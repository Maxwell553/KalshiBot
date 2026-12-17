"""Offline queue and collateral replay for a single weather date without any outcomes."""
import argparse
from collections import Counter,deque
from decimal import Decimal as D
from heapq import heappop, heappush
from pathlib import Path
import json

from kalshi_weather import capacity_study as cap
from kalshi_weather.liquidity_study import build_study_policy
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.tape import windows,write_json
from kalshi_weather.volume_replay import stress_variants
from research.quote_capacity import opportunities


def finished(selection,cutoff):
    if selection["live_authorized"] is not False or len(selection["calendar"])!=1:
        raise ValueError("Expected one research date")
    out={}
    for key in ("pilot","expanded"):
        if any(q["day"]!=selection["calendar"][0] or set(q)&{"result","settle","available_at"}
               or not q["snapshot"]<=q["ready"]<q["expires"] for q in selection[key]):
            raise ValueError("Unexpected clock or outcome")
        out[key]=[dict(q,expires=min(q["expires"],q["ready"]+900))
                  for q in selection[key] if q["ready"]+930<cutoff]
    return out


def match(quotes,tape,policy,case,*,arrival_stress=None,coverage=None,pressure_delay=None):
    if pressure_delay is not None and (arrival_stress!="book" or not coverage):
        raise ValueError("Pressure research requires verified timing and the book veto")
    if case.ttl>900 or any(set(q)&{"result","settle","available_at"} for q in quotes):
        raise ValueError("Unsupported timing or market outcome")
    opportunities(quotes,tape)
    prints={p[4]:D(str(p[3])) for trades in tape.values() for p in trades}
    if any(trades!=sorted(trades) for trades in tape.values()):
        raise ValueError("Unordered trade tape")
    recent,unfilled,locked=deque(),[],set()
    by_region,skips=Counter(),Counter()
    risk=peak=D(0)
    ledger=[]

    def expire(t):
        nonlocal risk
        while unfilled and unfilled[0][0]<=t:
            _,tk,region,release,unlock=heappop(unfilled)
            risk-=release
            by_region[region]-=release
            if unlock:
                locked.remove(tk)

    for q in sorted(quotes,key=lambda x:(x["ready"],-x["edge"],x["ticker"])):
        now,tk,region=q["ready"],q["ticker"],q["region"]
        expire(now)
        while recent and recent[0]<=now-3600:
            recent.popleft()
        cost=cap._cost(q)+D(case.cost_cents)/100
        qty,block=cap._decide_order_size(quote=q,policy=policy,cost_pc=cost,
                         settled_equity=policy.bankroll_dollars,open_risk=risk,
                         region_risk=by_region.get(region,D(0)),gross_daily_losses=D(0),
                         hourly_orders=len(recent),existing=tk in locked)
        if block=="invalid_account_state":
            raise ValueError("Invalid collateral state")
        if block:
            skips[block]+=1
            continue
        recent.append(now)
        locked.add(tk)
        risk+=qty*cost
        peak=max(peak,risk)
        by_region[region]+=qty*cost
        if (risk>min(policy.open_risk_cap_dollars,policy.daily_loss_cap_dollars)
                or by_region[region]>policy.region_cap_dollars or qty*cost>policy.market_cap_dollars):
            raise AssertionError("Reservation exceeds policy")
        touched=cap.arrival_touch_ids(q,tape[tk],case,arrival_stress,coverage)
        execution,alarm=(tape[tk],None) if touched else cap.trade_pressure.after_arrival(
            q,tape[tk],case,pressure_delay,coverage.get(tk) if coverage else None)
        fills=[] if touched else cap.match_resting_ask(q,execution,case,requested_contracts=qty,remaining_print_qty=prints)
        amount=sum((r["qty_dec"] for r in fills),D(0))
        # Nothing is returned to available funds before expiry. Even partial
        # matches keep the ticker locked through the end of this cohort.
        heappush(unfilled,(min(q["expires"],now+case.ttl),tk,region,(qty-amount)*cost,amount==0))
        ledger.append(dict(ticker=tk,ready=now,limit=q["limit"],side=q.get("side","ask"),requested=qty,
                           **({"arrival_touch_ids":touched} if arrival_stress is not None else {}),
                           **({"pressure_alarm":alarm} if pressure_delay is not None else {}),
                           filled=float(amount),reserved_at_expiry=str(amount*cost),
                           prints=[{k:v for k,v in f.items() if k!="qty_dec"} for f in fills]))
    expire(float("inf"))
    if (sum((D(r["reserved_at_expiry"]) for r in ledger),D(0))!=risk or sum(by_region.values())!=risk
            or len(locked)!=sum(bool(r["filled"]) for r in ledger) or any(x<0 for x in prints.values())):
        raise AssertionError("Mismatch in outstanding collateral or trade use")
    return dict(orders=len(ledger),eligible_orders=len(locked),units=sum(r["filled"] for r in ledger),
                risk=float(risk),peak=float(peak),skips=dict(skips),ledger=ledger)


def verified_inputs(folder,selections):
    meta=json.loads((folder/"selection.json").read_text())
    d=json.loads((selections/(meta["selection"]+".json")).read_text())
    doc=json.loads((folder/"tape.json").read_text())
    tape=doc["trades"]
    if (meta["live_authorized"] is not False or fingerprint(d)!=meta["selection"] or
            fingerprint(meta)!=doc["metadata"] or fingerprint(tape)!=doc["sha256"]):
        raise ValueError("Unverified input")
    groups=finished(d,meta["asof"])
    query=[dict(q,ready=q["ready"]-900) for q in groups["expanded"]+groups["pilot"]]
    bounds=windows(dict(quotes=query))
    if fingerprint(query)!=meta["window_hash"] or set(tape)!=set(bounds):
        raise ValueError("Wrong windows")
    for tk,(a,b) in bounds.items():
        cache=json.loads((folder/"cache"/(fingerprint([tk,a,b])+".json")).read_text())
        if cache!=dict(ticker=tk,start=a,end=b,trades=tape[tk]) or any(not a<=r[0]<=b for r in tape[tk]):
            raise ValueError("Invalid cached trades")
    result=dict(**meta,trade_hash=doc["sha256"],actual_fills=False,validated=False,
                records=sum(map(len,tape.values())),markets=len(tape),runs=[])
    variants=[("pilot",groups["pilot"])]
    variants.extend((k,v["quotes"]) for k,v in stress_variants(dict(quotes=groups["expanded"]),tape,
                    {tk:[(a,b)] for tk,(a,b) in bounds.items()}) if k in ("baseline","limited + stale filter"))
    return result, variants, tape, bounds


def study(folder,selections,*,arrival_stress=None):
    result, variants, tape, bounds = verified_inputs(folder,selections)
    if arrival_stress:
        result["arrival_stress"] = arrival_stress
    for key,quotes in variants:
        for bank in ((100,) if key=="pilot" else (100,50000)):
            policy=cap.build_unchanged_pilot_policy(100) if key=="pilot" else build_study_policy(bank)
            for case in cap.STUDY_EXECUTION_SCENARIOS[:3]:
                r=match(quotes,tape,policy,case,arrival_stress=arrival_stress,coverage=bounds)
                result["runs"].append(dict(strategy=key,signals=len(quotes),bank=bank,case=case.name,**r))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?",default=Path("data/pilot100/research/dec16-unsettled"))
    parser.add_argument("--selections",type=Path,default=Path("data/pilot100/selections"))
    args=parser.parse_args()
    result=study(args.folder,args.selections)
    write_json(args.folder/"report.json",result)
    print(result["markets"],result["records"])
    for r in result["runs"]:
        print(r["strategy"],r["bank"],r["case"],r["orders"],r["eligible_orders"],round(r["units"],3),r["risk"])
