"""Reprice the archived sample without conditioning participation on a known settlement."""
from pathlib import Path
import json

from kalshi_weather import capacity_study as cap
from kalshi_weather.pilot100.inputs import epoch,fingerprint
from kalshi_weather.pilot100.tape import windows
from kalshi_weather.pilot100.replay import replay
from kalshi_weather.liquidity_study import build_study_policy,verify_ledger_budget_accounting
from kalshi_weather.prior_tape import load_prefixes, LOOKBACK
from kalshi_weather.settlement_study import paired
from kalshi_weather.volume_replay import stress_variants
from research.quote_capacity import opportunities,ceiling


def observed(q):
    return {k:v for k,v in q.items() if k not in ("result","settle","available_at","book_requested","book_received")}


def join(quotes, archived, receipts):
    labels = {fingerprint(observed(q)):q for q in archived}
    if len(labels)!=len(archived):
        raise ValueError("Duplicate archived proposals")
    pending = {m["ticker"]:m for m in receipts["markets"]}
    when = epoch(receipts["received"])
    if len(pending)!=len(receipts["markets"]) or when<=max(q["expires"] for q in quotes):
        raise ValueError("Ambiguous unresolved-market receipt")
    orders, sides = [],{}
    for q in quotes:
        if q!=observed(q):
            raise ValueError("Unexpected labels before selection")
        tk = q["ticker"]
        if tk not in pending:
            key = fingerprint(q)
            if key not in labels:
                raise ValueError("Proposal without matching execution window")
            orders.append(labels.pop(key))
            continue
        m = pending[tk]
        side = q.get("side","ask")
        if (m["status"]!="closed" or m.get("result") or m.get("settlement_ts")
                or not tk.startswith(m["event_ticker"]+"-")
                or not q["expires"]<=epoch(m["close_time"])<when
                or side!=sides.setdefault(tk,side)):
            raise ValueError("Not an unresolved single-direction contract")
        # The engine requires two-sided labels. Both endpoints release strictly
        # after the last decision. This is a stress horizon, never a booked result.
        orders.append(dict(q,result="yes" if side=="ask" else "no",settle=when,
                           available_at=when,pending_stress=True))
    if labels:
        raise ValueError("Prior proposal disappeared")
    return orders


def read(path):
    return json.loads(path.read_text())


def inputs(root):
    folder = root/"research"
    extra = read(folder/"inventory-trades.json")
    digest = extra["selection"]
    frozen = read(folder/f"inventory-{digest}.json")
    receipt = read(folder/"inventory-receipts.json")
    if fingerprint(frozen)!=digest or frozen["live_authorized"] is not False:
        raise ValueError("Changed selection")
    output = dict(live_authorized=False,validated=False,selection=digest,receipt_hash=fingerprint(receipt),
                  additional_tape=fingerprint(extra),market_count=len(frozen["markets"]),rows=[])
    return output, frozen, receipt, extra


def samples(root, frozen, receipt, extra):
    folder = root/"research"
    for key,expanded in [("asof_calendar_dec16",False),("expanded_dec16",True)]:
        archive = read(folder/f"partition-checked-{key}.json")
        prior,tape,hashes = cap.load_pilot_artifacts(root/key, verify_profile=not expanded)
        paired(prior,archive)
        if archive["target_calendar"]!=frozen["calendar"]:
            raise ValueError("Calendar changed")
        orders = join(frozen[key],archive["quotes"],receipt)
        data = dict(archive,quotes=orders)
        pending = {q["ticker"] for q in orders if q.get("pending_stress")}
        data["books"] = {**archive["books"], **{tk:[] for tk in pending}}
        if pending & set(tape):
            raise ValueError("Overlapping tape")
        for tk,(lo,hi) in windows(data).items():
            if tk in pending:
                cached = read(folder/"inventory-cache"/(fingerprint([tk,lo-LOOKBACK,hi])+".json"))
                if (cached!=dict(start=lo-LOOKBACK,end=hi,ticker=tk,trades=extra["trades"][tk])
                        or any(not lo-LOOKBACK<=r[0]<=hi for r in cached["trades"])):
                    raise ValueError("Unverified supplemental tape")
                tape[tk]=cached["trades"]
        yield key, expanded, data, tape


def run(root):
    folder = root/"research"
    output, frozen, receipt, extra = inputs(root)
    for key, expanded, data, tape in samples(root, frozen, receipt, extra):
        orders = data["quotes"]
        variants = [("pilot",data)]
        if expanded:
            prefix = load_prefixes(root/key,folder/"prefix-15m.json")
            history = {tk:prefix.get(tk,[])+rows for tk,rows in tape.items()}
            coverage = {tk:[(a-LOOKBACK,b)] for tk,(a,b) in windows(data).items()}
            variants = [(k,v) for k,v in stress_variants(data,history,coverage) if not k.startswith("active")]
        for name,variant in variants:
            days,offers = opportunities(variant["quotes"],tape)
            for bank in ((100,1000,5000,10000,25000,50000) if expanded else (100,)):
                policy = build_study_policy(bank) if expanded else cap.build_unchanged_pilot_policy(100)
                limit = ceiling(days,offers,frozen["calendar"],bank,one_contract=bank==100)
                for case in cap.STUDY_EXECUTION_SCENARIOS[:3]:
                    scores = []
                    for upside in (False,True):
                        qs=[dict(q,result="no" if q["result"]=="yes" else "yes")
                            if upside and q.get("pending_stress") else q for q in variant["quotes"]]
                        sample = dict(variant,quotes=qs)
                        sim=cap.simulate_capacity(sample,tape,policy,case,calendar_days=frozen["calendar"],
                                                  verify_profile=not expanded,include_ledger=True)
                        ledger=sim["ledger"]
                        verify_ledger_budget_accounting(result=sim,ledger=ledger,policy=policy,case=case)
                        if not expanded:
                            check = replay(sample,tape,case)
                            if [(r["ticker"],r["ready"],r["filled"],r["net"]) for r in check["ledger"]] != [
                                (r["ticker"],r["ready"],r["filled"],r["net"]) for r in ledger]:
                                raise ValueError("Independent pilot replay disagrees")
                        scores.append(dict(net=sim["net_dollars"],daily=sim["mean_daily_dollars"],
                             orders=sim["orders"],fills=sim["fills"],
                             unresolved_orders=sum(1 for r in ledger if r.get("pending_stress")),
                             unresolved_filled=sum(r["filled"] for r in ledger if r.get("pending_stress")),
                             decisions=fingerprint([{k:r[k] for k in ("ticker","ready","requested_contracts","fills")}
                                                   for r in ledger])))
                    low,high=scores
                    if (low["decisions"]!=high["decisions"] or high["daily"] > limit["daily_bound"]+1e-6
                            or abs(high["net"]-low["net"]-low["unresolved_filled"])>1e-6):
                        raise AssertionError("Future outcomes affected decisions, or unbounded fill")
                    output["rows"].append(dict(strategy=name,bank=bank,case=case.name,quotes=len(orders),
                                               ceiling=limit,low=low,high=high))
    return output


def render(output):
    lines = ["# Participation before settlement, December 8–15", "",
             "The inventory contains 2,608 active weather tickers. Eight had no local result and the public "
             "exchange reported all eight closed without an outcome. Nine additional Denver temperature "
             "proposals and three Orlando rain proposals were absent from the settled-only study. "
             "The expanded strategy includes both groups. The temperature pilot includes Denver only.", "",
             "Both endpoints hold unresolved collateral through the last decision. The low endpoint treats "
             "all pending fills as losses and the high endpoint treats them as wins. Orders, quantities and "
             "trade IDs were identical under both labels. All numbers are simulations. Daily limits in the "
             "last column assume free queue priority and a win on every execution. The average uses eight dates.", "",
             "| Rule | Capital | Execution | Posted | Filled orders | Pending orders | Pending contracts filled | Net range | Daily ceiling |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in output["rows"]:
        if r["bank"] not in (100,50000):
            continue
        l,h = r["low"],r["high"]
        lines.append(f"| {r['strategy']} | ${r['bank']:,} | {r['case']} | {l['orders']} | {l['fills']} | "
                     f"{l['unresolved_orders']} | {l['unresolved_filled']:g} | ${l['net']:+.2f} to ${h['net']:+.2f} | "
                     f"${r['ceiling']['daily_bound']:.2f} |")
    return "\n".join(lines+["", "Selection uses snapshot books, current static contract, station and fee metadata, "
              "and the historical weather index with point-in-time calibration. Results from previous development "
              "work informed the strategy. The test isolates missing outcomes as one source of bias. "
              "Market metadata revisions and unobserved queue changes remain possible.", ""])


if __name__=="__main__":
    root=Path("data/pilot100")
    out=run(root)
    (root/"research/inventory-replay.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    (root/"research/inventory-replay.md").write_text(render(out))
    print(render(out))
