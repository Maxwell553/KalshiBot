"""Deterministic one-contract strategy shared by the paper journal and the forward ledger."""
from collections import defaultdict
from decimal import Decimal as D
import math

from kalshi_weather import backtest
from kalshi_weather.pilot100.inputs import propose_sweep, signal_profile
from kalshi_weather.pilot100.partitions import complete_temperature
from kalshi_weather.pilot100.policy import entry_block, LIMITS
from kalshi_weather.book_comparison import stamp

ZERO = D(0)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def score(weather,meta,books,prior,ready):
    """Use only temperature events with full, synchronized contract coverage."""
    cutoff=weather.cutoff
    key=cutoff.isoformat()
    groups=defaultdict(list)
    for tk,m in meta.items():
        groups[m["event_ticker"]].append(tk)
    rows,closes=[],{}
    for names in groups.values():
        if not complete_temperature(names,meta) or not all(tk in books for tk in names):
            continue
        batch=[]
        for tk in sorted(names):
            book=books[tk]
            try:
                b,a,x,y=[float(book[k]) for k in ("yes_bid_dollars","yes_ask_dollars",
                                                 "yes_bid_size_fp","yes_ask_size_fp")]
                if (book["status"]!="active" or not 0<=b<a<=1 or not all(math.isfinite(z) and z>=0 for z in (x,y))
                        or stamp(book["close_time"])<=ready):
                    break
            except (KeyError,TypeError,ValueError,AttributeError):
                break
            batch.append((tk,b,a,x,y,None))
        if len(batch)==len(names) and len({stamp(books[t]["close_time"]) for t in names})==1:
            rows.extend(batch)
            closes.update({(t,key):books[t]["close_time"] for t in names})
    rows.sort()
    raw,dsm=backtest._price_snapshot_events(weather,meta,{key:rows},{key:cutoff})
    cfg,families,_=signal_profile(False)
    data=dict(mkt_meta=meta,raw_cache=raw,dsm_cache=dsm,snap_close_time_map=closes)
    quotes=propose_sweep(data,key,rows,ready.timestamp(),cfg,families,
                         {m["series_ticker"] for m in meta.values()},prior.copy(),defaultdict(list),
                         research_channels=False,historical=False)
    for q in quotes:
        q["expires"]=min(q["expires"],q["ready"]+LIMITS.ttl_seconds)
        require(0.05<=q["limit"]<=0.25 and q["ready"]<q["expires"]
                and q.get("side","ask")=="ask","Unexpected pilot proposal")
    return sorted(quotes,key=lambda q:(-q["edge"],q["ticker"])),len(rows)


def empty_state():
    return dict(equity="100",pending={},recent=[],losses={})


def allocate(quotes,state,when):
    """Reserve full liability on each accepted proposal before seeing any trade."""
    pending=state["pending"]
    recent=[t for t in state["recent"] if t>when-3600]
    risk=sum((D(r["risk"]) for r in pending.values()),ZERO)
    regions=defaultdict(lambda:ZERO)
    for r in pending.values():
        regions[r["region"]]+=D(r["risk"])
    gross=D(state["losses"].get(str(int(when//86400)),"0"))
    decisions=[]
    seen=set()
    for q in sorted(quotes,key=lambda q:(-q["edge"],q["ticker"])):
        tk=q["ticker"]
        require(q["ready"]==when and tk not in seen and not set(q)&{"result","settle","available_at"}
                and q.get("side","ask")=="ask" and tk.startswith(("KXHIGH","KXLOWT"))
                and .05<=q["limit"]<=.25 and when<q["expires"]<=when+900,"Invalid pilot quote")
        seen.add(tk)
        cost=1-D(str(q["limit"]))
        reason=entry_block(cost=cost,settled_equity=D(state["equity"]),open_risk=risk,
                    region_risk=regions[q["region"]],gross_daily_losses=gross,
                    hourly_orders=len(recent),existing=tk in pending)
        require(reason!="invalid_account_state","Unsafe account state")
        if not reason:
            risk+=cost
            regions[q["region"]]+=cost
            recent.append(when)
        decisions.append(dict(ticker=tk,reason=reason,accepted=reason is None,
                              reserved=str(cost if not reason else ZERO),risk_after=str(risk)))
    return decisions


def final_quotes(first,second):
    eligible={q["ticker"] for q in first}
    return [q for q in second if q["ticker"] in eligible]
