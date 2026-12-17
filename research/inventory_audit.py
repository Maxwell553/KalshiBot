"""Check historical selection against all active books, including still-unresolved tickers.

The market universe uses snapshot identities and static contract terms. The
weather index may use earlier settled calibration data subject to its as-of
filters. Current-event labels are attached only after sealing selection.
"""
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import json

from kalshi_weather import backtest, market_receipts
from kalshi_weather.collector import parse_event_target_date
from kalshi_weather.pilot100.inputs import epoch, fingerprint, propose_sweep, signal_profile
from kalshi_weather.pilot100.policy import LIMITS
from kalshi_weather.pilot100.tape import write_json
from kalshi_weather.stations import build_target_key, is_celsius_contract
from research.liquid_quotes import CALENDAR


def inventory(db, calendar=CALENDAR, *, diagnostics=None):
    excluded_celsius = set()
    dates = set(calendar)
    if not dates:
        raise ValueError("Empty weather calendar")
    terms = {tk:(series,event,kind,lo,hi) for tk,series,event,kind,lo,hi in db.execute(
        "SELECT ticker,series_ticker,event_ticker,strike_type,floor_strike,cap_strike FROM markets")}
    stations = {key:(st,tz) for key,st,tz in db.execute(
        "SELECT target_key,icao_station,timezone FROM station_mappings")}
    fees = {tk:(kind,mult) for tk,kind,mult in db.execute("SELECT ticker,fee_type,fee_multiplier FROM series")}
    meta, sweeps, closes = {}, defaultdict(list), {}
    for ts,tk,series,event,b,a,bs,az,v,cl in db.execute("""
        SELECT snapshot_ts,market_ticker,series_ticker,event_ticker,yes_bid_dollars,
               yes_ask_dollars,yes_bid_size_fp,yes_ask_size_fp,volume_fp,close_time
        FROM market_snapshots WHERE status='active'
        AND (series_ticker LIKE 'KXHIGH%' OR series_ticker LIKE 'KXLOWT%' OR series_ticker='KXRAIN')
        ORDER BY snapshot_ts,market_ticker"""):
        if parse_event_target_date(event) not in dates:
            continue
        if tk not in terms or terms[tk][:2] != (series,event) or not tk.startswith(event+"-"):
            raise ValueError("Unknown or inconsistent market")
        if is_celsius_contract(series):
            excluded_celsius.add(tk)
            continue
        if tk not in meta:
            day = parse_event_target_date(event)
            st,tz = stations[build_target_key(series,{"ticker":tk})]
            _,_,kind,lo,hi = terms[tk]
            fee,mult = fees[series]
            if day not in dates or not st or not tz or not kind or (fee,mult)!=("quadratic",1):
                raise ValueError("Unverified terms")
            meta[tk] = dict(series_ticker=series,event_ticker=event,station_icao=st,timezone=tz,
                            strike_type=kind,floor_strike=lo,cap_strike=hi,fee_type=fee,
                            fee_multiplier=mult,target_date_lst=day)
        if b is None or a is None or not cl or epoch(ts)>=epoch(cl):
            continue
        sweeps[ts].append((tk,b,a,bs,az,v))
        closes[tk,ts] = cl
    if diagnostics is not None:
        diagnostics["excluded_celsius"] = sorted(excluded_celsius)
    return meta,sweeps,closes


def timed_sweeps(db, meta, sweeps, closes):
    return market_receipts.timed_sweeps(db, meta, sweeps, closes, max_age=LIMITS.max_snapshot_age)


def decisions(db, calendar=CALENDAR, *, diagnostics=None):
    meta,sweeps,closes = inventory(db,calendar,diagnostics=diagnostics)
    accepted, ready_at, timing_at = timed_sweeps(db, meta, sweeps, closes)
    audit = backtest._PointInTimeAudit()
    index = backtest._AsOfDataIndex(db, audit)
    times = {ts:datetime.fromtimestamp(epoch(ts),timezone.utc) for ts in sweeps}
    raw,dsm = backtest._price_snapshot_events(index,meta,accepted,times)
    if diagnostics is not None:
        diagnostics.update(timed=len(timing_at),legacy=len(accepted)-len(timing_at),
                           excluded=len(sweeps)-len(accepted),timing_audit=audit.to_dict())
    data = dict(mkt_meta=meta,raw_cache=raw,dsm_cache=dsm,snap_close_time_map=closes)
    result = dict(calendar=calendar,markets=sorted(meta),live_authorized=False,validated=False)
    for key,expanded in [("asof_calendar_dec16",False),("expanded_dec16",True)]:
        cfg,families,_ = signal_profile(expanded)
        previous,books,quotes = {},defaultdict(list),[]
        series = {m["series_ticker"] for m in meta.values()}
        for stamp,rows in accepted.items():
            batch = propose_sweep(data,stamp,rows,ready_at[stamp],cfg,families,series,previous,books,
                                  research_channels=expanded,historical=False)
            if stamp in timing_at:
                for q in batch:
                    q["book_requested"],q["book_received"] = timing_at[stamp][q["ticker"]]
            quotes.extend(batch)
        result[key] = quotes
    return result


def compare(selection,db,folder):
    known = {r[0] for r in db.execute("SELECT market_ticker FROM settlements WHERE result IN ('yes','no')")}
    audit = dict(live_authorized=False,validated=False,selection=fingerprint(selection),
                 missing=sorted(set(selection["markets"])-known),total_markets=len(selection["markets"]))
    for key in ("asof_calendar_dec16","expanded_dec16"):
        old = json.loads((folder/f"partition-checked-{key}.json").read_text())["quotes"]
        rows = [{k:v for k,v in q.items() if k not in ("result","settle","available_at","book_requested",
                                                         "book_received")} for q in old]
        first,second = [{fingerprint(q):q for q in sample} for sample in (rows,selection[key])]
        if len(first)!=len(rows) or len(second)!=len(selection[key]):
            raise ValueError("Duplicate signal")
        audit[key] = dict(before=len(first),all_active=len(second),exact_matches=len(first.keys()&second.keys()),
                          added=[second[k] for k in sorted(second.keys()-first.keys())],
                          removed=[first[k] for k in sorted(first.keys()-second.keys())])
    return audit


if __name__ == "__main__":
    folder = Path("data/pilot100/research")
    with closing(backtest._open_readonly_sqlite(Path("data/kalshi_weather.sqlite"))) as db:
        db.execute("BEGIN")
        selection = decisions(db)
        dest = folder/("inventory-"+fingerprint(selection)+".json")
        if not dest.exists():
            write_json(dest,selection)
        if fingerprint(json.loads(dest.read_text())) != dest.stem.split("-")[-1]:
            raise ValueError("Corrupt selection")
        audit = compare(selection,db,folder)
    target=folder/("inventory-audit-"+fingerprint(audit)+".json")
    if not target.exists():
        write_json(target,audit)
    print(str(audit)[:1200])
