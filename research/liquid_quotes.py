"""One predeclared research candidate. No orders or live settings.

Choose at most one new weather ticker in each UTC hour. Require the latest
book imbalance and the preceding price move to agree. Rank only on volume.
No trained weather model or settlement table is used in selection.
"""
from collections import defaultdict
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal as D
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sqlite3

from kalshi_weather.collector import parse_event_target_date
from kalshi_weather.pilot100.inputs import epoch, fingerprint
from kalshi_weather.pilot100.tape import backfill, write_json
from kalshi_weather.stations import build_target_key
from kalshi_weather.strategy import get_station_region

CALENDAR = [(date(2026,12,8)+timedelta(days=n)).isoformat() for n in range(8)]
RULE = dict(mid_range=[.20,.80], min_interval=300, max_interval=2700, min_traded=50,
            min_move=.02, max_spread=.03, ttl=900, cutoff_seconds=5400,
            price="join best on side of move", forecast="top size weighted microprice",
            selection="one ticker per UTC hour and one order per ticker, largest volume change first",
            volume_cap_fraction=.10, live_authorized=False)


def signal(previous, current):
    tk, ts, ready, b, a, bs, az, vol, close = current
    if previous is None or previous[0] != tk:
        return None
    _, earlier, prev_ready, b0, a0, _, _, vol0, _ = previous
    if not (300 <= ts-earlier <= 2700 and prev_ready <= ts <= ready and close-ready >= 5400+900):
        return None
    b, a, bs, az, vol, b0, a0, vol0 = map(lambda n: D(str(n)), (b,a,bs,az,vol,b0,a0,vol0))
    mid, move = (b+a)/2, (b+a-b0-a0)/2
    if not (0 < b0 < a0 < 1 and 0 < b < a < 1 and a-b <= D(".03") and min(bs,az) >= 1
            and D(".20") <= mid <= D(".80") and vol-vol0 >= 50 and abs(move) >= D(".02")
            and (bs-az)*move > 0):
        return None
    buying = move > 0
    px = b if buying else a
    micro = (a*bs+b*az)/(bs+az)
    return dict(ticker=tk, snapshot=ts, ready=ready, expires=ready+900, side="bid" if buying else "ask",
                bid=float(b), ask=float(a), limit=float(px), ahead=float(bs if buying else az),
                fair=float(micro), edge=float(abs(micro-px)), delta_volume=float(vol-vol0),
                liquidity_clip=int((vol-vol0)/10), previous_snapshot=earlier, move=float(move))


def select(sweeps):
    seen, hours, last, selected = set(), set(), {}, []
    previous_ready = 0
    for ready, rows in sweeps:
        if ready <= previous_ready:
            raise ValueError("Unordered sweeps")
        previous_ready = ready
        hour = int(ready // 3600)
        candidates = []
        for row, attrs in rows:
            tk = row[0]
            if row[2] != ready or (tk in last and row[1] <= last[tk][1]):
                raise ValueError("Ambiguous observation")
            q = signal(last.get(tk), row)
            last[tk] = row
            if q and tk not in seen:
                candidates.append(dict(q, **attrs))
        if candidates and hour not in hours:
            choice = min(candidates,key=lambda q:(-q["delta_volume"],q["ticker"]))
            hours.add(hour)
            selected.append(choice)
            seen.add(choice["ticker"])
    return selected


def build(conn):
    # The archive uses minute timestamps. Wait for an unambiguous completed
    # cycle. Exclude all later revisions, settlement columns and current status.
    runs = [(epoch(a),epoch(b)) for a,b in conn.execute(
        "SELECT started_at,finished_at FROM collector_runs WHERE status='succeeded' "
        "AND markets_logged>0 AND finished_at IS NOT NULL")]
    stations = dict(conn.execute("SELECT target_key,icao_station FROM station_mappings"))
    fees = set(r[0] for r in conn.execute(
        "SELECT ticker FROM series WHERE fee_type='quadratic' AND fee_multiplier=1"))
    sweeps = defaultdict(list)
    for t,tk,series,evt,b,a,bs,az,v,cl in conn.execute("""
        SELECT snapshot_ts,market_ticker,series_ticker,event_ticker,yes_bid_dollars,
               yes_ask_dollars,yes_bid_size_fp,yes_ask_size_fp,volume_fp,close_time
        FROM market_snapshots WHERE status='active'
        AND (series_ticker LIKE 'KXHIGH%' OR series_ticker LIKE 'KXLOWT%' OR series_ticker='KXRAIN')
        ORDER BY snapshot_ts,market_ticker"""):
        day = parse_event_target_date(evt)
        if (day not in CALENDAR or not tk.startswith(evt+"-") or not evt.startswith(series+"-")
                or None in (b,a,bs,az,v,cl) or series not in fees):
            continue
        station = stations.get(build_target_key(series, {"ticker":tk}))
        if not station or not (0 <= b < a <= 1 and min(bs,az,v) >= 0):
            continue
        sweeps[t].append(((tk,b,a,bs,az,v,epoch(cl)),dict(day=day, series=series,station=station,
                                                         region=get_station_region(station))))
    def ordered():
        for stamp,rows in sorted(sweeps.items(),key=lambda item:epoch(item[0])):
            ts = epoch(stamp)
            matches = [end+1 for start,end in runs if start < ts+60 and end >= max(start,ts)]
            if len(matches)!=1 or matches[0]-ts>600:
                continue
            ready=matches[0]
            yield ready, [((tk,ts,ready,*fields),attrs) for (tk,*fields),attrs in rows]
    return dict(rule=RULE, quotes=select(ordered()), target_calendar=CALENDAR, live_authorized=False,
                selector_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def read(path):
    doc=json.loads((path/"selection.json").read_text())
    data=doc["data"]
    if (doc["sha256"]!=fingerprint(data) or data["rule"]!=RULE or data["live_authorized"] is not False
            or data["selector_sha256"]!=sha256(Path(__file__).read_bytes()).hexdigest()
            or any(set(q) & {"result","settle","available_at"} for q in data["quotes"])):
        raise ValueError("Unverified signal archive")
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","fetch"])
    p.add_argument("path",type=Path)
    p.add_argument("--db",type=Path,default=Path("data/kalshi_weather.sqlite"))
    a=p.parse_args()
    if a.action=="prepare":
        with closing(sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            db.execute("BEGIN")
            data=build(db)
        if not data["quotes"]:
            raise ValueError("No signals")
        a.path.mkdir(parents=True, exist_ok=False)
        write_json(a.path/"selection.json",dict(data=data,sha256=fingerprint(data)))
        print("Orders",len(data["quotes"]),fingerprint(data))
    else:
        data=read(a.path)
        if (a.path/"trades.json").exists():
            raise FileExistsError("Keep existing trades")
        # Include the collection interval for the pre-quote stale price check.
        query=dict(quotes=[dict(q,ready=q["snapshot"]) for q in data["quotes"]])
        trades=backfill(query,a.path/"cache")
        write_json(a.path/"trades.json",dict(trades=trades,selection=fingerprint(data),sha256=fingerprint(trades)))
        print("Markets and records",len(trades),sum(map(len,trades.values())))
