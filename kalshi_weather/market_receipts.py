"""Exact request/receipt intervals for the market leg of new collector sweeps.

Older rows have no receipt. A failed or interrupted pass stays incomplete.
The open-market response can span several pages, so time bounds refer to
the entire series request, never to individual exchange updates.
"""
from datetime import datetime, timezone
import json

from .stations import build_target_key


def _now():
    return datetime.now(timezone.utc).isoformat()


def _timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Naive collection time")
    return parsed.timestamp()


class MarketPass:
    """Record each new minute once, without attributing new times to earlier quotes."""

    def __init__(self, db, stamp):
        self.db = db
        self.stamp = stamp
        self.batches = []
        self.started_at = _now()
        with db:
            self.owned = db.execute("""
                INSERT OR IGNORE INTO market_receipts(snapshot_ts, started_at)
                SELECT ?, ? WHERE NOT EXISTS (
                  SELECT 1 FROM market_snapshots WHERE snapshot_ts=? LIMIT 1)
                """, (stamp, self.started_at, stamp)).rowcount == 1
        self.fees = {s: (ft, fm) for s, ft, fm in db.execute(
            "SELECT ticker, fee_type, fee_multiplier FROM series")}
        self.stations = {s: (icao, zone) for s, icao, zone in db.execute(
            "SELECT target_key, icao_station, timezone FROM station_mappings")}

    def received(self, series, markets, requested_at, received_at):
        if not self.owned:
            return
        contracts = {}
        for m in markets:
            tk = m["ticker"]
            station = self.stations.get(build_target_key(series, m))
            contracts[tk] = [m.get("event_ticker"), m.get("strike_type"),
                             m.get("floor_strike"), m.get("cap_strike"), m.get("close_time"), station]
        self.batches.append(dict(series=series, requested_at=requested_at, received_at=received_at,
                                 fees=self.fees.get(series), contracts=contracts))

    def finish(self, expected_batches, inserted):
        if not self.owned or len(self.batches) != expected_batches or not inserted:
            return
        if sum(len(b["contracts"]) for b in self.batches) != inserted:
            return
        finished = _now()
        with self.db:
            self.db.execute("""
                UPDATE market_receipts SET completed_at=?, batches_json=?, contract_count=?
                WHERE snapshot_ts=? AND started_at=? AND completed_at IS NULL
                """, (finished, json.dumps(self.batches, separators=(",", ":"), allow_nan=False),
                      inserted, self.stamp, self.started_at))


def load_receipts(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_receipts'").fetchone():
        return {}
    return {row[0]: row[1:] for row in db.execute(
        "SELECT snapshot_ts, started_at, completed_at, batches_json, contract_count FROM market_receipts")}


def verified_pass(stamp, receipt, rows, meta, closes):
    """Return completion time and verified tickers. Never fall back on a bad receipt."""
    started, finished, raw, count = receipt
    if not finished or not raw:
        return None
    start, end, ts = _timestamp(started), _timestamp(finished), _timestamp(stamp)
    if not ts <= start < ts+60 or end < start:
        return None
    expected, timing, excluded = set(), {}, set()
    seen = {row[0] for row in rows}
    last = start
    for batch in json.loads(raw):
        a, b = _timestamp(batch["requested_at"]), _timestamp(batch["received_at"])
        if not last <= a <= b <= end:
            return None
        last = b
        for tk, (event, strike, floor, cap, close, station) in batch["contracts"].items():
            if tk in expected:
                return None
            expected.add(tk)
            m = meta.get(tk)
            group = (event, tk if batch["series"] == "KXRAIN" else None)
            if (tk not in seen or not m or not station or batch["fees"] != ["quadratic", 1]
                    or batch["fees"] != [m["fee_type"], m["fee_multiplier"]]
                    or close != closes.get((tk, stamp))
                    or [event, strike, floor, cap, batch["series"], *station] !=
                       [m[k] for k in ("event_ticker", "strike_type", "floor_strike", "cap_strike",
                                       "series_ticker", "station_icao", "timezone")]):
                excluded.add(group)
                continue
            timing[tk] = (a, b, group)
    if len(expected) != count or not seen <= expected:
        return None
    return end, {tk: (a, b) for tk, (a, b, group) in timing.items() if group not in excluded}


def legacy_completions(db, stamps):
    """One successful job must identify exactly one raw snapshot minute and vice versa.

    Use the full capture history, before filtering tickers, weather dates or
    settlements. Interrupted collectors can leave a second minute in a
    successful job's interval. Neither minute then has a provable owner.
    """
    from bisect import bisect_right
    requested = set(stamps)
    all_stamps = set(requested)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='market_snapshots'").fetchone():
        all_stamps.update(r[0] for r in db.execute("SELECT DISTINCT snapshot_ts FROM market_snapshots"))
    ordered = sorted((_timestamp(stamp), stamp) for stamp in all_stamps)
    times = [t for t, _ in ordered]
    matches = {}
    for a, b in db.execute("""SELECT started_at,finished_at FROM collector_runs
        WHERE status='succeeded' AND markets_logged>0 AND finished_at IS NOT NULL"""):
        start, end = _timestamp(a), _timestamp(b)
        if end < start:
            continue
        lo = bisect_right(times, start-60)
        hi = bisect_right(times, end)
        for _, stamp in ordered[lo:hi]:
            matches[stamp] = end+1 if hi-lo == 1 and stamp not in matches else None
    return {stamp: ready for stamp, ready in matches.items() if stamp in requested and ready is not None}


def timed_sweeps(db, meta, sweeps, closes, *, max_age):
    """Filter book receipts before pricing without consulting forecasts or outcomes."""
    completions = legacy_completions(db, sweeps)
    receipts = load_receipts(db)
    # Verify collection before pricing. A rejected first sweep must never
    # populate the cached forecasts of a later valid sweep in the same bucket.
    accepted, ready_at, timing_at = {}, {}, {}
    for stamp in sorted(sweeps,key=_timestamp):
        ts,rows = _timestamp(stamp),sweeps[stamp]
        if stamp in receipts:
            verified = verified_pass(stamp,receipts[stamp],rows,meta,closes)
            if not verified or verified[0]-ts > max_age:
                continue
            ready,timing = verified
            rows = [r for r in rows if r[0] in timing]
            if not rows:
                continue
            timing_at[stamp]=timing
        else:
            ready = completions.get(stamp)
            if ready is None or ready-ts > max_age:
                continue
        accepted[stamp], ready_at[stamp] = rows, ready
    return accepted, ready_at, timing_at
