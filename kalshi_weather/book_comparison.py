"""Pair already logged demo forecasts with later public quotes. No orders or assumed fills."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal as D, InvalidOperation
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from statistics import median
from time import sleep

import httpx

from kalshi_weather.config import DEFAULT_PUBLIC_MARKET_DATA_BASE_URL, DEFAULT_DEMO_TRADING_BASE_URL


def now():
    return datetime.now(timezone.utc)


def stamp(s):
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("Timezone required")
    return d.astimezone(timezone.utc)


def snapshot(path: Path):
    """Take one consistent read before sending any quote requests."""
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = list(map(dict, db.execute("""
            SELECT decision_id,decision_ts,market_ticker,station_icao,target_date_lst,
                   model_prob,yes_bid,yes_ask,action,reason
            FROM trade_decisions WHERE dry_run=0 AND decision_ts=(
              SELECT max(decision_ts) FROM trade_decisions WHERE dry_run=0)
              AND (series_ticker LIKE 'KXHIGH%' OR series_ticker LIKE 'KXLOWT%')
            ORDER BY market_ticker,decision_id""")))
    observed = now()
    if not rows or not 0 <= (observed-stamp(rows[0]['decision_ts'])).total_seconds() <= 300:
        raise ValueError("Missing, future or stale trader cycle")
    if len({r['market_ticker'] for r in rows}) != len(rows):
        raise ValueError("Ambiguous trader cycle")
    return observed, rows


def quote_fields(market):
    if not market:
        return None
    return {k: market.get(k) for k in (
        "ticker", "status", "close_time", "yes_bid_dollars", "yes_ask_dollars",
        "yes_bid_size_fp", "yes_ask_size_fp", "event_ticker", "strike_type",
        "floor_strike", "cap_strike")}


def compare(row, market, received):
    """Compare spreads only for two-sided books showing size on the public side."""
    if market is None:
        return "absent"
    if market["ticker"] != row["market_ticker"]:
        raise ValueError("Ticker mismatch")
    if market["status"] != "active":
        return "inactive"
    try:
        if (stamp(market["close_time"]) - received).total_seconds() <= 5400:
            return "inside_close_window"
        bid, ask, bs, az, db, da = (D(str(v)) for v in (
            market["yes_bid_dollars"], market["yes_ask_dollars"], market["yes_bid_size_fp"],
            market["yes_ask_size_fp"], row["yes_bid"], row["yes_ask"]))
        if not all(x.is_finite() for x in (bid, ask, bs, az, db, da)):
            return "malformed"
        if not 0 < bid < ask < 1 or min(bs, az) < 1:
            return "thin_public"
        if not 0 < db < da < 1:
            return "one_sided_demo"
        return "paired"
    except (InvalidOperation, ValueError, TypeError, AttributeError):
        return "malformed"


def _books(client, base, tickers, observed, cycle, *, include_terms=False):
    sent = now()
    response = client.get(base + "/markets", params={"tickers": ",".join(tickers)})
    response.raise_for_status()
    received = now()
    server = parsedate_to_datetime(response.headers["Date"])
    if (not observed <= sent <= received or (received-sent).total_seconds() > 5
            or abs((received-server).total_seconds()) > 5
            or (received-cycle).total_seconds() > 300):
        raise ValueError("Stale, slow or inconsistent public quote response")
    data = response.json()
    markets = {m["ticker"]: quote_fields(m) for m in data["markets"]}
    if include_terms:
        for m in data["markets"]:
            markets[m["ticker"]].update(rules_primary=m["rules_primary"],
                price_level_structure=m["price_level_structure"], result=m["result"],
                settlement_ts=m.get("settlement_ts"))
    if data.get("cursor") or len(markets) != len(data["markets"]) or set(markets)-set(tickers):
        raise ValueError("Ambiguous public market response")
    return markets, dict(request_at=sent.isoformat(), server_at=server.isoformat(), received_at=received.isoformat())


def capture(db_path, client):
    observed, rows = snapshot(db_path)
    pairs = []
    for offset in range(0, len(rows), 50):
        if offset:
            sleep(.42)  # Match the collector's per-host pacing.
        batch = rows[offset:offset+50]
        tickers = [r["market_ticker"] for r in batch]
        cycle = stamp(batch[0]["decision_ts"])
        demo, dt = _books(client, DEFAULT_DEMO_TRADING_BASE_URL, tickers, observed, cycle)
        public, pt = _books(client, DEFAULT_PUBLIC_MARKET_DATA_BASE_URL, tickers, observed, cycle)
        received = stamp(pt["received_at"])
        if not 0 <= (received-stamp(dt["request_at"])).total_seconds() <= 2:
            raise ValueError("Quote pair more than two seconds apart")
        for row in batch:
            tk = row["market_ticker"]
            dm, market = demo.get(tk), public.get(tk)
            current = dict(market_ticker=tk, yes_bid=dm and dm["yes_bid_dollars"],
                           yes_ask=dm and dm["yes_ask_dollars"])
            status = compare(current, market, received) if dm else "absent_demo"
            if status == "paired":
                demo_status = compare(current, dm, received)
                if demo_status != "paired":
                    status = "demo_" + demo_status.removesuffix("_public")
                elif stamp(dm["close_time"]) != stamp(market["close_time"]):
                    status = "different_close"
            pairs.append(dict(decision=row, demo_book=dm, demo=current, public=market, demo_times=dt,
                              status=status, **pt))
    return dict(observed_at=observed.isoformat(), pairs=pairs, live_authorized=False,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def describe(run):
    counts = Counter(x["status"] for x in run["pairs"])
    pairs = [x for x in run["pairs"] if x["status"] == "paired"]
    def values(x):
        demo, public = x["demo"], x["public"]
        return [D(str(v)) for v in (demo["yes_bid"], demo["yes_ask"],
                public["yes_bid_dollars"], public["yes_ask_dollars"])]
    books = [values(x) for x in pairs]
    wide = [(db, da, b, a) for db, da, b, a in books if da-db >= D(".04")]
    return dict(counts=dict(counts), observed_at=run["observed_at"],
                median_demo_spread_cents=float(median((da-db)*100 for db,da,b,a in books)) if books else None,
                median_public_spread_cents=float(median((a-b)*100 for db,da,b,a in books)) if books else None,
                wide_demo=len(wide), also_wide_public=sum(a-b >= D(".04") for db,da,b,a in wide),
                demo_ask_above_public=sum(da > a for db,da,b,a in wide),
                interpretation="Demo and public quotes collected within two seconds per pair. No execution assumed.")


def save(run, directory):
    directory.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(run, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    name = stamp(run["observed_at"]).strftime("%Y%m%dT%H%M%S%fZ")
    dest = directory / (name+"-"+sha256(raw).hexdigest()+".json")
    with dest.open("xb") as f:
        f.write(raw)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/kalshi_weather.sqlite"))
    parser.add_argument("--output", type=Path, default=Path("data/pilot100/paired-books"))
    args = parser.parse_args()
    with httpx.Client(timeout=5, follow_redirects=False) as http:
        run = capture(args.db, http)
    print(json.dumps(dict(describe(run), path=str(save(run, args.output))), indent=2))
