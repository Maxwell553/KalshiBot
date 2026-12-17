"""Read-only comparison of completed demo asks with recent public trade prints.

Run with `python -m kalshi_weather.maker_audit --since 2026-12-17T02:01:00Z`.
No credit is given for resting orders, unobserved depth or hypothetical P&L.
Prices at our ask can have queue ahead. Higher trades are stronger evidence,
but even these cannot prove how another participant would have reacted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal as D
import json
import sqlite3

from .config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL, DEFAULT_PUBLIC_MARKET_DATA_BASE_URL
from .http_client import RateLimitedHttpClient
from .kalshi_demo import KalshiDemoClient
from .safety import SafetyGuard


def stamp(value):
    ts = datetime.fromisoformat(value)
    if ts.tzinfo is None:
        raise ValueError("Timezone required")
    return ts.astimezone(timezone.utc)


def windows(decisions, orders, since, until):
    """Use exchange creation times. Cycle start times can precede posting by minutes."""
    lookup = {o["order_id"]: o for o in orders}
    if len(lookup) != len(orders):
        raise ValueError("Duplicate exchange order")
    result = defaultdict(list)
    pending = 0
    for oid, ticker, limit in decisions:
        o = lookup.get(oid)
        if not o or o["ticker"] != ticker or o["book_side"] != "ask" or (
                D(o["yes_price_dollars"]) != D(str(limit))):
            raise ValueError("Missing or mismatched exchange ask")
        start = stamp(o["created_time"])
        if not since <= start < until:
            continue
        expiration = stamp(o["expiration_time"])
        updated = stamp(o["last_update_time"])
        if o["status"] == "resting" or updated > until:
            pending += 1
            continue
        qty, filled = D(o["initial_count_fp"]), D(o["fill_count_fp"])
        if (o["status"] not in {"canceled", "executed"} or D(o["remaining_count_fp"]) != 0
                or not 0 <= filled <= qty or qty <= 0 or not qty.is_finite()
                or updated < start or not 0 < (expiration-start).total_seconds() <= 900):
            raise ValueError("Invalid order window or quantity")
        result[ticker].append(dict(start=start, end=min(updated, expiration), limit=D(str(limit)),
                                   offered=qty, demo_filled=filled))
    for group in result.values():
        group.sort(key=lambda w: w["start"])
        if any(a["end"] > b["start"] for a, b in zip(group, group[1:])):
            raise ValueError("Overlapping windows could double-count trade volume")
    return result, pending


def public_trades(client, ticker, group):
    """Read all pages for a recent window or fail without a partial score."""
    query = dict(ticker=ticker, min_ts=int(group[0]["start"].timestamp()) - 1,
                 max_ts=int(group[-1]["end"].timestamp()) + 1, limit=1000)
    cursors, seen = set(), {}
    while True:
        page = client.get_json(DEFAULT_PUBLIC_MARKET_DATA_BASE_URL + "/markets/trades", params=query)
        if not isinstance(page.get("trades"), list):
            raise ValueError("Incomplete trades response")
        for row in page["trades"]:
            uid = row["trade_id"]
            if not uid or row["ticker"] != ticker or seen.setdefault(uid, row) != row:
                raise ValueError("Conflicting public trade")
        cursor = page["cursor"]
        if cursor == "":
            return list(seen.values())
        if not isinstance(cursor, str) or cursor in cursors:
            raise ValueError("Broken public trade pagination")
        cursors.add(cursor)
        query["cursor"] = cursor


def compare(ticker, group, trades):
    results = []
    for w in group:
        through = compatible = D(0)
        for r in trades:
            if r["is_block_trade"] is not False or r["taker_outcome_side"] != "yes":
                continue
            ts = stamp(r["created_time"])
            if (ts-w["start"]).total_seconds() <= 2 or ts >= w["end"]:
                continue
            px, qty = D(r["yes_price_dollars"]), D(r["count_fp"])
            if not 0 <= px <= 1 or not qty.is_finite() or qty <= 0:
                raise ValueError("Invalid public trade amounts")
            if px >= w["limit"]:
                compatible += qty
            if px > w["limit"]:
                through += qty
        results.append(dict(ticker=ticker, **w, at_or_above=min(w["offered"], compatible),
                            strictly_above=min(w["offered"], through)))
    return results


def audit(settings, since, until):
    if (settings.safety.trading_env != "demo" or settings.trading_base_url != DEFAULT_DEMO_TRADING_BASE_URL
            or since >= until or until > datetime.now(timezone.utc)):
        raise ValueError("Expected a completed interval and demo credentials")
    with closing(sqlite3.connect(settings.db_path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        decisions = list(db.execute("""
            SELECT order_id, market_ticker, limit_price FROM trade_decisions
            WHERE dry_run=0 AND action='PLACE_MAKER' AND side='ask'
            AND reason LIKE 'PUBLIC_MAKER expires=%' AND order_id IS NOT NULL
            AND unixepoch(decision_ts) BETWEEN ? AND ?
        """, (since.timestamp()-600, until.timestamp())))
    with KalshiDemoClient(trading_base_url=settings.trading_base_url,
                          api_key_id=settings.api_key_id.get_secret_value(),
                          private_key_path=settings.private_key_path,
                          safety_guard=SafetyGuard(settings.trading_base_url, settings.safety)) as client:
        groups, pending = windows(decisions, client.list_orders(status=None), since, until)
    rows = []
    with RateLimitedHttpClient(user_agent="weather-maker-audit/1", min_interval_seconds=1) as http:
        if groups and since <= stamp(http.get_json(
                DEFAULT_PUBLIC_MARKET_DATA_BASE_URL+"/historical/cutoff")["trades_created_ts"]):
            raise ValueError("Window requires archived trades")
        for ticker, group in groups.items():
            rows.extend(compare(ticker, group, public_trades(http, ticker, group)))
    totals = {key: sum((r[key] for r in rows), D(0)) for key in
              ("offered", "demo_filled", "at_or_above", "strictly_above")}
    return dict(since=since, until=until, completed=len(rows), pending=pending, totals=totals,
                measure="Public trade volume capped by order size. No public fills inferred.", rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=stamp, required=True)
    parser.add_argument("--until", type=stamp)
    args = parser.parse_args()
    print(json.dumps(audit(BotSettings(), args.since, args.until or datetime.now(timezone.utc)),
                     default=str, indent=2))
