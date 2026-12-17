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


def account_history(client, key, *, historical=False):
    """Fetch every page of one account history tier, including on older clients."""
    identity = {"orders": "order_id", "fills": "fill_id"}[key]
    prefix = "/historical/" if historical else "/portfolio/"
    params, cursors, seen = {"limit": 200}, set(), {}
    for _ in range(100):
        page = client._request_json("GET", prefix + key, params=params)
        if not isinstance(page.get(key), list):
            raise ValueError("Missing account history")
        for row in page[key]:
            uid = row[identity]
            if not uid or uid in seen:
                raise ValueError("Duplicate or missing account receipt")
            seen[uid] = row
        cursor = page.get("cursor")
        if cursor == "":
            return list(seen.values())
        if not isinstance(cursor, str) or cursor in cursors:
            raise ValueError("Incomplete account pagination")
        cursors.add(cursor)
        params = dict(params, cursor=cursor)
    raise ValueError("Account history exceeds page budget")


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


def volume(w, trades, *, ask):
    through = compatible = D(0)
    for r in trades:
        if r["is_block_trade"] is not False or r["taker_outcome_side"] != ("yes" if ask else "no"):
            continue
        ts = stamp(r["created_time"])
        if (ts-w["start"]).total_seconds() <= 2 or ts >= w["end"]:
            continue
        px, qty = D(r["yes_price_dollars"]), D(r["count_fp"])
        if not 0 <= px <= 1 or not qty.is_finite() or qty <= 0:
            raise ValueError("Invalid public trade amounts")
        improvement = (px-w["limit"]) if ask else (w["limit"]-px)
        if improvement >= 0:
            compatible += qty
        if improvement > 0:
            through += qty
    return compatible, through


def compare(ticker, group, trades):
    results = []
    for w in group:
        compatible, through = volume(w, trades, ask=True)
        results.append(dict(ticker=ticker, **w, at_or_above=min(w["offered"], compatible),
                            strictly_above=min(w["offered"], through)))
    return results


def fill_schedule(order, window, receipts):
    """Check individual maker fills against the exchange's terminal order totals."""
    schedule, ids, fees = [], set(), D(0)
    for f in receipts:
        if f["order_id"] != order["order_id"]:
            continue
        when, qty, fee = stamp(f["created_time"]), D(f["count_fp"]), D(f["fee_cost"])
        if (not f["fill_id"] or f["fill_id"] in ids or f["is_taker"] is not False
                or f["ticker"] != order["ticker"] or f["book_side"] != order["book_side"]
                or D(f["yes_price_dollars"]) != window["limit"]
                or not window["start"] <= when <= window["end"]
                or not qty.is_finite() or qty <= 0 or not fee.is_finite() or fee < 0):
            raise ValueError("Invalid maker fill receipt")
        ids.add(f["fill_id"])
        schedule.append((when, qty))
        fees += fee
    if (sum(q for _, q in schedule) != D(order["fill_count_fp"])
            or fees != D(order["maker_fees_dollars"]) or D(order["taker_fees_dollars"]) != 0):
        raise ValueError("Maker receipts disagree with order totals")
    return sorted(schedule)


def volume_by_fill(window, trades, schedule, *, ask):
    """Each partial fill can use only public prints preceding it, once per measure."""
    matched = strict = D(0)
    for when, qty in schedule:
        available, through = volume(dict(window, end=when), trades, ask=ask)
        matched = min(available, matched + qty)
        strict = min(through, strict + qty)
    return matched, strict


def closed_pairs(group, orders, post_only_ids, until, receipts):
    """Report only isolated, fully matched maker round trips, never an open mark."""
    filled = sorted((o for o in orders if D(o["fill_count_fp"]) > 0),
                    key=lambda o: stamp(o["created_time"]))
    entries = {w["start"]: w for w in group if w["demo_filled"] > 0}
    for opening, closing in zip(filled, filled[1:]):
        w = entries.get(stamp(opening["created_time"]))
        if not w or opening["book_side"] != "ask" or closing["book_side"] != "bid":
            continue
        qty = w["demo_filled"]
        start, end = stamp(closing["created_time"]), stamp(closing["last_update_time"])
        if (not w["end"] <= start < end <= until or D(closing["fill_count_fp"]) != qty
                or D(opening["fill_count_fp"]) != qty or D(opening["yes_price_dollars"]) != w["limit"]
                or closing["status"] not in {"executed", "canceled"}
                or any(o["order_id"] not in post_only_ids or D(o["taker_fill_cost_dollars"]) != 0
                       for o in (opening, closing))):
            continue
        if closing.get("expiration_time"):
            end = min(end, stamp(closing["expiration_time"]))
        if end <= start:
            continue
        costs = [D(o[key]) for o in (opening, closing)
                 for key in ("maker_fill_cost_dollars", "maker_fees_dollars", "taker_fees_dollars")]
        if any(not cost.is_finite() or cost < 0 for cost in costs):
            raise ValueError("Invalid paired execution costs")
        px = D(closing["yes_price_dollars"])
        if not 0 < px < 1 or costs[0] != (1-w["limit"])*qty or costs[3] != px*qty:
            raise ValueError("Maker costs do not match order prices")
        exit_window = dict(start=start, end=end, limit=px)
        entry_fills = fill_schedule(opening, w, receipts)
        exit_fills = fill_schedule(closing, exit_window, receipts)
        inventory = D(0)
        for f in receipts:
            if f["order_id"] in (opening["order_id"], closing["order_id"]):
                continue
            when = stamp(f["created_time"])
            if when < w["start"]:
                if f["book_side"] not in {"bid", "ask"}:
                    raise ValueError("Unknown fill direction")
                inventory += D(f["count_fp"]) * (1 if f["book_side"] == "bid" else -1)
            elif when <= end:
                break  # Another fill overlaps this pair.
        else:
            if inventory == 0:
                yield dict(entry=w, exit=exit_window, contracts=qty, demo_net=qty-sum(costs),
                           entry_fills=entry_fills, exit_fills=exit_fills)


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
        post_only_ids = {r[0] for r in db.execute(
            "SELECT order_id FROM demo_orders WHERE trading_env='demo' AND post_only=1")}
    with KalshiDemoClient(trading_base_url=settings.trading_base_url,
                          api_key_id=settings.api_key_id.get_secret_value(),
                          private_key_path=settings.private_key_path,
                          safety_guard=SafetyGuard(settings.trading_base_url, settings.safety)) as client:
        orders = account_history(client, "orders")
        groups, pending = windows(decisions, orders, since, until)
        receipts = defaultdict(list)
        for f in account_history(client, "fills"):
            receipts[f["ticker"]].append(f)
    rows, pairs = [], []
    with RateLimitedHttpClient(user_agent="weather-maker-audit/1", min_interval_seconds=1) as http:
        if groups and since <= stamp(http.get_json(
                DEFAULT_PUBLIC_MARKET_DATA_BASE_URL+"/historical/cutoff")["trades_created_ts"]):
            raise ValueError("Window requires archived trades")
        for ticker, group in groups.items():
            local = [o for o in orders if o["ticker"] == ticker]
            completed = list(closed_pairs(group, local, post_only_ids, until, receipts[ticker]))
            all_windows = group + [p["exit"] for p in completed]
            trades = public_trades(http, ticker, sorted(all_windows, key=lambda w: w["end"]))
            rows.extend(compare(ticker, group, trades))
            for pair in completed:
                entry, strict_entry = volume_by_fill(pair["entry"], trades, pair["entry_fills"], ask=True)
                exit_qty, strict_exit = volume_by_fill(pair["exit"], trades, pair["exit_fills"], ask=False)
                pairs.append(dict(ticker=ticker, **pair,
                                  compatible_both=min(entry, exit_qty, pair["contracts"]),
                                  through_both=min(strict_entry, strict_exit, pair["contracts"])))
    totals = {key: sum((r[key] for r in rows), D(0)) for key in
              ("offered", "demo_filled", "at_or_above", "strictly_above")}
    return dict(since=since, until=until, completed=len(rows), pending=pending, totals=totals,
                paired_demo_net=sum((p["demo_net"] for p in pairs), D(0)), maker_pairs=pairs,
                measure="Public trade volume capped by order size. No public fills inferred.", rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=stamp, required=True)
    parser.add_argument("--until", type=stamp)
    args = parser.parse_args()
    print(json.dumps(audit(BotSettings(), args.since, args.until or datetime.now(timezone.utc)),
                     default=str, indent=2))
