"""Insert missing, exchange-verified demo taker orders. Never edit fills or submit orders."""
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
import argparse
import json
import sqlite3

from kalshi_weather.config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.safety import SafetyGuard, assert_demo_trading_url


def demo_client(settings):
    url = settings.trading_base_url
    assert_demo_trading_url(url)
    if (settings.safety.trading_env != "demo" or settings.safety.live_production_confirmation.strip()
            or url != DEFAULT_DEMO_TRADING_BASE_URL):
        raise ValueError("Only the default, unarmed demo environment is supported")
    if not settings.api_key_id or not settings.private_key_path:
        raise ValueError("Demo credentials required")
    return KalshiDemoClient(trading_base_url=url, api_key_id=settings.api_key_id.get_secret_value(),
                            private_key_path=settings.private_key_path,
                            safety_guard=SafetyGuard(url, settings.safety))


def missing(db):
    return [dict(row) for row in db.execute("""
        SELECT f.* FROM demo_fills f LEFT JOIN demo_orders o
        ON o.order_id=f.order_id AND o.trading_env=f.trading_env
        WHERE f.trading_env='demo' AND o.order_id IS NULL ORDER BY f.fill_id""")]


def amount(value):
    n = Decimal(str(value))
    if not n.is_finite() or n < 0:
        raise ValueError("Invalid exchange amount")
    return n


def verify(local, orders, fills):
    """Refuse to guess post-only flags, fees, identities or exchange terminal status."""
    by_order = defaultdict(list)
    for row in local:
        by_order[row["order_id"]].append(row)
    remote_orders = {x["order_id"]: x for x in orders if x["order_id"] in by_order}
    remote_fills = {x["fill_id"]: x for x in fills if x["order_id"] in by_order}
    if len(remote_orders) != len(by_order) or set(remote_fills) != {r["fill_id"] for r in local}:
        raise ValueError("Incomplete exchange order or fill history")
    if len(orders) != len({o["order_id"] for o in orders}) or len(fills) != len({f["fill_id"] for f in fills}):
        raise ValueError("Duplicate exchange records")
    for oid, rows in by_order.items():
        o = remote_orders[oid]
        side, tk, status = o["book_side"], o["ticker"], o["status"]
        initial, filled, limit = map(amount, (o["initial_count_fp"], o["fill_count_fp"], o["yes_price_dollars"]))
        if (not oid or not o["client_order_id"].startswith("kwb-") or o["subaccount_number"] != 0
                or not 0 < filled <= initial or not 0 < limit < 1 or amount(o["remaining_count_fp"])
                or status not in ("executed", "canceled") or side not in ("bid", "ask")):
            raise ValueError("Unexpected order or account")
        qty = fees = weighted = Decimal(0)
        for r in rows:
            f = remote_fills[r["fill_id"]]
            size, price, fee = map(amount, (f["count_fp"], f["yes_price_dollars"], f["fee_cost"]))
            if (not size or f["order_id"] != oid or f["ticker"] != tk or r["market_ticker"] != tk
                    or f["subaccount_number"] != 0 or f["book_side"] != side or f["is_taker"] is not True
                    or not r["is_taker"] or r["side"] != f["side"] or r["action"] != f["action"]
                    or r["created_time"] != f["created_time"] or amount(r["count"]) != size
                    or amount(r["fee_dollars"]) != fee or amount(r["yes_price"]) != price
                    or (price > limit if side == "bid" else price < limit)):
                raise ValueError("Exchange fill mismatch")
            qty += size
            weighted += size * price
            fees += fee
        if qty != filled or fees != amount(o["taker_fees_dollars"]) or amount(o["maker_fees_dollars"]):
            raise ValueError("Exchange totals differ from local fills")
        yield (oid, o["client_order_id"], tk, tk.split("-")[0], side, float(limit), float(initial),
               float(qty), 0, status, 0, o["created_time"], o["last_update_time"], "demo",
               round(float(weighted / qty), 5), float(fees))


def reconcile(db, client, *, apply=False):
    local = missing(db)
    if not local:
        return {"unmatched": 0, "inserted": 0}
    assert_demo_trading_url(client.base_url)
    orders = client.list_orders(status=None)
    fills = client.get_fills()
    rows = list(verify(local, orders, fills))
    if apply:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if missing(db) != local:
                raise RuntimeError("Ledger changed while checking exchange data. Retry.")
            for row in rows:
                if db.execute("SELECT 1 FROM demo_orders WHERE client_order_id=?", (row[1],)).fetchone():
                    raise ValueError("Existing client ID requires separate review")
                db.execute("""INSERT INTO demo_orders
                    (order_id,client_order_id,market_ticker,series_ticker,side,price,count,fill_count,
                     remaining_count,status,post_only,created_at,updated_at,trading_env,avg_fill_price,fee_dollars)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", row)
            if missing(db):
                raise RuntimeError("Incomplete repair")
    return dict(verified_fills=len(local), verified_orders=len(rows), inserted=len(rows) if apply else 0,
                unmatched=len(missing(db)), fees=round(sum(r[-1] for r in rows), 6),
                partially_filled_canceled=sum(r[9] == "canceled" and r[7] < r[6] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    settings = BotSettings()
    uri = settings.db_path.resolve().as_uri() + ("?mode=rw" if args.apply else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True)) as db, demo_client(settings) as client:
        db.row_factory = sqlite3.Row
        print(json.dumps(reconcile(db, client, apply=args.apply), indent=2))
