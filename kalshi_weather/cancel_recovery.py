"""Recover demo cancellation receipts without manufacturing bot intent or fills.

Run without arguments first. --apply HASH pins a second independent review to
the same discrepancies. Writes only the append-only demo evidence table and
an audit view. A 404 is *never* confirmation of a cancellation.
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal as D
import hashlib
import json
import sqlite3
from uuid import UUID

import httpx

from .config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL
from .kalshi_demo import KalshiDemoClient
from .maker_audit import account_history, stamp
from .safety import SafetyGuard


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def history(client):
    result = []
    for kind, key in (("orders", "order_id"), ("fills", "fill_id")):
        rows = {}
        for archive in (False, True):
            for row in account_history(client, kind, historical=archive):
                require(rows.setdefault(row[key], row) == row, "Conflicting history tiers")
        result.append(rows)
    return tuple(result)


def details(client, oid):
    require(str(UUID(oid)) == oid, "Invalid order identity")
    try:
        return client._request_json("GET", "/portfolio/orders/" + oid)["order"]
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return None
        raise


def local_orders(db):
    return {r["order_id"]: dict(r) for r in db.execute(
        "SELECT * FROM demo_orders WHERE trading_env='demo'")}


def plan(db, orders, fills, lookup):
    owners = {o["user_id"] for o in orders.values()}
    require(len(owners) == 1 and all(owners), "Ambiguous demo account")
    scope = digest([DEFAULT_DEMO_TRADING_BASE_URL, owners.pop()])
    local = local_orders(db)
    known = {r["fill_id"]: r["order_id"] for r in db.execute(
        "SELECT fill_id,order_id FROM demo_fills WHERE trading_env='demo'")}
    require(known == {fid: f["order_id"] for fid, f in fills.items()}, "Fill inventory differs")
    filled = set(known.values())
    clients = {}
    for row in [*local.values(), *orders.values()]:
        cid = row["client_order_id"]
        require(cid and clients.setdefault(cid, row["order_id"]) == row["order_id"],
                "Missing or reused client ID")
    has_intents = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='order_intents'").fetchone()
    records = {}
    for oid in sorted(local.keys() ^ orders.keys()):
        remote = oid in orders
        row = (orders if remote else local)[oid]
        cid = row["client_order_id"]
        require(oid not in filled and row["status"] == "canceled", "Nonempty discrepancy")
        if has_intents:
            require(not db.execute("SELECT 1 FROM order_intents WHERE order_id=? OR client_order_id=?",
                                   (oid, cid)).fetchone(), "Tracked intent requires full reconciliation")
        if remote:
            require(row["subaccount_number"] == 0 and row.get("exchange_index", 0) == 0
                    and row["book_side"] in ("bid", "ask") and 0 < D(row["yes_price_dollars"]) < 1
                    and D(row["initial_count_fp"]) > 0 and D(row["initial_count_fp"]).is_finite()
                    and stamp(row["created_time"]) <= stamp(row["last_update_time"]) <= datetime.now(timezone.utc)
                    and all(D(row[k]) == 0 for k in ("fill_count_fp", "remaining_count_fp",
                        "maker_fees_dollars", "taker_fees_dollars", "maker_fill_cost_dollars",
                        "taker_fill_cost_dollars")), "Unverified terminal terms")
            for key in ("fill_count", "remaining_count", "maker_fees", "taker_fees",
                        "maker_fill_cost", "taker_fill_cost"):
                require(key not in row or D(str(row[key])) == 0, "Conflicting legacy values")
            require(lookup(oid) == row, "Individual receipt differs from history")
            body = {k: v for k, v in row.items() if k != "user_id"}
            kind = "exchange_unattributed"
        else:
            require(row["remaining_count"] == row["fill_count"] == row.get("fee_dollars", 0) == 0
                    and row.get("avg_fill_price") is None and row["count"] > 0 and 0 < row["price"] < 1
                    and row["side"] in ("bid", "ask") and row["post_only"] in (0, 1),
                    "Invalid local cancellation")
            decisions = list(db.execute("""SELECT market_ticker,side,limit_price,contracts,is_maker,
                action,decision_ts,dry_run FROM trade_decisions WHERE order_id=?""", (oid,)))
            require(len(decisions) == 1 and tuple(decisions[0]) == (
                row["market_ticker"], row["side"], row["price"], row["count"], row["post_only"],
                "PLACE_MAKER" if row["post_only"] else "PLACE_TAKER", row["created_at"], 0),
                "Missing or conflicting local decision")
            require(lookup(oid) is None, "Order found outside list. Investigate individually")
            body = dict(local=row, decision=dict(decisions[0]))
            kind = "awaiting_exchange"
        records[oid] = [scope, kind, encoded(body)]
    return records


def persist(db, records):
    """Called inside the same write transaction as the final comparison."""
    require(db.in_transaction, "Missing transaction")
    db.execute("""CREATE TABLE IF NOT EXISTS demo_cancel_recovery(
        order_id TEXT PRIMARY KEY NOT NULL, account_hash TEXT NOT NULL,
        category TEXT NOT NULL CHECK(category IN ('exchange_unattributed','awaiting_exchange')),
        evidence TEXT NOT NULL, observed_utc TEXT NOT NULL, digest TEXT NOT NULL)""")
    for event in ("UPDATE", "DELETE", "INSERT"):
        condition = ("WHEN EXISTS(SELECT 1 FROM demo_cancel_recovery WHERE order_id=NEW.order_id)"
                     if event == "INSERT" else "")
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS demo_cancel_recovery_no_{event}
            BEFORE {event} ON demo_cancel_recovery {condition}
            BEGIN SELECT RAISE(ABORT,'Immutable demo evidence'); END""")
    prior = set()
    for oid, scope, kind, body, at, checksum in db.execute("SELECT * FROM demo_cancel_recovery"):
        require(records.get(oid) == [scope, kind, body] and checksum == digest([oid, scope, kind, body, at]),
                "Evidence changed. Preserve both versions for manual review")
        prior.add(oid)
    at = datetime.now(timezone.utc).isoformat()
    for oid in records.keys() - prior:
        data = [oid, *records[oid], at]
        db.execute("INSERT INTO demo_cancel_recovery VALUES(?,?,?,?,?,?)", (*data, digest(data)))
    # No post_only or reduce_only assertion for imported receipts. Consumers
    # must never use this historical view to authorize an order or cancellation.
    db.execute("""CREATE VIEW IF NOT EXISTS demo_reconciled_history AS
        SELECT o.order_id,o.client_order_id,o.market_ticker,o.status,o.post_only,
               o.fill_count,o.remaining_count,coalesce(r.category,'local') AS source
          FROM demo_orders o LEFT JOIN demo_cancel_recovery r ON o.order_id=r.order_id
         WHERE o.trading_env='demo'
        UNION ALL SELECT r.order_id,json_extract(r.evidence,'$.client_order_id'),
               json_extract(r.evidence,'$.ticker'),'canceled',NULL,0,0,r.category
          FROM demo_cancel_recovery r WHERE r.category='exchange_unattributed'
           AND NOT EXISTS(SELECT 1 FROM demo_orders o WHERE o.order_id=r.order_id)""")
    return len(records) - len(prior)


def run(s, apply=None):
    require(s.safety.trading_env == "demo" and not s.safety.live_production_confirmation.strip()
            and s.trading_base_url == DEFAULT_DEMO_TRADING_BASE_URL, "Unarmed demo only")
    guard = SafetyGuard(s.trading_base_url, s.safety)
    guard.assert_startup_safe()
    mode = "rw" if apply else "ro"
    with closing(sqlite3.connect(s.db_path.resolve().as_uri()+"?mode="+mode, uri=True)) as db, \
            KalshiDemoClient(trading_base_url=s.trading_base_url, safety_guard=guard,
                             api_key_id=s.api_key_id.get_secret_value(),
                             private_key_path=s.private_key_path) as client:
        db.row_factory = sqlite3.Row
        orders, fills = history(client)
        checks = {}
        def lookup(oid):
            checks[oid] = details(client, oid)
            return checks[oid]
        records = plan(db, orders, fills, lookup)
        require(history(client) == (orders, fills), "Exchange changed during review. Retry")
        guard.assert_startup_safe()
        token = digest(records)
        inserted = 0
        if apply:
            require(apply == token, "Review digest changed")
            with db:
                db.execute("BEGIN IMMEDIATE")
                require(plan(db, orders, fills, checks.__getitem__) == records, "Local evidence changed")
                inserted = persist(db, records)
        return dict(review_digest=token, exchange_receipts=sum(r[1]=="exchange_unattributed" for r in records.values()),
                    awaiting_exchange=sum(r[1]=="awaiting_exchange" for r in records.values()),
                    individual_checks=len(checks), inserted=inserted, exchange_writes=0, live_authorized=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", metavar="REVIEW_DIGEST")
    print(json.dumps(run(BotSettings(), parser.parse_args().apply), indent=2))
