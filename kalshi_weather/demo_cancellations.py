"""Remember first-seen zero-fill demo cancellations without creating an order or intent.

These observations are never a substitute for current exchange history. The journal
also covers exchange-only cancellations, whose disappearance would otherwise erase
the discrepancy from both sides of a subsequent reconciliation.
"""

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json

from .order_receipts import UncertainOrder, quantity


def _check(ok):
    if not ok:
        raise UncertainOrder("Invalid, changed or missing demo cancellation receipt")


def _time(value):
    t = datetime.fromisoformat(value)
    _check(t.tzinfo is not None)
    return t.astimezone(timezone.utc)


def _hash(value):
    return sha256(value.encode()).hexdigest()


def _identity(value):
    _check(isinstance(value, str) and value.strip() and value == value.strip())
    return value


def _money(value):
    n = Decimal(str(value))
    _check(n.is_finite() and 0 <= n <= 1)
    return n


def _body(row, seen):
    """Normalize equivalent times and decimal representations across history tiers."""
    _check(row["status"] == "canceled" and row["book_side"] in ("ask", "bid"))
    initial = quantity(row, "initial_count")
    _check(initial > 0 and quantity(row, "remaining_count") == quantity(row, "fill_count") == 0)
    created = _time(row["created_time"])
    updated = _time(row["last_update_time"]) if "last_update_time" in row else None
    _check(created <= seen and (updated is None or created <= updated <= seen))
    px = _money(row["yes_price_dollars"])
    _check(0 < px < 1)
    if "side" in row and "action" in row:
        _check(row["side"] in ("yes", "no") and row["action"] in ("buy", "sell"))
        v1_ok = (row["book_side"] == "bid") == ((row["side"] == "yes") == (row["action"] == "buy"))
        out_side = row.get("outcome_side")
        v2_ok = (
            out_side in ("yes", "no")
            and out_side == row["side"]
            and (row["book_side"] == "bid") == (out_side == "yes")
            and (row["book_side"] == "bid") == (row["action"] == "buy")
        )
        _check(v1_ok or v2_ok)
    if "no_price_dollars" in row:
        _check(px + _money(row["no_price_dollars"]) == 1)
    for field in ("maker_fees_dollars", "taker_fees_dollars"):
        _check(_money(row[field]) == 0)
    for field in (
        "maker_fees",
        "taker_fees",
        "maker_fill_cost",
        "taker_fill_cost",
        "maker_fill_cost_dollars",
        "taker_fill_cost_dollars",
    ):
        if field in row:
            _check(_money(row[field]) == 0)
    for field in ("exchange_index", "subaccount_number"):
        _check(type(row.get(field, 0)) is int and row.get(field, 0) == 0)
    flags = {}
    for field in ("post_only", "reduce_only", "cancel_order_on_pause"):
        if field in row:
            _check(type(row[field]) is bool)
            flags[field] = row[field]
    body = dict(
        version=1,
        order_id=_identity(row["order_id"]),
        client_order_id=_identity(row["client_order_id"]),
        ticker=_identity(row["ticker"]),
        account=_hash(_identity(row["user_id"])) if "user_id" in row else None,
        side=row["book_side"],
        price=str(px.normalize()),
        count=str(initial.normalize()),
        created=created.isoformat(),
        updated=updated.isoformat() if updated else None,
        expiry=_time(row["expiration_time"]).isoformat() if row.get("expiration_time") else None,
        flags=flags,
        status="canceled",
        filled=0,
        remaining=0,
        fees=0,
        reported_zero_costs=sorted(
            k for k in ("maker_fill_cost_dollars", "taker_fill_cost_dollars") if k in row
        ),
    )
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def _exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='demo_cancel_receipts' AND type='table'"
    ).fetchone()


def expected(db):
    if not _exists(db):
        return set()
    return {r[0] for r in db.execute("SELECT order_id FROM demo_cancel_receipts")}


def _seal(oid, at, body):
    return _hash(json.dumps([oid, at, body], separators=(",", ":")))


def check(db, orders, now=None):
    """Read-only. A vanished exchange-only receipt must remain a blocking error."""
    if not _exists(db):
        return set()
    now = now or datetime.now(timezone.utc)
    prior = set()
    for oid, at, body, checksum in db.execute(
        "SELECT order_id,first_seen,body,digest FROM demo_cancel_receipts"
    ):
        _check(oid in orders and checksum == _seal(oid, at, body))
        first = _time(at)
        _check(first <= now and _body(orders[oid], first) == body)
        prior.add(oid)
    return prior


def consistent(db, orders):
    try:
        check(db, orders)
        return True
    except (UncertainOrder, TypeError, ValueError, KeyError, InvalidOperation, OverflowError):
        return False


def observe(db, rows, *, now=None):
    """Called only after demo inventory validation. Never commit a caller's transaction."""
    from .account_audit import keyed

    now = now or datetime.now(timezone.utc)
    orders = keyed(rows, "order_id")
    keyed(orders.values(), "client_order_id")
    _check(len({r.get("user_id") for r in orders.values()}) <= 1)
    prior = check(db, orders, now)
    new = []
    at = now.isoformat()
    for oid, row in orders.items():
        if oid in prior or row["status"] != "canceled" or quantity(row, "fill_count"):
            continue
        body = _body(row, now)
        new.append((oid, at, body, _seal(oid, at, body)))
    if not new:
        return 0
    db.execute("SAVEPOINT demo_cancel_capture")
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS demo_cancel_receipts(
             order_id TEXT PRIMARY KEY NOT NULL, first_seen TEXT NOT NULL,
             body TEXT NOT NULL, digest TEXT NOT NULL)""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS demo_cancel_no_replace
            BEFORE INSERT ON demo_cancel_receipts
            WHEN EXISTS(SELECT 1 FROM demo_cancel_receipts WHERE order_id=NEW.order_id)
            BEGIN SELECT RAISE(ABORT,'Cannot replace first demo cancellation'); END""")
        for operation in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS demo_cancel_no_{operation}
                BEFORE {operation} ON demo_cancel_receipts BEGIN
                SELECT RAISE(ABORT,'Cannot rewrite first demo cancellation'); END""")
        db.executemany(
            "INSERT INTO demo_cancel_receipts(order_id,first_seen,body,digest) VALUES(?,?,?,?)", new
        )
    except BaseException:
        db.execute("ROLLBACK TO demo_cancel_capture")
        raise
    finally:
        db.execute("RELEASE demo_cancel_capture")
    return len(new)
