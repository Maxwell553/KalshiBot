"""Deadlines for isolated pilot orders. Never recover an expiry from the exchange alone."""
from datetime import datetime, timezone
import re
from decimal import Decimal, InvalidOperation

from kalshi_weather.safety import SafetyViolationError
from .policy import LIMITS


def remember(db, client_id, ticker, expires):
    """Commit before dispatch, never extend an existing client's authorization.

    A crash between this write and the order intent can leave an unused row.
    It carries no spending authority. Only the ordinary intent path can submit.
    """
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS pilot100_order_deadlines(
            client_order_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, expires INTEGER NOT NULL)""")
        db.execute("""INSERT INTO pilot100_order_deadlines VALUES(?,?,?)
                      ON CONFLICT(client_order_id) DO NOTHING""", (client_id, ticker, expires))
        row = db.execute("SELECT ticker,expires FROM pilot100_order_deadlines WHERE client_order_id=?",
                         (client_id,)).fetchone()
        if tuple(row) != (ticker, expires):
            raise SafetyViolationError("Duplicate order intent cannot change expiry")


def read(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pilot100_order_deadlines'").fetchone():
        return {}
    return {key:(tk,expires) for key,tk,expires in db.execute(
        "SELECT client_order_id,ticker,expires FROM pilot100_order_deadlines")}


def timestamp(value):
    try:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                            r"(?:[.][0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})", value):
            raise ValueError
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError
        return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise SafetyViolationError("Invalid or missing pilot order timestamp or expiry") from exc


def check_resting(row, *, cid, oid, ticker, price, filled, expected, now, contracts=1):
    """Both the full history and the working-order page must match the original request."""
    if (row.get("client_order_id") != cid or row.get("order_id") != oid or row.get("ticker") != ticker
            or row.get("book_side") != "ask" or row.get("status") != "resting"
            or row.get("cancel_order_on_pause", True) is not True
            or row.get("post_only", True) is not True or row.get("reduce_only", False) is not False
            or row.get("subaccount_number", 0) != 0):
        raise SafetyViolationError("Pilot resting order identity or terms changed")
    try:
        actual = tuple(Decimal(str(row[k])) for k in (
            "yes_price_dollars", "initial_count_fp", "fill_count_fp", "remaining_count_fp"))
        contracts = Decimal(str(contracts))
        if actual != (price, contracts, filled, contracts-filled) or not 0 <= filled < contracts:
            raise ValueError
    except (KeyError, ValueError, InvalidOperation) as exc:
        raise SafetyViolationError("Pilot resting price or quantity changed") from exc
    when = timestamp(row.get("created_time"))
    end = timestamp(row.get("expiration_time"))
    if (expected is None or type(expected[1]) is not int or expected != (ticker, end.timestamp())
            or not when <= now < end or (end-when).total_seconds() > LIMITS.ttl_seconds):
        raise SafetyViolationError("Unverified, changed or expired pilot deadline")


def check_fills(fills, settlements, history, authorized, *, now):
    """Verify the execution clock before allowing any new fill into the ledger."""
    last = {}
    for fill in fills:
        order = history.get(fill["order_id"])
        if not order or order.get("ticker") != fill["ticker"]:
            raise SafetyViolationError("Unrecognized pilot execution")
        cid = order["client_order_id"]
        expected = authorized.get(cid)
        if expected is None or type(expected[1]) is not int:
            raise SafetyViolationError("Missing local pilot deadline for fill")
        start = timestamp(order.get("created_time"))
        end = timestamp(order.get("expiration_time"))
        when = timestamp(fill.get("created_time"))
        if (expected != (fill["ticker"], end.timestamp()) or not start <= when < end
                or when > now or (end-start).total_seconds() > LIMITS.ttl_seconds):
            raise SafetyViolationError("Execution outside authorized pilot order lifetime")
        last[fill["ticker"]] = max(when, last.get(fill["ticker"], when))
    for row in settlements:
        if row["ticker"] in last:
            try:
                paid = timestamp(row.get("settled_time"))
            except SafetyViolationError as exc:
                raise SafetyViolationError("Invalid settlement timestamp") from exc
            if paid < last[row["ticker"]] or paid > now:
                raise SafetyViolationError("Invalid settlement outside execution chronology")
