"""Read-only consistency checks before the shared reconciler updates pilot orders."""
from collections import defaultdict
from decimal import Decimal as D

from kalshi_weather import order_receipts, order_transitions
from kalshi_weather.safety import SafetyViolationError
from . import deadlines
from .policy import FUNDED_CONTRACTS, LIMITS


def _check(ok, message):
    if not ok:
        raise SafetyViolationError(message)


def _terms(row, intent, oid, expected, now):
    cid, tk = intent["client_order_id"], intent["market_ticker"]
    order_receipts.identity(row, ticker=tk, order_id=oid, client_id=cid)
    _check(row["ticker"] == tk and row["client_order_id"] == cid
           and row["book_side"] == intent["side"] == "ask"
           and D(row["yes_price_dollars"]) == D(str(intent["price"]))
           and intent["post_only"] == 1 and intent["reduce_only"] == 0
           and row.get("post_only", True) is True and row.get("reduce_only", False) is False
           and row.get("cancel_order_on_pause", True) is True
           and type(row.get("subaccount_number", 0)) is int and row.get("subaccount_number", 0) == 0,
           "Unexpected pilot order terms")
    for field in ("maker_fees", "taker_fees"):
        _check(D(str(row[field + "_dollars"])) == 0 and D(str(row.get(field, 0))) == 0,
               "Unexpected pilot order fee")
    created = deadlines.timestamp(row.get("created_time"))
    end = deadlines.timestamp(row.get("expiration_time"))
    _check(expected and type(expected[1]) is int and expected == (tk, end.timestamp())
           and deadlines.timestamp(intent["created_at"]) <= created <= now
           and 0 < (end-created).total_seconds() <= LIMITS.ttl_seconds,
           "Unverified pilot order lifetime or deadline")
    initial, filled, remaining = (order_receipts.quantity(row, name)
                                  for name in ("initial_count", "fill_count", "remaining_count"))
    capacity = FUNDED_CONTRACTS if intent["trading_env"] == "production" else 1
    _check(initial == intent["count"] and 1 <= initial <= capacity and initial == int(initial)
           and initial * (1-D(str(intent["price"]))) <= LIMITS.bankroll
           and all(key+"_fp" in row for key in ("initial_count", "fill_count", "remaining_count"))
           and ((row["status"] == "resting" and remaining > 0 and filled+remaining == initial)
                or (row["status"] == "executed" and filled == initial and not remaining)
                or (row["status"] == "canceled" and filled < initial and not remaining)),
           "Invalid exchange quantity")
    return created, filled, remaining


def _local_filled(prior):
    """Allow SQLite REAL summation noise scaled to the original order size."""
    actual = D(str(prior["fill_count"]))
    tolerance = D("2e-14") * D(str(prior["count"])) ** 2
    _check(actual.is_finite() and 0 <= actual <= D(str(prior["count"])) + tolerance, "Invalid local fill count")
    rounded = actual.quantize(D(".01"))
    _check(abs(actual - rounded) <= tolerance, "Invalid local fill precision")
    return rounded


def validate(db, exchange, resting, fills, settlements, now, *, env="demo"):
    """Only an exact, empty cancellation can recover an ambiguous submission."""
    intents = {r["client_order_id"]:r for r in db.execute(
        "SELECT * FROM order_intents WHERE trading_env=?", (env,))}
    local = {r["order_id"]:r for r in db.execute("SELECT * FROM demo_orders WHERE trading_env=?", (env,))}
    authorized = deadlines.read(db)
    _check(all(i["intent_key"].endswith("-pilot100") for i in intents.values()), "Foreign ledger")
    by_client = {o["client_order_id"]:o for o in exchange}
    by_id = {o["order_id"]:o for o in exchange}
    _check(by_client.keys() <= intents.keys(), "Foreign account orders")
    _check(len(by_client) == len(exchange) == len(by_id), "Duplicate client order ID or order ID")
    active = {o["order_id"]:o for o in resting}
    _check(active.keys() == {oid for oid,o in by_id.items() if o["status"] == "resting"},
           "Resting book changed")
    deadlines.check_fills(fills, settlements, by_id, authorized, now=now)
    quantities = defaultdict(D)
    receipts = defaultdict(list)
    for fill in fills:
        oid = fill["order_id"]
        receipts[oid].append(fill)
        _check(D(fill["yes_price_dollars"]) == D(by_id[oid]["yes_price_dollars"]),
               "Unexpected pilot fill price")
        quantities[oid] += order_receipts.quantity(fill, "count")
    recovered = []
    for cid, intent in intents.items():
        order = by_client.get(cid)
        if intent["state"] == "FAILED":
            _check(order is None and intent["order_id"] is None, "Failed intent has exchange order")
            continue
        _check(order is not None, "Unresolved intent or missing order history")
        oid = order["order_id"]
        expected = authorized.get(cid)
        terms = _terms(order, intent, oid, expected, now)
        _, filled, _ = terms
        prior = local.pop(oid, None)
        if intent["state"] == "PENDING":
            _check(intent["order_id"] is None and prior is None and order["status"] == "canceled"
                   and not filled, "Unresolved intent")
            recovered.append(order)
        else:
            _check(intent["state"] in ("SUBMITTED", "RECONCILED") and intent["order_id"] == oid
                   and prior and prior["client_order_id"] == cid and prior["post_only"] == 1
                   and prior["side"] == "ask" and prior["market_ticker"] == order["ticker"]
                   and prior["price"] == intent["price"] and prior["count"] == intent["count"]
                   and prior["fee_dollars"] == 0 and _local_filled(prior) <= filled,
                   "Missing or changed local pilot order")
            if prior["status"] != "resting":
                _check(prior["status"] == order["status"] and not prior["remaining_count"]
                       and _local_filled(prior) == filled, "Changed terminal pilot order")
        _check(filled == quantities[oid], "Fill quantity mismatch")
        order_transitions.economics(order, receipts[oid], now)
        if oid in active:
            _check(terms == _terms(active[oid], intent, oid, expected, now),
                   "Resting order creation time or quantity changed")
            order_transitions.economics(active[oid], receipts[oid], now)
            _check(now < deadlines.timestamp(order["expiration_time"]), "Expired pilot deadline")
    _check(not local, "Unexpected local order history")
    return by_id, recovered


def check_readback(db, order, cid, oid, ticker, price, expires, now, *, env="demo"):
    """Use the same terms on first acknowledgment as on a later restart."""
    intent = db.execute("""SELECT * FROM order_intents WHERE trading_env=?
            AND client_order_id=? AND order_id=? AND state='SUBMITTED'""", (env,cid,oid)).fetchone()
    _check(intent is not None, "Missing submitted pilot intent")
    expected = deadlines.read(db).get(cid)
    _check(expected == (ticker,expires), "Local pilot deadline changed during submission")
    deadlines.check_resting(order,cid=cid,oid=oid,ticker=ticker,price=price,filled=D(0),
                            expected=expected,now=now,contracts=intent["count"])
    try:
        _terms(order,intent,oid,expected,now)
    except (KeyError, ArithmeticError, TypeError, ValueError, order_receipts.UncertainOrder) as exc:
        raise SafetyViolationError("Invalid pilot readback terms") from exc
