"""Validate order acknowledgements before releasing risk or completing an intent.

An ambiguous response is an operational error, never a confirmed rejection.
The caller must leave a create intent pending until exchange reconciliation.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any


class UncertainOrder(RuntimeError):
    """The exchange may have applied the request."""


def quantity(row: dict[str, Any], key: str) -> Decimal:
    values = []
    for alias in (key+"_fp", key):
        if alias not in row:
            continue
        try:
            n = Decimal(str(row[alias]))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise UncertainOrder(f"Invalid {key}") from exc
        if not n.is_finite() or n < 0 or n > 10**12 or n != n.quantize(Decimal(".01")):
            raise UncertainOrder(f"Invalid {key}")
        values.append(n)
    if not values or len(set(values)) != 1:
        raise UncertainOrder(f"Missing or inconsistent {key}")
    return values[0]


def require_engine_timestamp(row):
    """A V2 success receipt carries a matching engine timestamp in milliseconds."""
    ts = row.get("ts_ms") if isinstance(row, dict) else None
    if type(ts) is not int or not 10**12 <= ts < 10**13:
        raise UncertainOrder("Missing or invalid matching engine timestamp")


def identity(row, *, ticker, order_id=None, client_id=None):
    if not isinstance(row,dict) or row.get("error"):
        raise UncertainOrder("Missing or rejected order acknowledgement")
    oid = row.get("order_id")
    if not isinstance(oid,str) or not oid.strip() or oid != oid.strip():
        raise UncertainOrder("Order acknowledgement missing ID. Intent left pending.")
    if ((order_id is not None and oid != order_id)
            or (client_id is not None and row.get("client_order_id", client_id) != client_id)
            or any(row.get(key,ticker)!=ticker for key in ("ticker","market_ticker"))):
        raise UncertainOrder("Mismatched order acknowledgement. Intent left pending.")
    return oid


def created(row, *, ticker, client_id, contracts, post_only, immediate):
    oid = identity(row,ticker=ticker,client_id=client_id)
    try:
        filled = quantity(row, "fill_count")
        remaining = quantity(row, "remaining_count")
    except UncertainOrder as exc:
        raise UncertainOrder(f"{exc}. Intent left pending.") from exc
    if (filled+remaining > contracts or (immediate and remaining)
            or (post_only and (filled or remaining!=contracts))):
        raise UncertainOrder("Inconsistent order quantities. Intent left pending.")
    state = "resting" if remaining else ("executed" if filled==contracts else "canceled")
    if row.get("status",state) != state:
        raise UncertainOrder("Order status disagrees with remaining quantity")
    return dict(row,order_id=oid,client_order_id=client_id,status=state,
                fill_count_fp=str(filled),remaining_count_fp=str(remaining))


def amended(row, *, ticker, order_id, contracts, client_id=None):
    identity(row,ticker=ticker,order_id=order_id,client_id=client_id)
    # Price-only amendments can omit both quantities. A fill, size change or
    # conflicting state requires a fresh account snapshot before more orders.
    if row.get("status","resting") != "resting":
        raise UncertainOrder("Amended order no longer resting")
    if {"fill_count","fill_count_fp","remaining_count","remaining_count_fp"}.intersection(row):
        if quantity(row,"fill_count") or quantity(row,"remaining_count")!=contracts:
            raise UncertainOrder("Amendment changed exposure")


def canceled(row, *, order_id, ticker, expected=None):
    identity(row,ticker=ticker,order_id=order_id)
    reduced = quantity(row,"reduced_by")
    if (row.get("status","canceled") != "canceled"
            or (("remaining_count" in row or "remaining_count_fp" in row)
                and quantity(row,"remaining_count") != 0)):
        raise UncertainOrder("Cancellation receipt still indicates an active order")
    if reduced <= 0 or (expected is not None and reduced != expected):
        raise UncertainOrder("Cancellation raced a fill or did not release the expected volume")
    return reduced


def cancel_observed(client, order, *, emergency=False):
    """Cancel an observed resting order and require the full observed remainder."""
    oid = order.get("order_id")
    tk = order.get("ticker") or order.get("market_ticker")
    if not isinstance(oid,str) or not oid.strip() or not isinstance(tk,str) or not tk.strip():
        raise UncertainOrder("Cannot identify resting order")
    snapshot = dict(order)
    if not emergency:
        quantity(snapshot, "remaining_count")
    # An emergency must still attempt cancellation even with missing size data.
    result = client.cancel_order(order_id=oid, market_ticker=tk)
    canceled(result, order_id=oid, ticker=tk, expected=quantity(snapshot, "remaining_count"))


def cancel_batch(client, orders):
    """Only fully acknowledged canceled IDs may be removed from the working set."""
    requests = {o["order_id"]:o for o in orders if o.get("order_id")}
    if len(requests) != len(orders):
        raise UncertainOrder("Duplicate or missing cancellation ID")
    identifiers = list(requests)
    tickers = {oid:o.get("ticker") or o.get("market_ticker") for oid,o in requests.items()}
    expected = {oid: quantity(o, "remaining_count") for oid, o in requests.items()}
    ids = client.cancel_orders_batch(identifiers, market_tickers=tickers, expected=expected)
    if not isinstance(ids,list) or len(ids)!=len(set(ids)) or not set(ids)<=set(identifiers):
        raise UncertainOrder("Unverified batch cancellation IDs")
    return set(ids)


def record_create(storage, row, *, trading_env, ticker, series_ticker, client_id,
                  side, price, contracts, post_only, immediate, now):
    """Write the validated order before resolving its crash-recovery intent."""
    result = created(row, ticker=ticker, client_id=client_id, contracts=contracts,
                     post_only=post_only, immediate=immediate)
    # The V2 response may omit these terms. Any supplied terms must match.
    echoed_side = result.get("book_side", result.get("side", side))
    if echoed_side in ("yes", "no") and result.get("action") in ("buy", "sell"):
        echoed_side = "bid" if (echoed_side == "yes") == (result["action"] == "buy") else "ask"
    try:
        terms_match = (
            echoed_side == side and result.get("post_only", post_only) is post_only
            and all(Decimal(str(result[k])) == Decimal(str(price))
                    for k in ("price", "yes_price_dollars") if k in result)
            and all(quantity(result, k) == contracts for k in ("initial_count", "count")
                    if k in result or k + "_fp" in result)
        )
    except InvalidOperation as exc:
        raise UncertainOrder("Invalid echoed price. Intent left pending.") from exc
    if not terms_match:
        raise UncertainOrder("Mismatched order terms. Intent left pending.")
    storage.commit_order_receipt(
        dict(order_id=result["order_id"], client_order_id=client_id, market_ticker=ticker,
             series_ticker=series_ticker, side=side, price=price, count=contracts,
             fill_count=float(result["fill_count_fp"]),
             remaining_count=float(result["remaining_count_fp"]), status=result["status"],
             post_only=post_only, created_at=result.get("created_time") or now),
        trading_env=trading_env,
    )
    return result
