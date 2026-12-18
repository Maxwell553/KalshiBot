"""Bounded, idempotent post-submit reconciliation for immediate and partial fills.

Eliminates the one-cycle ledger lag after immediate fills, partial fills, and
reduce-only auto-exits without inferring executions from order summaries or
blindly resubmitting uncertain orders.

Design invariants:
- Read-only against the exchange: never submits, amends, or cancels orders.
- Authenticated receipt semantics: fills, prices, quantities, and fees come
  strictly from authenticated `/portfolio/fills` receipts cross-checked against
  `/portfolio/orders`, `/portfolio/positions`, `/portfolio/settlements`, and
  two matching `/portfolio/balance` reads via `order_transitions`.
- Bounded retries: enforces explicit `max_attempts`, `retry_delay_seconds`, and
  `max_duration_seconds` limits with injectable clocks for deterministic tests.
- Idempotent across repeat calls and restarts: delegates persistence to
  `WeatherStorage`, `cash_observations.observe`, and `order_transitions.finish_scan`,
  rejects changed historical receipts, and self-verifies with `account_audit.compare`.
- Fail-closed on uncertainty: timeouts, partial visibility, cash drift, or
  missing receipts leave order intents unresolved and mark subsequent opening
  exposure blocked (`exposure_blocked=True`, `blocking_reason` populated for
  `OrderSafetyContext.reconciliation_failed_reason`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import math
import time
from typing import Any, Callable

import httpx

from kalshi_weather import account_audit, cash_observations, order_receipts, order_transitions
from kalshi_weather.safety import SafetyGuard, SafetyViolationError
from kalshi_weather.storage import WeatherStorage

ZERO = Decimal("0")
ONE = Decimal("1")

_TRANSIENT_UNCERTAIN_FRAGMENTS = (
    "Missing terminal order evidence",
    "Missing fill receipt",
    "Position and fill history disagree",
    "Working order list and history disagree",
    "Order cost differs from fill receipts",
    "Order fee differs from fill receipts",
    "Cash changed during order reconciliation",
    "not yet visible in exchange order history",
)


class _PartialVisibilityError(order_receipts.UncertainOrder):
    """Exchange pages are temporarily incomplete or lagging behind submission."""


class _CashDriftError(order_receipts.UncertainOrder):
    """Account cash or in-flight submissions changed during the scan."""


class _ReceiptMismatchError(order_receipts.UncertainOrder):
    """Authenticated exchange receipts conflict with local or prior evidence."""


@dataclass(frozen=True)
class PostSubmitBounds:
    """Hard bounds for post-submit reconciliation polling."""

    max_attempts: int = 4
    retry_delay_seconds: float = 0.25
    max_duration_seconds: float = 3.0
    fills_limit: int = 100
    settlements_limit: int = 100

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 20:
            raise ValueError("max_attempts must be an integer between 1 and 20")
        for name in ("retry_delay_seconds", "max_duration_seconds"):
            val = getattr(self, name)
            limit = 5.0 if name == "retry_delay_seconds" else 30.0
            if (
                type(val) not in (int, float)
                or not math.isfinite(val)
                or not 0.0 <= float(val) <= limit
            ):
                raise ValueError(f"{name} must be finite and between 0.0 and {limit}")
        for name in ("fills_limit", "settlements_limit"):
            val = getattr(self, name)
            if type(val) is not int or not 1 <= val <= 1000:
                raise ValueError(f"{name} must be an integer between 1 and 1000")


@dataclass(frozen=True)
class PostSubmitReconcileResult:
    """Structured outcome of a bounded post-submit reconciliation check."""

    reconciled: bool
    exposure_blocked: bool
    status: str
    trading_env: str
    client_order_id: str | None
    order_id: str | None
    attempts: int
    elapsed_seconds: float
    error: str | None = None
    balance_dollars: float | None = None
    portfolio_value_dollars: float | None = None
    order_status: str | None = None
    order_fill_count: Decimal | None = None
    order_remaining_count: Decimal | None = None
    order_fee_dollars: Decimal | None = None
    order_avg_fill_price: Decimal | None = None
    fills_new: int = 0
    settlements_new: int = 0
    orders_updated: int = 0
    order_fills: tuple[dict[str, Any], ...] = ()
    positions: tuple[dict[str, Any], ...] = ()
    resting_orders: tuple[dict[str, Any], ...] = ()
    normalized_fills: tuple[dict[str, Any], ...] = ()
    audit_matched: bool = False
    audit_errors: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.exposure_blocked is self.reconciled:
            raise ValueError("exposure_blocked must be the exact inverse of reconciled")

    @property
    def blocking_reason(self) -> str | None:
        """Reason string for `OrderSafetyContext.reconciliation_failed_reason`."""
        if not self.exposure_blocked:
            return None
        return self.error or f"Post-submit reconciliation uncertain ({self.status})"


def should_reconcile_post_submit(
    *,
    post_only: bool,
    reduce_only: bool,
    submit_ack: dict[str, Any] | None = None,
    submit_error: BaseException | None = None,
) -> bool:
    """Return True whenever a submission may have filled, exited, or left uncertain state."""
    if submit_error is not None:
        return True
    if reduce_only or not post_only:
        return True
    if submit_ack is None:
        return True
    if not isinstance(submit_ack, dict):
        return True
    try:
        filled = order_receipts.quantity(submit_ack, "fill_count")
        remaining = order_receipts.quantity(submit_ack, "remaining_count")
    except order_receipts.UncertainOrder:
        return True
    status = submit_ack.get("status")
    return filled > ZERO or remaining == ZERO or status in ("executed", "canceled")


def _clean_id(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise _ReceiptMismatchError(f"Invalid {field_name}")
    return value


def _read_balance(client: Any) -> tuple[Decimal, Decimal]:
    raw = client.get_balance(subaccount=0)
    if isinstance(raw, tuple) and len(raw) == 2:
        bal_val, pv_val = raw
    else:
        bal_val = getattr(raw, "balance_dollars", None)
        pv_val = getattr(raw, "portfolio_value_dollars", 0.0)
    if bal_val is None or isinstance(bal_val, bool) or isinstance(pv_val, bool):
        raise _ReceiptMismatchError("Malformed balance receipt")
    try:
        bal = account_audit.number(bal_val)
        pv = account_audit.number(0 if pv_val is None else pv_val)
    except (ValueError, InvalidOperation) as exc:
        raise _ReceiptMismatchError(f"Invalid balance amount: {exc}") from exc
    return bal, pv


def _validate_list_of_dicts(rows: Any, label: str) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise _PartialVisibilityError(f"Malformed {label} response from exchange")
    return rows


def _validate_and_normalize_fills(
    storage: WeatherStorage,
    env: str,
    fills_raw: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate V2 authenticated fill receipts and check immutability against local ledger."""
    by_id = account_audit.keyed(fills_raw, "fill_id")
    norm: list[dict[str, Any]] = []
    for fid, f in by_id.items():
        oid = _clean_id(f.get("order_id"), field_name="order_id")
        tk = _clean_id(f.get("ticker"), field_name="ticker")
        book_side = f.get("book_side")
        side = f.get("side")
        action = f.get("action")
        v1_side_ok = (book_side == "bid") == ((side == "yes") == (action == "buy"))
        outcome_side = f.get("outcome_side")
        v2_side_ok = (
            outcome_side in ("yes", "no")
            and outcome_side == side
            and (book_side == "bid") == (outcome_side == "yes")
            and (book_side == "bid") == (action == "buy")
        )
        if (
            oid is None
            or tk is None
            or book_side not in ("bid", "ask")
            or side not in ("yes", "no")
            or action not in ("buy", "sell")
            or not (v1_side_ok or v2_side_ok)
            or type(f.get("is_taker")) is not bool
        ):
            raise _ReceiptMismatchError(f"Invalid fill receipt fields for {fid}")
        if "subaccount_number" in f and (
            type(f["subaccount_number"]) is not int or f["subaccount_number"] != 0
        ):
            raise _ReceiptMismatchError(f"Unexpected subaccount on fill {fid}")

        cnt = order_receipts.quantity(f, "count")
        yes_px = account_audit.number(f["yes_price_dollars"])
        no_px = account_audit.number(f["no_price_dollars"])
        fee = account_audit.number(f["fee_cost"])
        created_dt = account_audit.timestamp(f["created_time"])
        if cnt <= ZERO or yes_px + no_px != ONE:
            raise _ReceiptMismatchError(f"Invalid fill quantity or prices for {fid}")

        prev = storage.conn.execute(
            "SELECT raw_json, order_id, market_ticker, side, action, count, yes_price, no_price, fee_dollars, is_taker, created_time "
            "FROM demo_fills WHERE fill_id = ? AND trading_env = ?",
            (fid, env),
        ).fetchone()
        if prev is not None:
            prev_raw = json.loads(prev["raw_json"]) if prev["raw_json"] else None
            if (
                prev["order_id"] != oid
                or prev["market_ticker"] != tk
                or prev["side"] != side
                or prev["action"] != action
                or bool(prev["is_taker"]) is not f["is_taker"]
                or account_audit.timestamp(prev["created_time"]) != created_dt
                or account_audit.number(prev["count"]) != cnt
                or account_audit.number(prev["yes_price"]) != yes_px
                or account_audit.number(prev["no_price"]) != no_px
                or account_audit.number(prev["fee_dollars"]) != fee
            ):
                raise _ReceiptMismatchError(f"Changed fill receipt for {fid}")
            if isinstance(prev_raw, dict):
                prev_raw_fee = prev_raw.get("fee_cost", prev_raw.get("fee_dollars"))
                if (
                    (prev_raw.get("book_side") is not None and prev_raw.get("book_side") != book_side)
                    or (prev_raw_fee is not None and account_audit.number(prev_raw_fee) != fee)
                    or order_receipts.quantity(prev_raw, "count") != cnt
                ):
                    raise _ReceiptMismatchError(f"Changed raw fill receipt for {fid}")

        norm.append(
            {
                "fill_id": fid,
                "order_id": oid,
                "market_ticker": tk,
                "side": side,
                "action": action,
                "count": float(cnt),
                "yes_price": float(yes_px),
                "no_price": float(no_px),
                "fee_dollars": float(fee),
                "is_taker": bool(f["is_taker"]),
                "created_time": str(f["created_time"]),
                "raw": f,
            }
        )
    return norm


def _validate_and_normalize_settlements(
    storage: WeatherStorage,
    env: str,
    settlements_raw: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    by_tk = account_audit.keyed(settlements_raw, "ticker")
    norm: list[dict[str, Any]] = []
    existing_tickers: set[str] = set()
    for tk, s in by_tk.items():
        if "subaccount_number" in s and (
            type(s["subaccount_number"]) is not int or s["subaccount_number"] != 0
        ):
            raise _ReceiptMismatchError(f"Unexpected subaccount on settlement {tk}")
        result = s.get("market_result")
        if result not in ("yes", "no"):
            raise _ReceiptMismatchError(f"Invalid settlement result for {tk}")
        y_cnt = account_audit.number(s["yes_count_fp"])
        n_cnt = account_audit.number(s["no_count_fp"])
        y_cost = account_audit.number(s["yes_total_cost_dollars"])
        n_cost = account_audit.number(s["no_total_cost_dollars"])
        rev = account_audit.number(s["revenue_dollars"])
        fee_c = account_audit.number(s["fee_cost"])
        settled_dt = account_audit.timestamp(s["settled_time"])

        prev = storage.conn.execute(
            "SELECT market_result, yes_count, no_count, yes_total_cost_dollars, no_total_cost_dollars, "
            "revenue_dollars, fee_cost_dollars, settled_time "
            "FROM demo_settlements WHERE market_ticker = ? AND trading_env = ?",
            (tk, env),
        ).fetchone()
        if prev is not None:
            if (
                prev["market_result"] != result
                or account_audit.timestamp(prev["settled_time"]) != settled_dt
                or account_audit.number(prev["yes_count"]) != y_cnt
                or account_audit.number(prev["no_count"]) != n_cnt
                or account_audit.number(prev["yes_total_cost_dollars"]) != y_cost
                or account_audit.number(prev["no_total_cost_dollars"]) != n_cost
                or account_audit.number(prev["revenue_dollars"]) != rev
                or account_audit.number(prev["fee_cost_dollars"]) != fee_c
            ):
                raise _ReceiptMismatchError(f"Changed settlement receipt for {tk}")
            existing_tickers.add(tk)

        net_pnl = round(float(rev + min(y_cnt, n_cnt) - y_cost - n_cost - fee_c), 4)
        norm.append(
            {
                "market_ticker": tk,
                "event_ticker": s.get("event_ticker"),
                "market_result": result,
                "yes_count": float(y_cnt),
                "no_count": float(n_cnt),
                "yes_total_cost_dollars": float(y_cost),
                "no_total_cost_dollars": float(n_cost),
                "revenue_dollars": float(rev),
                "fee_cost_dollars": float(fee_c),
                "net_pnl_dollars": net_pnl,
                "settled_time": str(s["settled_time"]),
                "raw": s,
            }
        )
    return norm, existing_tickers


def _resolve_local_target(
    storage: WeatherStorage,
    env: str,
    *,
    client_order_id: str | None,
    order_id: str | None,
    submit_ack: dict[str, Any] | None,
) -> tuple[str | None, str | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Bind requested target IDs against local `order_intents`, `demo_orders`, and `submit_ack`."""
    coid = _clean_id(client_order_id, field_name="client_order_id")
    oid = _clean_id(order_id, field_name="order_id")

    if submit_ack is not None:
        if not isinstance(submit_ack, dict):
            raise _ReceiptMismatchError("Invalid submit_ack payload")
        ack_oid = _clean_id(submit_ack.get("order_id"), field_name="submit_ack.order_id")
        ack_coid = _clean_id(submit_ack.get("client_order_id"), field_name="submit_ack.client_order_id")
        if oid is not None and ack_oid is not None and oid != ack_oid:
            raise _ReceiptMismatchError("Target order_id conflicts with submit_ack")
        if coid is not None and ack_coid is not None and coid != ack_coid:
            raise _ReceiptMismatchError("Target client_order_id conflicts with submit_ack")
        oid = oid or ack_oid
        coid = coid or ack_coid

    if coid is None and oid is None:
        raise _ReceiptMismatchError("Post-submit check requires client_order_id or order_id")

    intent_row = None
    if coid is not None:
        row = storage.conn.execute(
            "SELECT * FROM order_intents WHERE trading_env = ? AND client_order_id = ?",
            (env, coid),
        ).fetchone()
        intent_row = dict(row) if row is not None else None
    elif oid is not None:
        row = storage.conn.execute(
            "SELECT * FROM order_intents WHERE trading_env = ? AND order_id = ?",
            (env, oid),
        ).fetchone()
        intent_row = dict(row) if row is not None else None

    order_row = None
    if oid is not None:
        row = storage.conn.execute(
            "SELECT * FROM demo_orders WHERE trading_env = ? AND order_id = ?",
            (env, oid),
        ).fetchone()
        order_row = dict(row) if row is not None else None
    elif coid is not None:
        row = storage.conn.execute(
            "SELECT * FROM demo_orders WHERE trading_env = ? AND client_order_id = ?",
            (env, coid),
        ).fetchone()
        order_row = dict(row) if row is not None else None

    if intent_row is None and order_row is None:
        raise _ReceiptMismatchError("Target order has no local intent or ledger record")

    if intent_row is not None:
        if coid is not None and intent_row["client_order_id"] != coid:
            raise _ReceiptMismatchError("Local intent client_order_id mismatch")
        if oid is not None and intent_row["order_id"] is not None and intent_row["order_id"] != oid:
            raise _ReceiptMismatchError("Local intent order_id mismatch")
        coid = coid or str(intent_row["client_order_id"])
        oid = oid or (str(intent_row["order_id"]) if intent_row["order_id"] else None)

    if order_row is not None:
        if oid is not None and order_row["order_id"] != oid:
            raise _ReceiptMismatchError("Local order_id mismatch")
        if coid is not None and order_row["client_order_id"] and order_row["client_order_id"] != coid:
            raise _ReceiptMismatchError("Local order client_order_id mismatch")
        oid = oid or str(order_row["order_id"])
        coid = coid or (str(order_row["client_order_id"]) if order_row["client_order_id"] else None)

    return coid, oid, intent_row, order_row


def _check_ack_against_exchange_order(
    submit_ack: dict[str, Any],
    exchange_order: dict[str, Any],
) -> None:
    """Ensure exchange order history does not contradict an earlier create acknowledgement."""
    ack_oid = _clean_id(submit_ack.get("order_id"), field_name="submit_ack.order_id")
    if ack_oid is not None and ack_oid != exchange_order["order_id"]:
        raise _ReceiptMismatchError("Exchange order_id conflicts with submit acknowledgement")
    ack_coid = _clean_id(submit_ack.get("client_order_id"), field_name="submit_ack.client_order_id")
    if ack_coid is not None and ack_coid != exchange_order["client_order_id"]:
        raise _ReceiptMismatchError("Exchange client_order_id conflicts with submit acknowledgement")
    for key in ("ticker", "market_ticker"):
        if key in submit_ack and submit_ack[key] != exchange_order["ticker"]:
            raise _ReceiptMismatchError("Exchange ticker conflicts with submit acknowledgement")

    ack_filled = order_receipts.quantity(submit_ack, "fill_count")
    ack_rem = order_receipts.quantity(submit_ack, "remaining_count")
    ex_filled = order_receipts.quantity(exchange_order, "fill_count")
    ex_rem = order_receipts.quantity(exchange_order, "remaining_count")

    if ex_filled < ack_filled:
        raise _ReceiptMismatchError(
            f"Exchange fill_count ({ex_filled}) regressed below acknowledged fill_count ({ack_filled})"
        )
    if ack_rem == ZERO:
        ack_status = submit_ack.get("status")
        if ex_rem != ZERO or ex_filled != ack_filled:
            raise _ReceiptMismatchError(
                "Terminal order acknowledgement disagrees with exchange order quantities"
            )
        if ack_status is not None and ack_status != exchange_order["status"]:
            raise _ReceiptMismatchError(
                f"Terminal order status ({exchange_order['status']}) disagrees with ack ({ack_status})"
            )


def _classify_exception(exc: Exception) -> tuple[str, bool]:
    """Return `(status, retryable)` for an exception raised during reconciliation."""
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "uncertain_timeout", True
    if isinstance(exc, _CashDriftError):
        return "uncertain_cash_drift", True
    if isinstance(exc, _PartialVisibilityError):
        return "uncertain_partial_visibility", True
    if isinstance(exc, _ReceiptMismatchError):
        return "uncertain_mismatch", False
    if isinstance(exc, order_receipts.UncertainOrder):
        msg = str(exc)
        if "Cash changed during order reconciliation" in msg:
            return "uncertain_cash_drift", True
        if any(frag in msg for frag in _TRANSIENT_UNCERTAIN_FRAGMENTS):
            return "uncertain_partial_visibility", True
        return "uncertain_mismatch", False
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code if exc.response is not None else None
        if code in (429, 500, 502, 503, 504):
            return "uncertain_error", True
        return "uncertain_mismatch", False
    if isinstance(exc, (ConnectionError, OSError, httpx.HTTPError)):
        return "uncertain_error", True
    return "uncertain_mismatch", False


def _reconcile_once(
    storage: WeatherStorage,
    client: Any,
    *,
    env: str,
    client_order_id: str | None,
    order_id: str | None,
    submit_ack: dict[str, Any] | None,
    bounds: PostSubmitBounds,
    require_cash_stability: bool,
    now_fn: Callable[[], datetime],
    check_deadline: Callable[[], float],
) -> dict[str, Any]:
    """Execute one full authenticated read, verification, and idempotent persistence pass."""
    coid, oid, _intent_row, _order_row = _resolve_local_target(
        storage,
        env,
        client_order_id=client_order_id,
        order_id=order_id,
        submit_ack=submit_ack,
    )

    waiting = order_transitions.awaiting_account(storage.conn, env)
    pending_before = {
        str(i["client_order_id"]): dict(i)
        for i in storage.get_pending_order_intents(trading_env=env)
    }

    bal_before, pv_before = _read_balance(client)
    positions = _validate_list_of_dicts(
        client.get_positions(count_filter="position"), "positions"
    )
    resting = _validate_list_of_dicts(
        client.list_orders(status="resting"), "resting orders"
    )
    fills_raw = _validate_list_of_dicts(
        client.get_fills(limit=bounds.fills_limit), "fills"
    )
    settlements_raw = _validate_list_of_dicts(
        client.get_settlements(limit=bounds.settlements_limit), "settlements"
    )

    fills_raw = order_transitions.fill_history(client, storage.conn, env, fills_raw)
    norm_fills = _validate_and_normalize_fills(storage, env, fills_raw)
    norm_settles, existing_settles = _validate_and_normalize_settlements(storage, env, settlements_raw)

    orders = order_transitions.check_account(
        client,
        storage.conn,
        env,
        resting,
        fills_raw,
        positions,
        settlements_raw,
    )

    orders_by_id = account_audit.keyed(orders, "order_id")
    orders_by_coid: dict[str, dict[str, Any]] = {}
    for row in orders:
        row_coid = row.get("client_order_id")
        if row_coid is None:
            continue
        if not isinstance(row_coid, str) or not row_coid.strip() or row_coid in orders_by_coid:
            raise _ReceiptMismatchError("Invalid or duplicate client_order_id in exchange orders")
        orders_by_coid[row_coid] = row

    for p_coid in pending_before:
        if p_coid not in orders_by_coid:
            raise _PartialVisibilityError(
                f"Pending order intent {p_coid} not yet visible in exchange order history"
            )

    target_order = (
        orders_by_id.get(oid) if oid is not None else None
    ) or (
        orders_by_coid.get(coid) if coid is not None else None
    )
    if target_order is None:
        raise _PartialVisibilityError(
            f"Target order ({oid or coid}) not yet visible in exchange order history"
        )
    resolved_oid = str(target_order["order_id"])
    resolved_coid = str(target_order["client_order_id"])
    if oid is not None and resolved_oid != oid:
        raise _ReceiptMismatchError("Exchange order_id conflicts with target order_id")
    if coid is not None and resolved_coid != coid:
        raise _ReceiptMismatchError("Exchange client_order_id conflicts with target client_order_id")

    if submit_ack is not None:
        _check_ack_against_exchange_order(submit_ack, target_order)

    ex_filled = order_receipts.quantity(target_order, "fill_count")
    ex_remaining = order_receipts.quantity(target_order, "remaining_count")

    # Never infer an execution from an order summary: every filled contract must
    # be backed by authenticated fill receipts from /portfolio/fills.
    target_fills = [f for f in fills_raw if f.get("order_id") == resolved_oid]
    fill_sum = sum((order_receipts.quantity(f, "count") for f in target_fills), ZERO)
    if fill_sum != ex_filled:
        raise _PartialVisibilityError(
            f"Missing fill receipt for {resolved_oid}: order fill_count={ex_filled}, fills sum={fill_sum}"
        )
    if ex_filled > ZERO and not target_fills:
        raise _PartialVisibilityError(f"Missing fill receipt for {resolved_oid}")

    final_bal, final_pv = bal_before, pv_before
    if require_cash_stability or waiting or pending_before or ex_filled > ZERO:
        bal_after, pv_after = _read_balance(client)
        try:
            order_transitions.confirm_cash(
                storage.conn, env, waiting, bal_before, bal_after
            )
        except order_receipts.UncertainOrder as exc:
            raise _CashDriftError(str(exc)) from exc
        pending_after = {
            str(i["client_order_id"]): dict(i)
            for i in storage.get_pending_order_intents(trading_env=env)
        }
        if pending_after != pending_before:
            raise _CashDriftError("Pending order intents changed during account scan")
        final_bal, final_pv = bal_after, pv_after

    check_deadline()  # Late reads must leave the original reservation in place.
    # Persist idempotently using existing WeatherStorage, cash_observations, and order_transitions APIs.
    fills_new = storage.upsert_demo_fills(norm_fills, trading_env=env)
    new_settles = [s for s in norm_settles if s["market_ticker"] not in existing_settles]
    settlements_new = storage.upsert_demo_settlements(new_settles, trading_env=env)

    recovered: list[tuple[str, str]] = []
    for p_coid, intent in pending_before.items():
        ex_row = orders_by_coid[p_coid]
        ex_oid = str(ex_row["order_id"])
        storage.commit_order_receipt(
            {
                "order_id": ex_oid,
                "client_order_id": p_coid,
                "market_ticker": str(ex_row["ticker"]),
                "series_ticker": intent["series_ticker"],
                "side": str(ex_row["book_side"]),
                "price": float(intent["price"]),
                "count": float(intent["count"]),
                "fill_count": float(order_receipts.quantity(ex_row, "fill_count")),
                "remaining_count": float(order_receipts.quantity(ex_row, "remaining_count")),
                "status": str(ex_row["status"]),
                "post_only": bool(intent["post_only"]),
                "created_at": str(ex_row["created_time"]),
            },
            trading_env=env,
        )
        recovered.append((p_coid, ex_oid))

    orders_updated = storage.reconcile_orders_from_fills(
        trading_env=env,
        live_resting_orders=resting,
    )
    cash_observations.observe(storage.conn, env, orders, settlements_raw)
    order_transitions.finish_scan(storage.conn, env, waiting)

    if recovered:
        reconciled_at = now_fn().astimezone(timezone.utc).isoformat()
        with storage.conn:
            for r_coid, r_oid in recovered:
                cur = storage.conn.execute(
                    """
                    UPDATE order_intents
                    SET state = 'RECONCILED', updated_at = ?
                    WHERE trading_env = ? AND client_order_id = ? AND order_id = ?
                      AND state = 'SUBMITTED'
                    """,
                    (reconciled_at, env, r_coid, r_oid),
                )
                if cur.rowcount != 1:
                    raise _CashDriftError("Recovered intent changed before confirmation")

    if order_transitions.awaiting_account(storage.conn, env):
        raise _CashDriftError("New non-passive order arrived during post-submit scan")
    if storage.get_pending_order_intents(trading_env=env):
        raise _PartialVisibilityError("Unresolved pending order intent remains after scan")

    evidence = account_audit.AccountEvidence(
        orders=orders,
        fills=fills_raw,
        settlements=settlements_raw,
        positions=positions,
        resting=resting,
        venue=getattr(client, "base_url", None),
    )
    audit_summary, partial_cancels = account_audit.compare(storage.conn, env, evidence)
    if not audit_summary["matched"] or partial_cancels:
        raise _ReceiptMismatchError(
            f"Post-submit account audit mismatch: {audit_summary['errors']}"
        )

    # Exact Decimal totals strictly from authenticated fill receipts.
    total_fee = sum((account_audit.number(f["fee_cost"]) for f in target_fills), ZERO)
    if ex_filled > ZERO:
        weighted_yes = sum(
            (
                order_receipts.quantity(f, "count")
                * account_audit.number(f["yes_price_dollars"])
                for f in target_fills
            ),
            ZERO,
        )
        avg_yes: Decimal | None = (weighted_yes / ex_filled).quantize(Decimal("0.00001"))
    else:
        avg_yes = None

    return {
        "client_order_id": resolved_coid,
        "order_id": resolved_oid,
        "balance_dollars": float(final_bal),
        "portfolio_value_dollars": float(final_pv),
        "order_status": str(target_order["status"]),
        "order_fill_count": ex_filled,
        "order_remaining_count": ex_remaining,
        "order_fee_dollars": total_fee,
        "order_avg_fill_price": avg_yes,
        "fills_new": int(fills_new),
        "settlements_new": int(settlements_new),
        "orders_updated": int(orders_updated),
        "order_fills": tuple(dict(f) for f in target_fills),
        "positions": tuple(dict(p) for p in positions),
        "resting_orders": tuple(dict(r) for r in resting),
        "normalized_fills": tuple(norm_fills),
        "audit_matched": bool(audit_summary["matched"]),
        "audit_errors": dict(audit_summary["errors"]),
    }


def reconcile_post_submit(
    storage: WeatherStorage,
    client: Any,
    *,
    trading_env: str = "demo",
    client_order_id: str | None = None,
    order_id: str | None = None,
    submit_ack: dict[str, Any] | None = None,
    safety_guard: SafetyGuard | None = None,
    bounds: PostSubmitBounds | None = None,
    require_cash_stability: bool = True,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> PostSubmitReconcileResult:
    """Bounded, idempotent post-submit reconciliation for immediate/partial fills and exits.

    Never submits, amends, or cancels orders. Re-raises `SafetyViolationError` so
    venue and hard safety locks remain inviolable. Returns a fail-closed result with
    `exposure_blocked=True` whenever authenticated exchange state is uncertain,
    incomplete, timing out, or inconsistent.
    """
    env = (trading_env or "").strip().lower()
    if env not in ("demo", "production"):
        raise ValueError(f"Unsupported trading_env: {trading_env!r}")

    cfg = bounds or PostSubmitBounds()
    guard = safety_guard if safety_guard is not None else getattr(client, "safety_guard", None)
    base_url = getattr(client, "base_url", None) if client is not None else None
    if guard is not None and isinstance(base_url, str) and base_url.strip():
        guard.assert_venue(base_url)

    started = float(monotonic())
    hint_coid = (
        client_order_id
        if isinstance(client_order_id, str)
        else (submit_ack.get("client_order_id") if isinstance(submit_ack, dict) else None)
    )
    hint_oid = (
        order_id
        if isinstance(order_id, str)
        else (submit_ack.get("order_id") if isinstance(submit_ack, dict) else None)
    )

    if client is None:
        return PostSubmitReconcileResult(
            reconciled=False,
            exposure_blocked=True,
            status="uncertain_error",
            trading_env=env,
            client_order_id=hint_coid if isinstance(hint_coid, str) else None,
            order_id=hint_oid if isinstance(hint_oid, str) else None,
            attempts=0,
            elapsed_seconds=0.0,
            error="Missing authenticated exchange client",
        )

    attempts = 0
    last_status = "uncertain_error"
    last_error = "Post-submit reconciliation did not complete"

    def check_deadline() -> float:
        elapsed = float(monotonic()) - started
        if not math.isfinite(elapsed) or not 0 <= elapsed <= cfg.max_duration_seconds:
            raise TimeoutError("Post-submit readback exceeded its freshness deadline")
        return elapsed

    for attempt in range(1, cfg.max_attempts + 1):
        elapsed_before = max(0.0, float(monotonic()) - started)
        if attempt > 1 and elapsed_before > cfg.max_duration_seconds:
            last_status = "uncertain_timeout"
            last_error = (
                f"Post-submit reconciliation exceeded max_duration_seconds "
                f"({elapsed_before:.3f}s > {cfg.max_duration_seconds:.3f}s): {last_error}"
            )
            break

        attempts = attempt
        try:
            if guard is not None and isinstance(base_url, str) and base_url.strip():
                guard.assert_venue(base_url)
            data = _reconcile_once(
                storage,
                client,
                env=env,
                client_order_id=client_order_id,
                order_id=order_id,
                submit_ack=submit_ack,
                bounds=cfg,
                require_cash_stability=require_cash_stability,
                now_fn=now_fn,
                check_deadline=check_deadline,
            )
            elapsed = check_deadline()
            return PostSubmitReconcileResult(
                reconciled=True,
                exposure_blocked=False,
                status="reconciled",
                trading_env=env,
                attempts=attempts,
                elapsed_seconds=elapsed,
                error=None,
                **data,
            )
        except SafetyViolationError:
            raise
        except Exception as exc:
            last_status, retryable = _classify_exception(exc)
            last_error = str(exc) or type(exc).__name__
            if not retryable or attempt >= cfg.max_attempts:
                break
            elapsed_now = max(0.0, float(monotonic()) - started)
            remaining = cfg.max_duration_seconds - elapsed_now
            if remaining <= 0.0:
                last_status = "uncertain_timeout"
                last_error = (
                    f"Post-submit reconciliation deadline reached "
                    f"({elapsed_now:.3f}s >= {cfg.max_duration_seconds:.3f}s): {last_error}"
                )
                break
            delay = min(cfg.retry_delay_seconds, remaining)
            if delay > 0.0:
                sleep(delay)

    elapsed = max(0.0, float(monotonic()) - started)
    return PostSubmitReconcileResult(
        reconciled=False,
        exposure_blocked=True,
        status=last_status,
        trading_env=env,
        client_order_id=hint_coid if isinstance(hint_coid, str) else None,
        order_id=hint_oid if isinstance(hint_oid, str) else None,
        attempts=attempts,
        elapsed_seconds=elapsed,
        error=last_error,
        audit_matched=False,
    )
