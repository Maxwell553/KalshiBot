"""Hard safety checks: demo-only trading guard, kill switch, and risk limits.

All order-placing code MUST pass through `assert_demo_trading_url` on startup and
`SafetyGuard.check_order_allowed` before every order submission.
"""

from __future__ import annotations

import math
import os
from time import monotonic
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from kalshi_weather import order_receipts
from kalshi_weather.config import (
    ALLOWED_DEMO_HOSTS,
    ALLOWED_PROD_HOSTS,
    LIVE_PRODUCTION_CONFIRM_PHRASE,
    SafetyLimits,
)


class SafetyViolationError(RuntimeError):
    """Raised whenever a hard safety invariant or risk cap is violated."""


def _trading_host(base_url: str) -> str:
    """Validate the HTTPS authority without echoing supplied secrets."""
    if not isinstance(base_url, str) or any(ch.isspace() or ord(ch) < 32 for ch in base_url):
        raise SafetyViolationError("Invalid trading URL")
    try:
        parsed = urlparse(base_url)
        port = parsed.port
    except ValueError:
        raise SafetyViolationError("Malformed trading URL") from None
    if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
            or port not in (None, 443) or parsed.netloc.endswith(":")
            or "?" in base_url or "#" in base_url or "\\" in base_url or parsed.params):
        raise SafetyViolationError("Invalid HTTPS trading endpoint or embedded credentials")
    return (parsed.hostname or "").lower()


def assert_demo_execution(base_url: str, limits: SafetyLimits) -> None:
    """The demo command must never inherit a live configuration."""
    if (limits.trading_env or "").strip().lower() != "demo":
        raise SafetyViolationError("demo-trade requires the demo environment")
    assert_demo_trading_url(base_url)
    if urlparse(base_url).path.rstrip("/") != "/trade-api/v2":
        raise SafetyViolationError("demo-trade requires the Kalshi V2 trading API root")


def assert_demo_trading_url(base_url: str) -> None:
    """Refuse to run any order-placing code if `base_url` is not a verified Kalshi demo host.

    Checks:
    - Scheme must be `https`.
    - Hostname must strictly match an official Kalshi demo host in `ALLOWED_DEMO_HOSTS`.
    - Rejects embedded credentials, localhost, production hosts, or lookalike suffixes.
    """
    hostname = _trading_host(base_url)
    if hostname not in ALLOWED_DEMO_HOSTS:
        raise SafetyViolationError(
            f"HARD SAFETY BLOCK: trading_base_url host {hostname!r} is not an allowed "
            f"Kalshi DEMO host ({sorted(ALLOWED_DEMO_HOSTS)}). Orders are strictly "
            "restricted to Kalshi's demo environment."
        )


def assert_trading_url_allowed(base_url: str, limits: SafetyLimits) -> None:
    """Enforce strict Demo-only host lock by default, or verified two-key Production host lock.

    Live real-money trading is ONLY permitted when ALL of the following hold:
    1. `limits.trading_env.lower() == "production"`
    2. `limits.live_production_confirmation == LIVE_PRODUCTION_CONFIRM_PHRASE`
    3. `base_url` is HTTPS, contains no embedded credentials, and matches `ALLOWED_PROD_HOSTS`.
    Demo is the default. Unknown environments cannot create separate risk ledgers.
    """
    env = (limits.trading_env or "").strip().lower()
    if env == "demo":
        assert_demo_trading_url(base_url)
        return

    if env != "production":
        raise SafetyViolationError("Unknown trading environment")
    if (limits.live_production_confirmation or "").strip() != LIVE_PRODUCTION_CONFIRM_PHRASE:
        raise SafetyViolationError(
            "HARD SAFETY BLOCK: KALSHI_TRADING_ENV=production requires explicit confirmation "
            f"KALSHI_ALLOW_LIVE_PRODUCTION_TRADING={LIVE_PRODUCTION_CONFIRM_PHRASE!r}."
        )
    hostname = _trading_host(base_url)
    if hostname not in ALLOWED_PROD_HOSTS:
        raise SafetyViolationError(
            f"HARD SAFETY BLOCK: KALSHI_TRADING_ENV=production requires an official Kalshi "
            f"PRODUCTION host ({sorted(ALLOWED_PROD_HOSTS)}), got {hostname!r}."
        )


def is_kill_switch_engaged(limits: SafetyLimits) -> tuple[bool, str]:
    """Return `(True, reason)` if either the env flag or kill-switch file is active."""
    if limits.kill_switch:
        return True, "KALSHI_KILL_SWITCH environment flag is enabled."
    if limits.kill_switch_file.exists():
        return True, f"Kill switch file exists at {limits.kill_switch_file}."
    return False, ""


@dataclass(frozen=True)
class OrderSafetyContext:
    """Current account/bot risk state supplied to `SafetyGuard.check_order_allowed`."""

    contracts: int
    order_max_loss_dollars: float
    current_open_exposure_dollars: float
    orders_placed_last_hour: int
    realized_daily_loss_dollars: float
    current_market_exposure_dollars: float = 0.0
    is_reduce_only: bool = False
    data_stale_reason: str | None = None
    intraday_drawdown_dollars: float = 0.0
    reconciliation_failed_reason: str | None = None
    quote_deadline_monotonic: float | None = None


def assert_order_matches_context(
    ctx: OrderSafetyContext | None, *, side: str, contracts: int, yes_price: float,
    post_only: bool, reduce_only: bool, time_in_force: str | None = None,
) -> None:
    """Bind safety exemptions and minimum principal at risk to the submitted V2 order."""
    if not isinstance(ctx, OrderSafetyContext):
        raise SafetyViolationError("Order requires a safety context")
    if type(contracts) is not int or contracts <= 0 or contracts != ctx.contracts:
        raise SafetyViolationError("Order size differs from checked quantity")
    if (side not in ("bid", "ask") or type(yes_price) not in (int, float)
            or not 0 < yes_price < 1 or abs(yes_price-round(yes_price,4)) > 1e-10):
        raise SafetyViolationError("Invalid side or unrepresentable order price")
    if (type(post_only) is not bool or type(reduce_only) is not bool
            or ctx.is_reduce_only is not reduce_only):
        raise SafetyViolationError("Order flags differ from the checked risk classification")
    tif = time_in_force if time_in_force is not None else (
        "good_till_canceled" if post_only else "immediate_or_cancel")
    if (tif not in ("good_till_canceled", "immediate_or_cancel", "fill_or_kill")
            or (post_only and tif != "good_till_canceled")
            or (reduce_only and tif != "immediate_or_cancel")):
        raise SafetyViolationError("Order flags incompatible with time in force")
    # Resting orders cannot be exchange-enforced reduce-only. A previously
    # offsetting position may be closed by another fill before this order trades.
    price = round(yes_price,4)
    principal = contracts * (price if side == "bid" else 1-price)
    if (type(ctx.order_max_loss_dollars) not in (int, float)
            or not math.isfinite(ctx.order_max_loss_dollars)
            or (not reduce_only and ctx.order_max_loss_dollars + 1e-9 < principal)):
        raise SafetyViolationError("Checked loss understates the submitted order's principal at risk")


def resting_principal(order: dict[str, Any]) -> float:
    """Reserve full remaining risk even if this order currently offsets inventory."""
    side = order.get("book_side") or order.get("side")
    action = order.get("action")
    if side in ("yes", "no") and action in ("buy", "sell"):
        side = "bid" if (side == "yes") == (action == "buy") else "ask"
    try:
        qty = order.get("remaining_count_fp", order.get("remaining_count"))
        price = order.get("yes_price_dollars", order.get("price"))
        if (side not in ("bid", "ask") or isinstance(qty, bool) or isinstance(price, bool)
                or not 0 < float(qty) < math.inf or not 0 < float(price) < 1):
            raise ValueError
        return float(qty) * (float(price) if side == "bid" else 1-float(price))
    except (TypeError, ValueError, OverflowError) as exc:
        raise SafetyViolationError("Ambiguous resting order exposure") from exc


@dataclass(frozen=True)
class EmergencyCancelResult:
    """Outcome of an emergency cancel-all sweep of resting orders."""

    reason: str
    attempted: int = 0
    canceled: int = 0
    failed: int = 0
    order_ids_canceled: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def cancel_all_resting_orders(
    client: Any,
    *,
    storage: Any | None = None,
    trading_env: str = "demo",
    reason: str = "emergency",
) -> EmergencyCancelResult:
    """Fail-safe emergency cancel-all for every resting order on Kalshi's book.

    Designed to run safely even when the kill switch is engaged, daily loss is breached,
    or consecutive cycle errors occur. Never raises on partial cancel failures so every
    remaining resting order still gets a cancel attempt.
    """
    if client is None:
        return EmergencyCancelResult(reason=reason)

    errors: list[str] = []
    canceled_ids: list[str] = []
    try:
        resting = list(client.list_orders(status="resting") or [])
    except Exception as exc:
        return EmergencyCancelResult(
            reason=reason,
            attempted=0,
            canceled=0,
            failed=1,
            errors=(f"list_orders failed during cancel-all: {exc}",),
        )

    if not resting:
        return EmergencyCancelResult(reason=reason)

    # Attempt batch cancel when client supports it and >1 orders are resting;
    # fall back to individual per-order cancels for any order not confirmed canceled.
    remaining_to_cancel: list[dict[str, Any]] = list(resting)
    if len(resting) > 1 and hasattr(client, "cancel_orders_batch"):
        batch_ids = [str(o.get("order_id") or "") for o in resting if o.get("order_id")]
        if batch_ids:
            try:
                batch_ok = order_receipts.cancel_batch(client, resting)
                if batch_ok:
                    for o in list(remaining_to_cancel):
                        oid = str(o.get("order_id") or "")
                        if oid in batch_ok:
                            canceled_ids.append(oid)
                            remaining_to_cancel.remove(o)
                            _record_emergency_cancel_in_storage(
                                storage, o, trading_env=trading_env, reason=reason
                            )
            except Exception as exc:
                errors.append(f"batch cancel fallback ({exc})")

    failed = 0
    for o in remaining_to_cancel:
        oid = str(o.get("order_id") or "")
        tk = str(o.get("ticker") or o.get("market_ticker") or "")
        if not oid or not tk:
            failed += 1
            errors.append(f"Malformed resting order missing order_id/ticker: {o!r}")
            continue
        try:
            order_receipts.cancel_observed(client, o, emergency=True)
            canceled_ids.append(oid)
            _record_emergency_cancel_in_storage(
                storage, o, trading_env=trading_env, reason=reason
            )
        except Exception as exc:
            failed += 1
            errors.append(f"cancel_order({oid}, {tk}) failed: {exc}")

    return EmergencyCancelResult(
        reason=reason,
        attempted=len(resting),
        canceled=len(canceled_ids),
        failed=failed,
        order_ids_canceled=tuple(canceled_ids),
        errors=tuple(errors),
    )


def _record_emergency_cancel_in_storage(
    storage: Any | None,
    order: dict[str, Any],
    *,
    trading_env: str,
    reason: str,
) -> None:
    if storage is None or not hasattr(storage, "upsert_demo_order"):
        return
    try:
        oid = str(order.get("order_id") or "")
        tk = str(order.get("ticker") or order.get("market_ticker") or "")
        if not oid or not tk:
            return
        raw_px = order.get("yes_price_dollars")
        if raw_px is None:
            raw_px = order.get("price")
        if raw_px is None and order.get("yes_price") is not None:
            raw_px = float(order["yes_price"]) / 100.0
        raw_cnt = order.get("initial_count_fp") or order.get("count_fp") or order.get("count") or 0.0
        raw_fill = order.get("fill_count_fp") or order.get("fill_count") or 0.0
        storage.upsert_demo_order(
            {
                "order_id": oid,
                "client_order_id": order.get("client_order_id"),
                "market_ticker": tk,
                "side": str(order.get("side") or "bid"),
                "price": float(raw_px or 0.0),
                "count": float(raw_cnt or 0.0),
                "fill_count": float(raw_fill or 0.0),
                "remaining_count": 0.0,
                "status": "canceled",
                "canceled_reason": f"EMERGENCY_CANCEL_ALL: {reason}",
            },
            trading_env=trading_env,
        )
    except Exception:
        pass


class SafetyGuard:
    """Stateful hard-limit gatekeeper for demo or explicitly-unlocked production execution."""

    def __init__(self, trading_base_url: str, limits: SafetyLimits) -> None:
        assert_trading_url_allowed(trading_base_url, limits)
        self.trading_base_url = trading_base_url
        self._bound_url = trading_base_url.rstrip("/")
        self.limits = limits
        self._recent_order_timestamps: list[datetime] = []

    def assert_venue(self, base_url: str) -> None:
        """A guard cannot be retargeted, even with a valid second profile."""
        if (not isinstance(base_url, str) or not isinstance(self.trading_base_url, str)
                or self.trading_base_url.rstrip("/") != self._bound_url
                or base_url.rstrip("/") != self._bound_url):
            raise SafetyViolationError("Trading endpoint changed after guard initialization")
        assert_trading_url_allowed(base_url, self.limits)

    def _check_limits(self) -> None:
        """Settings are mutable. NaN and infinity must never disable a comparison."""
        caps = self.limits
        for name in ("max_open_exposure_dollars", "max_daily_loss_dollars",
                     "max_single_market_exposure_dollars", "min_cash_reserve_dollars"):
            value = getattr(caps, name)
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or (value == 0 and name in ("max_open_exposure_dollars", "max_daily_loss_dollars"))):
                raise SafetyViolationError(f"Invalid hard limit {name}")
        for name, minimum in (("max_contracts_per_order", 1), ("max_orders_per_hour", 1),
                              ("max_obs_age_minutes", 15), ("max_forecast_age_hours", 6)):
            value = getattr(caps, name)
            if type(value) is not int or value < minimum:
                raise SafetyViolationError(f"Invalid hard limit {name}")

    def assert_startup_safe(self) -> None:
        """Run startup safety verification (verified host lock + kill switch)."""
        self.assert_venue(self.trading_base_url)
        engaged, reason = is_kill_switch_engaged(self.limits)
        if engaged:
            raise SafetyViolationError(f"Kill switch engaged on startup: {reason}")
        self._check_limits()

    def record_order_timestamp(self, now: datetime | None = None) -> None:
        """Record an order timestamp for rolling 1-hour order rate tracking."""
        ts = now or datetime.now(timezone.utc)
        self._prune_old_timestamps(ts)
        self._recent_order_timestamps.append(ts)

    def orders_in_last_hour(self, now: datetime | None = None) -> int:
        ts = now or datetime.now(timezone.utc)
        self._prune_old_timestamps(ts)
        return len(self._recent_order_timestamps)

    def _prune_old_timestamps(self, now: datetime) -> None:
        cutoff = now - timedelta(hours=1)
        self._recent_order_timestamps = [
            t for t in self._recent_order_timestamps if t > cutoff
        ]

    def check_order_allowed(self, ctx: OrderSafetyContext) -> None:
        """Validate every hard safety invariant before permitting an order.

        Raises `SafetyViolationError` on any violation.
        """
        self.assert_venue(self.trading_base_url)

        engaged, reason = is_kill_switch_engaged(self.limits)
        if engaged:
            raise SafetyViolationError(f"Kill switch engaged: {reason}")
        self._check_limits()

        deadline = ctx.quote_deadline_monotonic
        if deadline is not None and (type(deadline) not in (float, int)
                                     or not math.isfinite(deadline) or monotonic() >= deadline):
            raise SafetyViolationError("Quote expired before order dispatch")

        if (type(ctx.contracts) is not int or type(ctx.is_reduce_only) is not bool
                or type(ctx.orders_placed_last_hour) is not int or ctx.orders_placed_last_hour < 0
                or any(type(n) not in (int, float) or not math.isfinite(n) or n < 0 for n in (
                    ctx.order_max_loss_dollars, ctx.current_open_exposure_dollars,
                    ctx.current_market_exposure_dollars, ctx.realized_daily_loss_dollars,
                    ctx.intraday_drawdown_dollars))):
            raise SafetyViolationError("Invalid or non-finite order risk state")

        if not ctx.is_reduce_only and ctx.reconciliation_failed_reason:
            raise SafetyViolationError(
                f"Account reconciliation failure blocked opening order: {ctx.reconciliation_failed_reason}"
            )

        if not ctx.is_reduce_only and ctx.data_stale_reason:
            raise SafetyViolationError(
                f"Stale meteorological data blocked opening order: {ctx.data_stale_reason}"
            )

        if ctx.contracts <= 0:
            raise SafetyViolationError(
                f"Order contracts must be positive, got {ctx.contracts}."
            )
        if ctx.contracts > self.limits.max_contracts_per_order:
            raise SafetyViolationError(
                f"Order size {ctx.contracts} exceeds max_contracts_per_order "
                f"({self.limits.max_contracts_per_order})."
            )

        if ctx.order_max_loss_dollars < 0:
            raise SafetyViolationError(
                f"order_max_loss_dollars cannot be negative: {ctx.order_max_loss_dollars}."
            )
        projected_exposure = (
            ctx.current_open_exposure_dollars + ctx.order_max_loss_dollars
        )
        if projected_exposure > self.limits.max_open_exposure_dollars + 1e-9:
            raise SafetyViolationError(
                f"Projected open exposure ${projected_exposure:.2f} exceeds "
                f"max_open_exposure_dollars (${self.limits.max_open_exposure_dollars:.2f})."
            )

        if (
            not ctx.is_reduce_only
            and self.limits.max_single_market_exposure_dollars > 0.0
        ):
            projected_mkt = (
                ctx.current_market_exposure_dollars + ctx.order_max_loss_dollars
            )
            if projected_mkt > self.limits.max_single_market_exposure_dollars + 1e-9:
                raise SafetyViolationError(
                    f"Projected single-market exposure ${projected_mkt:.2f} exceeds "
                    f"max_single_market_exposure_dollars (${self.limits.max_single_market_exposure_dollars:.2f})."
                )

        effective_hourly_orders = max(
            ctx.orders_placed_last_hour, self.orders_in_last_hour()
        )
        hourly_cap = self.limits.max_orders_per_hour + (10 if ctx.is_reduce_only else 0)
        if effective_hourly_orders >= hourly_cap:
            raise SafetyViolationError(
                f"Hourly order count {effective_hourly_orders} reached "
                f"max_orders_per_hour ({hourly_cap})."
            )

        effective_daily_loss = max(
            float(ctx.realized_daily_loss_dollars),
            float(ctx.intraday_drawdown_dollars),
        )
        if (
            not ctx.is_reduce_only
            and effective_daily_loss >= self.limits.max_daily_loss_dollars - 1e-9
        ):
            raise SafetyViolationError(
                f"Daily loss stop breached (realized=${ctx.realized_daily_loss_dollars:.2f}, "
                f"intraday_mtm_drawdown=${ctx.intraday_drawdown_dollars:.2f}, "
                f"effective=${effective_daily_loss:.2f}) reached "
                f"max_daily_loss_dollars (${self.limits.max_daily_loss_dollars:.2f})."
            )


class ProcessLock:
    """Exclusive non-blocking POSIX flock singleton guard for live daemons.

    Prevents duplicate `collect` daemons from colliding on Kalshi rate limits and
    prevents duplicate `demo-trade` / live-production daemons from double-submitting orders.
    """

    def __init__(self, lock_path: Path | str) -> None:
        self.lock_path = Path(lock_path)
        self._fp: Any = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fp = self.lock_path.open("a+", encoding="utf-8")
        try:
            import fcntl

            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass
        except BlockingIOError as exc:
            fp.seek(0)
            holder = fp.read().strip() or "unknown PID"
            fp.close()
            raise SafetyViolationError(
                f"Another daemon instance already holds lock {self.lock_path} ({holder}). "
                "Stop the existing process before starting a new one."
            ) from exc
        fp.seek(0)
        fp.truncate(0)
        fp.write(f"pid={os.getpid()}\n")
        fp.flush()
        self._fp = fp

    def release(self) -> None:
        if self._fp is None:
            return
        try:
            import fcntl

            fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            self._fp.close()
        finally:
            self._fp = None

    def __enter__(self) -> ProcessLock:
        self.acquire()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release()
