"""Hard safety checks: demo-only trading guard, kill switch, and risk limits.

All order-placing code MUST pass through `assert_demo_trading_url` on startup and
`SafetyGuard.check_order_allowed` before every order submission.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from kalshi_weather.config import (
    ALLOWED_DEMO_HOSTS,
    ALLOWED_PROD_HOSTS,
    LIVE_PRODUCTION_CONFIRM_PHRASE,
    SafetyLimits,
)


class SafetyViolationError(RuntimeError):
    """Raised whenever a hard safety invariant or risk cap is violated."""


def assert_demo_trading_url(base_url: str) -> None:
    """Refuse to run any order-placing code if `base_url` is not a verified Kalshi demo host.

    Checks:
    - Scheme must be `https`.
    - Hostname must strictly match an official Kalshi demo host in `ALLOWED_DEMO_HOSTS`.
    - Rejects embedded credentials, localhost, production hosts, or lookalike suffixes.
    """
    parsed = urlparse(base_url.strip())
    if parsed.scheme != "https":
        raise SafetyViolationError(
            f"Refusing non-HTTPS trading base URL: {base_url!r}"
        )
    if parsed.username or parsed.password:
        raise SafetyViolationError(
            "Refusing trading base URL containing embedded credentials."
        )
    hostname = (parsed.hostname or "").lower()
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
    Otherwise, strictly enforces `assert_demo_trading_url(base_url)`.
    """
    env = (limits.trading_env or "demo").strip().lower()
    if env != "production":
        assert_demo_trading_url(base_url)
        return

    if (limits.live_production_confirmation or "").strip() != LIVE_PRODUCTION_CONFIRM_PHRASE:
        raise SafetyViolationError(
            "HARD SAFETY BLOCK: KALSHI_TRADING_ENV=production requires explicit confirmation "
            f"KALSHI_ALLOW_LIVE_PRODUCTION_TRADING={LIVE_PRODUCTION_CONFIRM_PHRASE!r}."
        )
    parsed = urlparse(base_url.strip())
    if parsed.scheme != "https":
        raise SafetyViolationError(
            f"Refusing non-HTTPS production trading base URL: {base_url!r}"
        )
    if parsed.username or parsed.password:
        raise SafetyViolationError(
            "Refusing trading base URL containing embedded credentials."
        )
    hostname = (parsed.hostname or "").lower()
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


class SafetyGuard:
    """Stateful hard-limit gatekeeper for demo or explicitly-unlocked production execution."""

    def __init__(self, trading_base_url: str, limits: SafetyLimits) -> None:
        assert_trading_url_allowed(trading_base_url, limits)
        self.trading_base_url = trading_base_url
        self.limits = limits
        self._recent_order_timestamps: list[datetime] = []

    def assert_startup_safe(self) -> None:
        """Run startup safety verification (verified host lock + kill switch)."""
        assert_trading_url_allowed(self.trading_base_url, self.limits)
        engaged, reason = is_kill_switch_engaged(self.limits)
        if engaged:
            raise SafetyViolationError(f"Kill switch engaged on startup: {reason}")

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
        assert_trading_url_allowed(self.trading_base_url, self.limits)

        engaged, reason = is_kill_switch_engaged(self.limits)
        if engaged:
            raise SafetyViolationError(f"Kill switch engaged: {reason}")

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

        if (
            not ctx.is_reduce_only
            and ctx.realized_daily_loss_dollars >= self.limits.max_daily_loss_dollars - 1e-9
        ):
            raise SafetyViolationError(
                f"Daily realized loss ${ctx.realized_daily_loss_dollars:.2f} reached "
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
