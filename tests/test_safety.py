"""Unit tests for hard safety rules: demo-only host enforcement, kill switch, and risk caps."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import SecretStr

from kalshi_weather.config import BotSettings, SafetyLimits
from kalshi_weather.safety import (
    OrderSafetyContext,
    SafetyGuard,
    SafetyViolationError,
    assert_demo_trading_url,
    is_kill_switch_engaged,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://external-api.demo.kalshi.co/trade-api/v2",
        "https://demo-api.kalshi.co/trade-api/v2",
        "https://EXTERNAL-API.DEMO.KALSHI.CO/trade-api/v2",
    ],
)
def test_allowed_demo_urls_pass(url: str) -> None:
    assert_demo_trading_url(url)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://external-api.kalshi.com/trade-api/v2",
        "https://api.elections.kalshi.com/trade-api/v2",
        "http://external-api.demo.kalshi.co/trade-api/v2",
        "https://external-api.demo.kalshi.co.evil.com/trade-api/v2",
        "https://user:pass@external-api.demo.kalshi.co/trade-api/v2",
        "http://localhost:8000/trade-api/v2",
        "",
    ],
)
def test_non_demo_urls_are_refused(bad_url: str) -> None:
    with pytest.raises(SafetyViolationError):
        assert_demo_trading_url(bad_url)


def test_kill_switch_env_flag(tmp_path: Path) -> None:
    limits = SafetyLimits(
        KALSHI_KILL_SWITCH=True,
        KALSHI_KILL_SWITCH_FILE=tmp_path / "KILL_SWITCH",
    )
    engaged, reason = is_kill_switch_engaged(limits)
    assert engaged is True
    assert "KALSHI_KILL_SWITCH" in reason

    guard = SafetyGuard("https://external-api.demo.kalshi.co/trade-api/v2", limits)
    with pytest.raises(SafetyViolationError, match="Kill switch"):
        guard.assert_startup_safe()


def test_kill_switch_file(tmp_path: Path) -> None:
    ks_file = tmp_path / "KILL_SWITCH"
    limits = SafetyLimits(
        KALSHI_KILL_SWITCH=False,
        KALSHI_KILL_SWITCH_FILE=ks_file,
    )
    guard = SafetyGuard("https://external-api.demo.kalshi.co/trade-api/v2", limits)
    guard.assert_startup_safe()

    ks_file.write_text("STOP", encoding="utf-8")
    with pytest.raises(SafetyViolationError, match="Kill switch"):
        guard.check_order_allowed(
            OrderSafetyContext(
                contracts=1,
                order_max_loss_dollars=0.50,
                current_open_exposure_dollars=0.0,
                orders_placed_last_hour=0,
                realized_daily_loss_dollars=0.0,
            )
        )

    ks_file.unlink()
    guard.assert_startup_safe()


def test_hard_limits_enforced(tmp_path: Path) -> None:
    limits = SafetyLimits(
        KALSHI_KILL_SWITCH=False,
        KALSHI_KILL_SWITCH_FILE=tmp_path / "KILL_SWITCH",
        KALSHI_MAX_CONTRACTS_PER_ORDER=5,
        KALSHI_MAX_OPEN_EXPOSURE_DOLLARS=20.0,
        KALSHI_MAX_ORDERS_PER_HOUR=3,
        KALSHI_MAX_DAILY_LOSS_DOLLARS=10.0,
    )
    guard = SafetyGuard("https://external-api.demo.kalshi.co/trade-api/v2", limits)

    # Valid order passes
    guard.check_order_allowed(
        OrderSafetyContext(
            contracts=5,
            order_max_loss_dollars=10.0,
            current_open_exposure_dollars=10.0,
            orders_placed_last_hour=2,
            realized_daily_loss_dollars=9.5,
        )
    )

    # Zero or negative contracts blocked
    with pytest.raises(SafetyViolationError, match="positive"):
        guard.check_order_allowed(
            OrderSafetyContext(0, 1.0, 0.0, 0, 0.0)
        )

    # Exceeds max contracts per order
    with pytest.raises(SafetyViolationError, match="max_contracts_per_order"):
        guard.check_order_allowed(
            OrderSafetyContext(6, 3.0, 0.0, 0, 0.0)
        )

    # Exceeds max open exposure
    with pytest.raises(SafetyViolationError, match="max_open_exposure_dollars"):
        guard.check_order_allowed(
            OrderSafetyContext(2, 5.01, 15.0, 0, 0.0)
        )

    # Exceeds max orders per hour (explicit counter)
    with pytest.raises(SafetyViolationError, match="max_orders_per_hour"):
        guard.check_order_allowed(
            OrderSafetyContext(1, 1.0, 0.0, 3, 0.0)
        )

    # Exceeds max orders per hour (internal rolling window)
    now = datetime.now(timezone.utc)
    guard.record_order_timestamp(now - timedelta(minutes=10))
    guard.record_order_timestamp(now - timedelta(minutes=5))
    guard.record_order_timestamp(now - timedelta(minutes=1))
    with pytest.raises(SafetyViolationError, match="max_orders_per_hour"):
        guard.check_order_allowed(
            OrderSafetyContext(1, 1.0, 0.0, 0, 0.0)
        )

    # Exceeds max daily loss
    fresh_guard = SafetyGuard("https://external-api.demo.kalshi.co/trade-api/v2", limits)
    with pytest.raises(SafetyViolationError, match="max_daily_loss_dollars"):
        fresh_guard.check_order_allowed(
            OrderSafetyContext(1, 1.0, 0.0, 0, 10.0)
        )


def test_redacted_summary_never_leaks_secret() -> None:
    secret_val = "super-secret-demo-key-12345"
    settings = BotSettings(KALSHI_API_KEY_ID=SecretStr(secret_val))
    summary_str = str(settings.redacted_summary())
    assert secret_val not in summary_str
    assert settings.redacted_summary()["api_key_configured"] is True


def test_production_two_key_lock_and_hard_guards(tmp_path: Path) -> None:
    ks = tmp_path / "KILL_SWITCH"
    # Production env WITHOUT exact confirmation phrase MUST fail
    bad_prod = SafetyLimits(
        _env_file=None,
        KALSHI_TRADING_ENV="production",
        KALSHI_ALLOW_LIVE_PRODUCTION_TRADING="yes",
        KALSHI_KILL_SWITCH=False,
        KALSHI_KILL_SWITCH_FILE=ks,
    )
    with pytest.raises(SafetyViolationError, match="KALSHI_ALLOW_LIVE_PRODUCTION_TRADING"):
        SafetyGuard("https://external-api.kalshi.com/trade-api/v2", bad_prod)

    # Production env WITH confirmation phrase STILL rejects demo or evil host
    armed_prod = SafetyLimits(
        _env_file=None,
        KALSHI_TRADING_ENV="production",
        KALSHI_ALLOW_LIVE_PRODUCTION_TRADING="I_UNDERSTAND_REAL_MONEY_RISK",
        KALSHI_KILL_SWITCH=False,
        KALSHI_KILL_SWITCH_FILE=ks,
        KALSHI_MAX_CONTRACTS_PER_ORDER=25,
        KALSHI_MAX_OPEN_EXPOSURE_DOLLARS=100.0,
        KALSHI_MAX_SINGLE_MARKET_EXPOSURE_DOLLARS=30.0,
        KALSHI_MAX_ORDERS_PER_HOUR=20,
        KALSHI_MAX_DAILY_LOSS_DOLLARS=25.0,
    )
    with pytest.raises(SafetyViolationError, match="PRODUCTION host"):
        SafetyGuard("https://external-api.demo.kalshi.co/trade-api/v2", armed_prod)

    # Valid production host passes startup
    guard = SafetyGuard("https://external-api.kalshi.com/trade-api/v2", armed_prod)
    guard.assert_startup_safe()

    # Stale meteorological data blocks NEW opening orders, but allows reduce_only exits!
    with pytest.raises(SafetyViolationError, match="Stale meteorological data"):
        guard.check_order_allowed(
            OrderSafetyContext(
                contracts=5,
                order_max_loss_dollars=4.0,
                current_open_exposure_dollars=0.0,
                orders_placed_last_hour=0,
                realized_daily_loss_dollars=0.0,
                is_reduce_only=False,
                data_stale_reason="ASOS obs age=180m > 120m",
            )
        )
    # Reduce-only exit MUST still pass even with stale weather data or daily loss hit!
    guard.check_order_allowed(
        OrderSafetyContext(
            contracts=5,
            order_max_loss_dollars=0.0,
            current_open_exposure_dollars=0.0,
            orders_placed_last_hour=0,
            realized_daily_loss_dollars=30.0,
            is_reduce_only=True,
            data_stale_reason="ASOS obs age=180m > 120m",
        )
    )

    # Hard per-market exposure cap enforced on opening orders
    with pytest.raises(SafetyViolationError, match="max_single_market_exposure_dollars"):
        guard.check_order_allowed(
            OrderSafetyContext(
                contracts=10,
                order_max_loss_dollars=15.0,
                current_open_exposure_dollars=20.0,
                orders_placed_last_hour=0,
                realized_daily_loss_dollars=0.0,
                current_market_exposure_dollars=20.0,
                is_reduce_only=False,
            )
        )


def test_demo_and_production_ledgers_isolated_in_shared_db(tmp_path) -> None:
    """Demo losses and hourly order counts must NEVER bleed into Production safety checks."""
    from datetime import datetime, timezone
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "shared.sqlite")
    try:
        today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT12:00:00Z")
        st.upsert_demo_order(
            {
                "order_id": "demo-ord-1",
                "market_ticker": "KXHIGHNY-26DEC16-T57",
                "side": "ask",
                "price": 0.15,
                "count": 10,
                "status": "resting",
            },
            trading_env="demo",
        )
        st.upsert_demo_settlements(
            [
                {
                    "market_ticker": "KXHIGHPHIL-26DEC16-T52",
                    "net_pnl_dollars": -25.0,
                    "settled_time": today_iso,
                }
            ],
            trading_env="demo",
        )
        assert st.count_demo_orders_last_hour(trading_env="demo") == 1
        assert st.realized_demo_loss_today_dollars(trading_env="demo") == pytest.approx(25.0)
        # Production starts completely spotless on the same shared weather DB!
        assert st.count_demo_orders_last_hour(trading_env="production") == 0
        assert st.realized_demo_loss_today_dollars(trading_env="production") == pytest.approx(0.0)
    finally:
        st.close()


def test_process_lock_blocks_duplicate_daemon_and_releases_cleanly(tmp_path) -> None:
    """ProcessLock must strictly block a second overlapping daemon and release on exit."""
    from kalshi_weather.safety import ProcessLock

    lock_file = tmp_path / ".trader_production.lock"
    with ProcessLock(lock_file):
        # Second acquisition while lock is held must immediately raise SafetyViolationError
        with pytest.raises(SafetyViolationError, match="already holds lock"):
            with ProcessLock(lock_file):
                pass
    # Once released, re-acquisition succeeds cleanly
    with ProcessLock(lock_file):
        assert "pid=" in lock_file.read_text(encoding="utf-8")


def test_reduce_only_exit_has_emergency_hourly_headroom() -> None:
    """Urgent reduce-only AUTO-EXITs must not be starved when opening hourly quota is full."""
    limits = SafetyLimits(max_orders_per_hour=40)
    guard = SafetyGuard("https://demo-api.kalshi.co/trade-api/v2", limits)
    # Opening order blocked at 40/40
    with pytest.raises(SafetyViolationError, match="Hourly order count"):
        guard.check_order_allowed(
            OrderSafetyContext(
                contracts=5,
                order_max_loss_dollars=2.0,
                current_open_exposure_dollars=10.0,
                orders_placed_last_hour=40,
                realized_daily_loss_dollars=0.0,
                is_reduce_only=False,
            )
        )
    # Reduce-only exit allowed inside +10 emergency headroom (40..49)
    guard.check_order_allowed(
        OrderSafetyContext(
            contracts=5,
            order_max_loss_dollars=0.0,
            current_open_exposure_dollars=0.0,
            orders_placed_last_hour=40,
            realized_daily_loss_dollars=0.0,
            is_reduce_only=True,
        )
    )
    # Still capped at 50 (40 + 10) to prevent runaway loops
    with pytest.raises(SafetyViolationError, match="Hourly order count"):
        guard.check_order_allowed(
            OrderSafetyContext(
                contracts=5,
                order_max_loss_dollars=0.0,
                current_open_exposure_dollars=0.0,
                orders_placed_last_hour=50,
                realized_daily_loss_dollars=0.0,
                is_reduce_only=True,
            )
        )




