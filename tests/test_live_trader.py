"""Comprehensive tests for production live trading (`LiveTrader`, `live-trade`, `live-smoke-test`, `live-report`)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from pydantic import SecretStr

from kalshi_weather import cli, demo_trader, live_trader
from kalshi_weather.config import (
    BotSettings,
    DEFAULT_DEMO_TRADING_BASE_URL as DEMO,
    DEFAULT_PUBLIC_MARKET_DATA_BASE_URL as PROD,
    LIVE_PRODUCTION_CONFIRM_PHRASE,
    SafetyLimits,
    StrategyConfig,
    load_settings,
)
from kalshi_weather.kalshi_demo import DemoBalance
from kalshi_weather.demo_trader import DemoCycleSummary
from kalshi_weather.ops import ClockSyncStatus
from kalshi_weather.safety import SafetyViolationError
from kalshi_weather.storage import WeatherStorage


def _make_pem(path: Path) -> Path:
    path.write_bytes(
        Ed25519PrivateKey.generate().private_bytes(
            Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()
        )
    )
    path.chmod(0o600)
    return path


@pytest.fixture
def prod_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BotSettings:
    monkeypatch.setattr(httpx.Client, "send", MagicMock(side_effect=AssertionError("Network forbidden")))
    pem = _make_pem(tmp_path / "prod.key")
    return BotSettings(
        _env_file=None,
        db_path=tmp_path / "live.sqlite",
        trading_base_url=PROD,
        market_data_base_url=PROD,
        mirror_public_makers=False,
        api_key_id=SecretStr("prod-key-id"),
        private_key_path=pem,
        safety=SafetyLimits(
            _env_file=None,
            trading_env="production",
            live_production_confirmation=LIVE_PRODUCTION_CONFIRM_PHRASE,
            kill_switch=False,
            kill_switch_file=tmp_path / "KILL_SWITCH",
            max_contracts_per_order=5,
            max_single_market_exposure_dollars=5.0,
            max_open_exposure_dollars=40.0,
            min_cash_reserve_dollars=25.0,
            max_orders_per_hour=20,
            max_daily_loss_dollars=15.0,
        ),
        strategy=StrategyConfig(
            _env_file=None,
            allow_taker=False,
            use_prod_reference_oracle=False,
            enable_ws_toxic_guard=False,
            max_dollars_per_trade=5.0,
            max_region_exposure_dollars=15.0,
            stale_order_minutes=20,
            min_minutes_to_close=90,
        ),
    )


def test_load_settings_isolates_nested_models_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure no ambient KALSHI_* env vars interfere
    for k in list(monkeypatch._setitem if hasattr(monkeypatch, "_setitem") else []):
        pass
    for key in (
        "KALSHI_TRADING_ENV",
        "KALSHI_ALLOW_LIVE_PRODUCTION_TRADING",
        "KALSHI_TRADING_BASE_URL",
        "KALSHI_MAX_OPEN_EXPOSURE_DOLLARS",
        "KALSHI_ALLOW_TAKER",
        "KALSHI_MAX_SINGLE_MARKET_EXPOSURE_DOLLARS",
    ):
        monkeypatch.delenv(key, raising=False)

    env_live = tmp_path / ".env.live"
    env_live.write_text(
        "\n".join(
            [
                "KALSHI_TRADING_ENV=production",
                f"KALSHI_ALLOW_LIVE_PRODUCTION_TRADING={LIVE_PRODUCTION_CONFIRM_PHRASE}",
                f"KALSHI_TRADING_BASE_URL={PROD}",
                f"KALSHI_MARKET_DATA_BASE_URL={PROD}",
                "KALSHI_MAX_OPEN_EXPOSURE_DOLLARS=40.0",
                "KALSHI_MAX_SINGLE_MARKET_EXPOSURE_DOLLARS=5.0",
                "KALSHI_MIN_CASH_RESERVE_DOLLARS=25.0",
                "KALSHI_MAX_DAILY_LOSS_DOLLARS=15.0",
                "KALSHI_ALLOW_TAKER=false",
                "KALSHI_USE_PROD_REFERENCE_ORACLE=false",
                "KALSHI_MIRROR_PUBLIC_MAKERS=false",
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_settings(env_live)
    assert loaded.safety.trading_env == "production"
    assert loaded.safety.live_production_confirmation == LIVE_PRODUCTION_CONFIRM_PHRASE
    assert loaded.trading_base_url == PROD
    assert loaded.safety.max_open_exposure_dollars == pytest.approx(40.0)
    assert loaded.safety.max_single_market_exposure_dollars == pytest.approx(5.0)
    assert loaded.safety.min_cash_reserve_dollars == pytest.approx(25.0)
    assert loaded.strategy.allow_taker is False
    assert loaded.mirror_public_makers is False

    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "does-not-exist.env")


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("demo_env", "production"),
        ("missing_phrase", "confirmation"),
        ("demo_url", "PRODUCTION host"),
        ("bad_path", "/trade-api/v2"),
        ("mirror", "MIRROR_PUBLIC_MAKERS"),
        ("oracle", "ORACLE"),
        ("zero_single_mkt", "MAX_SINGLE_MARKET_EXPOSURE"),
        ("kill_switch", "Kill switch"),
        ("missing_key", "KALSHI_API_KEY_ID"),
        ("missing_pem", "KALSHI_PRIVATE_KEY_PATH"),
    ],
)
def test_assert_production_execution_rejects_unsafe_configs(
    prod_settings: BotSettings, mutation: str, match: str
) -> None:
    if mutation == "demo_env":
        prod_settings.safety.trading_env = "demo"
    elif mutation == "missing_phrase":
        prod_settings.safety.live_production_confirmation = ""
    elif mutation == "demo_url":
        prod_settings.trading_base_url = DEMO
    elif mutation == "bad_path":
        prod_settings.trading_base_url = "https://external-api.kalshi.com/trade-api/v1"
    elif mutation == "mirror":
        prod_settings.mirror_public_makers = True
    elif mutation == "oracle":
        prod_settings.strategy.use_prod_reference_oracle = True
    elif mutation == "zero_single_mkt":
        prod_settings.safety.max_single_market_exposure_dollars = 0.0
    elif mutation == "kill_switch":
        prod_settings.safety.kill_switch = True
    elif mutation == "missing_key":
        prod_settings.api_key_id = None
    elif mutation == "missing_pem":
        prod_settings.private_key_path = prod_settings.db_path.parent / "missing.key"

    with pytest.raises(SafetyViolationError, match=match):
        live_trader.assert_production_execution(prod_settings, dry_run=False)


def test_live_cli_refuses_demo_and_demo_cli_refuses_prod(
    prod_settings: BotSettings, capsys: pytest.CaptureFixture[str]
) -> None:
    # demo-trade refuses production settings
    with patch.object(cli, "BotSettings", return_value=prod_settings), patch.object(cli, "DemoTrader") as dt:
        assert cli.main(["demo-trade", "--dry-run"]) == 2
        dt.assert_not_called()
        capsys.readouterr()

    # live-trade refuses demo settings
    demo_cfg = prod_settings.model_copy(
        update={
            "trading_base_url": DEMO,
            "safety": prod_settings.safety.model_copy(
                update={"trading_env": "demo", "live_production_confirmation": ""}
            ),
        }
    )
    with patch.object(cli, "BotSettings", return_value=demo_cfg), patch.object(cli, "LiveTrader") as lt:
        assert cli.main(["live-trade", "--dry-run"]) == 2
        lt.assert_not_called()
        payload = json.loads(capsys.readouterr().out)
        assert "production" in payload["error"]
    assert not prod_settings.db_path.exists()


def test_live_trader_refuses_unhealthy_clock_on_live_startup(prod_settings: BotSettings) -> None:
    bad_clock = ClockSyncStatus("https_date", 22.5, healthy=False, warning=True, detail="drift +22.5s")
    with patch.object(live_trader.launch_review, "require_launch"), patch.object(live_trader, "check_clock_sync", return_value=bad_clock):
        with pytest.raises(SafetyViolationError, match="clock sync"):
            live_trader.LiveTrader(prod_settings, dry_run=False, verify_clock=True)


def test_live_trader_rejects_venue_mutation_before_reconciling(prod_settings: BotSettings) -> None:
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False) as trader:
        prod_settings.safety = prod_settings.safety.model_copy(update={"trading_env": "demo"})
        with patch.object(trader, "_reconcile_account") as recon:
            with pytest.raises(SafetyViolationError, match="production"):
                trader.run_cycle()
            recon.assert_not_called()


def test_live_trader_deadman_expiry_clamped_before_close(prod_settings: BotSettings) -> None:
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False) as trader:
        soon_close = (datetime.now(timezone.utc) + timedelta(minutes=100)).strftime("%Y-%m-%dT%H:%M:%SZ")
        far_close = (datetime.now(timezone.utc) + timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader._live_close_by_ticker = {"SOON": soon_close, "FAR": far_close}

        exp_soon = trader._compute_deadman_expiry("SOON")
        exp_far = trader._compute_deadman_expiry("FAR")
        assert exp_soon is not None
        assert exp_far is not None
        # Clamped to close - 90m (~10m from now)
        soon_dt = datetime.fromisoformat(soon_close.replace("Z", "+00:00"))
        assert exp_soon == int(soon_dt.timestamp()) - 90 * 60
        assert 898 <= exp_far - int(datetime.now(timezone.utc).timestamp()) <= 900
        assert exp_far < int(datetime.fromisoformat(far_close.replace("Z", "+00:00")).timestamp())


def test_cancel_stale_orders_preserves_v2_book_side_and_yes_price_dollars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpx.Client, "send", MagicMock(side_effect=AssertionError("Network forbidden")))
    cfg = BotSettings(
        _env_file=None,
        db_path=tmp_path / "stale.sqlite",
        trading_base_url=DEMO,
        mirror_public_makers=False,
        safety=SafetyLimits(
            _env_file=None,
            trading_env="demo",
            kill_switch=False,
            kill_switch_file=tmp_path / "KS",
            max_single_market_exposure_dollars=5.0,
            max_open_exposure_dollars=20.0,
            max_daily_loss_dollars=10.0,
        ),
        strategy=StrategyConfig(_env_file=None, enable_ws_toxic_guard=False, min_minutes_to_close=90),
    )
    with demo_trader.DemoTrader(cfg, dry_run=True) as trader:
        mock_client = MagicMock()
        mock_client.cancel_order.return_value = {
            "order_id": "ord-v2-1",
            "ticker": "KXHIGHNY-26DEC17-T50",
            "status": "canceled",
            "reduced_by_fp": "2.00",
            "remaining_count_fp": "0.00",
            "ts_ms": 1797510000000,
        }
        trader.demo_client = mock_client
        now = datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc)
        close_soon = (now + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        resting = [
            {
                "order_id": "ord-v2-1",
                "client_order_id": "kwb-1",
                "ticker": "KXHIGHNY-26DEC17-T50",
                "side": "no",
                "action": "buy",
                "book_side": "ask",
                "yes_price_dollars": "0.1800",
                "initial_count_fp": "2.00",
                "fill_count_fp": "0.00",
                "remaining_count_fp": "2.00",
                "created_time": "2026-12-17T14:00:00Z",
            }
        ]
        canceled, still = trader._cancel_stale_orders(
            resting, {"KXHIGHNY-26DEC17-T50": close_soon}, now
        )
        assert canceled == 1
        assert still == []
        row = trader.storage.conn.execute(
            "SELECT side, price, status FROM demo_orders WHERE order_id='ord-v2-1'"
        ).fetchone()
        assert row["side"] == "ask"
        assert row["price"] == pytest.approx(0.18)
        assert row["status"] == "canceled"


def test_live_report_isolated_from_demo_rows(tmp_path: Path) -> None:
    db = tmp_path / "iso.sqlite"
    with WeatherStorage(db) as st:
        st.insert_demo_account_snapshot(
            {
                "snapshot_ts": "2026-12-17T14:00:00Z",
                "balance_dollars": 44.0,
                "portfolio_value_dollars": 80.0,
                "open_positions_count": 5,
                "resting_orders_count": 2,
                "estimated_open_exposure_dollars": 30.0,
                "realized_daily_loss_dollars": 2.0,
            },
            trading_env="demo",
        )
        st.insert_demo_account_snapshot(
            {
                "snapshot_ts": "2026-12-17T14:05:00Z",
                "balance_dollars": 99.5,
                "portfolio_value_dollars": 0.5,
                "open_positions_count": 1,
                "resting_orders_count": 0,
                "estimated_open_exposure_dollars": 0.5,
                "realized_daily_loss_dollars": 0.0,
            },
            trading_env="production",
        )
    demo_rep = demo_trader.generate_demo_daily_report(db, trading_env="demo")
    prod_rep = demo_trader.generate_demo_daily_report(db, trading_env="production")
    assert demo_rep["trading_env"] == "demo"
    assert demo_rep["latest_account"]["balance_dollars"] == pytest.approx(44.0)
    assert prod_rep["trading_env"] == "production"
    assert prod_rep["latest_account"]["balance_dollars"] == pytest.approx(99.5)
    assert "Live Production Trading Report" in demo_trader.format_demo_report_markdown(prod_rep)


def test_live_smoke_test_penny_order_roundtrip_and_reconciliation(prod_settings: BotSettings) -> None:
    """Verify $0.01 1-contract submit -> resting -> balance check -> immediate cancel -> full reconciliation."""
    created_ts = "2026-12-17T14:30:00Z"
    updated_ts = "2026-12-17T14:30:01Z"
    ts_ms = 1797517800000
    state: dict[str, object] = {"resting": [], "all_orders": [], "cash": 100.00}

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.get_positions.return_value = []
    mock_client.get_fills.return_value = []
    mock_client.get_settlements.return_value = []

    def _get_balance(subaccount: int = 0) -> DemoBalance:
        return DemoBalance(balance_dollars=float(state["cash"]), portfolio_value_dollars=0.0, updated_ts=ts_ms)

    def _list_orders(status: str | None = "resting", **_kw):
        return list(state["resting"]) if status == "resting" else list(state["all_orders"])

    def _create_order(**kw):
        row = {
            "order_id": "prod-smoke-ord-1",
            "client_order_id": kw["client_order_id"],
            "ticker": kw["ticker"],
            "book_side": kw["side"],
            "side": "yes",
            "action": "buy",
            "yes_price_dollars": "0.0100",
            "initial_count_fp": "1.00",
            "fill_count_fp": "0.00",
            "remaining_count_fp": "1.00",
            "status": "resting",
            "post_only": True,
            "reduce_only": False,
            "maker_fees_dollars": "0.0000",
            "taker_fees_dollars": "0.0000",
            "created_time": created_ts,
            "last_update_time": created_ts,
            "ts_ms": ts_ms,
        }
        state["resting"] = [dict(row)]
        state["all_orders"] = [dict(row)]
        state["cash"] = 99.99
        return dict(row)

    def _cancel_order(order_id: str, market_ticker: str):
        state["resting"] = []
        state["all_orders"][0]["status"] = "canceled"
        state["all_orders"][0]["remaining_count_fp"] = "0.00"
        state["all_orders"][0]["last_update_time"] = updated_ts
        state["cash"] = 100.00
        return {
            "order_id": order_id,
            "ticker": market_ticker,
            "status": "canceled",
            "reduced_by_fp": "1.00",
            "remaining_count_fp": "0.00",
            "ts_ms": ts_ms + 1000,
        }

    mock_client.get_balance.side_effect = _get_balance
    mock_client.list_orders.side_effect = _list_orders
    mock_client.create_order.side_effect = _create_order
    mock_client.cancel_order.side_effect = _cancel_order

    mock_pub = MagicMock()
    mock_pub.__enter__.return_value = mock_pub
    mock_pub.list_markets.return_value = [
        {
            "ticker": "KXHIGHNY-26DEC17-B48.5",
            "status": "active",
            "yes_bid_dollars": "0.2000",
            "yes_ask_dollars": "0.2500",
        }
    ]

    with WeatherStorage(prod_settings.db_path) as st:
        st.upsert_series([{"ticker": "KXHIGHNY", "title": "NYC High", "fee_type": "quadratic", "fee_multiplier": 1.0}])

    good_clock = ClockSyncStatus("https_date", 0.25, healthy=True, warning=False, detail="ok")
    good_readiness = {
        "production_ready_engineering": True,
        "blockers_failed": 0,
        "equity": {"cash_dollars": 100.0, "portfolio_value_dollars": 0.0, "total_equity_dollars": 100.0},
    }
    good_dry_summary = DemoCycleSummary(
        dry_run=True, balance_dollars=160.0, portfolio_value_dollars=0.0, markets_evaluated=42, orders_proposed=2
    )

    with (
        # Exercise the legacy protocol solely with a fake exchange. The real bid is forbidden.
        patch.object(live_trader, "_require_smoke_scope"),
        patch.object(live_trader, "check_clock_sync", return_value=good_clock),
        patch.object(live_trader, "run_production_readiness_audit", return_value=good_readiness),
        patch.object(live_trader, "KalshiPublicClient", return_value=mock_pub),
        patch.object(live_trader, "KalshiDemoClient", return_value=mock_client),
        patch.object(live_trader, "_run_ws_smoke_check", return_value={"passed": True, "messages_received": 5}),
        patch.object(live_trader.LiveTrader, "run_cycle", return_value=good_dry_summary),
    ):
        res = live_trader.run_live_smoke_test(
            prod_settings, check_ws=True, execute_order_test=True, ws_seconds=2.0
        )

    assert res["checks_passed"] is True
    assert res["ready_to_trade_live"] is False and res["live_authorized"] is False
    rt = res["order_roundtrip_test"]
    assert rt["passed"] is True
    assert rt["seen_resting"] is True
    assert rt["canceled_ok"] is True
    assert rt["still_resting_after_cancel"] is False
    assert rt["cash_before_dollars"] == pytest.approx(100.0)
    assert rt["cash_while_resting_dollars"] == pytest.approx(99.99)
    assert rt["cash_reserved_by_exchange_dollars"] == pytest.approx(0.01)
    assert rt["cash_after_cancel_dollars"] == pytest.approx(100.0)
    assert rt["reconciled_clean"] is True


@pytest.mark.parametrize("args", [
    ["live-trade"], ["live-trade", "--loop"], ["live-trade", "--skip-clock-check"],
    ["live-smoke-test", "--execute-order-test"], ["live-smoke-test", "--skip-ws"],
])
def test_unqualified_candidate_never_opens_production_client(prod_settings, args, capsys):
    with (patch.object(cli, "BotSettings", return_value=prod_settings),
          patch.object(live_trader, "check_clock_sync") as clock,
          patch.object(demo_trader, "KalshiDemoClient") as private,
          patch.object(live_trader, "KalshiDemoClient") as smoke):
        assert cli.main(args) == 2
        assert json.loads(capsys.readouterr().out)["error"]
        clock.assert_not_called()
        private.assert_not_called()
        smoke.assert_not_called()
        assert not prod_settings.db_path.exists()


def test_direct_smoke_and_trader_require_pilot_scope(prod_settings):
    with pytest.raises(SafetyViolationError, match="pilot"):
        live_trader._execute_penny_order_roundtrip(prod_settings, {"ticker":"KXHIGHNY-26DEC17-T41"})
    with pytest.raises(SafetyViolationError, match="clock"):
        live_trader.LiveTrader(prod_settings, verify_clock=False)
    with pytest.raises(SafetyViolationError, match="pilot|Pilot"):
        live_trader.LiveTrader(prod_settings)
    assert not prod_settings.db_path.exists()


def test_unprotected_shadow_cannot_promote_with_credentials(prod_settings, monkeypatch):
    from kalshi_weather.pilot100 import observer
    from kalshi_weather.lockbox import LockboxLedger
    path = prod_settings.db_path.parent / "shadow.sqlite"
    monkeypatch.setattr(observer, "LEDGER", path)
    with LockboxLedger(path) as ledger:
        ledger.freeze_pilot()
    before = path.read_bytes()
    status, report = live_trader.launch_review.check_launch(prod_settings)
    assert status.current_stage == "SHADOW_ONLY" and not report.compatible
    assert not status.gate1.passed and not status.live_authorized
    with pytest.raises(SafetyViolationError, match="Pilot blocked"):
        live_trader.LiveTrader(prod_settings)
    assert before == path.read_bytes()
    assert not prod_settings.db_path.exists()


def test_full_strategy_opt_in_preserves_hard_safety_guards(prod_settings, monkeypatch):
    from types import SimpleNamespace

    assert live_trader.LiveTrader.settlement_only is True
    # Still blocks bad clock sync even when full_strategy=True
    bad_clock = SimpleNamespace(healthy=False, detail="skew")
    monkeypatch.setattr(live_trader, "check_clock_sync", lambda **_kw: bad_clock)
    with pytest.raises(SafetyViolationError, match="clock"):
        live_trader.LiveTrader(prod_settings, full_strategy=True)

    # Still blocks missing production confirmation even when full_strategy=True
    good_clock = SimpleNamespace(healthy=True, detail="ok")
    monkeypatch.setattr(live_trader, "check_clock_sync", lambda **_kw: good_clock)
    unconfirmed = prod_settings.model_copy(
        update={"safety": prod_settings.safety.model_copy(update={"live_production_confirmation": ""})}
    )
    with pytest.raises(SafetyViolationError, match="KALSHI_ALLOW_LIVE_PRODUCTION_TRADING"):
        live_trader.LiveTrader(unconfirmed, full_strategy=True)

    # With valid production locks + healthy clock, full_strategy=True initializes with active exits
    with live_trader.LiveTrader(prod_settings, full_strategy=True) as trader:
        assert trader._full_strategy is True
        assert trader.settlement_only is False
        assert trader._allow_real_world_taker is bool(prod_settings.strategy.allow_taker)
        assert live_trader.LiveTrader.settlement_only is True

    # Real-world taker stays off by default in evaluate_market_opportunity and only activates when opted in
    from kalshi_weather.strategy import evaluate_market_opportunity
    taker_cfg = prod_settings.strategy.model_copy(
        update={"allow_taker": True, "taker_safety_margin": 0.03, "aggressive_longshot_maker": True}
    )
    common = dict(
        market_ticker="KXLOWTCHI-26DEC19-B19.5",
        series_ticker="KXLOWTCHI",
        event_ticker="KXLOWTCHI-26DEC19",
        station_icao="KMDW",
        target_date_lst="2026-12-19",
        model_prob_yes=0.35,
        raw_model_prob_yes=0.35,
        yes_bid=0.21,
        yes_ask=0.28,
        close_time_iso="2026-12-20T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=60,
        cfg=taker_cfg,
    )
    default_prop = evaluate_market_opportunity(**common)
    assert default_prop.action != "PLACE_TAKER"
    optin_prop = evaluate_market_opportunity(**common, allow_real_world_taker=True)
    assert optin_prop.action == "PLACE_TAKER" and optin_prop.side == "bid" and optin_prop.contracts > 0
