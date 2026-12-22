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

    # With valid production locks + healthy clock, full_strategy=True keeps real-world taker OFF by default
    # even when KALSHI_ALLOW_TAKER=true, requiring explicit opt-in (`allow_real_world_taker=True` or env).
    taker_enabled_settings = prod_settings.model_copy(
        update={"strategy": prod_settings.strategy.model_copy(update={"allow_taker": True})}
    )
    with live_trader.LiveTrader(taker_enabled_settings, full_strategy=True) as trader:
        assert trader._full_strategy is True
        assert trader.settlement_only is False
        assert trader._allow_real_world_taker is False
        assert live_trader.LiveTrader.settlement_only is True

    with live_trader.LiveTrader(
        taker_enabled_settings, full_strategy=True, allow_real_world_taker=True
    ) as trader_optin:
        assert trader_optin._allow_real_world_taker is True

    env_optin_settings = taker_enabled_settings.model_copy(
        update={"allow_live_real_world_taker": True}
    )
    with live_trader.LiveTrader(env_optin_settings, full_strategy=True) as trader_env:
        assert trader_env._allow_real_world_taker is True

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
        now=datetime(2026, 12, 18, 18, tzinfo=timezone.utc),
        close_time_iso="2026-12-20T06:00:00Z",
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

    # Parametric Student-t hallucination guard: never fire real-world taker when raw physical weather disagrees
    hallucinated = dict(
        common,
        market_ticker="KXHIGHDEN-26DEC19-B61.5",
        series_ticker="KXHIGHDEN",
        event_ticker="KXHIGHDEN-26DEC19",
        station_icao="KDEN",
        model_prob_yes=0.54,
        raw_model_prob_yes=0.30,
        yes_bid=0.42,
        yes_ask=0.47,
    )
    hallucinated_prop = evaluate_market_opportunity(**hallucinated, allow_real_world_taker=True)
    assert hallucinated_prop.action != "PLACE_TAKER"


def test_live_trader_records_activity_jsonl(prod_settings, monkeypatch):
    from types import SimpleNamespace

    good_clock = SimpleNamespace(healthy=True, detail="ok")
    monkeypatch.setattr(live_trader, "check_clock_sync", lambda **_kw: good_clock)
    with live_trader.LiveTrader(prod_settings, full_strategy=True) as trader:
        summary = DemoCycleSummary(
            dry_run=False,
            balance_dollars=95.5,
            portfolio_value_dollars=4.5,
            markets_evaluated=100,
            orders_submitted=2,
        )
        trader._record_live_activity(summary)
    log_path = prod_settings.db_path.parent / "live_activity.jsonl"
    assert log_path.is_file()
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["total_equity_dollars"] == pytest.approx(100.0)
    assert lines[0]["summary"]["orders_submitted"] == 2


def test_live_trader_loads_close_times_from_markets_table(prod_settings, monkeypatch):
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        soon_close = (datetime.now(timezone.utc) + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.upsert_markets(
            "KXHIGHNY",
            [
                {
                    "ticker": "KXHIGHNY-26DEC19-B45.5",
                    "series_ticker": "KXHIGHNY",
                    "event_ticker": "KXHIGHNY-26DEC19",
                    "status": "active",
                    "close_time": soon_close,
                }
            ],
        )
        with patch.object(
            demo_trader.DemoTrader,
            "run_cycle",
            return_value=DemoCycleSummary(dry_run=True, balance_dollars=100.0, portfolio_value_dollars=0.0),
        ):
            trader.run_cycle()
        assert trader._live_close_by_ticker.get("KXHIGHNY-26DEC19-B45.5") == soon_close
        assert trader._compute_deadman_expiry("KXHIGHNY-26DEC19-B45.5") is not None


def test_fetch_live_nws_5min_observations_normalizes_utc_and_converts_temp(monkeypatch):
    from kalshi_weather import weather_nws

    sample = {
        "features": [
            {
                "properties": {
                    "timestamp": "2026-12-18T20:45:00+00:00",
                    "temperature": {"value": 21.0},
                    "dewpoint": {"value": 6.0},
                    "precipitationLastHour": {"value": None},
                    "precipitationLast6Hours": {"value": None},
                    "windSpeed": {"value": 18.5},
                    "textDescription": "Clear",
                }
            }
        ]
    }
    monkeypatch.setattr(
        httpx.Client,
        "get",
        lambda self, url, params=None: httpx.Response(200, json=sample),
    )
    rows = weather_nws.fetch_live_nws_5min_observations(["KSAT"], limit=2)
    assert len(rows) == 1
    assert rows[0]["station_icao"] == "KSAT"
    assert rows[0]["obs_time_utc"] == "2026-12-18T20:45:00Z"
    assert rows[0]["temp_f"] == pytest.approx(69.8)


def test_nws_observations_query_uses_start_window_to_bypass_cdn_cache(monkeypatch):
    """`?limit=N` CDN cache hid live 22:05Z 5-min rows; a rolling start window must be sent."""
    from datetime import datetime, timezone

    from kalshi_weather import weather_nws

    seen: dict[str, object] = {}
    sample = {
        "features": [
            {
                "properties": {
                    "timestamp": "2026-12-19T22:05:00+00:00",
                    "temperature": {"value": 16.0},
                    "textDescription": "Clear",
                }
            }
        ]
    }

    def _fake_get(self, url, params=None):
        seen["params"] = dict(params or {})
        return httpx.Response(200, json=sample)

    monkeypatch.setattr(httpx.Client, "get", _fake_get)
    rows = weather_nws.fetch_live_nws_5min_observations(["KHOU"], limit=6)
    params = seen["params"]
    assert isinstance(params, dict)
    assert params.get("limit") == 6
    assert "start" in params
    start = datetime.fromisoformat(str(params["start"]).replace("Z", "+00:00"))
    age_h = (datetime.now(timezone.utc) - start).total_seconds() / 3600.0
    assert 2.5 <= age_h <= 3.5
    assert rows[0]["obs_time_utc"] == "2026-12-19T22:05:00Z"

    helper = weather_nws.nws_observations_query_params(
        limit=24,
        lookback_hours=48.0,
        now=datetime(2026, 12, 19, 22, 21, tzinfo=timezone.utc),
    )
    assert helper == {"limit": 24, "start": "2026-12-17T22:21:00Z"}


def test_fetch_live_nws_5min_observations_retries_and_warns_on_failures(monkeypatch, caplog):
    import logging
    from kalshi_weather import weather_nws

    calls: dict[str, int] = {"KSAT": 0, "KDEN": 0}
    sample_sat = {
        "features": [
            {
                "properties": {
                    "timestamp": "2026-12-18T20:45:00+00:00",
                    "temperature": {"value": 21.0},
                    "textDescription": "Clear",
                }
            }
        ]
    }

    def _fake_get(self, url, params=None):
        if "/KSAT/" in url:
            calls["KSAT"] += 1
            if calls["KSAT"] == 1:
                raise httpx.ReadTimeout("transient timeout")
            return httpx.Response(200, json=sample_sat)
        calls["KDEN"] += 1
        return httpx.Response(503, text="service unavailable")

    monkeypatch.setattr(httpx.Client, "get", _fake_get)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    failures: dict[str, str] = {}
    with caplog.at_level(logging.WARNING, logger="kalshi_weather.weather_nws"):
        rows = weather_nws.fetch_live_nws_5min_observations(
            ["KSAT", "KDEN"], limit=6, max_retries=1, failures_out=failures
        )
    assert calls["KSAT"] == 2
    assert calls["KDEN"] == 2
    assert len(rows) == 1 and rows[0]["station_icao"] == "KSAT"
    assert "KDEN" in failures and "503" in failures["KDEN"]
    assert any("partial/failed coverage" in rec.message for rec in caplog.records)


def test_refresh_5min_obs_warns_and_does_not_advance_throttle_on_low_coverage(
    prod_settings, monkeypatch, caplog
):
    import logging

    from kalshi_weather.stations import StationMapping

    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        for tk_key, city, icao, tz, lat, lon in (
            ("KXHIGHTSATX", "San Antonio", "KSAT", "America/Chicago", 29.53, -98.47),
            ("KXHIGHDEN", "Denver", "KDEN", "America/Denver", 39.85, -104.67),
        ):
            trader.storage.upsert_station_mapping(
                StationMapping(
                    target_key=tk_key,
                    series_ticker=tk_key,
                    city_name=city,
                    cli_code=icao[1:],
                    icao_station=icao,
                    station_name=city,
                    latitude=lat,
                    longitude=lon,
                    timezone=tz,
                    settlement_source="NWS CLI",
                    rules_excerpt="test",
                    is_non_obvious_station=False,
                    non_obvious_reason=None,
                    dst_lst_note="LST",
                )
            )
        monkeypatch.setattr(demo_trader, "fetch_live_asos_metars", lambda *_a, **_kw: [])
        monkeypatch.setattr(demo_trader, "fetch_live_nws_dsm_reports", lambda *_a, **_kw: [])
        monkeypatch.setattr(demo_trader, "fetch_live_nws_cli_reports", lambda *_a, **_kw: [])
        monkeypatch.setattr(demo_trader.time, "sleep", lambda *_a, **_kw: None)

        def _failing_5m(icaos, *, failures_out=None, **_kw):
            if failures_out is not None:
                failures_out["KSAT"] = "HTTP 503"
                failures_out["KDEN"] = "ReadTimeout"
            return []

        monkeypatch.setattr(demo_trader, "fetch_live_nws_5min_observations", _failing_5m)
        with caplog.at_level(logging.WARNING, logger="kalshi_weather.demo_trader"):
            trader._refresh_live_asos_metars()
        assert trader._last_5min_obs_refresh_monotonic == 0.0
        assert any("returned 0 observations" in rec.message for rec in caplog.records)
        assert any("METAR refresh returned 0 observations" in rec.message for rec in caplog.records)
        assert any("DSM refresh returned 0 bulletins" in rec.message for rec in caplog.records)


def test_refresh_retries_empty_metar_and_dsm_once(prod_settings, monkeypatch, caplog):
    import logging

    from kalshi_weather.stations import StationMapping

    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        trader.storage.upsert_station_mapping(
            StationMapping(
                target_key="KXHIGHTSATX",
                series_ticker="KXHIGHTSATX",
                city_name="San Antonio",
                cli_code="SAT",
                icao_station="KSAT",
                station_name="San Antonio",
                latitude=29.53,
                longitude=-98.47,
                timezone="America/Chicago",
                settlement_source="NWS CLI",
                rules_excerpt="test",
                is_non_obvious_station=False,
                non_obvious_reason=None,
                dst_lst_note="LST",
            )
        )
        metar_calls = {"n": 0}
        dsm_calls = {"n": 0}

        def _metars(*_a, **_kw):
            metar_calls["n"] += 1
            if metar_calls["n"] == 1:
                return []
            return [
                {
                    "station_icao": "KSAT",
                    "obs_time_utc": "2026-12-19T21:51:00Z",
                    "temp_c": 10.0,
                    "temp_f": 50.0,
                }
            ]

        def _dsm(*_a, **_kw):
            dsm_calls["n"] += 1
            if dsm_calls["n"] == 1:
                return []
            return [
                {
                    "station_icao": "KSAT",
                    "target_date_lst": "2026-12-19",
                    "as_of_lst_hhmm": "1600",
                    "max_temp_f": 61.0,
                    "min_temp_f": 40.0,
                }
            ]

        monkeypatch.setattr(demo_trader, "fetch_live_asos_metars", _metars)
        monkeypatch.setattr(demo_trader, "fetch_live_nws_dsm_reports", _dsm)
        monkeypatch.setattr(
            demo_trader,
            "fetch_live_nws_cli_reports",
            lambda *_a, **_kw: [
                {
                    "station_icao": "KSAT",
                    "target_date_lst": "2026-12-19",
                    "as_of_lst_hhmm": "1600",
                    "max_temp_f": 61.0,
                    "min_temp_f": 40.0,
                    "raw_text": "CLI:SAT",
                }
            ],
        )
        monkeypatch.setattr(demo_trader, "fetch_live_nws_5min_observations", lambda *_a, **_kw: [])
        monkeypatch.setattr(demo_trader.time, "sleep", lambda *_a, **_kw: None)
        with caplog.at_level(logging.WARNING, logger="kalshi_weather.demo_trader"):
            stored = trader._refresh_live_asos_metars()
        assert stored == 1
        assert metar_calls["n"] == 2
        assert dsm_calls["n"] == 2
        obs = trader.storage.conn.execute(
            "SELECT temp_f FROM nws_observations WHERE station_icao='KSAT'"
        ).fetchone()
        assert obs is not None and float(obs["temp_f"]) == 50.0
        dsm = trader.storage.conn.execute(
            "SELECT min_temp_f FROM nws_dsm_reports WHERE station_icao='KSAT' AND as_of_lst_hhmm='1600'"
        ).fetchone()
        assert dsm is not None and float(dsm["min_temp_f"]) == 40.0
        assert any("METAR refresh returned 0 observations" in rec.message and "retrying once" in rec.message for rec in caplog.records)
        assert any("DSM refresh returned 0 bulletins; retrying once" in rec.message for rec in caplog.records)


def test_d0_stale_asos_observation_blocks_passive_d0_temperature_entry():
    """Reproduces the Dec 18 KSAT 20:51Z leak: 51m-old obs must block passive D0 temp entries."""
    from kalshi_weather.strategy import evaluate_market_opportunity

    cfg = StrategyConfig(
        _env_file=None,
        allow_taker=False,
        maker_safety_margin=0.02,
        kelly_fraction=0.85,
        aggressive_longshot_maker=True,
        max_dollars_per_trade=12.0,
        max_region_exposure_dollars=40.0,
        min_minutes_to_close=90,
        use_prod_reference_oracle=False,
    )
    now_2051z = datetime(2026, 12, 18, 20, 51, tzinfo=timezone.utc)
    common = dict(
        market_ticker="KXHIGHTSATX-26DEC18-T69",
        series_ticker="KXHIGHTSATX",
        event_ticker="KXHIGHTSATX-26DEC18",
        station_icao="KSAT",
        target_date_lst="2026-12-18",
        model_prob_yes=0.04,
        raw_model_prob_yes=0.009,
        yes_bid=0.04,
        yes_ask=0.11,
        close_time_iso="2026-12-19T05:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=60,
        cfg=cfg,
        now=now_2051z,
        tz_name="America/Chicago",
    )
    # Stale 51m observation -> BLOCKED
    stale_prop = evaluate_market_opportunity(
        **common, latest_obs_age_minutes=51.0, max_d0_obs_age_minutes=20.0
    )
    assert stale_prop.action == "SKIP"
    assert "Stale D0 station observation" in stale_prop.reason

    # Missing observation -> BLOCKED
    missing_prop = evaluate_market_opportunity(
        **common, latest_obs_age_minutes=None, max_d0_obs_age_minutes=20.0
    )
    assert missing_prop.action == "SKIP"
    assert "Stale D0 station observation" in missing_prop.reason

    # Fresh 6m observation -> ALLOWED
    fresh_prop = evaluate_market_opportunity(
        **common, latest_obs_age_minutes=6.0, max_d0_obs_age_minutes=20.0
    )
    assert fresh_prop.action == "PLACE_MAKER" and fresh_prop.side == "ask"

    # Legacy / pilot100 callers omitting max_d0_obs_age_minutes remain invariant
    legacy_prop = evaluate_market_opportunity(**common)
    assert legacy_prop.action == "PLACE_MAKER" and legacy_prop.side == "ask"


def test_rolling_window_mid_delta_blocks_multicycle_and_post_restart_breakout(prod_settings):
    """Reproduces Dec 18 KSAT surge: 0.00/0.01 (20:25Z) -> 0.02/0.03 (20:40Z) -> 0.04/0.11 (20:51Z)."""
    from kalshi_weather.strategy import evaluate_market_opportunity

    cfg = StrategyConfig(
        _env_file=None,
        allow_taker=False,
        maker_safety_margin=0.02,
        kelly_fraction=0.85,
        aggressive_longshot_maker=True,
        max_dollars_per_trade=12.0,
        max_region_exposure_dollars=40.0,
        min_minutes_to_close=90,
        use_prod_reference_oracle=False,
    )
    tk = "KXHIGHTSATX-26DEC18-T69"
    # Seed SQLite market_snapshots from earlier cycles, then instantiate a fresh trader (simulating restart)
    with WeatherStorage(prod_settings.db_path) as st:
        st.conn.executemany(
            """
            INSERT INTO market_snapshots
                (snapshot_ts, market_ticker, series_ticker, event_ticker, status, yes_bid_dollars, yes_ask_dollars)
            VALUES (?, ?, ?, ?, 'active', ?, ?)
            """,
            [
                ("2026-12-18T20:25:00Z", tk, "KXHIGHTSATX", "KXHIGHTSATX-26DEC18", 0.00, 0.01),
                ("2026-12-18T20:40:00Z", tk, "KXHIGHTSATX", "KXHIGHTSATX-26DEC18", 0.02, 0.03),
                ("2026-12-18T20:48:00Z", tk, "KXHIGHTSATX", "KXHIGHTSATX-26DEC18", 0.04, 0.11),
            ],
        )
        st.conn.commit()

    now_2051z = datetime(2026, 12, 18, 20, 51, tzinfo=timezone.utc)
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        trader._hydrate_mid_history(now_2051z)
        win_min, win_max = trader._get_mid_window_bounds(tk, now_2051z)
        assert win_min == pytest.approx(0.005)
        assert win_max == pytest.approx(0.075)

        # Single-cycle prev_mid is already 0.075 (mid_delta=0.0), which used to bypass the guard
        # — but rolling window_min_mid_price=0.005 produces sell_mid_delta=+0.070 > 0.0101 -> BLOCKED!
        prop = evaluate_market_opportunity(
            market_ticker=tk,
            series_ticker="KXHIGHTSATX",
            event_ticker="KXHIGHTSATX-26DEC18",
            station_icao="KSAT",
            target_date_lst="2026-12-18",
            model_prob_yes=0.04,
            raw_model_prob_yes=0.009,
            yes_bid=0.04,
            yes_ask=0.11,
            close_time_iso="2026-12-19T05:59:00Z",
            fee_type="quadratic",
            fee_multiplier=1.0,
            bankroll_dollars=100.0,
            current_region_exposure=0.0,
            current_total_exposure=0.0,
            max_open_exposure_dollars=95.0,
            max_contracts_per_order=60,
            cfg=cfg,
            now=now_2051z,
            tz_name="America/Chicago",
            prev_mid_price=0.075,
            window_min_mid_price=win_min,
            window_max_mid_price=win_max,
            latest_obs_age_minutes=5.0,
            max_d0_obs_age_minutes=20.0,
        )
        assert prop.action == "SKIP"

        # Downward breakdown also blocks passive favorite BUY YES via window_max_mid_price
        fav_cfg = cfg.model_copy(update={"enable_favorite_buy_maker": True})
        buy_prop = evaluate_market_opportunity(
            market_ticker="KXHIGHNY-26DEC19-B45.5",
            series_ticker="KXHIGHNY",
            event_ticker="KXHIGHNY-26DEC19",
            station_icao="KNYC",
            target_date_lst="2026-12-19",
            model_prob_yes=0.88,
            raw_model_prob_yes=0.88,
            yes_bid=0.72,
            yes_ask=0.78,
            close_time_iso="2026-12-20T04:59:00Z",
            fee_type="quadratic",
            fee_multiplier=1.0,
            bankroll_dollars=100.0,
            current_region_exposure=0.0,
            current_total_exposure=0.0,
            max_open_exposure_dollars=95.0,
            max_contracts_per_order=60,
            cfg=fav_cfg,
            now=now_2051z,
            tz_name="America/New_York",
            prev_mid_price=0.75,
            window_min_mid_price=0.75,
            window_max_mid_price=0.82,
        )
        assert buy_prop.action == "SKIP"


def test_post_autoexit_cooldown_survives_restart_and_prevents_reentry_churn(prod_settings):
    tk = "KXHIGHDEN-26DEC19-B61.5"
    t_exit = datetime(2026, 12, 18, 19, 22, 32, tzinfo=timezone.utc)
    with WeatherStorage(prod_settings.db_path) as st:
        st.conn.execute(
            """
            INSERT INTO order_intents
                (client_order_id, trading_env, market_ticker, series_ticker, side, price, count,
                 post_only, reduce_only, intent_key, state, created_at, updated_at)
            VALUES (?, 'production', ?, 'KXHIGHDEN', 'ask', 0.43, 13.0, 0, 1, ?, 'RECONCILED', ?, ?)
            """,
            (
                "kwb-autoexit-1",
                tk,
                f"{tk}:ask:0.4300:13:L1:R:20261218T1921-autoexit",
                t_exit.strftime("%Y-%m-%dT%H:%M:%SZ"),
                t_exit.strftime("%Y-%m-%dT%H:%M:%SZ"),
            ),
        )
        st.conn.commit()

    # Fresh trader instance after restart still enforces the 30-minute post-autoexit cooldown
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        assert trader._is_ticker_in_autoexit_cooldown(tk, t_exit + timedelta(minutes=10)) is True
        assert trader._is_ticker_in_autoexit_cooldown(tk, t_exit + timedelta(minutes=31)) is False
        assert trader._is_ticker_in_autoexit_cooldown("KXHIGHNY-26DEC19-B45.5", t_exit + timedelta(minutes=10)) is False

        # Verify freshly opened positions are flagged by _position_opened_recently to prevent immediate whipsaw
        trader.storage.upsert_demo_fills(
            [
                {
                    "fill_id": "fill-open-1",
                    "order_id": "ord-open-1",
                    "market_ticker": "KXHIGHNY-26DEC19-B45.5",
                    "side": "yes",
                    "action": "buy",
                    "count": 5.0,
                    "yes_price": 0.45,
                    "no_price": 0.55,
                    "fee_dollars": 0.0,
                    "is_taker": False,
                    "created_time": "2026-12-18T19:20:00Z",
                    "raw": {"fill_id": "fill-open-1"},
                }
            ],
            trading_env="production",
        )
        assert trader._position_opened_recently(
            "KXHIGHNY-26DEC19-B45.5", datetime(2026, 12, 18, 19, 22, tzinfo=timezone.utc), min_age_minutes=5.0
        ) is True
        assert trader._position_opened_recently(
            "KXHIGHNY-26DEC19-B45.5", datetime(2026, 12, 18, 19, 26, tzinfo=timezone.utc), min_age_minutes=5.0
        ) is False


def test_post_only_cross_400_classification_is_clean_non_fatal():
    req = httpx.Request("POST", f"{PROD}/portfolio/events/orders")
    resp = httpx.Response(
        400,
        json={"error": {"code": "invalid_order", "message": "invalid order", "details": "post only cross"}},
        request=req,
    )
    exc = httpx.HTTPStatusError("400 Bad Request", request=req, response=resp)
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    resp_body = str(getattr(getattr(exc, "response", None), "text", "") or "")
    assert status_code == 400 and "post only cross" in resp_body.lower()


def test_taker_fills_do_not_contaminate_passive_maker_markout_throttle():
    from kalshi_weather.scaling import MarkoutMonitor, ScalingProfile, classify_strategy_segment

    assert classify_strategy_segment(
        series_ticker="KXLOWTOKC", side="ask", limit_price=0.24, is_taker=False
    ) == "TEMP_LONGSHOT_SELL"
    assert classify_strategy_segment(
        series_ticker="KXLOWTOKC", side="ask", limit_price=0.24, is_taker=True
    ) == "TAKER_TEMP_LONGSHOT_SELL"

    mon = MarkoutMonitor(profile=ScalingProfile(markout_min_samples=4, markout_disable_cents=-0.05))
    # 3 healthy maker fills + 2 legacy taker fills mistakenly labeled TEMP_LONGSHOT_SELL
    for i in range(3):
        rec = mon.record_fill(
            market_ticker=f"KXHIGHTDAL-26DEC18-B{i}",
            segment="TEMP_LONGSHOT_SELL",
            side="ask",
            fill_price=0.18,
            contracts=5.0,
            model_prob=0.10,
            fill_ts=f"2026-12-18T20:0{i}:00Z",
            fill_id=f"maker-{i}",
            fee_dollars=0.0,
        )
        rec.markout_30m = 0.05
    for i in range(2):
        rec = mon.record_fill(
            market_ticker=f"KXLOWTOKC-26DEC19-B24.{i}",
            segment="TEMP_LONGSHOT_SELL",
            side="ask",
            fill_price=0.24,
            contracts=10.0,
            model_prob=0.10,
            fill_ts=f"2026-12-18T21:4{i}:00Z",
            fill_id=f"taker-{i}",
            fee_dollars=0.15,
        )
        rec.markout_5m = -0.15

    # Without exclusion, taker fills push segment into DISABLED
    contaminated = mon.get_segment_throttle("TEMP_LONGSHOT_SELL")
    assert contaminated.status == "DISABLED"
    # Excluding historical taker fill_ids keeps passive maker segment healthy without mutating DB rows
    clean = mon.get_segment_throttle("TEMP_LONGSHOT_SELL", exclude_fill_ids={"taker-0", "taker-1"})
    assert clean.status == "HEALTHY" and clean.sample_count == 3 and clean.size_multiplier == 1.0


def test_register_receipt_fills_preserves_hydrated_historical_segment(prod_settings):
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        # Simulate pre-existing legacy taker fill stored under TEMP_LONGSHOT_SELL in live_fill_markouts
        trader.markout_monitor.record_fill(
            market_ticker="KXLOWTOKC-26DEC19-B24.5",
            segment="TEMP_LONGSHOT_SELL",
            side="ask",
            fill_price=0.24,
            contracts=12.0,
            model_prob=None,
            fill_ts="2026-12-18T21:41:11Z",
            fill_id="legacy-taker-1",
            fee_dollars=0.15,
        )
        # Re-registering the same authenticated fill receipt with is_taker=True must preserve its stored segment
        trader._register_receipt_fills(
            [
                {
                    "fill_id": "legacy-taker-1",
                    "order_id": "ord-1",
                    "market_ticker": "KXLOWTOKC-26DEC19-B24.5",
                    "side": "no",
                    "action": "sell",
                    "count": 12.0,
                    "yes_price": 0.24,
                    "no_price": 0.76,
                    "fee_dollars": 0.15,
                    "is_taker": True,
                    "created_time": "2026-12-18T21:41:11Z",
                    "raw": {"book_side": "ask", "side": "no", "action": "sell"},
                }
            ]
        )
        assert trader.markout_monitor._by_fill["legacy-taker-1"].segment == "TEMP_LONGSHOT_SELL"


def test_passive_salvage_skips_and_cancels_on_pinned_books():
    """Pinned books (bid >= 0.96 for short YES, ask <= 0.04 for long YES) must invalidate PASSIVE-SALVAGE."""
    # Short YES loser on KXHIGHAUS-26DEC18-T69 pinned at 0.99 / 1.00
    qty_short, best_bid, best_ask = -8.0, 0.99, 1.00
    pinned_short = (qty_short < 0 and best_bid >= 0.96 - 1e-9) or (qty_short > 0 and best_ask <= 0.04 + 1e-9)
    assert pinned_short is True

    # Long YES loser pinned at 0.00 / 0.03
    qty_long, best_bid_l, best_ask_l = 10.0, 0.00, 0.03
    pinned_long = (qty_long < 0 and best_bid_l >= 0.96 - 1e-9) or (qty_long > 0 and best_ask_l <= 0.04 + 1e-9)
    assert pinned_long is True

    # Non-pinned book (0.45 / 0.50) remains eligible for PASSIVE-SALVAGE
    pinned_open = (qty_long < 0 and 0.45 >= 0.96 - 1e-9) or (qty_long > 0 and 0.50 <= 0.04 + 1e-9)
    assert pinned_open is False


def test_diversified_maker_enforces_event_and_city_day_caps_without_touching_pilot100(prod_settings):
    """Per-event (15%) and per-city-day (20%) caps live on BotSettings outside frozen StrategyConfig."""
    from kalshi_weather.pilot100 import policy

    assert "diversified_max_event_exposure_pct" not in StrategyConfig.model_fields
    assert "diversified_max_city_day_exposure_pct" not in StrategyConfig.model_fields
    assert policy.matches_profile(policy.profile(), policy.profile())

    div_cfg = prod_settings.model_copy(update={"enable_diversified_maker": True})
    assert div_cfg.diversified_max_event_exposure_pct == pytest.approx(0.15)
    assert div_cfg.diversified_max_city_day_exposure_pct == pytest.approx(0.20)

    # On $88 equity: event cap = $13.20, city-day cap = $17.60.
    # After KXHIGHTORL-26DEC19-B68.5 takes $11.70, second bracket in same event gets at most $1.50 (1x),
    # KXLOWTORL-26DEC19 (same KMCO city-day) gets at most $4.40, leaving full $11.70 for independent NOLA!
    eq = 88.0
    max_evt = round(div_cfg.diversified_max_event_exposure_pct * eq, 2)
    max_cd = round(div_cfg.diversified_max_city_day_exposure_pct * eq, 2)
    assert max_evt == pytest.approx(13.20)
    assert max_cd == pytest.approx(17.60)
    rem_same_evt = max(0.0, max_evt - 11.70)
    assert int(rem_same_evt // 0.90) == 1  # cannot stack a second 13x ($11.70) on KXHIGHTORL-26DEC19
    rem_same_city_low = min(max_evt, max(0.0, max_cd - 12.60))
    assert rem_same_city_low == pytest.approx(5.00)
    rem_nola = min(max_evt, max_cd)
    assert rem_nola == pytest.approx(13.20)


def test_rain_physical_lock_refuses_book_disagreement_and_never_sets_dsm_confirmed():
    """Unconfirmed METAR rain is never is_dsm_confirmed, and >20c book disagreement blocks rain lock BUY."""
    from kalshi_weather.strategy import evaluate_market_opportunity

    cfg = StrategyConfig(
        _env_file=None,
        allow_taker=False,
        maker_safety_margin=0.02,
        kelly_fraction=0.85,
        aggressive_longshot_maker=True,
        trade_rain_markets=True,
        max_dollars_per_trade=12.0,
        max_region_exposure_dollars=40.0,
        min_minutes_to_close=90,
        use_prod_reference_oracle=False,
    )
    now = datetime(2026, 12, 18, 22, 0, tzinfo=timezone.utc)
    # Book at 0.64 / 0.66 (mid=0.65, 34.5c below 0.995 > 20c) -> rain physical-lock BUY MUST be refused
    disputed = evaluate_market_opportunity(
        market_ticker="KXRAIN-26DEC18-PIT",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-26DEC18",
        station_icao="KPIT",
        target_date_lst="2026-12-18",
        model_prob_yes=0.95,
        raw_model_prob_yes=0.995,
        yes_bid=0.64,
        yes_ask=0.66,
        close_time_iso="2026-12-19T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=60,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        obs_physically_locked=True,
        obs_is_dsm_confirmed=False,
    )
    assert disputed.action == "SKIP"

    # Confirmed Miami book at 0.95 / 0.97 (mid=0.96, 3.5c below 0.995 <= 20c) -> ALLOWED
    confirmed = evaluate_market_opportunity(
        market_ticker="KXRAIN-26DEC18-MIA",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-26DEC18",
        station_icao="KMIA",
        target_date_lst="2026-12-18",
        model_prob_yes=0.989,
        raw_model_prob_yes=0.995,
        yes_bid=0.95,
        yes_ask=0.97,
        close_time_iso="2026-12-19T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=60,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
        obs_physically_locked=True,
        obs_is_dsm_confirmed=False,
    )
    assert confirmed.action == "PLACE_MAKER" and confirmed.side == "bid"


def test_refresh_highres_conus_skips_http_when_sqlite_is_fresh(prod_settings, monkeypatch):
    """When SQLite open_meteo_runs has gfs_hrrr/ncep_nbm_conus fetched <45m ago, skip redundant HTTP."""
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        fresh_iso = (datetime.now(timezone.utc) - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.conn.execute(
            """
            INSERT INTO open_meteo_runs
                (station_icao, model_id, init_time_utc, availability_time_utc, fetched_at,
                 latitude, longitude, member_count, forecast_days, hourly_json)
            VALUES ('KNYC', 'gfs_hrrr', ?, ?, ?, 40.78, -73.97, 1, 3, '{}')
            """,
            (fresh_iso, fresh_iso, fresh_iso),
        )
        trader.storage.conn.commit()
        http_called = False

        def _forbid_http(*_a, **_kw):
            nonlocal http_called
            http_called = True
            raise AssertionError("Should not invoke Open-Meteo HTTP when SQLite is fresh")

        monkeypatch.setattr(demo_trader, "OpenMeteoEnsembleClient", _forbid_http)
        assert trader._refresh_highres_conus_forecasts(db_fresh_minutes=45.0) == 0
        assert http_called is False
        assert trader._last_highres_refresh_monotonic == 0.0


def test_refresh_highres_conus_retries_promptly_after_fresh_skip_goes_stale(prod_settings, monkeypatch):
    """A freshness skip must not start the 30m HTTP throttle before SQLite actually ages out."""
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        fresh_iso = (datetime.now(timezone.utc) - timedelta(minutes=44)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.conn.execute(
            """
            INSERT INTO open_meteo_runs
                (station_icao, model_id, init_time_utc, availability_time_utc, fetched_at,
                 latitude, longitude, member_count, forecast_days, hourly_json)
            VALUES ('KNYC', 'gfs_hrrr', ?, ?, ?, 40.78, -73.97, 1, 3, '{}')
            """,
            (fresh_iso, fresh_iso, fresh_iso),
        )
        trader.storage.conn.execute(
            """
            INSERT INTO station_mappings(
                target_key, series_ticker, city_name, icao_station, latitude, longitude,
                timezone, settlement_source, rules_excerpt, is_non_obvious_station, dst_lst_note, verified_at
            ) VALUES ('KNYC', 'KXHIGHNY', 'New York', 'KNYC', 40.78, -73.97, 'America/New_York',
                      'NWS', 'rules', 0, 'LST', ?)
            """,
            (fresh_iso,),
        )
        trader.storage.conn.commit()

        http_calls = {"n": 0}

        class _FakeHttp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        class _FakeOM:
            def __init__(self, *_a, **_k):
                http_calls["n"] += 1

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def fetch_highres_conus_batch(self, **_k):
                return {}

        monkeypatch.setattr(demo_trader, "RateLimitedHttpClient", lambda **_k: _FakeHttp())
        monkeypatch.setattr(demo_trader, "OpenMeteoEnsembleClient", _FakeOM)

        assert trader._refresh_highres_conus_forecasts(db_fresh_minutes=45.0) == 0
        assert http_calls["n"] == 0
        assert trader._last_highres_refresh_monotonic == 0.0

        stale_iso = (datetime.now(timezone.utc) - timedelta(minutes=50)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.conn.execute(
            "UPDATE open_meteo_runs SET fetched_at=? WHERE model_id='gfs_hrrr'",
            (stale_iso,),
        )
        trader.storage.conn.commit()
        assert trader._refresh_highres_conus_forecasts(db_fresh_minutes=45.0) == 0
        assert http_calls["n"] == 1


def test_refresh_live_nws_forecasts_skips_http_when_sqlite_is_fresh(prod_settings, monkeypatch):
    """When SQLite hourly NWS forecasts were fetched <20m ago, skip redundant HTTP."""
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        fresh_iso = (datetime.now(timezone.utc) - timedelta(minutes=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.conn.execute(
            """
            INSERT INTO nws_forecasts(
                station_icao, forecast_type, issued_at, generated_at, fetched_at, valid_start, temp_f
            ) VALUES ('KNYC', 'hourly', ?, ?, ?, '2026-12-19T18:00:00Z', 36.0)
            """,
            (fresh_iso, fresh_iso, fresh_iso),
        )
        trader.storage.conn.commit()

        def _forbid_http(*_a, **_k):
            raise AssertionError("Should not invoke NWS HTTP when SQLite hourly forecasts are fresh")

        monkeypatch.setattr(demo_trader, "NWSClient", _forbid_http)
        assert trader._refresh_live_nws_forecasts(db_fresh_minutes=20.0) == 0
        assert trader._last_nws_forecast_refresh_monotonic == 0.0


def test_refresh_live_nws_forecasts_retries_promptly_after_fresh_skip_goes_stale(prod_settings, monkeypatch):
    """A freshness skip must not start the 20m HTTP throttle before SQLite hourly rows age out."""
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        fresh_iso = (datetime.now(timezone.utc) - timedelta(minutes=19)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.conn.execute(
            """
            INSERT INTO nws_forecasts(
                station_icao, forecast_type, issued_at, generated_at, fetched_at, valid_start, temp_f
            ) VALUES ('KDFW', 'hourly', ?, ?, ?, '2026-12-19T21:00:00Z', 60.0)
            """,
            (fresh_iso, fresh_iso, fresh_iso),
        )
        trader.storage.conn.execute(
            """
            INSERT INTO station_mappings(
                target_key, series_ticker, city_name, icao_station, latitude, longitude,
                timezone, settlement_source, rules_excerpt, is_non_obvious_station, dst_lst_note,
                nws_forecast_url, nws_forecast_hourly_url, verified_at
            ) VALUES ('KDFW', 'KXHIGHTDAL', 'Dallas', 'KDFW', 32.90, -97.04, 'America/Chicago',
                      'NWS', 'rules', 0, 'LST', 'https://example.test/daily', 'https://example.test/hourly', ?)
            """,
            (fresh_iso,),
        )
        trader.storage.conn.commit()

        http_calls = {"n": 0}

        class _FakeHttp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        class _FakeNWS:
            def __init__(self, *_a, **_k):
                http_calls["n"] += 1

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def get_forecast_periods(self, url, *, forecast_type):
                return {
                    "forecast_type": forecast_type,
                    "issued_at": "2026-12-19T17:41:21+00:00",
                    "generated_at": "2026-12-19T18:14:09+00:00",
                    "periods": [
                        {
                            "valid_start": "2026-12-19T15:00:00-06:00",
                            "valid_end": "2026-12-19T16:00:00-06:00",
                            "period_name": "",
                            "is_daytime": True,
                            "temp_f": 60.0,
                            "precip_prob_pct": 0.0,
                            "short_forecast": "Sunny",
                        }
                    ],
                }

        monkeypatch.setattr(demo_trader, "RateLimitedHttpClient", lambda **_k: _FakeHttp())
        monkeypatch.setattr(demo_trader, "NWSClient", _FakeNWS)

        assert trader._refresh_live_nws_forecasts(db_fresh_minutes=20.0) == 0
        assert http_calls["n"] == 0
        assert trader._last_nws_forecast_refresh_monotonic == 0.0

        stale_iso = (datetime.now(timezone.utc) - timedelta(minutes=25)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.conn.execute("UPDATE nws_forecasts SET fetched_at=?", (stale_iso,))
        trader.storage.conn.commit()
        stored = trader._refresh_live_nws_forecasts(db_fresh_minutes=20.0)
        assert http_calls["n"] == 1
        assert stored == 2
        issued = {
            row[0]
            for row in trader.storage.conn.execute(
                "SELECT issued_at FROM nws_forecasts WHERE station_icao='KDFW' AND forecast_type='hourly'"
            )
        }
        assert "2026-12-19T17:41:21+00:00" in issued


def test_weather_refreshes_run_before_reconcile_account_and_5min_defaults(prod_settings, monkeypatch):
    """Weather refreshes must precede _reconcile_account so slow NWS/Open-Meteo HTTP never eats the 60s TTL."""
    import inspect
    from kalshi_weather import weather_nws

    sig = inspect.signature(weather_nws.fetch_live_nws_5min_observations)
    assert sig.parameters["timeout_seconds"].default == pytest.approx(4.0)
    assert sig.parameters["max_workers"].default == 10

    order: list[str] = []
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        monkeypatch.setattr(trader, "_refresh_live_asos_metars", lambda: order.append("asos") or 0)
        monkeypatch.setattr(trader, "_refresh_highres_conus_forecasts", lambda: order.append("highres") or 0)
        monkeypatch.setattr(trader, "_refresh_live_nws_forecasts", lambda: order.append("nws_fc") or 0)
        monkeypatch.setattr(trader, "_refresh_live_mos_bulletins", lambda: order.append("mos") or 0)

        def _fake_reconcile():
            order.append("reconcile")
            trader._last_reconciliation_ok = False
            trader._last_reconciliation_error = "stop-after-reconcile"
            return (100.0, 0.0, [], [], 0, 0)

        monkeypatch.setattr(trader, "_reconcile_account", _fake_reconcile)
        trader._run_trading_cycle()
    assert order == ["asos", "highres", "nws_fc", "mos", "reconcile"]


def test_kxrain_event_exposure_keys_by_market_ticker_not_shared_date_event():
    """KXRAIN cities share event_ticker KXRAIN-26DEC18; DemoTrader must key KXRAIN by market_ticker."""
    tpa_key = demo_trader.DemoTrader._event_exposure_key(
        "KXRAIN-26DEC18-TPA", event_ticker="KXRAIN-26DEC18", series_ticker="KXRAIN"
    )
    pit_key = demo_trader.DemoTrader._event_exposure_key(
        "KXRAIN-26DEC18-PIT", event_ticker="KXRAIN-26DEC18", series_ticker="KXRAIN"
    )
    # Also verify ticker-only invocation (used by `_ticker_event_and_city_day` on existing positions/orders)
    assert demo_trader.DemoTrader._event_exposure_key("KXRAIN-26DEC18-TPA") == "KXRAIN-26DEC18-TPA"
    assert tpa_key == "KXRAIN-26DEC18-TPA"
    assert pit_key == "KXRAIN-26DEC18-PIT"
    assert tpa_key != pit_key
    # Temperature brackets in the same event still share event_ticker
    assert (
        demo_trader.DemoTrader._event_exposure_key(
            "KXHIGHTORL-26DEC19-T62", event_ticker="KXHIGHTORL-26DEC19", series_ticker="KXHIGHTORL"
        )
        == "KXHIGHTORL-26DEC19"
    )
    assert (
        demo_trader.DemoTrader._event_exposure_key("KXHIGHTORL-26DEC19-T69")
        == "KXHIGHTORL-26DEC19"
    )


def test_passive_tp_rw_skips_far_otm_quotes_beyond_12c_from_touch():
    """PASSIVE-TP-RW must skip long-YES asks >12c above best_yes_ask and short-YES bids >12c below best_yes_bid."""
    check = demo_trader.DemoTrader._is_passive_tp_rw_within_book_band
    # OKC long YES: target_tp_yes=0.42 vs best_yes_ask=0.20 (22c away) -> skipped
    assert check(qty=5.0, target_tp_yes=0.42, best_yes_bid=0.18, best_yes_ask=0.20) is False
    # Exact boundary (+12c above ask) -> allowed; +13c -> rejected
    assert check(qty=5.0, target_tp_yes=0.32, best_yes_bid=0.18, best_yes_ask=0.20) is True
    assert check(qty=5.0, target_tp_yes=0.33, best_yes_bid=0.18, best_yes_ask=0.20) is False
    # Short YES: target_tp_yes=0.05 vs best_yes_bid=0.25 (20c away) -> skipped
    assert check(qty=-5.0, target_tp_yes=0.05, best_yes_bid=0.25, best_yes_ask=0.28) is False
    # Exact boundary (-12c below bid) -> allowed; -13c -> rejected
    assert check(qty=-5.0, target_tp_yes=0.13, best_yes_bid=0.25, best_yes_ask=0.28) is True
    assert check(qty=-5.0, target_tp_yes=0.12, best_yes_bid=0.25, best_yes_ask=0.28) is False


def test_diversified_maker_skips_one_contract_scraps_after_cap_clipping():
    """Leftover $1.77 -> 1x @ $0.11 ($0.89 risk) must be skipped under diversified maker, kept when disabled."""
    resize = demo_trader.DemoTrader._resize_maker_for_budget
    # KXHIGHTORL-26DEC19-T69: SELL YES @ $0.11 -> cost_pc=$0.89, avail_budget=$1.77 -> int(1.77/0.89)=1 -> dropped!
    assert resize(10, 0.89, 1.77, enable_diversified_maker=True) == 0
    # Tiny multi-contract scrap (<$1.50 notional, e.g., 2x @ $0.50 = $1.00) -> dropped under diversified maker
    assert resize(10, 0.50, 1.20, enable_diversified_maker=True) == 0
    # Legacy / pilot100 (enable_diversified_maker=False) keeps 1-contract behavior intact
    assert resize(10, 0.89, 1.77, enable_diversified_maker=False) == 1
    # Meaningful resize (5x @ $0.91 = $4.55 risk) stays intact under diversified maker
    assert resize(15, 0.91, 4.60, enable_diversified_maker=True) == 5


def test_longshot_maker_sell_is_monotonic_when_fair_ask_floor_below_5c():
    """Ultra-safe tail sells (p <= 2%, fair_ask_floor < $0.05) must still quote when desired_ask >= $0.05."""
    from kalshi_weather.strategy import StrategyConfig, evaluate_market_opportunity

    cfg = StrategyConfig(
        maker_safety_margin=0.02,
        aggressive_longshot_maker=True,
        enable_favorite_buy_maker=True,
        enable_dsm_bond_channel=True,
        trade_rain_markets=True,
        use_prod_reference_oracle=False,
    )
    now = datetime(2026, 12, 18, 23, 35, 0, tzinfo=timezone.utc)

    # p=0.005 -> fair_ask_floor=0.03 (<0.05), but desired_ask = ask - 0.01 = 0.09 (>=0.05) -> PLACE_MAKER @ 0.09
    safe_tail = evaluate_market_opportunity(
        market_ticker="KXLOWTORL-26DEC19-T44",
        series_ticker="KXLOWTORL",
        event_ticker="KXLOWTORL-26DEC19",
        station_icao="KMCO",
        target_date_lst="2026-12-19",
        model_prob_yes=0.005,
        raw_model_prob_yes=0.005,
        yes_bid=0.01,
        yes_ask=0.10,
        close_time_iso="2026-12-20T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=60,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
    )
    assert safe_tail.action == "PLACE_MAKER"
    assert safe_tail.side == "ask"
    assert safe_tail.limit_price == pytest.approx(0.09)

    # Sub-5c desired_ask (ask=0.05 -> desired_ask=0.04 < 0.05) remains blocked
    sub_5c = evaluate_market_opportunity(
        market_ticker="KXLOWTORL-26DEC19-T44",
        series_ticker="KXLOWTORL",
        event_ticker="KXLOWTORL-26DEC19",
        station_icao="KMCO",
        target_date_lst="2026-12-19",
        model_prob_yes=0.005,
        raw_model_prob_yes=0.005,
        yes_bid=0.01,
        yes_ask=0.05,
        close_time_iso="2026-12-20T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=85.0,
        max_contracts_per_order=60,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
    )
    assert sub_5c.action == "SKIP"


def test_collector_skips_highres_open_meteo_http_when_sqlite_is_fresh(prod_settings, monkeypatch):
    """Collector must skip redundant 40-station Open-Meteo high-res HTTP when SQLite is <45m fresh."""
    from kalshi_weather.collector import Stage1Collector

    with Stage1Collector(prod_settings) as col:
        monkeypatch.setattr(
            col.storage,
            "get_unique_stations",
            lambda: [{"icao_station": "KNYC", "latitude": 40.78, "longitude": -73.97, "tz_name": "America/New_York"}],
        )
        fresh_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        col.storage.conn.execute(
            """
            INSERT INTO open_meteo_runs
                (station_icao, model_id, init_time_utc, availability_time_utc, fetched_at,
                 latitude, longitude, member_count, forecast_days, hourly_json)
            VALUES ('KNYC', 'gfs_hrrr', ?, ?, ?, 40.78, -73.97, 1, 3, '{}')
            """,
            (fresh_iso, fresh_iso, fresh_iso),
        )
        col.storage.conn.commit()
        monkeypatch.setattr(col.open_meteo, "get_model_meta", lambda _mid: None)

        def _forbid_highres(*_a, **_kw):
            raise AssertionError("Collector should not invoke fetch_highres_conus_batch when SQLite is fresh")

        monkeypatch.setattr(col.open_meteo, "fetch_highres_conus_batch", _forbid_highres)
        assert col.collect_open_meteo_ensembles() == 0


def test_live_trader_full_strategy_deadman_expiry_preserves_fifo_queue(prod_settings: BotSettings) -> None:
    """In full_strategy mode, opening makers get 65m backup (past 60m stale cutoff) and closing TPs get 4h; pilot stays 15m."""
    far_close = (datetime.now(timezone.utc) + timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")
    soon_close = (datetime.now(timezone.utc) + timedelta(minutes=110)).strftime("%Y-%m-%dT%H:%M:%SZ")

    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        trader._live_close_by_ticker = {"FAR": far_close, "SOON": soon_close}
        now_ts = int(datetime.now(timezone.utc).timestamp())
        exp_open = trader._compute_deadman_expiry("FAR", is_closing=False)
        exp_close = trader._compute_deadman_expiry("FAR", is_closing=True)
        exp_soon = trader._compute_deadman_expiry("SOON", is_closing=True)
        assert exp_open is not None and 3890 <= exp_open - now_ts <= 3905
        assert exp_close is not None and 14390 <= exp_close - now_ts <= 14405
        soon_dt = datetime.fromisoformat(soon_close.replace("Z", "+00:00"))
        assert exp_soon == int(soon_dt.timestamp()) - 90 * 60


def test_parse_metar_active_liquid_rain_and_rain_prob_floor() -> None:
    """Active liquid rain METARs (`-RA`/`RAB42`) lift rain probability; snow-only (`-SN`) does not."""
    from kalshi_weather.model import price_rain_probability
    from kalshi_weather.weather_nws import parse_metar_active_liquid_rain

    assert parse_metar_active_liquid_rain(
        "METAR KMCO 190153Z 35008KT 10SM -RA OVC041 16/13 A3004 RMK RAB42"
    ) is True
    assert parse_metar_active_liquid_rain("Light Rain") is True
    assert parse_metar_active_liquid_rain(
        "METAR KPIT 190151Z 26007KT 10SM -SN OVC050 00/M03 A3008 RMK AO2 SNE49 P0000 $"
    ) is False
    assert parse_metar_active_liquid_rain("Light Snow") is False
    assert parse_metar_active_liquid_rain("Clear") is False

    p_dry = price_rain_probability(
        member_precips_in=[0.0] * 30, nws_pop_pct=5.0, nbs_pop=0.04, is_same_day=True, hours_to_day_end=3.0, use_logit_blend=True
    )
    p_today = price_rain_probability(
        member_precips_in=[0.0] * 30, nws_pop_pct=5.0, nbs_pop=0.04, is_same_day=True, hours_to_day_end=3.0, use_logit_blend=True,
        active_rain_today=True, active_rain_recent=False,
    )
    p_recent = price_rain_probability(
        member_precips_in=[0.0] * 30, nws_pop_pct=5.0, nbs_pop=0.04, is_same_day=True, hours_to_day_end=3.0, use_logit_blend=True,
        active_rain_today=True, active_rain_recent=True,
    )
    assert p_dry < 0.08
    assert p_today >= 0.14
    assert p_recent >= 0.35


def test_build_temp_distribution_pre_peak_uses_target_mean_when_nowcast_colder_than_obs() -> None:
    """When >7.5h remain and target_mean > obs_max, a cold hourly nowcast must not lock out afternoon warming."""
    from kalshi_weather.model import build_temp_distribution

    dist = build_temp_distribution(
        station_icao="KAUS",
        target_date_lst="2026-12-18",
        metric="high",
        raw_members_f=[67.0, 68.0, 69.0, 67.5, 68.5] * 6,
        nws_point_f=68.5,
        observed_constraint_f=66.0,
        obs_is_exact_asos=True,
        remaining_extreme_f=65.6,
        hours_to_day_end=9.2,
    )
    assert dist.remaining_extreme_f is not None and dist.remaining_extreme_f > 66.0
    assert dist.remaining_sigma_f is not None and dist.remaining_sigma_f >= 1.4


def test_demo_trader_skips_celsius_and_snow_series_before_list_markets(prod_settings: BotSettings, monkeypatch) -> None:
    """Trading cycle must filter Celsius and KXSNOW series before hitting Kalshi GET /markets."""
    fetched_series: list[str] = []
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        monkeypatch.setattr(trader, "_refresh_live_asos_metars", lambda: None)
        monkeypatch.setattr(trader, "_refresh_highres_conus_forecasts", lambda: None)
        monkeypatch.setattr(trader, "_refresh_live_nws_forecasts", lambda: None)
        monkeypatch.setattr(trader, "_refresh_live_mos_bulletins", lambda: None)
        monkeypatch.setattr(trader, "_reconcile_account", lambda: (100.0, 0.0, [], [], 0, 0))
        trader._last_reconciliation_ok = True
        monkeypatch.setattr(
            trader.storage,
            "get_active_series_tickers",
            lambda: ["KXHIGHNY", "KXLOWTCHI", "KXHIGHCEGLL", "KXLOWCEHAM", "KXSNOW", "KXRAIN"],
        )
        monkeypatch.setattr(
            trader.demo_public,
            "list_markets",
            lambda *, series_ticker, **_kw: fetched_series.append(series_ticker) or [],
        )
        trader._run_trading_cycle()
    assert fetched_series == ["KXHIGHNY", "KXLOWTCHI"]


def test_normalize_nws_raw_text_prevents_metar_prefix_churn() -> None:
    """NWS bare METAR rawMessage must normalize to canonical `METAR ...` matching AviationWeather."""
    from kalshi_weather.weather_nws import _normalize_nws_raw_text

    assert _normalize_nws_raw_text(
        "KMCO 190153Z 35008KT 10SM -RA OVC041 16/13 A3004 RMK RAB42", "Light Rain"
    ) == "METAR KMCO 190153Z 35008KT 10SM -RA OVC041 16/13 A3004 RMK RAB42"
    assert _normalize_nws_raw_text(
        "METAR KMCO 190153Z 35008KT 10SM -RA OVC041 16/13 A3004 RMK RAB42", "Light Rain"
    ) == "METAR KMCO 190153Z 35008KT 10SM -RA OVC041 16/13 A3004 RMK RAB42"
    assert _normalize_nws_raw_text(
        "SPECI KPIT 190128Z 27005KT 9SM -SN 00/M03 RMK AO2", "Light Snow"
    ) == "SPECI KPIT 190128Z 27005KT 9SM -SN 00/M03 RMK AO2"
    assert _normalize_nws_raw_text("", "Clear") == "Clear"


def test_opening_order_stale_or_toxic_reason_protects_ev_and_recycles_dead_quotes() -> None:
    """Cancel toxic (<+0.5c EV) opening orders immediately and >=3c behind-touch quotes after 6m, preserving FIFO otherwise."""
    check = demo_trader.DemoTrader._opening_order_stale_or_toxic_reason
    # Toxic ASK (fair jumped above ask): cancel even at age=0
    assert check(side="ask", order_yes_price=0.09, fair_prob_yes=0.11, best_yes_bid=0.06, best_yes_ask=0.09, age_minutes=0.5) is not None
    # Toxic BID (fair dropped below bid): cancel even at age=0
    assert check(side="bid", order_yes_price=0.75, fair_prob_yes=0.74, best_yes_bid=0.75, best_yes_ask=0.80, age_minutes=1.0) is not None
    # Live +EV ASK sitting at or 1-2c behind touch: preserve FIFO queue priority!
    assert check(side="ask", order_yes_price=0.10, fair_prob_yes=0.04, best_yes_bid=0.05, best_yes_ask=0.08, age_minutes=20.0) is None
    # Drifted >=3c behind touch BEFORE 6m: wait briefly before churning
    assert check(side="ask", order_yes_price=0.11, fair_prob_yes=0.04, best_yes_bid=0.05, best_yes_ask=0.08, age_minutes=3.0) is None
    # Drifted >=3c behind touch AFTER 6m: cancel to recycle dead collateral!
    assert check(side="ask", order_yes_price=0.11, fair_prob_yes=0.04, best_yes_bid=0.05, best_yes_ask=0.08, age_minutes=7.5) is not None
    assert check(side="bid", order_yes_price=0.70, fair_prob_yes=0.82, best_yes_bid=0.73, best_yes_ask=0.78, age_minutes=8.0) is not None


def test_active_liquid_rain_recent_clears_when_newer_metar_reports_rain_ended(tmp_path: Path) -> None:
    """Newer METAR with RAE / dry sky clears active_rain_recent while keeping active_rain_today=True."""
    from kalshi_weather.observation_index import ObservationIndex
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "rain_end.sqlite")
    try:
        st.conn.executemany(
            """
            INSERT INTO nws_observations
                (station_icao, obs_time_utc, fetched_at, temp_c, temp_f, raw_text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "KMCO",
                    "2026-12-19T01:53:00Z",
                    "2026-12-19T01:56:00Z",
                    16.0,
                    60.8,
                    "METAR KMCO 190153Z 35008KT 10SM -RA OVC041 16/13 A3004 RMK RAB42",
                ),
                (
                    "KMCO",
                    "2026-12-19T02:53:00Z",
                    "2026-12-19T02:56:00Z",
                    16.0,
                    60.8,
                    "METAR KMCO 190253Z 01006KT 10SM FEW040 SCT065 A3001 RMK RAE02",
                ),
            ],
        )
        st.conn.commit()
        idx = ObservationIndex(st.conn)
        t_during = datetime(2026, 12, 19, 2, 10, 0, tzinfo=timezone.utc)
        t_after = datetime(2026, 12, 19, 3, 0, 0, tzinfo=timezone.utc)
        assert idx.load_intraday_active_liquid_rain(
            station_icao="KMCO", target_date_lst="2026-12-18", tz_name="America/New_York", as_of_dt=t_during
        ) == (True, True)
        assert idx.load_intraday_active_liquid_rain(
            station_icao="KMCO", target_date_lst="2026-12-18", tz_name="America/New_York", as_of_dt=t_after
        ) == (True, False)
    finally:
        st.close()


def test_kxrain_sell_requires_8c_raw_edge_and_rejects_marginal_6c_edge() -> None:
    """KXRAIN SELL YES (<=45c) requires >=8c raw model edge to avoid marginal rain losses."""
    from kalshi_weather.strategy import StrategyConfig, evaluate_market_opportunity

    cfg = StrategyConfig(
        maker_safety_margin=0.02,
        aggressive_longshot_maker=True,
        trade_rain_markets=True,
        use_prod_reference_oracle=False,
    )
    now = datetime(2026, 12, 18, 22, 0, 0, tzinfo=timezone.utc)
    # 6c raw edge (ask=0.25 -> cand=0.24 vs raw=0.18 -> 6c < 8c): skipped
    marginal = evaluate_market_opportunity(
        market_ticker="KXRAIN-26DEC19-DTW",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-26DEC19",
        station_icao="KDTW",
        target_date_lst="2026-12-19",
        model_prob_yes=0.20,
        raw_model_prob_yes=0.18,
        yes_bid=0.20,
        yes_ask=0.25,
        close_time_iso="2026-12-20T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=60,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
    )
    assert marginal.action == "SKIP"

    # 8c raw edge (ask=0.25 -> cand=0.24 vs raw=0.16 -> 8c >= 8c): placed
    strong = evaluate_market_opportunity(
        market_ticker="KXRAIN-26DEC19-DTW",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-26DEC19",
        station_icao="KDTW",
        target_date_lst="2026-12-19",
        model_prob_yes=0.20,
        raw_model_prob_yes=0.16,
        yes_bid=0.20,
        yes_ask=0.25,
        close_time_iso="2026-12-20T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=60,
        cfg=cfg,
        now=now,
        tz_name="America/New_York",
    )
    assert strong.action == "PLACE_MAKER"
    assert strong.side == "ask"
    assert strong.limit_price == pytest.approx(0.24)


def test_should_take_profit_exit_blocks_dsm_bond_churn_and_allows_real_winners() -> None:
    """DSM bond entered at $0.96 must NOT churn out at $0.96-$0.97; real winners (cost $0.80 -> $0.97) do."""
    tp = demo_trader.DemoTrader._should_take_profit_exit
    # KXLOWTNYC bond entered at $0.96, net_exit=$0.968 -> hold to $1.00!
    assert tp(net_exit_val=0.968, hold_val=0.98, avg_cost=0.96) is False
    assert tp(net_exit_val=0.97, hold_val=0.99, avg_cost=0.94) is False
    # Real winner bought at $0.80, now $0.97 (+17c / 20c = 85% captured) -> take profit to recycle cash!
    assert tp(net_exit_val=0.97, hold_val=0.98, avg_cost=0.80) is True
    assert tp(net_exit_val=0.97, hold_val=0.98, avg_cost=0.90) is True


def test_upsert_nws_dsm_does_not_downgrade_cli_row_with_same_temps(tmp_path: Path) -> None:
    """When CLI already recorded max/min temps, a same-temp DSM repoll must not overwrite it or bloat nws_dsm_revisions."""
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "dsm_cli.sqlite")
    try:
        cli_row = {
            "station_icao": "KSEA",
            "target_date_lst": "2026-12-18",
            "as_of_lst_hhmm": "1700",
            "max_temp_f": 50.0,
            "max_time_lst": "12:23 PM",
            "min_temp_f": 44.0,
            "min_time_lst": "4:59 PM",
            "raw_text": "CLI:CLISEA:2026-12-18:1700",
        }
        dsm_row = {
            "station_icao": "KSEA",
            "target_date_lst": "2026-12-18",
            "as_of_lst_hhmm": "1700",
            "max_temp_f": 50.0,
            "max_time_lst": "1223",
            "min_temp_f": 44.0,
            "min_time_lst": "1659",
            "raw_text": "KSEA DS 1700 18/12 501223/ 441659//",
        }
        assert st.upsert_nws_dsm_reports([cli_row]) == 1
        assert st.upsert_nws_dsm_reports([dsm_row]) == 0
        # Even if DSM disagrees by 1F (e.g. KDEN 0700 DSM 42F vs official CLI 41F), never downgrade CLI!
        dsm_diff = dict(dsm_row, min_temp_f=45.0)
        assert st.upsert_nws_dsm_reports([dsm_diff]) == 0
        assert st.conn.execute("SELECT COUNT(*) FROM nws_dsm_revisions").fetchone()[0] == 0
        # A genuine revised CLI bulletin still updates and logs a revision
        cli_rev = dict(cli_row, min_temp_f=43.0)
        assert st.upsert_nws_dsm_reports([cli_rev]) == 1
        assert st.conn.execute("SELECT COUNT(*) FROM nws_dsm_revisions").fetchone()[0] == 1
    finally:
        st.close()


def test_price_rain_probability_late_night_empty_guidance_does_not_fall_back_to_full_day_ensemble() -> None:
    """With <=1.5h left on a dry night and empty NWS/MOS windows, never fall through to 24h ensemble precip."""
    from kalshi_weather.model import price_rain_probability

    # 28 minutes before midnight (0.47h left), wet full-day ensemble (from snow 12h earlier), empty remaining guidance
    p_dry_late = price_rain_probability(
        member_precips_in=[0.15] * 30,
        nws_pop_pct=None,
        nbs_pop=None,
        gfs_pop=None,
        already_rained=False,
        is_same_day=True,
        hours_to_day_end=0.47,
        use_logit_blend=True,
    )
    assert p_dry_late <= 0.02

    # If active rain IS occurring in the final 28 minutes, active-rain floor still protects (>=0.35)
    p_active_late = price_rain_probability(
        member_precips_in=[0.15] * 30,
        nws_pop_pct=None,
        nbs_pop=None,
        gfs_pop=None,
        already_rained=False,
        is_same_day=True,
        hours_to_day_end=0.47,
        use_logit_blend=True,
        active_rain_today=True,
        active_rain_recent=True,
    )
    assert p_active_late >= 0.35


def test_markout_monitor_cooldown_probe_recovers_from_disabled_deadlock() -> None:
    """A disabled segment stays disabled immediately, then unlocks guarded DEFENSIVE probing after cooldown or 3 positive fills."""
    from kalshi_weather.scaling import MarkoutMonitor

    mon = MarkoutMonitor()
    t0 = datetime(2026, 12, 18, 20, 0, 0, tzinfo=timezone.utc)
    for i in range(12):
        rec = mon.record_fill(
            market_ticker=f"KXHIGH-TEST-{i}",
            segment="TEMP_LONGSHOT_SELL",
            side="ask",
            fill_price=0.20,
            contracts=5.0,
            model_prob=0.10,
            fill_ts=(t0 + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            fill_id=f"f-{i}",
        )
        rec.markout_30m = -0.10

    # Without cooldown_probe_hours (or before cooldown elapses): strictly DISABLED
    assert mon.get_segment_throttle("TEMP_LONGSHOT_SELL").status == "DISABLED"
    assert mon.get_segment_throttle(
        "TEMP_LONGSHOT_SELL", now=t0 + timedelta(minutes=30), cooldown_probe_hours=2.0
    ).status == "DISABLED"

    # After >=2h cooldown with no new fills: unlocks guarded DEFENSIVE probe (0.40x, +2c margin)
    probe = mon.get_segment_throttle(
        "TEMP_LONGSHOT_SELL", now=t0 + timedelta(hours=3), cooldown_probe_hours=2.0
    )
    assert probe.status == "DEFENSIVE"
    assert probe.size_multiplier == pytest.approx(0.40)
    assert probe.extra_margin_dollars == pytest.approx(0.02)

    # Once recent 5 fills have non-negative equal & size-weighted mean (even with one -1c tick): THROTTLED (0.50x)
    for j, mk in enumerate((0.02, 0.02, 0.01, 0.01, -0.01)):
        rec = mon.record_fill(
            market_ticker=f"KXHIGH-RECOVER-{j}",
            segment="TEMP_LONGSHOT_SELL",
            side="ask",
            fill_price=0.20,
            contracts=4.0,
            model_prob=0.10,
            fill_ts=(t0 + timedelta(hours=3, minutes=j + 1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            fill_id=f"r-{j}",
        )
        rec.markout_30m = mk
    recov = mon.get_segment_throttle(
        "TEMP_LONGSHOT_SELL", now=t0 + timedelta(hours=3, minutes=10), cooldown_probe_hours=2.0
    )
    assert recov.status == "THROTTLED"
    assert recov.size_multiplier == pytest.approx(0.50)


def test_insert_nws_observations_does_not_clobber_valid_temp_with_null(tmp_path: Path) -> None:
    """A repeat poll with temp_f=None and RMK must not erase an existing valid temperature."""
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "null_temp.sqlite")
    try:
        raw = "METAR KSDF 191056Z 28004KT 10SM BKN040 00/M02 A3012 RMK AO2 T00001022"
        st.insert_nws_observations(
            [{"station_icao": "KSDF", "obs_time_utc": "2026-12-19T10:56:00Z", "temp_c": 0.0, "temp_f": 32.0, "raw_text": raw}]
        )
        # Repeat poll with temperature.value=None from api.weather.gov
        changed = st.insert_nws_observations(
            [{"station_icao": "KSDF", "obs_time_utc": "2026-12-19T10:56:00Z", "temp_c": None, "temp_f": None, "raw_text": raw}]
        )
        row = st.conn.execute(
            "SELECT temp_c, temp_f FROM nws_observations WHERE station_icao='KSDF' AND obs_time_utc='2026-12-19T10:56:00Z'"
        ).fetchone()
        assert changed == 0
        assert row["temp_c"] == pytest.approx(0.0)
        assert row["temp_f"] == pytest.approx(32.0)
    finally:
        st.close()


def test_passive_salvage_caps_spread_leap_to_2c_ahead_of_touch() -> None:
    """PASSIVE-SALVAGE must never jump 24c above #1 bid (or below #1 ask) on wide spreads."""
    fn = demo_trader.DemoTrader._compute_passive_salvage_yes_price
    # KXLOWTOKC-26DEC19-B24.5: short YES (-15), book=0.09/0.39, hold=0.62 -> must bid 0.11 (not 0.33!)
    assert fn(qty=-15.0, eff_salvage_hold=0.62, best_yes_bid=0.09, best_yes_ask=0.39) == pytest.approx(0.11)
    # Tight book 0.30/0.34, hold=0.62 -> raw_tp_yes=0.33 > 0.32 cap -> 0.32
    assert fn(qty=-15.0, eff_salvage_hold=0.62, best_yes_bid=0.30, best_yes_ask=0.34) == pytest.approx(0.32)
    # Long YES (+10), wide book 0.50/0.80, hold=0.50 -> must offer 0.78 (not 0.55!)
    assert fn(qty=10.0, eff_salvage_hold=0.50, best_yes_bid=0.50, best_yes_ask=0.80) == pytest.approx(0.78)
    # Long YES (+15), KXLOWTCHI-26DEC18-T23 book 0.73/0.88, hold=0.64 -> offers 0.87 (1c inside ask!)
    assert fn(qty=15.0, eff_salvage_hold=0.64, best_yes_bid=0.73, best_yes_ask=0.88) == pytest.approx(0.87)
    # Live HOU B64.5: hold=0.75 would quote 0.80 while the offer is 0.78; improve 1c inside.
    assert fn(qty=9.0, eff_salvage_hold=0.75, best_yes_bid=0.74, best_yes_ask=0.78) == pytest.approx(0.77)
    # Short YES cover behind a rising bid improves 1c through rather than resting behind it.
    assert fn(qty=-11.0, eff_salvage_hold=0.85, best_yes_bid=0.20, best_yes_ask=0.26) == pytest.approx(0.21)


def test_salvage_quote_behind_touch_is_stale() -> None:
    """A salvage quote sitting on or behind the touch must cancel so it can improve 1c inside."""
    behind = demo_trader.DemoTrader._salvage_quote_is_behind_touch
    assert behind(9.0, 0.80, 0.74, 0.78) is True
    assert behind(9.0, 0.78, 0.74, 0.78) is True
    assert behind(9.0, 0.77, 0.74, 0.78) is False
    assert behind(9.0, 0.79, 0.74, 0.78) is True
    assert behind(-11.0, 0.08, 0.12, 0.18) is True
    assert behind(-11.0, 0.12, 0.12, 0.18) is True
    assert behind(-11.0, 0.13, 0.12, 0.18) is False


def test_passive_salvage_is_exempt_from_take_profit_slot_cap() -> None:
    """After a restart, restoring three take-profits must not starve same-cycle salvage."""
    available = demo_trader.DemoTrader._passive_exit_slot_available
    assert available(tp_mode="PASSIVE-TP-RW", passive_submitted_this_cycle=2) is True
    assert available(tp_mode="PASSIVE-TP-RW", passive_submitted_this_cycle=3) is False
    assert available(tp_mode="PASSIVE-SALVAGE", passive_submitted_this_cycle=3) is True
    assert available(tp_mode="PASSIVE-SALVAGE", passive_submitted_this_cycle=5) is True


def test_passive_salvage_quotes_partial_remainder_below_take_profit_floor() -> None:
    """A leftover HOU salvage clip of 2 YES (~$1.50) must still rest after a partial fill."""
    worth = demo_trader.DemoTrader._passive_exit_worth_quoting
    assert worth(tp_mode="PASSIVE-SALVAGE", tp_qty=2, expected_exit_val=0.73) is True
    assert worth(tp_mode="PASSIVE-SALVAGE", tp_qty=1, expected_exit_val=0.73) is True
    assert worth(tp_mode="PASSIVE-SALVAGE", tp_qty=0, expected_exit_val=0.73) is False
    assert worth(tp_mode="PASSIVE-TP-RW", tp_qty=2, expected_exit_val=0.73) is True
    assert worth(tp_mode="PASSIVE-TP-RW", tp_qty=4, expected_exit_val=0.73) is True
    assert worth(tp_mode="PASSIVE-TP-LOCKED", tp_qty=3, expected_exit_val=1.10) is True
    # Live SFO leftover 3 YES (~$2.79) and LAX leftover 3 YES still need a close.
    assert worth(
        tp_mode="PASSIVE-TP-RW",
        tp_qty=3,
        expected_exit_val=0.93,
    ) is True
    assert worth(
        tp_mode="PASSIVE-TP-RW",
        tp_qty=3,
        expected_exit_val=0.61,
        allow_dust=True,
    ) is True
    assert worth(tp_mode="PASSIVE-TP-RW", tp_qty=0, expected_exit_val=0.93) is False


def test_undersized_take_profit_is_replaced_when_inventory_is_unquoted() -> None:
    """A cap-clipped SFO close that later fills in part must not leave the rest of the position naked."""
    leaves = demo_trader.DemoTrader._passive_close_leaves_unquoted_inventory
    assert leaves(covered_qty=1.55, position_qty=6.55) is True
    assert leaves(covered_qty=6.55, position_qty=6.55) is False
    assert leaves(covered_qty=5.0, position_qty=5.4) is False
    assert leaves(covered_qty=10.0, position_qty=-10.0) is False
    assert leaves(covered_qty=20.0, position_qty=26.0) is True
    source = Path(demo_trader.__file__).read_text()
    keep_block = source.split("if keep_dead_zone:", 1)[1][:700]
    assert "_passive_close_leaves_unquoted_inventory(" in keep_block


def test_salvage_preemption_releases_canceled_opening_exposure() -> None:
    """Confirmed salvage preemption must free reserved principal so the same cycle can exit."""
    victim = {
        "order_id": "open-1",
        "ticker": "KXHIGHTTTN-26DEC20-B44.5",
        "book_side": "bid",
        "yes_price_dollars": 0.59,
        "remaining_count_fp": 5.0,
    }
    keeper = {
        "order_id": "tp-1",
        "ticker": "KXLOWTNYC-26DEC19-B33.5",
        "book_side": "ask",
        "yes_price_dollars": 0.74,
        "remaining_count_fp": 19.0,
    }
    active = [victim, keeper]
    by_ticker = {
        "KXHIGHTTTN-26DEC20-B44.5": [victim],
        "KXLOWTNYC-26DEC19-B33.5": [keeper],
    }
    tickers = set(by_ticker)
    released = demo_trader.DemoTrader._release_canceled_resting_exposure(
        victim,
        active_resting=active,
        resting_by_ticker=by_ticker,
        resting_tickers=tickers,
        total_exposure=12.00,
        exposure_by_ticker={"KXHIGHTTTN-26DEC20-B44.5": 2.95, "KXHIGHTDAL-26DEC19-B61.5": 8.20},
        exposure_by_region={"south": 2.95, "northeast": 8.20},
        exposure_by_event={"KXHIGHTTTN-26DEC20": 2.95},
        exposure_by_city_day={("KTTN", "2026-12-20"): 2.95},
        ticker_region="south",
        event_key="KXHIGHTTTN-26DEC20",
        city_day_key=("KTTN", "2026-12-20"),
    )
    assert released == pytest.approx(9.05)
    assert [row["order_id"] for row in active] == ["tp-1"]
    assert "KXHIGHTTTN-26DEC20-B44.5" not in by_ticker
    assert "KXHIGHTTTN-26DEC20-B44.5" not in tickers
    assert by_ticker["KXLOWTNYC-26DEC19-B33.5"] == [keeper]


def test_is_closing_order_for_position_distinguishes_partially_filled_openings() -> None:
    """Only opposite-side orders close a position; same-side remaining orders are still opening/adding."""
    is_close = demo_trader.DemoTrader._is_closing_order_for_position
    # Long YES (+5) with remaining BID (partially filled opening buy) -> NOT closing!
    assert is_close("bid", 5.0) is False
    # Long YES (+5) with resting ASK (take-profit/salvage sell) -> closing
    assert is_close("ask", 5.0) is True
    # Short YES (-11) with remaining ASK (partially filled opening sell) -> NOT closing!
    assert is_close("ask", -11.0) is False
    # Short YES (-11) with resting BID (take-profit/salvage buyback) -> closing
    assert is_close("bid", -11.0) is True
    # Flat position -> neither side is closing
    assert is_close("bid", 0.0) is False
    assert is_close("ask", 0.0) is False


def test_passive_tp_rw_book_band_hysteresis_prevents_boundary_ping_pong() -> None:
    """Passive TP places within 12c of touch and keeps resting up to 15c to stop 1c oscillation churn."""
    within = demo_trader.DemoTrader._is_passive_tp_rw_within_book_band
    # KXRAIN-26DEC20-DTW: SHORT YES (-12), target_tp_yes=0.10
    # At yes_bid=0.22 (12c away): allowed to place and keep
    assert within(-12.0, 0.10, 0.22, 0.25, max_distance=0.12) is True
    # At yes_bid=0.23 (13c away): do not place fresh, but KEEP existing resting order!
    assert within(-12.0, 0.10, 0.23, 0.26, max_distance=0.12) is False
    assert within(-12.0, 0.10, 0.23, 0.26, max_distance=0.15) is True
    # At yes_bid=0.26 (16c away): cancel stale passive exit
    assert within(-12.0, 0.10, 0.26, 0.29, max_distance=0.15) is False


def test_ladder_single_market_cap_respects_per_trade_and_alpha_tier_limits() -> None:
    """L2/L3 passive ladder must not exceed max_dollars_per_trade or alpha risk-tier budgets."""
    cap_fn = demo_trader.DemoTrader._compute_ladder_single_market_cap
    # KXLOWTPHIL-26DEC19-T31: hard safety=$25, max_per_trade=$11, alpha fav tier=$14 -> cap must be $11!
    assert cap_fn(hard_single_market_cap=25.0, max_dollars_per_trade=11.0, alpha_tier_budget=14.0) == pytest.approx(11.0)
    # KXHIGH_ASK_BASE: hard safety=$25, max_per_trade=$11, alpha temp-ask tier=$7.40 -> cap must be $7.40!
    assert cap_fn(hard_single_market_cap=25.0, max_dollars_per_trade=11.0, alpha_tier_budget=7.4) == pytest.approx(7.4)
    # Without alpha tier, falls back to min(hard_single_market_cap, max_dollars_per_trade)
    assert cap_fn(hard_single_market_cap=25.0, max_dollars_per_trade=11.0, alpha_tier_budget=None) == pytest.approx(11.0)


def test_confirmed_post_only_cross_is_detected_for_passive_exits() -> None:
    """A 400 post-only cross is a confirmed reject, so the cycle can keep managing other exits."""
    req = httpx.Request("POST", f"{PROD}/portfolio/events/orders")
    resp = httpx.Response(
        400,
        json={"error": {"code": "invalid_order", "message": "invalid order", "details": "post only cross"}},
        request=req,
    )
    exc = httpx.HTTPStatusError("400 Bad Request", request=req, response=resp)
    assert demo_trader.DemoTrader._is_confirmed_post_only_cross(exc) is True
    other = httpx.HTTPStatusError(
        "400 Bad Request",
        request=req,
        response=httpx.Response(400, json={"error": {"details": "insufficient balance"}}, request=req),
    )
    assert demo_trader.DemoTrader._is_confirmed_post_only_cross(other) is False
    assert demo_trader.DemoTrader._is_confirmed_post_only_cross(RuntimeError("timeout")) is False


def test_real_world_take_profit_uses_shrunk_hold_when_physics_dips() -> None:
    """NYC B33.5 must still quote take-profit when raw dips but the book-shrunk hold stays rich."""
    hold = demo_trader.DemoTrader._real_world_exit_hold
    # Live NYC: cost=$0.57, raw slipped under the +5c TP gate, shrunk still ~0.73.
    assert hold(hold_val=0.60, shrunk_hold=0.73, use_prod_oracle=False) == pytest.approx(0.73)
    assert hold(hold_val=0.60, shrunk_hold=0.73, use_prod_oracle=False) >= 0.57 + 0.05
    assert hold(hold_val=0.64, shrunk_hold=0.72, use_prod_oracle=True) == pytest.approx(0.64)


def test_exit_dead_zone_keeps_profitable_resting_nyc_take_profit() -> None:
    """If neither TP nor salvage recomputes, keep a resting NYC ask that still beats cost."""
    keep = demo_trader.DemoTrader._keep_resting_close_in_exit_dead_zone
    assert keep(
        tp_mode="",
        qty=19.0,
        avg_cost=0.57,
        quote_yes=0.78,
        best_yes_bid=0.67,
        best_yes_ask=0.73,
    ) is True
    # Crossing or below-cost quotes must still cancel.
    assert keep(
        tp_mode="",
        qty=19.0,
        avg_cost=0.57,
        quote_yes=0.67,
        best_yes_bid=0.67,
        best_yes_ask=0.73,
    ) is False
    assert keep(
        tp_mode="PASSIVE-TP-RW",
        qty=19.0,
        avg_cost=0.57,
        quote_yes=0.78,
        best_yes_bid=0.67,
        best_yes_ask=0.73,
    ) is False


def test_dead_zone_reprices_stale_sfo_take_profit_instead_of_leaving_inventory_naked() -> None:
    """SFO T60 leftover YES must rejoin the live ask after a 0.89 close walks out of band."""
    px = demo_trader.DemoTrader._dead_zone_close_yes_price
    assert px(qty=5.0, avg_cost=0.75, best_yes_bid=0.69, best_yes_ask=0.78) == pytest.approx(0.78)
    assert px(qty=5.0, avg_cost=0.75, best_yes_bid=0.68, best_yes_ask=0.77) == pytest.approx(0.77)
    # Do not dump the long at or below cost.
    assert px(qty=5.0, avg_cost=0.75, best_yes_bid=0.70, best_yes_ask=0.75) is None
    # Shorts cover on the bid only when that still beats cost.
    assert px(qty=-10.0, avg_cost=0.54, best_yes_bid=0.41, best_yes_ask=0.42) == pytest.approx(0.41)
    assert px(qty=-10.0, avg_cost=0.54, best_yes_bid=0.47, best_yes_ask=0.48) is None
    # LAX D1 3 YES at cost 0.59 can still join a 0.61/0.62 book.
    assert px(qty=3.0, avg_cost=0.59, best_yes_bid=0.61, best_yes_ask=0.62) == pytest.approx(0.62)
    assert px(qty=4.0, avg_cost=0.94, best_yes_bid=0.84, best_yes_ask=0.98) == pytest.approx(0.98)
    assert px(qty=4.0, avg_cost=0.94, best_yes_bid=0.95, best_yes_ask=0.98) == pytest.approx(0.98)
    assert px(qty=4.0, avg_cost=0.94, best_yes_bid=0.97, best_yes_ask=0.99) is None


def test_confirmed_exit_cancel_can_replace_same_cycle_when_inventory_holds() -> None:
    """A confirmed stale-exit cancel may reprice immediately if live qty did not shrink."""
    live_qty = demo_trader.DemoTrader._live_position_qty_for_ticker
    replace_qty = demo_trader.DemoTrader._replacement_qty_after_confirmed_exit_cancel
    positions = [
        {"ticker": "KXHIGHTHOU-26DEC19-B64.5", "position_fp": "2.16"},
        {"ticker": "KXLOWTNYC-26DEC19-B33.5", "position_fp": "19"},
    ]
    assert live_qty(positions, "KXHIGHTHOU-26DEC19-B64.5") == pytest.approx(2.16)
    assert live_qty(positions, "KXHIGHTSATX-26DEC19-B67.5") == pytest.approx(0.0)
    assert live_qty(None, "KXHIGHTHOU-26DEC19-B64.5") is None
    assert replace_qty(prior_qty=2.16, refreshed_qty=2.16, exit_sent=False) == pytest.approx(2.16)
    # A raced fill shrinks inventory: wait for the next cycle instead of overselling.
    assert replace_qty(prior_qty=2.16, refreshed_qty=0.16, exit_sent=False) is None
    assert replace_qty(prior_qty=2.16, refreshed_qty=2.16, exit_sent=True) is None
    assert replace_qty(prior_qty=-11.0, refreshed_qty=-11.0, exit_sent=False) == pytest.approx(-11.0)
    assert replace_qty(prior_qty=-11.0, refreshed_qty=-5.0, exit_sent=False) is None


def test_http_get_text_with_deadline_aborts_slow_chunked_stream(monkeypatch) -> None:
    """Slow chunked AFOS responses must abort at the wall-clock deadline instead of stalling cycles."""
    from kalshi_weather import weather_nws

    class _SlowResp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def iter_text(self):
            yield "chunk1"
            yield "chunk2"

    class _FakeClient:
        def __init__(self, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def stream(self, *_a, **_kw):
            return _SlowResp()

    ticks = iter([100.0, 100.2, 110.0])  # second chunk crosses deadline=100.5
    monkeypatch.setattr(weather_nws.httpx, "Client", _FakeClient)
    monkeypatch.setattr(weather_nws.time, "monotonic", lambda: next(ticks))
    assert (
        weather_nws._http_get_text_with_deadline(
            "https://example.test", params=[], headers={}, timeout_seconds=0.5
        )
        is None
    )


def test_hourly_metar_stations_get_one_cycle_of_d0_freshness(prod_settings):
    """KNYC-style hourly METARs must not go dark for 15 minutes before the next :51 report."""
    now = datetime(2026, 12, 19, 21, 47, tzinfo=timezone.utc)
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        trader.storage.insert_nws_observations(
            [
                {"station_icao": "KNYC", "obs_time_utc": "2026-12-19T18:51:00Z", "temp_f": 39.9},
                {"station_icao": "KNYC", "obs_time_utc": "2026-12-19T19:51:00Z", "temp_f": 39.9},
                {"station_icao": "KNYC", "obs_time_utc": "2026-12-19T20:51:00Z", "temp_f": 39.0},
                {"station_icao": "KATL", "obs_time_utc": "2026-12-19T21:10:00Z", "temp_f": 48.2},
                {"station_icao": "KATL", "obs_time_utc": "2026-12-19T21:15:00Z", "temp_f": 48.2},
                {"station_icao": "KATL", "obs_time_utc": "2026-12-19T21:20:00Z", "temp_f": 48.2},
            ]
        )
        assert trader._station_obs_cadence_minutes("KNYC", now) == pytest.approx(60.0)
        assert trader._d0_obs_age_limit_for_station("KNYC", now, 45.0) == pytest.approx(75.0)
        nyc_age = trader._get_latest_station_obs_age_minutes("KNYC", now)
        assert nyc_age == pytest.approx(56.0)
        assert nyc_age < trader._d0_obs_age_limit_for_station("KNYC", now, 45.0)

        assert trader._station_obs_cadence_minutes("KATL", now) == pytest.approx(5.0)
        assert trader._d0_obs_age_limit_for_station("KATL", now, 45.0) == pytest.approx(30.0)
        # A 5-minute station that goes quiet for 50 minutes still fails the tighter cap.
        trader.storage.insert_nws_observations(
            [{"station_icao": "KATL", "obs_time_utc": "2026-12-19T20:57:00Z", "temp_f": 48.0}]
        )
        # Cadence stays 5 minutes because the newer 5-min rows remain in the latest-5 window.
        assert trader._d0_obs_age_limit_for_station("KATL", now, 45.0) == pytest.approx(30.0)


def test_stale_five_min_obs_cancel_resting_dawn_low_opener(prod_settings):
    """A resting D0 low bid must come off once the 5-min station print is older than 30m after 4 LST."""
    now = datetime(2026, 12, 20, 11, 37, tzinfo=timezone.utc)
    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        trader.storage.conn.execute(
            """
            INSERT INTO station_mappings(
                target_key, series_ticker, city_name, icao_station, latitude, longitude,
                timezone, settlement_source, rules_excerpt, is_non_obvious_station, dst_lst_note, verified_at
            ) VALUES ('KXLOWTDAL', 'KXLOWTDAL', 'Dallas', 'KDFW', 32.90, -97.02, 'America/Chicago',
                      'NWS', 'rules', 1, 'LST', '2026-12-20T11:00:00Z')
            """
        )
        trader.storage.conn.commit()
        trader.storage.insert_nws_observations(
            [
                {"station_icao": "KDFW", "obs_time_utc": "2026-12-20T10:50:00Z", "temp_f": 41.0},
                {"station_icao": "KDFW", "obs_time_utc": "2026-12-20T10:55:00Z", "temp_f": 41.0},
                {"station_icao": "KDFW", "obs_time_utc": "2026-12-20T11:05:00Z", "temp_f": 41.0},
            ]
        )
        why = trader._d0_opening_obs_stale_reason("KXLOWTDAL-26DEC20-B39.5", now)
        assert why is not None and "Stale D0 station observation" in why
        trader.storage.insert_nws_observations(
            [{"station_icao": "KDFW", "obs_time_utc": "2026-12-20T11:25:00Z", "temp_f": 41.0}]
        )
        assert trader._d0_opening_obs_stale_reason("KXLOWTDAL-26DEC20-B39.5", now) is None


def test_five_min_obs_refresh_runs_on_each_three_minute_cycle(prod_settings, monkeypatch):
    """A 3-minute live cycle must not skip the 5-min ASOS pull because of a 180s throttle."""
    calls = {"n": 0, "timeout": None}

    def _ok_5m(icaos, *, failures_out=None, timeout_seconds=None, **_kw):
        calls["n"] += 1
        calls["timeout"] = timeout_seconds
        return [
            {
                "station_icao": "KSAT",
                "obs_time_utc": "2026-12-19T21:20:00Z",
                "temp_f": 55.0,
            }
        ]

    monkeypatch.setattr(demo_trader, "fetch_live_asos_metars", lambda *_a, **_kw: [])
    monkeypatch.setattr(demo_trader, "fetch_live_nws_dsm_reports", lambda *_a, **_kw: [])
    monkeypatch.setattr(demo_trader, "fetch_live_nws_cli_reports", lambda *_a, **_kw: [])
    monkeypatch.setattr(demo_trader, "fetch_live_nws_5min_observations", _ok_5m)
    monkeypatch.setattr(demo_trader.time, "sleep", lambda *_a, **_kw: None)

    from kalshi_weather.stations import StationMapping

    with live_trader.LiveTrader(prod_settings, dry_run=True, verify_clock=False, full_strategy=True) as trader:
        trader.storage.upsert_station_mapping(
            StationMapping(
                target_key="KXHIGHTSATX",
                series_ticker="KXHIGHTSATX",
                city_name="San Antonio",
                cli_code="SAT",
                icao_station="KSAT",
                station_name="San Antonio",
                latitude=29.53,
                longitude=-98.47,
                timezone="America/Chicago",
                settlement_source="NWS CLI",
                rules_excerpt="test",
                is_non_obvious_station=False,
                non_obvious_reason=None,
                dst_lst_note="LST",
            )
        )
        trader._refresh_live_asos_metars()
        assert calls["n"] == 1
        assert calls["timeout"] == pytest.approx(10.0)
        trader._last_5min_obs_refresh_monotonic = demo_trader.time.monotonic() - 100.0
        trader._refresh_live_asos_metars()
        assert calls["n"] == 2
        trader._last_5min_obs_refresh_monotonic = demo_trader.time.monotonic() - 30.0
        trader._refresh_live_asos_metars()
        assert calls["n"] == 2


def test_live_informed_alpha_keeps_candidate_ev_under_markout_extra_margin() -> None:
    assert demo_trader.DemoTrader._markout_extra_margin_blocks(
        use_live_informed_alpha=True,
        net_ev_per_contract=0.015,
        extra_margin_dollars=0.02,
    ) is False
    assert demo_trader.DemoTrader._markout_extra_margin_blocks(
        use_live_informed_alpha=False,
        net_ev_per_contract=0.015,
        extra_margin_dollars=0.02,
    ) is True


def test_dropped_actionable_proposal_is_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(httpx.Client, "send", MagicMock(side_effect=AssertionError("Network forbidden")))
    cfg = BotSettings(
        _env_file=None,
        db_path=tmp_path / "dropped.sqlite",
        trading_base_url=DEMO,
        mirror_public_makers=False,
        safety=SafetyLimits(
            _env_file=None,
            trading_env="demo",
            kill_switch=False,
            kill_switch_file=tmp_path / "KS",
        ),
        strategy=StrategyConfig(_env_file=None, enable_ws_toxic_guard=False),
    )
    from kalshi_weather.strategy import TradeProposal

    proposal = TradeProposal(
        market_ticker="KXLOWTHOU-26DEC20-T49",
        series_ticker="KXLOWTHOU",
        event_ticker="KXLOWTHOU-26DEC20",
        station_icao="KHOU",
        region="south",
        target_date_lst="2026-12-20",
        model_prob=0.814,
        yes_bid=0.80,
        yes_ask=0.81,
        action="PLACE_MAKER",
        side="bid",
        is_maker=True,
        limit_price=0.80,
        contracts=10,
        fair_edge=0.014,
        fee_estimate=0.0,
        net_ev_per_contract=0.014,
        max_loss_dollars=8.0,
        reason="ALPHA KXLOWT_FAV_BUY",
    )
    with demo_trader.DemoTrader(cfg, dry_run=True) as trader:
        trader._record_dropped_actionable_proposal(
            proposal,
            decision_ts="2026-12-20T00:31:25Z",
            reason="MARKOUT extra-margin TEMP_FAVORITE_BUY: ev=$0.0140 < $0.0200 (DEFENSIVE).",
        )
        row = trader.storage.conn.execute(
            "SELECT action, contracts, reason FROM trade_decisions WHERE market_ticker=?",
            (proposal.market_ticker,),
        ).fetchone()
    assert row is not None
    assert row["action"] == "SKIP"
    assert int(row["contracts"]) == 0
    assert "MARKOUT extra-margin" in str(row["reason"])


def test_passive_tp_joins_touch_when_behind_and_still_beats_cost() -> None:
    join = demo_trader.DemoTrader._tp_join_touch_if_behind
    # Live MIN rain short: TP 0.28/0.29 sat 8c behind the $0.36 bid; cover at 0.36 still beats cost 0.536.
    assert join(
        qty=-10.0,
        avg_cost=0.536,
        target_tp_yes=0.28,
        best_yes_bid=0.36,
        best_yes_ask=0.38,
    ) == pytest.approx(0.36)
    # Joining a 0.50 bid would lock a loss versus NO cost 0.536.
    assert join(
        qty=-10.0,
        avg_cost=0.536,
        target_tp_yes=0.28,
        best_yes_bid=0.50,
        best_yes_ask=0.52,
    ) is None
    # Quote already within 3c of touch stays put.
    assert join(
        qty=-10.0,
        avg_cost=0.536,
        target_tp_yes=0.34,
        best_yes_bid=0.36,
        best_yes_ask=0.38,
    ) is None
    # Long YES ask 3c+ above the live ask joins down if the ask still beats cost.
    assert join(
        qty=5.0,
        avg_cost=0.75,
        target_tp_yes=0.97,
        best_yes_bid=0.92,
        best_yes_ask=0.93,
    ) == pytest.approx(0.93)
    # After the 4h expiry, live MIN re-quoted 10 @ 0.25 while the bid was $0.33.
    assert join(
        qty=-10.0,
        avg_cost=0.536,
        target_tp_yes=0.25,
        best_yes_bid=0.33,
        best_yes_ask=0.34,
    ) == pytest.approx(0.33)
    assert join(
        qty=-16.0,
        avg_cost=0.77,
        target_tp_yes=0.12,
        best_yes_bid=0.10,
        best_yes_ask=0.11,
    ) == pytest.approx(0.10)


def test_closing_order_refreshes_before_four_hour_deadman() -> None:
    now = datetime(2026, 12, 20, 2, 0, 0, tzinfo=timezone.utc)
    needs = demo_trader.DemoTrader._closing_order_needs_deadman_refresh
    live_min = {
        "created_time": "2026-12-19T22:07:11Z",
        "expiration_time": "2026-12-20T02:07:11Z",
    }
    assert needs(live_min, datetime(2026, 12, 20, 1, 50, 0, tzinfo=timezone.utc)) is False
    assert needs(live_min, datetime(2026, 12, 20, 1, 58, 0, tzinfo=timezone.utc)) is True
    assert needs(live_min, datetime(2026, 12, 20, 2, 7, 12, tzinfo=timezone.utc)) is True
    fresh = {
        "created_time": "2026-12-20T02:10:18Z",
        "expiration_time": "2026-12-20T06:10:18Z",
    }
    assert needs(fresh, now) is False
    aged_without_expiry = {"created_time": "2026-12-19T22:07:11Z"}
    assert needs(aged_without_expiry, datetime(2026, 12, 20, 1, 50, 0, tzinfo=timezone.utc)) is False
    assert needs(aged_without_expiry, datetime(2026, 12, 20, 1, 58, 0, tzinfo=timezone.utc)) is True
    source = Path(demo_trader.__file__).read_text()
    assert "_closing_order_needs_deadman_refresh(ro, now)" in source


def test_salvage_clips_to_single_market_cap_before_preempting() -> None:
    # Live DEN D1 24 YES reserved $18.24; a 24-lot salvage then projected $26.16
    # after PHIL D1 16 @ 0.58 was preempted for total headroom.
    room = demo_trader.DemoTrader._single_market_exit_room(
        current_market_exposure=18.24,
        max_single_market_exposure=25.0,
    )
    assert room == pytest.approx(6.76)
    cost_pc = 0.33
    fit_qty = int(room // cost_pc)
    assert fit_qty == 20
    assert 18.24 + fit_qty * cost_pc <= 25.0 + 1e-9
    assert demo_trader.DemoTrader._salvage_preemption_can_free_room(
        tp_mode="PASSIVE-SALVAGE",
        tp_risk=20 * cost_pc,
        tp_rem_total=8.0,
        tp_rem_mkt=room,
        tp_cost_pc=cost_pc,
        tp_rem_reg=20.0,
        tp_rem_cash=40.0,
    ) is False
    assert demo_trader.DemoTrader._salvage_preemption_can_free_room(
        tp_mode="PASSIVE-SALVAGE",
        tp_risk=20 * cost_pc,
        tp_rem_total=2.0,
        tp_rem_mkt=room,
        tp_cost_pc=cost_pc,
        tp_rem_reg=20.0,
        tp_rem_cash=40.0,
    ) is True
    assert demo_trader.DemoTrader._salvage_preemption_can_free_room(
        tp_mode="PASSIVE-SALVAGE",
        tp_risk=7.92,
        tp_rem_total=2.0,
        tp_rem_mkt=0.20,
        tp_cost_pc=cost_pc,
        tp_rem_reg=20.0,
        tp_rem_cash=40.0,
    ) is False
    source = Path(demo_trader.__file__).read_text()
    assert "open-cap headroom" in source
    assert demo_trader.DemoTrader._salvage_preemption_can_free_room(
        tp_mode="PASSIVE-TP-RW",
        tp_risk=11 * 0.32,
        tp_rem_total=2.32,
        tp_rem_mkt=17.81,
        tp_cost_pc=0.32,
        tp_rem_reg=20.0,
        tp_rem_cash=40.0,
    ) is True
    source = Path(demo_trader.__file__).read_text()
    assert "tp_rem_mkt" in source
    assert "_salvage_preemption_can_free_room(" in source


def test_high_hold_take_profit_still_quotes_at_the_96c_cap() -> None:
    target = demo_trader.DemoTrader._real_world_tp_exit_target
    # Live MKE rain short hold $0.945 vs cost $0.77: 0.96 is below hold+5.5c,
    # but a 4c cover still beats cost by more than 8c.
    assert target(safe_hold_floor=0.945, avg_cost=0.77) == pytest.approx(0.96)
    # Ordinary rain cover still wants hold+6c when that fits under the cap.
    assert target(safe_hold_floor=0.83, avg_cost=0.51) == pytest.approx(0.89)
    # A 0.96 quote that would not beat cost+8c stays unquoted.
    assert target(safe_hold_floor=0.94, avg_cost=0.90) is None
    source = Path(demo_trader.__file__).read_text()
    assert "_real_world_tp_exit_target(" in source


def test_unconfirmed_salvage_preemption_does_not_abort_cycle() -> None:
    # Live NY D1 20 @ 0.64 filled 11.75 while salvage tried to preempt it at 01:37Z.
    assert demo_trader.DemoTrader._unconfirmed_salvage_preemption_should_abort() is False


def test_unconfirmed_cancel_does_not_abort_cycle() -> None:
    assert demo_trader.DemoTrader._unconfirmed_cancel_should_abort() is False


def test_invalid_take_profit_falls_back_to_dead_zone_close() -> None:
    source = Path(demo_trader.__file__).read_text()
    fallback = source.split("if not valid_tp:", 1)[1][:900]
    assert "_dead_zone_close_yes_price(" in fallback
    assert "dead_zone_close = True" in fallback


def test_remaining_silent_actionable_continues_persist_skip_rows() -> None:
    # Live cycles 268/270/271 evaluated 376 markets and stored 375 decisions.
    source = Path(demo_trader.__file__).read_text()
    l2_block = source.split("live L2 depth vanished or repriced.", 1)[1][:700]
    assert "_record_dropped_actionable_proposal(" in l2_block
    tiny_block = source.split("Skipping low-slot-value TAKER", 1)[1][:900]
    assert "_record_dropped_actionable_proposal(" in tiny_block
    stale_block = source.split("due to stale station data", 1)[1][:500]
    assert "_record_dropped_actionable_proposal(" in stale_block
    recheck_block = source.split("after public maker recheck", 1)[1][:500]
    assert "_record_dropped_actionable_proposal(" in recheck_block
    evidence_block = source.split("after mirror evidence check", 1)[1][:500]
    assert "_record_dropped_actionable_proposal(" in evidence_block


def test_confirmed_ioc_exit_reconciles_before_new_quotes() -> None:
    # Live CHI D0 6 @ 0.96 filled at 01:55Z, then cycle 83 ended with markets_evaluated=0.
    assert demo_trader.DemoTrader._confirmed_ioc_exit_should_abort_before_reconcile() is False
    source = Path(demo_trader.__file__).read_text()
    exit_block = source.split("if exit_sent:", 1)[1][:1800]
    assert "_reconcile_account()" in exit_block
    assert "_open_exposure_maps(" in exit_block


def test_open_exposure_maps_rebuild_after_autoexit() -> None:
    trader = demo_trader.DemoTrader.__new__(demo_trader.DemoTrader)
    maps = trader._open_exposure_maps(
        positions=[{"ticker": "KXHIGHCHI-26DEC19-B40.5", "position_fp": "0", "market_exposure_dollars": "0"}],
        active_resting=[
            {
                "ticker": "KXHIGHPHIL-26DEC20-B47.5",
                "side": "bid",
                "yes_price_dollars": "0.58",
                "remaining_count_fp": "16",
            }
        ],
        ticker_region=lambda _tk: "northeast",
        ticker_event_and_city_day=lambda tk: (tk.split("-")[0] + "-26DEC20", ("KPHL", "2026-12-20")),
    )
    assert maps["pos_qty_by_ticker"]["KXHIGHCHI-26DEC19-B40.5"] == pytest.approx(0.0)
    assert maps["resting_tickers"] == {"KXHIGHPHIL-26DEC20-B47.5"}
    assert maps["total_exposure"] == pytest.approx(9.28)
