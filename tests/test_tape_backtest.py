"""Unit and causality-invariance tests for the real public trade-tape backtester and diversified maker."""

from __future__ import annotations

from datetime import datetime, timezone

from kalshi_weather.config import StrategyConfig
from kalshi_weather.pilot100.replay import Scenario
from kalshi_weather.strategy import evaluate_market_opportunity
from kalshi_weather.tape_backtest import (
    TapeReplayConfig,
    simulate_real_tape_portfolio,
    two_sided_t_pvalue,
    verify_future_invariance,
)


def test_two_sided_t_pvalue_matches_known_critical_values() -> None:
    # For df=8, two-sided 5% critical value is ~2.306, 1% is ~3.355
    p_05 = two_sided_t_pvalue(2.306, 8)
    p_01 = two_sided_t_pvalue(3.355, 8)
    assert p_05 is not None and abs(p_05 - 0.05) < 0.002
    assert p_01 is not None and abs(p_01 - 0.01) < 0.001
    assert two_sided_t_pvalue(0.0, 8) == 1.0


def test_rain_buy_tail_safety_guard_blocks_thin_mid_range_rain_bids() -> None:
    cfg_scaled = StrategyConfig(
        _env_file=None,
        trade_rain_markets=True,
        enable_scaled_channels=True,
        enable_favorite_buy_maker=True,
        enable_dsm_bond_channel=True,
    )
    # 62c rain bid with raw_model_prob=0.73 fails the strict >=70c / 1.8x tail margin guard
    p_blocked = evaluate_market_opportunity(
        market_ticker="KXRAIN-NYC-26DEC16",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-NYC-26DEC16",
        station_icao="KJFK",
        target_date_lst="2026-12-16",
        model_prob_yes=0.70,
        yes_bid=0.61,
        yes_ask=0.65,
        close_time_iso="2026-12-17T04:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=1000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=900.0,
        max_contracts_per_order=200,
        cfg=cfg_scaled,
        now=datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc),
        tz_name="America/New_York",
        raw_model_prob_yes=0.73,
    )
    assert p_blocked.action == "SKIP"

    # High-conviction 74c rain bid with raw_model_prob=0.88 ((1-0.75)=0.25 >= 1.8*0.12=0.216) passes
    p_ok = evaluate_market_opportunity(
        market_ticker="KXRAIN-NYC-26DEC16",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-NYC-26DEC16",
        station_icao="KJFK",
        target_date_lst="2026-12-16",
        model_prob_yes=0.84,
        yes_bid=0.74,
        yes_ask=0.78,
        close_time_iso="2026-12-17T04:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=1000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=900.0,
        max_contracts_per_order=200,
        cfg=cfg_scaled,
        now=datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc),
        tz_name="America/New_York",
        raw_model_prob_yes=0.88,
    )
    assert p_ok.action == "PLACE_MAKER"
    assert p_ok.side == "bid"
    assert p_ok.limit_price == 0.75


def test_real_tape_portfolio_future_observation_invariance() -> None:
    t0 = 1797300000.0
    t1 = t0 + 3600.0
    t2 = t0 + 7200.0
    close_ts = t0 + 36000.0
    settle_ts = t0 + 40000.0
    avail_ts = t0 + 40500.0

    def _item(tk: str, day: str) -> dict:
        return {
            "ticker": tk,
            "series_ticker": "KXHIGHNY",
            "event_ticker": f"KXHIGHNY-{day}",
            "station_icao": "KNYC",
            "day": day,
            "tz": "America/New_York",
            "bid": 0.12,
            "ask": 0.20,
            "bsz": 20.0,
            "asz": 20.0,
            "close_iso": datetime.fromtimestamp(close_ts, timezone.utc).isoformat(),
            "fee_type": "quadratic",
            "fee_multiplier": 1.0,
            "fair": 0.08,
            "raw": 0.06,
            "mid_sum": 1.05,
            "prev_mid": 0.16,
            "locked": False,
            "dsm": False,
            "sample_count": 50,
            "close_ts": close_ts,
            "settle_ts": settle_ts,
            "avail_ts": avail_ts,
            "result": "no",
            "dv_prev": 25.0,
        }

    sweeps = [
        (t0, t0 - 60.0, [_item("KXHIGHNY-26DEC15-T50", "2026-12-15")]),
        (t1, t1 - 60.0, [_item("KXHIGHNY-26DEC15-T52", "2026-12-15")]),
        (t2, t2 - 60.0, [_item("KXHIGHNY-26DEC16-T54", "2026-12-16")]),
    ]
    tape = {
        "KXHIGHNY-26DEC15-T50": [[t0 + 30.0, "yes", 0.19, 50.0, "tr-1"]],
        "KXHIGHNY-26DEC15-T52": [[t1 + 30.0, "yes", 0.19, 50.0, "tr-2"]],
        "KXHIGHNY-26DEC16-T54": [[t2 + 30.0, "yes", 0.19, 50.0, "tr-3"]],
    }
    case = Scenario("displayed_queue", latency=2, ttl=900)
    cfg = TapeReplayConfig(bankroll_dollars=135.0)
    assert verify_future_invariance(sweeps, ["2026-12-15", "2026-12-16"], tape, t1, case, cfg)
    res = simulate_real_tape_portfolio(sweeps, ["2026-12-15", "2026-12-16"], tape, case, cfg)
    assert res["fills"] == 3
    assert res["wins"] == 3
    assert res["net_dollars"] > 0.0


def test_live_trader_inherits_parametric_model_activity_ranking_and_diversified_concurrency(tmp_path) -> None:
    """Verify Milestone 1 & 2 improvements transfer directly to LiveTrader while preserving prod locks."""
    from kalshi_weather.config import BotSettings, LIVE_PRODUCTION_CONFIRM_PHRASE, SafetyLimits
    from kalshi_weather.demo_trader import DemoTrader
    from kalshi_weather.live_trader import LiveTrader, assert_production_execution
    from kalshi_weather.safety import SafetyViolationError
    import pytest

    assert issubclass(LiveTrader, DemoTrader)

    # Without two-key confirmation, production execution is still strictly refused
    demo_settings = BotSettings(
        _env_file=None,
        db_path=tmp_path / "live_dry.sqlite",
        enable_diversified_maker=True,
    )
    with pytest.raises(SafetyViolationError):
        assert_production_execution(demo_settings, dry_run=True)

    # Dry-run LiveTrader with production settings inherits _prev_vols and diversified concurrency flag
    prod_settings = BotSettings(
        _env_file=None,
        db_path=tmp_path / "live_dry.sqlite",
        trading_base_url="https://external-api.kalshi.com/trade-api/v2",
        market_data_base_url="https://external-api.kalshi.com/trade-api/v2",
        enable_diversified_maker=True,
        safety=SafetyLimits(
            _env_file=None,
            trading_env="production",
            live_production_confirmation=LIVE_PRODUCTION_CONFIRM_PHRASE,
            max_single_market_exposure_dollars=15.0,
        ),
        strategy=StrategyConfig(_env_file=None, ladder_levels=2),
    )
    with LiveTrader(prod_settings, dry_run=True, verify_clock=False) as lt:
        assert hasattr(lt, "_prev_vols")
        assert isinstance(lt._prev_vols, dict)
        assert lt.settings.enable_diversified_maker is True
        assert lt.settings.strategy.ladder_levels == 2
