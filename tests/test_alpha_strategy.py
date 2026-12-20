"""Regression & zero-lookahead invariance tests for the opt-in Live-Informed Alpha Strategy."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from kalshi_weather.alpha_strategy import (
    AlphaStrategyConfig,
    apply_alpha_liquidity_clip,
    build_live_alpha_config,
    compute_alpha_market_budget,
    evaluate_alpha_opportunity,
    recalibrate_rain_flb,
    simulate_alpha_tape_portfolio,
    verify_alpha_future_invariance,
)
from kalshi_weather.config import StrategyConfig
from kalshi_weather.pilot100.replay import Scenario


def _base_strat_cfg() -> StrategyConfig:
    return StrategyConfig(
        _env_file=None,
        kelly_fraction=0.85,
        maker_safety_margin=0.02,
        max_dollars_per_trade=30.0,
        max_region_exposure_dollars=50.0,
        aggressive_longshot_maker=True,
        trade_rain_markets=True,
        enable_favorite_buy_maker=True,
        enable_dsm_bond_channel=True,
        ladder_levels=2,
        enable_live_informed_alpha=True,
    )


def test_alpha_flag_disabled_by_default() -> None:
    cfg = StrategyConfig(_env_file=None)
    assert cfg.enable_live_informed_alpha is False
    assert cfg.enable_scaled_capacity is False


def test_recalibrate_rain_flb_sharpens_tails_and_preserves_mid() -> None:
    assert recalibrate_rain_flb(0.50, rain_gamma=1.18) == pytest.approx(0.50, abs=1e-6)
    assert recalibrate_rain_flb(0.80, rain_gamma=1.18) > 0.80
    assert recalibrate_rain_flb(0.20, rain_gamma=1.18) < 0.20
    # Extreme pinned probabilities outside [0.03, 0.97] remain unchanged
    assert recalibrate_rain_flb(0.01, rain_gamma=1.18) == pytest.approx(0.01, abs=1e-6)
    assert recalibrate_rain_flb(0.99, rain_gamma=1.18) == pytest.approx(0.99, abs=1e-6)


def test_favorite_buy_unlocked_even_when_raw_below_080() -> None:
    now = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    prop, seg = evaluate_alpha_opportunity(
        market_ticker="KXHIGHTNYC-26DEC14-B45.5",
        series_ticker="KXHIGHTNYC",
        event_ticker="KXHIGHTNYC-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.72,
        raw_model_prob_yes=0.38,  # legacy fav_buy_ok required >=0.80 and skipped this!
        yes_bid=0.68,
        yes_ask=0.71,
        close_time_iso="2026-12-15T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/New_York",
        yes_bid_size=50.0,
        yes_ask_size=50.0,
        prev_mid_price=0.695,
    )
    assert prop.action == "PLACE_MAKER"
    assert prop.is_maker is True
    assert prop.side == "bid"
    assert prop.limit_price == pytest.approx(0.69)
    assert seg == "KXHIGH_FAV_BUY"
    assert prop.contracts >= 24  # 24% tier budget (~$24 / $0.69 = 34 cts)


def test_blind_temp_sell_is_blocked_unless_dsm_locked() -> None:
    # Morning KXHIGH longshot ask: previously allowed before 14:00 LST, now DSM-only.
    morning = datetime(2026, 12, 18, 16, 0, tzinfo=timezone.utc)  # 10:00 CST
    prop_morning, seg_morning = evaluate_alpha_opportunity(
        market_ticker="KXHIGHAUS-26DEC18-T69",
        series_ticker="KXHIGHAUS",
        event_ticker="KXHIGHAUS-26DEC18",
        station_icao="KAUS",
        target_date_lst="2026-12-18",
        model_prob_yes=0.08,
        raw_model_prob_yes=0.04,
        yes_bid=0.14,
        yes_ask=0.21,
        close_time_iso="2026-12-19T06:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=morning,
        tz_name="America/Chicago",
        obs_physically_locked=False,
        obs_is_dsm_confirmed=False,
        yes_bid_size=30.0,
        yes_ask_size=30.0,
        prev_mid_price=0.175,
    )
    assert prop_morning.action == "SKIP"
    assert seg_morning == "SKIP"


def test_late_d0_blind_temp_sell_is_blocked_unless_dsm_locked() -> None:
    # 2026-12-18T20:48Z = 14:48 CST (Austin afternoon peak heating — exact live blowup window!)
    now = datetime(2026, 12, 18, 20, 48, tzinfo=timezone.utc)
    prop_blocked, seg_blocked = evaluate_alpha_opportunity(
        market_ticker="KXHIGHAUS-26DEC18-T69",
        series_ticker="KXHIGHAUS",
        event_ticker="KXHIGHAUS-26DEC18",
        station_icao="KAUS",
        target_date_lst="2026-12-18",
        model_prob_yes=0.12,
        raw_model_prob_yes=0.05,
        yes_bid=0.14,
        yes_ask=0.21,
        close_time_iso="2026-12-19T06:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/Chicago",
        obs_physically_locked=False,
        obs_is_dsm_confirmed=False,
        yes_bid_size=30.0,
        yes_ask_size=30.0,
        prev_mid_price=0.175,
    )
    assert prop_blocked.action == "SKIP"
    assert seg_blocked == "SKIP"

    # When officially DSM-confirmed and physically locked, bond sell is still allowed!
    prop_dsm, _ = evaluate_alpha_opportunity(
        market_ticker="KXHIGHAUS-26DEC18-T69",
        series_ticker="KXHIGHAUS",
        event_ticker="KXHIGHAUS-26DEC18",
        station_icao="KAUS",
        target_date_lst="2026-12-18",
        model_prob_yes=0.02,
        raw_model_prob_yes=0.01,
        yes_bid=0.04,
        yes_ask=0.08,
        close_time_iso="2026-12-19T06:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/Chicago",
        obs_physically_locked=True,
        obs_is_dsm_confirmed=True,
        yes_bid_size=30.0,
        yes_ask_size=30.0,
        prev_mid_price=0.06,
    )
    assert prop_dsm.action == "PLACE_MAKER"
    assert prop_dsm.side == "ask"


def test_anti_toxic_blocks_falling_knife_favorite_buy() -> None:
    now = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    prop, _ = evaluate_alpha_opportunity(
        market_ticker="KXHIGHTNYC-26DEC14-B45.5",
        series_ticker="KXHIGHTNYC",
        event_ticker="KXHIGHTNYC-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.72,
        raw_model_prob_yes=0.45,
        yes_bid=0.68,
        yes_ask=0.71,
        close_time_iso="2026-12-15T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/New_York",
        yes_bid_size=10.0,
        yes_ask_size=100.0,  # heavy ask pressure -> imb = -0.82 < -0.30
        prev_mid_price=0.74,  # mid fell -4.5c!
    )
    assert prop.action == "SKIP"
    assert "anti_buy" in (prop.reason or "")


def test_rain_expanded_sell_fires_at_4c_raw_edge_and_strictly_maker() -> None:
    now = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)
    prop, seg = evaluate_alpha_opportunity(
        market_ticker="KXRAIN-26DEC15-CLE",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-26DEC15",
        station_icao="KCLE",
        target_date_lst="2026-12-15",
        model_prob_yes=0.26,
        raw_model_prob_yes=0.22,  # 5c raw edge vs 27c ask (legacy required 8c!)
        yes_bid=0.25,
        yes_ask=0.28,
        close_time_iso="2026-12-16T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/New_York",
        yes_bid_size=40.0,
        yes_ask_size=40.0,
        prev_mid_price=0.265,
    )
    assert prop.action == "PLACE_MAKER"
    assert prop.is_maker is True
    assert prop.side == "ask"
    assert prop.limit_price == pytest.approx(0.27)
    assert seg == "KXRAIN_ASK_EXP"


def test_default_favorite_clip_is_24_percent() -> None:
    acfg = AlphaStrategyConfig()
    assert acfg.fav_target_pct == pytest.approx(0.24)
    assert acfg.max_market_pct == pytest.approx(0.24)
    assert acfg.require_dsm_lock_for_temp_asks is True
    assert acfg.ladder_levels == 1
    fav_bud = compute_alpha_market_budget(
        eff_bankroll=100.0, fair_prob_yes=0.72, side="bid", limit_price=0.69,
        series_ticker="KXHIGHTNYC", segment="KXHIGH_FAV_BUY", alpha_cfg=acfg,
    )
    assert float(fav_bud) == pytest.approx(24.0)


def test_risk_tier_budget_caps_negative_skew_asks_below_favorites() -> None:
    acfg = AlphaStrategyConfig(bankroll_dollars=100.0, max_market_pct=0.15, fav_target_pct=0.15, temp_ask_max_pct=0.08)
    fav_bud = compute_alpha_market_budget(
        eff_bankroll=100.0, fair_prob_yes=0.72, side="bid", limit_price=0.69,
        series_ticker="KXHIGHTNYC", segment="KXHIGH_FAV_BUY", alpha_cfg=acfg,
    )
    ask_bud = compute_alpha_market_budget(
        eff_bankroll=100.0, fair_prob_yes=0.06, side="ask", limit_price=0.10,
        series_ticker="KXHIGHTNYC", segment="KXHIGH_ASK_BASE", alpha_cfg=acfg,
    )
    assert float(fav_bud) == pytest.approx(15.0)
    assert float(ask_bud) <= 8.0 + 1e-6


def test_synthetic_tape_simulation_topup_invariants_and_future_invariance() -> None:
    """Verify collateral invariants, partial-fill top-up cap, and bit-for-bit zero lookahead."""
    base_ts = 1797200000.0
    close_ts = base_ts + 12 * 3600
    settle_ts = base_ts + 18 * 3600
    tk = "KXHIGHTNYC-26DEC14-B45.5"

    sweeps = []
    for i in range(6):
        t = base_ts + i * 1800.0
        sweeps.append(
            (
                t + 60.0,
                t,
                [
                    {
                        "ticker": tk,
                        "series_ticker": "KXHIGHTNYC",
                        "event_ticker": "KXHIGHTNYC-26DEC14",
                        "station_icao": "KNYC",
                        "day": "2026-12-14",
                        "tz": "America/New_York",
                        "bid": 0.68,
                        "ask": 0.71,
                        "bsz": 50.0,
                        "asz": 50.0,
                        "close_iso": datetime.fromtimestamp(close_ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "fee_type": "quadratic",
                        "fee_multiplier": 1.0,
                        "fair": 0.72,
                        "raw": 0.40,
                        "mid_sum": 1.03,
                        "prev_mid": 0.695,
                        "locked": False,
                        "dsm": False,
                        "sample_count": 20,
                        "close_ts": close_ts,
                        "settle_ts": settle_ts,
                        "avail_ts": settle_ts,
                        "result": "yes",
                        "dv_prev": 50.0,
                    }
                ],
            )
        )

    # Small partial prints across two sweeps so partial-fill top-up executes cleanly without exceeding $15 cap
    tape = {
        tk: [
            [base_ts + 120.0, "no", 0.69, 5.0, "p1"],
            [base_ts + 1920.0, "no", 0.69, 10.0, "p2"],
            [base_ts + 3720.0, "no", 0.69, 100.0, "p3"],
        ]
    }
    sc = Scenario("displayed_queue", latency=2, extra_ahead=0, through_only=False, cost_cents=0, ttl=900)
    acfg = AlphaStrategyConfig(bankroll_dollars=100.0, max_market_pct=0.15, fav_target_pct=0.15)

    res = simulate_alpha_tape_portfolio(sweeps, ["2026-12-14"], tape, sc, acfg)
    assert res["fills"] >= 2  # topped up across sweeps
    assert res["total_collateral_dollars"] <= 15.0 + 1e-6  # strictly bounded by 15% market cap
    assert res["net_dollars"] > 0.0

    inv = verify_alpha_future_invariance(sweeps, ["2026-12-14"], tape, acfg)
    assert inv["passed"] is True
    assert inv["orders_before_cutoff"] > 0


def test_topup_price_guard_blocks_worse_restack_and_stays_off_by_default() -> None:
    """Default top-up still restacks; the opt-in guard skips a worse YES bid."""
    base_ts = 1797200000.0
    close_ts = base_ts + 12 * 3600
    settle_ts = base_ts + 18 * 3600
    tk = "KXHIGHTNYC-26DEC14-B45.5"

    def _item(bid: float, ask: float) -> dict:
        return {
            "ticker": tk,
            "series_ticker": "KXHIGHTNYC",
            "event_ticker": "KXHIGHTNYC-26DEC14",
            "station_icao": "KNYC",
            "day": "2026-12-14",
            "tz": "America/New_York",
            "bid": bid,
            "ask": ask,
            "bsz": 50.0,
            "asz": 50.0,
            "close_iso": datetime.fromtimestamp(close_ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fee_type": "quadratic",
            "fee_multiplier": 1.0,
            "fair": 0.78,
            "raw": 0.40,
            "mid_sum": 1.03,
            "prev_mid": bid,
            "locked": False,
            "dsm": False,
            "sample_count": 20,
            "close_ts": close_ts,
            "settle_ts": settle_ts,
            "avail_ts": settle_ts,
            "result": "yes",
            "dv_prev": 50.0,
        }

    sweeps = [
        (base_ts + 60.0, base_ts, [_item(0.68, 0.71)]),
        (base_ts + 1860.0, base_ts + 1800.0, [_item(0.70, 0.73)]),
        (base_ts + 3660.0, base_ts + 3600.0, [_item(0.70, 0.73)]),
    ]
    tape = {
        tk: [
            [base_ts + 120.0, "no", 0.67, 5.0, "p1"],
            [base_ts + 1920.0, "no", 0.69, 20.0, "p2"],
            [base_ts + 3720.0, "no", 0.69, 20.0, "p3"],
        ]
    }
    sc = Scenario("displayed_queue", latency=2, extra_ahead=0, through_only=False, cost_cents=0, ttl=900)
    open_cfg = AlphaStrategyConfig(bankroll_dollars=100.0, max_market_pct=0.15, fav_target_pct=0.15)
    guarded = AlphaStrategyConfig(
        bankroll_dollars=100.0,
        max_market_pct=0.15,
        fav_target_pct=0.15,
        topup_require_non_worsening_price=True,
    )
    open_res = simulate_alpha_tape_portfolio(sweeps, ["2026-12-14"], tape, sc, open_cfg)
    guard_res = simulate_alpha_tape_portfolio(sweeps, ["2026-12-14"], tape, sc, guarded)
    assert open_res["fills"] >= 2
    assert guard_res["fills"] < open_res["fills"]
    assert AlphaStrategyConfig().topup_require_non_worsening_price is False


def test_alpha_respects_existing_resting_order_stale_d0_obs_and_max_dollars_cap() -> None:
    # 1. Existing resting order blocks duplicate stacking
    now = datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc)  # 11:00 EST (post-10h cutoff for KXHIGH)
    prop_dup, _ = evaluate_alpha_opportunity(
        market_ticker="KXHIGHTNYC-26DEC14-B45.5",
        series_ticker="KXHIGHTNYC",
        event_ticker="KXHIGHTNYC-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.72,
        raw_model_prob_yes=0.40,
        yes_bid=0.68,
        yes_ask=0.71,
        close_time_iso="2026-12-15T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        has_existing_position_or_order=True,
        now=now,
        tz_name="America/New_York",
    )
    assert prop_dup.action == "SKIP"

    # 2. Stale D0 observation (> 20m) blocks post-cutoff temperature entry
    prop_stale, _ = evaluate_alpha_opportunity(
        market_ticker="KXHIGHTNYC-26DEC14-B45.5",
        series_ticker="KXHIGHTNYC",
        event_ticker="KXHIGHTNYC-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.72,
        raw_model_prob_yes=0.40,
        yes_bid=0.68,
        yes_ask=0.71,
        close_time_iso="2026-12-15T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/New_York",
        latest_obs_age_minutes=35.0,
        max_d0_obs_age_minutes=20.0,
    )
    assert prop_stale.action == "SKIP"
    assert "Stale D0" in prop_stale.reason

    # 3. Respects tighter cfg.max_dollars_per_trade cap (e.g. $9.00 live cap)
    tight_cfg = StrategyConfig(
        _env_file=None,
        kelly_fraction=0.85,
        maker_safety_margin=0.02,
        max_dollars_per_trade=9.0,
        max_region_exposure_dollars=40.0,
        aggressive_longshot_maker=True,
        trade_rain_markets=True,
        enable_favorite_buy_maker=True,
        enable_dsm_bond_channel=True,
        ladder_levels=2,
        enable_live_informed_alpha=True,
    )
    prop_capped, seg = evaluate_alpha_opportunity(
        market_ticker="KXHIGHTNYC-26DEC14-B45.5",
        series_ticker="KXHIGHTNYC",
        event_ticker="KXHIGHTNYC-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.72,
        raw_model_prob_yes=0.40,
        yes_bid=0.68,
        yes_ask=0.71,
        close_time_iso="2026-12-15T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=tight_cfg,
        now=now,
        tz_name="America/New_York",
        latest_obs_age_minutes=5.0,
        max_d0_obs_age_minutes=20.0,
    )
    assert prop_capped.action == "PLACE_MAKER"
    assert seg == "KXHIGH_FAV_BUY"
    assert prop_capped.max_loss_dollars <= 9.0 + 1e-6


def test_alpha_blocks_non_dsm_lowt_ask_base_while_allowing_dsm_bond_and_lowt_fav_buy() -> None:
    """Default AlphaStrategyConfig drops negative-EV KXLOWT_ASK_BASE but preserves DSM locks and KXLOWT_FAV_BUY."""
    now = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc)
    # Non-DSM KXLOWT longshot sell -> skipped by default
    prop_skip, seg_skip = evaluate_alpha_opportunity(
        market_ticker="KXLOWTOKC-26DEC20-B31.5",
        series_ticker="KXLOWTOKC",
        event_ticker="KXLOWTOKC-26DEC20",
        station_icao="KOKC",
        target_date_lst="2026-12-20",
        model_prob_yes=0.05,
        raw_model_prob_yes=0.03,
        yes_bid=0.03,
        yes_ask=0.15,
        close_time_iso="2026-12-21T06:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/Chicago",
        obs_physically_locked=False,
        obs_is_dsm_confirmed=False,
    )
    assert prop_skip.action == "SKIP"
    assert seg_skip == "SKIP"

    # KXLOWT favorite BUY YES -> still allowed!
    prop_fav, seg_fav = evaluate_alpha_opportunity(
        market_ticker="KXLOWTNYC-26DEC19-B33.5",
        series_ticker="KXLOWTNYC",
        event_ticker="KXLOWTNYC-26DEC19",
        station_icao="KNYC",
        target_date_lst="2026-12-19",
        model_prob_yes=0.64,
        raw_model_prob_yes=0.45,
        yes_bid=0.55,
        yes_ask=0.61,
        close_time_iso="2026-12-20T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/New_York",
        yes_bid_size=25.0,
        yes_ask_size=25.0,
        prev_mid_price=0.58,
    )
    assert prop_fav.action == "PLACE_MAKER"
    assert seg_fav == "KXLOWT_FAV_BUY"


def test_alpha_blocks_dawn_low_favorite_when_five_min_obs_are_stale() -> None:
    """A stale five-minute observation blocks a low entry at dawn."""
    dawn = datetime(2026, 12, 20, 11, 37, tzinfo=timezone.utc)  # 5.62 LST hours in Chicago
    common = dict(
        market_ticker="KXLOWTDAL-26DEC20-B39.5",
        series_ticker="KXLOWTDAL",
        event_ticker="KXLOWTDAL-26DEC20",
        station_icao="KDFW",
        target_date_lst="2026-12-20",
        model_prob_yes=0.864,
        raw_model_prob_yes=0.47,
        yes_bid=0.80,
        yes_ask=0.95,
        close_time_iso="2026-12-21T06:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=60,
        cfg=_base_strat_cfg(),
        now=dawn,
        tz_name="America/Chicago",
        yes_bid_size=25.0,
        yes_ask_size=25.0,
        prev_mid_price=0.86,
        max_d0_obs_age_minutes=30.0,
    )
    stale, _ = evaluate_alpha_opportunity(**common, latest_obs_age_minutes=32.9)
    assert stale.action == "SKIP"
    assert "Stale D0 station observation" in stale.reason

    overnight = dict(common)
    overnight["now"] = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)  # 3.0 LST hours
    early, _ = evaluate_alpha_opportunity(**overnight, latest_obs_age_minutes=32.9)
    assert "Stale D0 station observation" not in (early.reason or "")


def test_scaled_capacity_profile_is_opt_in_and_keeps_default_clips() -> None:
    default = AlphaStrategyConfig()
    assert default.fav_target_pct == pytest.approx(0.24)
    assert default.rain_target_pct == pytest.approx(0.15)
    assert default.fav_allow_lowt is True
    assert default.rain_flb_gamma == pytest.approx(1.18)
    assert default.enable_rain_buy_expansion is False
    assert default.enable_temp_mid_buy is False
    assert default.liquidity_clip_mult is None
    assert default.topup_require_non_worsening_price is False

    small = AlphaStrategyConfig.scaled_capacity(100.0)
    assert small.fav_target_pct == pytest.approx(0.24)
    assert small.max_region_pct == pytest.approx(0.40)
    assert small.liquidity_clip_mult == pytest.approx(2.0)
    assert small.rain_liquidity_clip_mult == pytest.approx(4.0)
    assert small.allow_partial_topup is True
    assert small.topup_require_non_worsening_price is False

    quarter = AlphaStrategyConfig.scaled_capacity(250.0)
    assert quarter.allow_partial_topup is True
    assert quarter.topup_require_non_worsening_price is True
    assert quarter.liquidity_clip_mult == pytest.approx(2.5)

    mid_small = AlphaStrategyConfig.scaled_capacity(500.0)
    assert mid_small.allow_partial_topup is True
    assert mid_small.topup_require_non_worsening_price is True
    assert mid_small.liquidity_clip_mult == pytest.approx(3.0)
    assert mid_small.max_region_pct == pytest.approx(0.23)

    still_small = AlphaStrategyConfig.scaled_capacity(750.0)
    assert still_small.fav_target_pct == pytest.approx(0.24)
    assert still_small.liquidity_clip_mult == pytest.approx(3.0)
    assert still_small.topup_require_non_worsening_price is True

    mid = AlphaStrategyConfig.scaled_capacity(1000.0)
    assert mid.rain_flb_gamma == pytest.approx(1.19)
    assert mid.fav_target_pct == pytest.approx(0.02)
    assert mid.rain_target_pct == pytest.approx(0.25)
    assert mid.allow_partial_topup is True
    assert mid.topup_require_non_worsening_price is True
    assert mid.liquidity_clip_mult is None
    assert mid.fav_allow_lowt is False

    scaled = AlphaStrategyConfig.scaled_capacity(10000.0)
    assert scaled.bankroll_dollars == pytest.approx(10000.0)
    assert scaled.fav_target_pct == pytest.approx(0.02)
    assert scaled.rain_target_pct == pytest.approx(0.25)
    assert scaled.max_market_pct == pytest.approx(0.25)
    assert scaled.max_region_pct == pytest.approx(0.22)
    assert scaled.rain_flb_gamma == pytest.approx(1.19)
    assert scaled.rain_ask_max_price == pytest.approx(0.45)
    assert scaled.rain_ask_min_raw_edge == pytest.approx(0.06)
    fav_bud = compute_alpha_market_budget(
        eff_bankroll=10000.0, fair_prob_yes=0.72, side="bid", limit_price=0.69,
        series_ticker="KXHIGHTNYC", segment="KXHIGH_FAV_BUY", alpha_cfg=scaled,
    )
    rain_bud = compute_alpha_market_budget(
        eff_bankroll=10000.0, fair_prob_yes=0.20, side="ask", limit_price=0.30,
        series_ticker="KXRAIN", segment="KXRAIN_ASK_EXP", alpha_cfg=scaled,
    )
    assert float(fav_bud) == pytest.approx(200.0)
    assert float(rain_bud) <= 2500.0 + 1e-6

    huge = AlphaStrategyConfig.scaled_capacity(20000.0)
    assert huge.enable_temp_favorite_buy is False
    assert huge.allow_partial_topup is True
    assert huge.topup_require_non_worsening_price is True
    assert huge.max_region_pct == pytest.approx(0.16)


def test_live_alpha_config_keeps_default_path_and_selects_scaled_tier() -> None:
    default_live = build_live_alpha_config(
        account_equity=117.57,
        include_rain=True,
        enable_temp_favorite_buy=True,
        ladder_levels=1,
        min_minutes_to_close=90.0,
        enable_scaled_capacity=False,
    )
    baseline = AlphaStrategyConfig(
        include_rain=True,
        enable_temp_favorite_buy=True,
        ladder_levels=1,
        min_minutes_to_close=90.0,
    )
    assert default_live == baseline
    assert default_live.liquidity_clip_mult is None
    assert default_live.topup_require_non_worsening_price is False

    scaled_live = build_live_alpha_config(
        account_equity=117.57,
        include_rain=True,
        enable_temp_favorite_buy=True,
        ladder_levels=1,
        min_minutes_to_close=90.0,
        enable_scaled_capacity=True,
    )
    quarter = AlphaStrategyConfig.scaled_capacity(117.57)
    assert scaled_live.bankroll_dollars == pytest.approx(117.57)
    assert scaled_live.max_region_pct == pytest.approx(quarter.max_region_pct)
    assert scaled_live.liquidity_clip_mult == pytest.approx(2.5)
    assert scaled_live.rain_liquidity_clip_mult == pytest.approx(5.0)
    assert scaled_live.topup_require_non_worsening_price is True
    assert scaled_live.fav_target_pct == pytest.approx(0.24)
    assert scaled_live.rain_flb_gamma == pytest.approx(1.18)

    rain_only = build_live_alpha_config(
        account_equity=20000.0,
        include_rain=True,
        enable_temp_favorite_buy=True,
        ladder_levels=1,
        min_minutes_to_close=90.0,
        enable_scaled_capacity=True,
    )
    assert rain_only.enable_temp_favorite_buy is False
    assert rain_only.max_region_pct == pytest.approx(0.16)


def test_liquidity_clip_is_inactive_by_default_and_caps_when_enabled() -> None:
    default = AlphaStrategyConfig()
    assert apply_alpha_liquidity_clip(
        80, displayed_size=10.0, series_ticker="KXHIGHTNYC", alpha_cfg=default
    ) == 80
    clipped = AlphaStrategyConfig(liquidity_clip_mult=2.0, rain_liquidity_clip_mult=4.0, min_liquidity_clip_contracts=5)
    assert apply_alpha_liquidity_clip(
        80, displayed_size=10.0, series_ticker="KXHIGHTNYC", alpha_cfg=clipped
    ) == 20
    assert apply_alpha_liquidity_clip(
        80, displayed_size=10.0, series_ticker="KXRAIN", alpha_cfg=clipped
    ) == 40


def test_optional_mid_buy_stays_off_unless_enabled() -> None:
    now = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
    kwargs = dict(
        market_ticker="KXHIGHTNYC-26DEC14-B45.5",
        series_ticker="KXHIGHTNYC",
        event_ticker="KXHIGHTNYC-26DEC14",
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        model_prob_yes=0.48,
        raw_model_prob_yes=0.40,
        yes_bid=0.40,
        yes_ask=0.44,
        close_time_iso="2026-12-15T05:00:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=100.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=95.0,
        max_contracts_per_order=100,
        cfg=_base_strat_cfg(),
        now=now,
        tz_name="America/New_York",
        yes_bid_size=25.0,
        yes_ask_size=25.0,
        prev_mid_price=0.42,
    )
    prop_off, seg_off = evaluate_alpha_opportunity(**kwargs)
    assert prop_off.action == "SKIP"
    assert seg_off == "SKIP"
    prop_on, seg_on = evaluate_alpha_opportunity(
        **kwargs, alpha_cfg=AlphaStrategyConfig(enable_temp_mid_buy=True, enable_temp_favorite_buy=False)
    )
    assert prop_on.action == "PLACE_MAKER"
    assert seg_on == "KXHIGH_MID_BUY"



@pytest.mark.parametrize("fault", ["valid", "crossed", "missing", "one_sided", "no_edge",
                                   "committed", "stale", "duplicate", "momentum", "near_close"])
def test_full_alpha_wide_market_still_needs_an_executable_signal(fault):
    cfg = build_live_alpha_config(account_equity=100, include_rain=True, enable_temp_favorite_buy=True,
                                  ladder_levels=1, min_minutes_to_close=90,
                                  enable_scaled_capacity=True, full_alpha=True)
    args = dict(market_ticker="KXHIGHTNYC-26DEC14-B45.5", series_ticker="KXHIGHTNYC",
                event_ticker="KXHIGHTNYC-26DEC14", station_icao="KNYC", target_date_lst="2026-12-14",
                model_prob_yes=.72, raw_model_prob_yes=.64, yes_bid=.55, yes_ask=.99,
                close_time_iso="2026-12-15T05:00:00Z", fee_type="quadratic", fee_multiplier=1.,
                bankroll_dollars=100., current_region_exposure=0., current_total_exposure=0.,
                max_open_exposure_dollars=95., max_contracts_per_order=3, cfg=_base_strat_cfg(),
                now=datetime(2026, 12, 14, 16, tzinfo=timezone.utc), tz_name="America/New_York",
                yes_bid_size=50., yes_ask_size=50., latest_obs_age_minutes=3, max_d0_obs_age_minutes=30)
    legacy, _ = evaluate_alpha_opportunity(**args)
    assert legacy.action == "SKIP" and "Spread too wide" in legacy.reason
    args.update({
        "valid": {}, "crossed": dict(yes_ask=.50), "missing": dict(yes_ask=None),
        "one_sided": dict(yes_bid=0.), "no_edge": dict(model_prob_yes=.55),
        "committed": dict(current_total_exposure=95.), "stale": dict(latest_obs_age_minutes=35),
        "duplicate": dict(has_existing_position_or_order=True), "momentum": dict(prev_mid_price=.85),
        "near_close": dict(close_time_iso="2026-12-14T16:12:00Z"),
    }[fault])
    proposal, _ = evaluate_alpha_opportunity(**args, alpha_cfg=cfg)
    if fault == "valid":
        assert proposal.action == "PLACE_MAKER" and proposal.is_maker
        assert proposal.side == "bid" and proposal.limit_price == .56 and proposal.contracts == 3
    else:
        assert proposal.action == "SKIP" and proposal.contracts == 0


def test_full_alpha_uses_funded_limits_without_extra_count_ceiling():
    import math
    from types import SimpleNamespace
    from kalshi_weather.demo_trader import DemoTrader

    t = SimpleNamespace(settings=SimpleNamespace(enable_diversified_maker=True))
    kw = dict(use_prod_oracle=False, total_exposure=32., effective_max_exposure=95., ladder_levels=1)
    limits = DemoTrader._maker_quote_limits
    assert limits(t, full_alpha=True, **kw) == (math.inf, math.inf)
    assert limits(t, full_alpha=False, **kw) == (6, 12)
    t.settings.enable_diversified_maker = False
    assert limits(t, full_alpha=False, **kw) == (4, 10)
    kw["use_prod_oracle"] = True
    assert limits(t, full_alpha=False, **kw) == (0, 2)
