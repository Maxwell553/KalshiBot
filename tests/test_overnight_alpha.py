"""Dec 19 trading policy, isolated from production credentials and order clients."""
from datetime import datetime, timezone
import math
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from kalshi_weather.alpha_strategy import AlphaStrategyConfig, apply_alpha_liquidity_clip
from kalshi_weather.config import BotSettings, StrategyConfig, load_settings
from kalshi_weather.demo_trader import AlphaPolicy, DemoTrader
from kalshi_weather.scaling import MarkoutMonitor, ScalingProfile


def settings_for(**overrides):
    params = dict(enable_live_informed_alpha=True, enable_overnight_alpha=True,
                  enable_scaled_capacity=False, trade_rain_markets=True, ladder_levels=1,
                  enable_favorite_buy_maker=True, min_minutes_to_close=90)
    params.update(overrides)
    return BotSettings(_env_file=None, enable_diversified_maker=True,
                       strategy=StrategyConfig(_env_file=None, **params))


def test_overnight_is_opt_in_and_loads_from_nested_env(tmp_path):
    assert not StrategyConfig(_env_file=None).enable_overnight_alpha
    path = tmp_path / "demo.env"
    path.write_text(
        "KALSHI_ENABLE_LIVE_INFORMED_ALPHA=true\nKALSHI_ENABLE_OVERNIGHT_ALPHA=true\n"
        "KALSHI_ENABLE_SCALED_CAPACITY=false\nKALSHI_ENABLE_DIVERSIFIED_MAKER=true\n"
        "KALSHI_ENABLE_FAVORITE_BUY_MAKER=true\nKALSHI_TRADE_RAIN_MARKETS=true\n"
        "KALSHI_MIN_MINUTES_TO_CLOSE=90\nKALSHI_LADDER_LEVELS=1\n"
    )
    settings = load_settings(path)
    assert "demo" in settings.trading_base_url
    assert AlphaPolicy.select(settings, production_full=True) == AlphaPolicy(True, True, False)


@pytest.mark.parametrize("change", [
    dict(enable_scaled_capacity=True), dict(enable_live_informed_alpha=False),
    dict(use_prod_reference_oracle=True), dict(enable_favorite_buy_maker=False),
    dict(trade_rain_markets=False), dict(ladder_levels=2), dict(min_minutes_to_close=45),
])
def test_conflicting_profiles_rejected(change):
    with pytest.raises(ValidationError, match="Overnight alpha"):
        settings_for(**change)


@pytest.mark.parametrize("change", [dict(enable_diversified_maker=False), dict(mirror_public_makers=True)])
def test_reject_other_maker_modes(change):
    with pytest.raises(ValidationError, match="Overnight alpha"):
        BotSettings(_env_file=None, strategy=settings_for().strategy, **change)


@pytest.mark.parametrize("equity", [90, 100, 118, 1000])
def test_overnight_uses_original_channels_clips_and_limits(equity):
    settings = settings_for()
    policy = AlphaPolicy.select(settings, production_full=True)
    cfg = policy.quote_config(settings, equity)
    assert cfg == AlphaStrategyConfig()
    assert (cfg.fav_min_price, cfg.fav_max_price, cfg.fav_target_pct) == (.55, .96, .24)
    assert cfg.require_dsm_lock_for_temp_asks and cfg.rain_target_pct == .15
    assert cfg.max_maker_spread == .40 and cfg.ladder_levels == 1
    assert apply_alpha_liquidity_clip(35, displayed_size=1, series_ticker="KXHIGHNY", alpha_cfg=cfg) == 35
    kw = dict(use_prod_oracle=False, total_exposure=25, effective_max_exposure=95, ladder_levels=1)
    trader = SimpleNamespace(settings=settings)
    assert DemoTrader._maker_quote_limits(trader, full_alpha=policy.expanded, **kw) == (6, 12)
    scaled = settings_for(enable_overnight_alpha=False, enable_scaled_capacity=True)
    modern = AlphaPolicy.select(scaled, production_full=True)
    assert modern.quote_config(scaled, equity).max_maker_spread is None
    assert modern.pooled_feedback
    assert DemoTrader._maker_quote_limits(trader, full_alpha=modern.expanded, **kw) == (math.inf, math.inf)


def test_overnight_feedback_is_per_segment_with_loss_gate_and_margin():
    policy = AlphaPolicy.select(settings_for(), production_full=True)
    monitor = MarkoutMonitor(ScalingProfile(markout_min_samples=2))
    now = datetime(2026, 12, 19, 23, tzinfo=timezone.utc)
    for i in range(4):
        rec = monitor.record_fill(market_ticker="T", segment="TEMP_FAVORITE_BUY",
                                  side="bid", fill_price=.70, contracts=2, model_prob=.7,
                                  fill_ts=now.isoformat(), fill_id=str(i))
        rec.markout_5m = -.09
    kw = dict(alpha=policy.pooled_feedback, sizing_only=policy.expanded,
              now=now, cooldown_probe_hours=2.0)
    assert monitor.entry_throttle("TEMP_FAVORITE_BUY", price=.70, **kw).status == "DISABLED"
    assert monitor.entry_throttle("TEMP_MID_BUY", price=.60, **kw).sample_count == 0
    assert DemoTrader._markout_extra_margin_blocks(
        use_live_informed_alpha=policy.pooled_feedback, net_ev_per_contract=.013, extra_margin_dollars=.02
    )


def test_original_take_profit_threshold_and_salvage_exception():
    target = DemoTrader._real_world_tp_exit_target
    assert target(safe_hold_floor=.945, avg_cost=.77, overnight=True) is None
    assert target(safe_hold_floor=.945, avg_cost=.77) == .96
    assert target(safe_hold_floor=.73, avg_cost=.60, overnight=True) == .79
    quote = DemoTrader._passive_exit_worth_quoting
    kw = dict(tp_qty=3, expected_exit_val=.93)
    assert not quote(tp_mode="PASSIVE-TP-RW", overnight=True, **kw)
    assert quote(tp_mode="PASSIVE-TP-RW", **kw)
    assert quote(tp_mode="PASSIVE-SALVAGE", overnight=True, **kw)
    assert quote(tp_mode="PASSIVE-TP-RW", tp_qty=4, expected_exit_val=.6, overnight=True)


@pytest.mark.parametrize("qty,bid,ask,target,touch", [(5, .70, .72, .80, .72), (-5, .28, .30, .20, .28)])
def test_overnight_avoids_new_touch_repricing(qty, bid, ask, target, touch):
    args = dict(qty=qty, avg_cost=.60, best_yes_bid=bid, best_yes_ask=ask)
    fallback = DemoTrader._dead_zone_close_yes_price
    join = DemoTrader._tp_join_touch_if_behind
    assert fallback(**args) == touch
    assert fallback(overnight=True, **args) is None
    assert join(target_tp_yes=target, **args) == touch
    assert join(target_tp_yes=target, overnight=True, **args) is None


@pytest.mark.parametrize("mode", ["spread", "spread_depth"])
def test_overnight_entry_filters_require_explicit_profile(mode, tmp_path):
    assert settings_for().strategy.overnight_entry_filter == "original"
    with pytest.raises(ValidationError, match="require overnight"):
        settings_for(enable_overnight_alpha=False, overnight_entry_filter=mode)
    with pytest.raises(ValidationError):
        settings_for(overnight_entry_filter="invalid")
    path = tmp_path / "demo.env"
    path.write_text(
        "KALSHI_ENABLE_LIVE_INFORMED_ALPHA=true\nKALSHI_ENABLE_OVERNIGHT_ALPHA=true\n"
        "KALSHI_ENABLE_SCALED_CAPACITY=false\nKALSHI_ENABLE_DIVERSIFIED_MAKER=true\n"
        "KALSHI_ENABLE_FAVORITE_BUY_MAKER=true\nKALSHI_TRADE_RAIN_MARKETS=true\n"
        "KALSHI_MIN_MINUTES_TO_CLOSE=90\nKALSHI_LADDER_LEVELS=1\n"
        f"KALSHI_OVERNIGHT_ENTRY_FILTER={mode}\n"
    )
    settings = load_settings(path)
    policy = AlphaPolicy.select(settings, production_full=True)
    assert policy.overnight and not policy.expanded and not policy.pooled_feedback
    assert settings.strategy.overnight_entry_filter == mode
    for equity in (75, 100, 1500):
        config = policy.quote_config(settings, equity)
        assert config.max_maker_spread == .15
        assert config.require_displayed_depth == (mode == "spread_depth")
        assert config.ladder_levels == 1 and config.fav_target_pct == .24
        assert config.rain_target_pct == .15 and config.require_dsm_lock_for_temp_asks


def filtered_entry(mode, *, rain=False, ask=.83, bid_size=2.5, ask_size=2., room=95):
    from kalshi_weather.alpha_strategy import evaluate_alpha_opportunity

    settings = settings_for(overnight_entry_filter=mode)
    policy = AlphaPolicy.select(settings, production_full=True)
    return evaluate_alpha_opportunity(
        market_ticker="KXRAIN-26DEC15-CLE" if rain else "KXHIGHTNYC-26DEC14-B45.5",
        series_ticker="KXRAIN" if rain else "KXHIGHTNYC",
        event_ticker="KXRAIN-26DEC15" if rain else "KXHIGHTNYC-26DEC14",
        station_icao="KCLE" if rain else "KNYC",
        target_date_lst="2026-12-15" if rain else "2026-12-14",
        model_prob_yes=.26 if rain else .78, raw_model_prob_yes=.22 if rain else .60,
        yes_bid=.25 if rain else .68, yes_ask=.28 if rain else ask,
        yes_bid_size=bid_size, yes_ask_size=ask_size, close_time_iso="2026-12-16T05:00:00Z",
        fee_type="quadratic", fee_multiplier=1., bankroll_dollars=100.,
        current_region_exposure=0., current_total_exposure=95-room,
        max_open_exposure_dollars=95., max_contracts_per_order=60,
        cfg=settings.strategy, alpha_cfg=policy.quote_config(settings, 100),
        now=datetime(2026, 12, 14, 15, tzinfo=timezone.utc), tz_name="America/New_York",
    )[0]


@pytest.mark.parametrize("mode", ["spread", "spread_depth"])
def test_overnight_spread_at_boundary_and_above(mode):
    assert filtered_entry("original", ask=.84).action == "PLACE_MAKER"
    assert filtered_entry(mode, ask=.84).reason.startswith("Spread too wide")
    entry = filtered_entry(mode)
    assert entry.action == "PLACE_MAKER" and entry.side == "bid" and entry.is_maker
    assert entry.contracts == (5 if mode == "spread_depth" else filtered_entry("original").contracts)


def test_depth_caps_use_quoted_side_and_never_expand_risk():
    rain = filtered_entry("spread_depth", rain=True, bid_size=2., ask_size=1.7)
    assert rain.side == "ask" and rain.contracts == 6
    assert filtered_entry("spread_depth", bid_size=.5, ask_size=.5).contracts == 3
    assert filtered_entry("spread_depth", room=.75).contracts == 1
    assert filtered_entry("spread_depth", room=.5).action == "SKIP"


@pytest.mark.parametrize("size", [None, 0., -1., math.nan, math.inf])
def test_depth_requires_two_usable_sizes(size):
    for key in ("bid_size", "ask_size"):
        entry = filtered_entry("spread_depth", **{key: size})
        assert entry.action == "SKIP" and "depth" in entry.reason


@pytest.mark.parametrize("constraint", ["market/region/cash headroom", "open-cap headroom"])
@pytest.mark.parametrize("room, fit", [(.56, 3), (.14, 0)])
def test_passive_skip_log_separates_capacity_and_overnight_minimum(caplog, constraint, room, fit):
    mode = "PASSIVE-TP-RW"
    assert DemoTrader._passive_contracts_that_fit(room, .15) == fit
    assert not DemoTrader._passive_exit_worth_quoting(
        tp_mode=mode, tp_qty=fit, expected_exit_val=.85, overnight=True)
    with caplog.at_level("INFO", logger="kalshi_weather.demo_trader"):
        DemoTrader._log_passive_capacity_skip(mode, "TEST", constraint, room, .15, fit, .85)
    assert constraint in caplog.text
    if fit:
        assert "fits 3 at $0.15" in caplog.text
        assert "below overnight take-profit minimum (expected proceeds $2.55)" in caplog.text
        assert "cannot fit" not in caplog.text
    else:
        assert "cannot fit 1 contract at $0.15" in caplog.text
        assert "overnight" not in caplog.text
