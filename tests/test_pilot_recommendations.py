"""Synthetic gate checks. No exchange, credentials or shared ledger."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from kalshi_weather import shadow_orders
from kalshi_weather.config import BotSettings, SafetyLimits
from kalshi_weather.graduation import (CapacityEvidence, assess_capacity, evaluate_gate1_shadow,
                                       evaluate_gate3_segmented_scaling, evaluate_graduation_protocol)
from kalshi_weather.lockbox import LockboxGrade, compute_config_hash, package_sources
from kalshi_weather.pilot100 import forward, policy
from kalshi_weather.scaling import MarkoutMonitor


def sample():
    start = datetime.now(timezone.utc).date() - timedelta(days=30)
    days = tuple((start+timedelta(days=i), 3.) for i in range(30))
    config = dict(forward.config(), order_protocol=shadow_orders.PROTOCOL, sources=package_sources())
    grade = LockboxGrade(
        lockbox_id="synthetic", strategy_name=forward.PROTOCOL, git_commit="fixture",
        config_hash=compute_config_hash(config), freeze_date_utc=(start-timedelta(days=1)).isoformat(),
        integrity_valid=True, in_sample_trades_excluded=0, forward_trades_total=300,
        forward_trades_settled=300, signal_sweeps=1440, model_selected_orders=600,
        committed_orders=600, verified_shadow_fills=300, forward_calendar_days=30,
        forward_city_days=300, target_forward_days=30, target_city_days=200,
        forward_deployed_dollars=180., forward_net_pnl_dollars=90., forward_roi_pct=50.,
        forward_win_rate_pct=90., city_day_pnl_95pct_ci=(.1,.5), benign_fills=300, toxic_fills=0,
        series_covered=("KXHIGHNY",), ready_for_promotion=True, blockers=(),
        evidence_scope="production_shadow", capital_dollars=100., required_cash_dollars=5.,
        settlement_daily_net=tuple((d.isoformat(),p) for d,p in days))
    limits = SafetyLimits(_env_file=None, max_contracts_per_order=1, max_open_exposure_dollars=5,
                          max_single_market_exposure_dollars=1, max_daily_loss_dollars=5,
                          max_orders_per_hour=10, min_cash_reserve_dollars=80)
    settings = BotSettings(_env_file=None, safety=limits, strategy=policy.strategy())
    return settings, grade, CapacityEvidence("synthetic", 100., "production_shadow", days)


def recommendation(settings, grade, **kwargs):
    return evaluate_graduation_protocol(settings=settings, lockbox_grade=grade,
        ws_toxic_guard_verified=True, markout_monitor=MarkoutMonitor(), **kwargs)


def test_capital_cannot_exceed_the_verified_pilot():
    settings, grade, _ = sample()
    result = recommendation(settings, grade)
    assert result.current_stage == "MICRO_LIVE_ELIGIBLE"
    assert result.recommended_max_bankroll_dollars == 100
    assert result.recommended_ladder_levels == 1 and not result.unlocked_segments
    assert not result.live_authorized


@pytest.mark.parametrize("key,value", [
    ("max_contracts_per_order",2), ("max_open_exposure_dollars",5.01),
    ("max_single_market_exposure_dollars",1.01), ("min_cash_reserve_dollars",79.99),
    ("min_cash_reserve_dollars",100.), ("max_daily_loss_dollars",5.01),
    ("max_orders_per_hour",11), ("kill_switch",True), ("max_contracts_per_order",True),
])
def test_settings_drift_halts_recommendations(key,value):
    settings, grade, _ = sample()
    setattr(settings.safety, key, value)
    assert recommendation(settings,grade).recommended_max_bankroll_dollars == 0


def test_kill_file_blocks_recommendation(tmp_path):
    settings, grade, _ = sample()
    settings.safety.kill_switch_file = tmp_path / "stop"
    settings.safety.kill_switch_file.touch()
    assert recommendation(settings,grade).recommended_max_bankroll_dollars == 0


def test_pilot_identity_and_strategy_are_bound():
    settings, grade, _ = sample()
    for changes in (dict(config_hash="other"), dict(strategy_name="another"),
                    dict(capital_dollars=1000.)):
        assert recommendation(settings, replace(grade, **changes)).recommended_max_bankroll_dollars == 0
    settings.strategy.max_region_exposure_dollars=3
    assert recommendation(settings,grade).recommended_max_bankroll_dollars == 0


def test_failed_standalone_scaling_gate_recommends_zero():
    assert evaluate_gate3_segmented_scaling(markout_monitor=MarkoutMonitor(),
        max_realized_drawdown_pct=0.)[3] == 0


def test_target_must_survive_loss_of_best_day():
    _, grade, evidence = sample()
    days = tuple((day, 9. if i == 0 else 2.8) for i,(day,_) in enumerate(evidence.daily_net))
    grade = replace(grade, settlement_daily_net=tuple((d.isoformat(),v) for d,v in days),
                    forward_net_pnl_dollars=90.2)
    check = assess_capacity(replace(evidence, daily_net=days), grade, 100.)
    assert check.metrics["mean_daily_pct"] > 3 and check.metrics["mean_without_best_day_pct"] < 3
    assert not check.passed


@pytest.mark.parametrize("changes", [
    dict(ready_for_promotion="false"), dict(integrity_valid=1), dict(capital_dollars="100"),
    dict(required_cash_dollars=True), dict(city_day_pnl_95pct_ci=()),
    dict(city_day_pnl_95pct_ci=None), dict(city_day_pnl_95pct_ci=(True,2.)),
    dict(forward_net_pnl_dollars=True), dict(freeze_date_utc="bad"),
    dict(freeze_date_utc=datetime.now(timezone.utc).date().isoformat()),
])
def test_invalid_shadow_grade_fails_closed(changes):
    _, grade, _ = sample()
    assert not evaluate_gate1_shadow(replace(grade,**changes),ws_toxic_guard_verified=True).passed


@pytest.mark.parametrize("count,settled", [(5,0),(25,15)])
def test_aggregate_counts_cannot_stand_in_for_execution_records(count,settled):
    settings, grade, _ = sample()
    result = recommendation(settings, grade, live_fills_count=count, live_settled_markets=settled)
    assert not result.gate2.passed and result.recommended_max_bankroll_dollars == 0


def test_five_minute_mark_is_quantity_weighted_and_settlement_must_be_profitable():
    settings, grade, _ = sample()
    grade = replace(grade, strategy_name="larger_portfolio", capital_dollars=5000.)
    mon = MarkoutMonitor()
    executed = datetime.now(timezone.utc) - timedelta(minutes=7)
    for i in range(25):
        rec = mon.record_fill(market_ticker=str(i), segment="TEMP_LONGSHOT_SELL",
                              side="ask", fill_price=.2, contracts=24 if i==0 else 1,
                              model_prob=.1, fill_id=str(i), fee_dollars=.01, fill_ts=executed.isoformat())
        mon.update_markouts_from_live_mids({str(i): .17 if i == 0 else .19},
                                           now=executed + timedelta(minutes=5))
        mon.record_settlement(market_ticker=str(i), outcome_yes=0)
    from execution_fixture import synthetic_proof
    proof = synthetic_proof(grade, mon)
    def check(mean):
        return evaluate_graduation_protocol(settings=settings, lockbox_grade=grade,
            execution_proof=proof, ws_toxic_guard_verified=True, markout_monitor=mon, live_fills_count=25,
            live_settled_markets=25, live_mean_markout_dollars=mean, sim_mean_markout_dollars=.02)
    assert check(.02).gate2.passed
    assert check(.02).gate2.metrics["five_minute_net_per_contract"] == pytest.approx(.02 - .25 / 48)
    assert not check(.0108).gate2.passed
    mon.records[0].markout_5m = None
    assert not check(.02).gate2.passed
    mon.records[0].markout_5m = .03
    mon.records[0].settlement_pnl_pc = -.8
    assert not check(.02).gate2.passed


@pytest.mark.parametrize("change", [dict(contracts=2), dict(side="bid"), dict(fill_price=.30),
                                    dict(market_ticker="KXRAIN-TEST"), dict(segment="DSM_BOND")])
def test_incomplete_pilot_cannot_include_off_strategy_fills(change):
    settings, grade, _ = sample()
    mon = MarkoutMonitor()
    row = dict(market_ticker="KXHIGHNY-TEST", side="ask", contracts=1, fill_price=.2,
               segment="TEMP_LONGSHOT_SELL", model_prob=.1, fill_id="f1", fee_dollars=0.)
    mon.record_fill(**(row | change))
    result = evaluate_graduation_protocol(settings=settings, lockbox_grade=grade,
        markout_monitor=mon, live_fills_count=1, ws_toxic_guard_verified=True)
    assert result.recommended_max_bankroll_dollars == 0


@pytest.mark.parametrize("fee", [0.001, None])
def test_frozen_pilot_rejects_unexpected_or_unknown_cost_from_first_fill(fee):
    settings, grade, _ = sample()
    mon = MarkoutMonitor()
    mon.record_fill(market_ticker="KXHIGHNY-TEST", side="ask", contracts=1, fill_price=.2,
                    segment="TEMP_LONGSHOT_SELL", model_prob=.1, fill_id="f1", fee_dollars=fee)
    result = evaluate_graduation_protocol(settings=settings, lockbox_grade=grade,
        markout_monitor=mon, live_fills_count=1, ws_toxic_guard_verified=True)
    assert result.recommended_max_bankroll_dollars == 0
    assert any("zero maker fees" in reason for reason in result.gate2.blockers)


@pytest.mark.parametrize("fee", [.005, .01])
def test_unprofitable_five_minute_mark_cannot_qualify_aggregate(fee):
    settings, grade, _ = sample()
    grade = replace(grade, strategy_name="larger_portfolio", capital_dollars=5000.)
    mon = MarkoutMonitor()
    executed = datetime.now(timezone.utc) - timedelta(minutes=7)
    for i in range(25):
        mon.record_fill(market_ticker=str(i), segment="TEMP_LONGSHOT_SELL", side="ask",
                        contracts=1, fill_price=.2, model_prob=.1, fill_id=str(i),
                        fee_dollars=fee, fill_ts=executed.isoformat())
        mon.update_markouts_from_live_mids({str(i): .195}, now=executed+timedelta(minutes=5))
        mon.record_settlement(market_ticker=str(i), outcome_yes=0)
    result = evaluate_graduation_protocol(settings=settings, lockbox_grade=grade,
        markout_monitor=mon, live_fills_count=25, live_settled_markets=25, ws_toxic_guard_verified=True,
        live_mean_markout_dollars=.005, sim_mean_markout_dollars=.005)
    assert not result.gate2.passed and result.recommended_max_bankroll_dollars == 0
    assert result.gate2.metrics["five_minute_net_per_contract"] == pytest.approx(.005-fee)
