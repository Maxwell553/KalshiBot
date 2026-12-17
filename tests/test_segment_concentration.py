"""The scaling recommendation must survive losing the single largest payout."""
from datetime import datetime, timedelta, timezone

import pytest

from kalshi_weather.config import BotSettings, SafetyLimits, StrategyConfig
from kalshi_weather.graduation import (
    CapacityEvidence, evaluate_gate2_micro_live, evaluate_gate3_segmented_scaling,
    evaluate_graduation_protocol,
)
from kalshi_weather.lockbox import LockboxGrade
from kalshi_weather.scaling import MarkoutMonitor


SEG = "KXRAIN_SELL"


def pilot():
    return dict(settings=BotSettings(_env_file=None,
                    safety=SafetyLimits(_env_file=None, KALSHI_MAX_DAILY_LOSS_DOLLARS=5),
                    strategy=StrategyConfig(_env_file=None, KALSHI_ALLOW_TAKER=False,
                                            KALSHI_LADDER_LEVELS=1)),
                live_fills_count=30, live_settled_markets=20, settlement_discrepancies=0,
                live_mean_markout_dollars=.04, sim_mean_markout_dollars=.04,
                max_realized_drawdown_pct=1.)


def evidence():
    start = datetime.now(timezone.utc).date() - timedelta(days=30)
    days = tuple((start+timedelta(days=i), 150. if i else 180.) for i in range(30))
    grade = LockboxGrade(
        lockbox_id="test", strategy_name="test", git_commit="fixture", config_hash="fixture",
        freeze_date_utc=(start-timedelta(days=1)).isoformat(), integrity_valid=True,
        in_sample_trades_excluded=0, forward_trades_total=300, forward_trades_settled=300,
        signal_sweeps=300, model_selected_orders=600, committed_orders=600, verified_shadow_fills=300,
        forward_calendar_days=30, forward_city_days=300, target_forward_days=30,
        target_city_days=200, forward_deployed_dollars=5000., forward_net_pnl_dollars=4530.,
        forward_roi_pct=90.6, forward_win_rate_pct=90., city_day_pnl_95pct_ci=(1., 2.),
        benign_fills=300, toxic_fills=0, series_covered=("KXRAIN",), ready_for_promotion=True,
        settled_scope=(("KXRAIN",SEG,"ask"),), order_history_head="synthetic",
        blockers=(), evidence_scope="production_shadow", capital_dollars=5000.,
        required_cash_dollars=500., settlement_daily_net=tuple((d.isoformat(),p) for d,p in days))
    return dict(lockbox_grade=grade, capacity_evidence=CapacityEvidence(
        "test", 5000., "production_shadow", days))


def book(*, loss_size=1):
    mon = MarkoutMonitor()
    executed = datetime.now(timezone.utc) - timedelta(minutes=7)
    for i in range(13):
        tk = f"KXRAIN-{min(i, 11)}"
        mon.record_fill(market_ticker=tk, segment=SEG, side="ask", fill_price=.2,
                        contracts=loss_size if i == 0 else 10 if i >= 11 else 1,
                        model_prob=.1, fill_id=str(i), fee_dollars=.01, fill_ts=executed.isoformat())
        mon.update_markouts_from_live_mids({tk: .16}, now=executed + timedelta(minutes=5))
        mon.record_settlement(market_ticker=tk, outcome_yes=int(i == 0))
    return mon


def gate(mon, proof=None):
    return evaluate_gate3_segmented_scaling(markout_monitor=mon,
        max_realized_drawdown_pct=1., execution_proof=proof, **evidence())[0]


def test_large_winner_split_across_fills_cannot_support_an_increase():
    mon = book(loss_size=2.5)
    ev = gate(mon)
    s = ev.metrics["segments"][SEG]
    assert s["settled_markets"] == 12 and s["status"] == "HEALTHY"
    assert s["contract_weighted_settled_net_pc"] > 0 and s["mean_markout_dollars"] > 0
    assert s["best_settled_market"] == "KXRAIN-11"
    assert s["net_without_best_market_dollars"] == -.11
    assert not ev.passed and not s["unlocked"]
    assert any("best market" in b for b in ev.blockers)


def test_distributed_gains_and_full_capital_diagnostics():
    from execution_fixture import synthetic_proof
    mon = book()
    proof = synthetic_proof(evidence()["lockbox_grade"], mon)
    ev = gate(mon, proof)
    assert not ev.passed
    private = ev.metrics["realized_capacity"]
    assert private["net_dollars"] + private["partial_day_net_dollars"] == pytest.approx(5.07)
    assert private["markets"] == 12 and private["settlement_days"] <= 1
    assert private["mean_daily_pct"] < 3
    assert any("Private daily return" in b for b in ev.blockers)
    assert ev.metrics["segments"][SEG]["net_without_best_market_dollars"] == 1.09
    cap = ev.metrics["capacity"]
    assert cap["days_meeting_target"] == 30
    assert cap["net_without_best_day_dollars"] == 4350
    assert cap["mean_without_best_day_pct"] == 3


@pytest.mark.parametrize("field,value", [
    ("contracts", 0), ("contracts", True), ("fee_dollars", -.01), ("fill_id", " "),
    ("fill_id", "0"), ("settlement_pnl_pc", -.8), ("settlement_pnl_pc", .1),
])
def test_corrupt_recovered_execution_cannot_unlock(field, value):
    mon = book()
    setattr(mon.records[-1], field, value)
    assert not gate(mon).passed


def test_no_silent_settlement_coercion_or_partial_overwrite():
    mon = book()
    mon.records[-2].settlement_pnl_pc = None
    for value in (True, -1, 2, .5, "0", None, 1):
        with pytest.raises(ValueError):
            mon.record_settlement(market_ticker="KXRAIN-11", outcome_yes=value)
        assert [r.settlement_pnl_pc for r in mon.records[-2:]] == [None, .2]
    assert mon.record_settlement(market_ticker="KXRAIN-11", outcome_yes=0) == 2


@pytest.mark.parametrize("change", [
    dict(live_fills_count=float("nan")), dict(live_settled_markets=31),
    dict(settlement_discrepancies=float("nan")), dict(settlement_discrepancies=False),
    dict(live_fills_count=30.5), dict(live_fills_count=None), dict(live_settled_markets=-1),
    dict(live_mean_markout_dollars=True), dict(max_realized_drawdown_pct=None),
    dict(ws_toxic_guard_verified="false"),
])
def test_bad_operational_evidence_blocks_even_the_smallest_recommendation(change):
    args = dict(**pilot(), **evidence(), markout_monitor=book(), ws_toxic_guard_verified=True)
    result = evaluate_graduation_protocol(**(args | change))
    assert result.current_stage == "SHADOW_ONLY" and result.recommended_max_bankroll_dollars == 0


def test_invalid_slippage_tolerance():
    for value in (float("nan"), -1, True):
        assert not evaluate_gate2_micro_live(**pilot(), max_markout_slippage_dollars=value).passed


@pytest.mark.parametrize("mark", [.001, .01])
def test_profitable_settlements_cannot_replace_positive_net_five_minute_marks(mark):
    mon = book()
    for row in mon.records:
        row.markout_5m = mark
        row.fee_dollars = .01 * row.contracts
    ev = gate(mon)
    detail = ev.metrics["segments"][SEG]
    assert detail["contract_weighted_settled_net_pc"] > 0
    assert detail["net_without_best_market_dollars"] > 0
    assert detail["five_minute_net_per_contract"] == pytest.approx(mark - .01)
    assert not ev.passed and not detail["unlocked"]


@pytest.mark.parametrize("start,end", [(299,301),(300,601),(305,304),(None,301),(300,None)])
def test_first_five_minute_mark_requires_receipt_window(start, end):
    mon = book()
    rec = mon.records[0]
    def stamp(seconds):
        if seconds is not None:
            return (rec.execution_time()+timedelta(seconds=seconds)).isoformat()
    rec.markout_5m_started_at, rec.markout_5m_observed_at = stamp(start), stamp(end)
    ev = gate(mon)
    assert not ev.passed and ev.metrics["segments"][SEG]["five_minute_net_per_contract"] is None


def test_future_receipt_cannot_qualify():
    mon = book()
    rec = mon.records[0]
    created = datetime.now(timezone.utc)
    rec.fill_ts = created.isoformat()
    rec.markout_5m_started_at = rec.markout_5m_observed_at = (created+timedelta(minutes=5)).isoformat()
    assert not gate(mon).passed
