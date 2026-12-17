"""Fund competing proposals before checking whether a future book would fill them."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from kalshi_weather import backtest as bt
from kalshi_weather.scaling import LadderOrderSpec, ScalingProfile

START = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)


def stamp(minutes):
    return (START + timedelta(minutes=minutes)).isoformat()


def model(monkeypatch, scaled, future, capture=1, fees="quadratic", follow_up=None):
    def decision(**kw):
        tk = kw["market_ticker"]
        return SimpleNamespace(side="ask", action="PLACE_MAKER", limit_price=.20, contracts=5,
                               market_ticker=tk, net_ev_per_contract=.10, is_maker=True,
                               region=bt.get_station_region("KNYC"))

    def ladder(proposal, **kw):
        return [LadderOrderSpec(proposal.market_ticker, "KXHIGHNY", "E", "KNYC", proposal.region,
                                "TEMP_LONGSHOT_SELL", n, "ask", price, qty, .10, 0)
                for n, price, qty in [(1, .20, 3), (2, .21, 2)]]

    monkeypatch.setattr(bt, "evaluate_market_opportunity", decision)
    monkeypatch.setattr(bt, "build_passive_ladder", ladder)
    monkeypatch.setattr(bt, "shrink_event_probs_with_traded_books",
                        lambda entries, **kw: ({r[0]: .1 for r in entries}, 1.0))
    def row(tk):
        return (tk, .10, .22, 100, 100, 100)
    # The intervening sweep cannot know if A has future volume or even
    # a future book. Later empty sweeps expose cash before and after receipt.
    sweeps = {stamp(0): [row("A"), row("B")], stamp(5): [row("C")],
              stamp(11): [], stamp(60): [], stamp(65): [], stamp(75): []}
    if follow_up:
        minute, bid, ask = follow_up
        sweeps[stamp(minute)] = [("A", bid, ask, 100, 100, 101)]
    metadata = {tk: dict(series_ticker="KXHIGHNY", event_ticker="E", station_icao="KNYC",
                         timezone="America/New_York", fee_type=fees, fee_multiplier=1,
                         close_time=stamp(60), result="no", settlement_dt=START+timedelta(minutes=61),
                         settlement_available_dt=START+timedelta(minutes=70),
                         target_date_lst="2026-12-12" if tk == "C" else "2026-12-10")
                for tk in "ABC"}
    data = dict(mkt_meta=metadata, sweeps_by_ts=sweeps, sweeps_per_day={},
                next_snap_map={("A", stamp(0)): future} if future else {},
                raw_cache={(("E", "KNYC"), bt._bucket_key_utc(START)):
                           (dict.fromkeys("ABC", .1), True, False, 100)})
    limits = dict(max_market_pct=.04, max_region_pct=.04, max_total_pct=.05)
    if scaled:
        limits = {"profile": ScalingProfile(min_market_cap_dollars=.10, **limits)}
    run = bt.run_scaled_portfolio_backtest if scaled else bt.run_portfolio_backtest
    return run(None, initial_bankroll=100, max_ttl_hours=1, volume_capture_frac=capture,
               precomputed=data, record_decisions=True, **limits)


@pytest.mark.parametrize("scaled", [False, True])
def test_competitors_cannot_spend_same_money_or_predict_missing_book(monkeypatch, scaled):
    missed = model(monkeypatch, scaled, None)
    filled = model(monkeypatch, scaled, (stamp(10), .23, .25, 101))
    assert missed["decisions"][:2] == filled["decisions"][:2]
    a, b, c, d, e, f = filled["decisions"]
    funded = [r for r in a["submitted_orders"] if r.get("rungs", True)]
    assert [r["market_ticker"] for r in funded] == ["A"]
    assert b["cash_before_sweep"] == (96.02 if scaled else 96)
    assert b["pending_before_sweep"] == (3.98 if scaled else 4)
    assert not [r for r in b["submitted_orders"] if r.get("rungs", True)]
    assert b["equity_before_sweep"] == 100
    assert c["pending_before_sweep"] == 0
    assert c["cash_before_sweep"] == d["cash_before_sweep"] == e["cash_before_sweep"] == 99.2
    assert f["cash_before_sweep"] == 100.2
    assert filled["net_pnl_dollars"] == .20
    assert filled["calendar_days"] == 3 and filled["active_days"] == 1
    assert filled["all_days_daily_return_pct"] == .07
    assert [day["fills"] for day in filled["daily_breakdown"]] == [1, 0, 0]
    assert missed["decisions"][2]["pending_before_sweep"] > 0
    assert missed["decisions"][3]["pending_before_sweep"] == 0
    assert missed["final_equity_dollars"] == 100 and missed["max_drawdown_pct"] == 0


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("minute,vol,frac", [(10, 100, 1), (10, 200, 0), (60, 200, 1), (61, 200, 1)])
def test_no_cross_only_phantom_fills_or_expired_quotes(monkeypatch, scaled, minute, vol, frac):
    report = model(monkeypatch, scaled, (stamp(minute), .26, .28, vol), frac)
    assert report["peak_pending_dollars"] > 0
    assert not report["filled_markets"] and not report["active_days"]
    assert report["net_pnl_dollars"] == 0 and report["calendar_days"] == 3


def test_cost_includes_rounded_fees_at_the_reservation_boundary():
    meta = dict(fee_type="quadratic_with_maker_fees", fee_multiplier=1)
    assert bt._fund_order(50, .20, "ask", True, meta, 4) == (4, 3.22)
    assert bt._fund_order(1, .20, "bid", True, meta, .20) == (0, 0)
    assert bt._fund_order(1, .20, "ask", False, meta, .81) == (0, 0)


def test_drawdown_captures_between_poll_loss_but_nets_simultaneous_receipts():
    early = START + timedelta(minutes=10)
    late = START + timedelta(minutes=20)
    sweeps = [stamp(0), stamp(65)]
    path = bt._realized_path(100, 100, sweeps, {late: [20], early: [-20]})
    assert path["max_drawdown_pct"] == 20
    assert bt._realized_path(100, 100, sweeps, {early: [-20, 20]})["max_drawdown_pct"] == 0
    with pytest.raises(AssertionError, match="final equity"):
        bt._realized_path(100, 100, sweeps, {early: [-20]})


def test_late_receipts_include_elapsed_idle_days_and_use_utc_dates():
    late = (START + timedelta(days=2)).astimezone(timezone(timedelta(hours=13)))
    path = bt._realized_path(100, 103, [stamp(0)], {late: [3]})
    assert path["receipt_calendar_days"] == 3
    assert path["mean_daily_net_pct_initial"] == 1
    assert path["net_by_receipt_date_utc"] == {"2026-12-12": 3}


@pytest.mark.parametrize("scaled", [False, True])
def test_receipt_path_is_separate_from_weather_date_returns(monkeypatch, scaled):
    result = model(monkeypatch, scaled, (stamp(10), .23, .25, 101))
    assert result["calendar_days"] == 3
    assert result["receipt_calendar_days"] == 1
    assert result["net_by_receipt_date_utc"] == {"2026-12-10": .2}
    assert result["mean_daily_net_pct_initial"] == .2


def test_fill_book_does_not_double_as_five_minute_mark(monkeypatch):
    future = (stamp(10), .23, .25, 101)
    for later, expected in [(None, None), ((14, .3, .4), None), ((15, .3, .4), -.15),
                            ((15, .4, .3), None), ((25, .3, .4), None)]:
        report = model(monkeypatch, True, future, follow_up=later)
        stats = report["markout_summary"]["TEMP_LONGSHOT_SELL"]
        assert stats["mean_markout_5m"] == expected
        assert stats["marks_5m"] == int(expected is not None)
        assert stats["settled_net_dollars"] == report["net_pnl_dollars"]
