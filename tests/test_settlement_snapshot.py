"""An account snapshot can straddle a settlement even with no fill notifications."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from kalshi_weather import demo_trader
from kalshi_weather.fill_wakeup import FillWakeup
from kalshi_weather.kalshi_demo import DemoBalance
from test_order_transition import LATER, TK, account, order, partial


@pytest.mark.parametrize("case", [
    "overlap", "cash_only", "persistent", "missing_second", "changed_second",
    "wrong_quantity", "old", "invalid_payout", "changed_price", "stop", "slow",
    "duplicate", "remembered", "disabled", "no_stream", "unrelated", "two",
    "second_overlap", "second_missing_fill", "zero_payout",
])
def test_new_settlement_requires_consistent_second_read(account, monkeypatch, case):
    trader, row, history, working = account
    partial(trader, row)
    c = trader.demo_client
    stamp = datetime.fromisoformat(LATER) + timedelta(minutes=8)
    paid = dict(ticker=TK, market_result="no", yes_count_fp="0", no_count_fp=".25",
                yes_total_cost_dollars="0", no_total_cost_dollars=".20", fee_cost="0",
                revenue_dollars=".25", settled_time=stamp.isoformat())
    if case == "zero_payout":
        paid.update(market_result="yes", revenue_dollars="0")
    if case in ("two", "second_overlap"):
        other = TK + "-other"
        trader.storage.upsert_demo_order(dict(
            order_id="other", client_order_id="cid2", market_ticker=other, side="bid",
            count=1, price=.2, fill_count=0, remaining_count=1, status="resting",
            created_at=row["created_time"]))
        history.append(dict(row, ticker=other, order_id="other", client_order_id="cid2",
                            book_side="bid", maker_fill_cost_dollars=".05"))
        c.get_positions.return_value.append(dict(ticker=other, position_fp=".25"))
        c.get_fills.return_value.append(dict(c.get_fills.return_value[0], ticker=other,
                                            order_id="other", fill_id="f2", action="buy", book_side="bid"))
        other_paid = dict(paid, ticker=other, no_count_fp="0", yes_count_fp=".25",
                          yes_total_cost_dollars=".05", no_total_cost_dollars="0", revenue_dollars="0")
    if case == "remembered":
        c.get_settlements.return_value = [paid]
        c.get_positions.return_value = []
    trader._reconcile_account()
    assert trader._last_reconciliation_ok
    assert order(trader) == ("canceled", .25, 0)
    c.reset_mock()
    trader._full_strategy = case != "disabled"
    trader._fill_wakeup = None if case == "no_stream" else FillWakeup()
    if case == "changed_price":
        row["yes_price_dollars"] = ".19"
    if case == "invalid_payout":
        paid["revenue_dollars"] = ".23"
    if case == "old":
        paid["settled_time"] = (stamp - timedelta(minutes=5)).isoformat()
    c.get_settlements.return_value = [paid] * (2 if case == "duplicate" else 1)
    c.get_positions.return_value = [] if case == "cash_only" else [
        dict(ticker=TK, position_fp="-.24" if case == "wrong_quantity" else "-.25")]
    if case in ("two", "second_overlap"):
        c.get_positions.return_value.append(dict(ticker=other, position_fp=".25"))
        if case == "two":
            c.get_settlements.return_value.append(other_paid)
    if case == "unrelated":
        c.get_positions.return_value.append(dict(ticker="foreign", position_fp="1"))
    now = [stamp.timestamp() - 1]

    def read_balance(**kwargs):
        now[0] += 30 if case == "slow" else 2
        return DemoBalance(100.25 if c.get_balance.call_count == 2 else 100., 0., 0)
    c.get_balance.side_effect = read_balance
    waits = []

    def delay(seconds):
        waits.append(seconds)
        now[0] += seconds
        assert trader._account_session is None
        assert not trader.storage.conn.execute("select 1 from demo_settlements").fetchall()
        if case == "stop":
            trader._stop_requested = True
        if case != "persistent":
            c.get_positions.return_value = []
        if case == "missing_second":
            c.get_settlements.return_value = []
            c.get_positions.return_value = [dict(ticker=TK, position_fp="-.25")]
        if case == "second_missing_fill":
            c.get_fills.return_value = []
        if case == "second_overlap":
            other_paid["settled_time"] = (stamp + timedelta(seconds=2)).isoformat()
            c.get_settlements.return_value.append(other_paid)
        if case == "changed_second":
            paid["settled_time"] = (stamp - timedelta(seconds=4)).isoformat()
    monkeypatch.setattr(demo_trader, "time", SimpleNamespace(
        time=lambda: now[0], monotonic=lambda: now[0], sleep=delay))
    balance, _, positions, *_ = trader._reconcile_account()
    success = case in ("overlap", "cash_only", "two", "zero_payout")
    retry = success or case in ("persistent", "missing_second", "changed_second",
                                 "second_overlap", "second_missing_fill")
    assert waits == ([.5] if retry or case == "stop" else [])
    for fn in (c.get_positions, c.get_balance, c.get_fills, c.get_settlements, c.is_trading_active):
        assert fn.call_count == 1 + int(retry)
    assert trader._last_reconciliation_ok == success
    if success:
        assert not positions and balance == 100.25
        assert trader._account_session is c.trading_session
    else:
        assert trader._account_session is None
    saved = trader.storage.conn.execute("select count(*) from demo_settlements").fetchone()[0]
    assert saved == (2 if case == "two" else int(success or case == "remembered"))
    c.create_order.assert_not_called()
    c.cancel_order.assert_not_called()
