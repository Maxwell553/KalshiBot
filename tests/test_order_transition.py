"""A disappearing order is not proof of cancellation. No account or network access."""
from decimal import Decimal
from unittest.mock import MagicMock
import pytest

from kalshi_weather.config import BotSettings
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.kalshi_demo import DemoBalance
from kalshi_weather.pilot100.demo import PilotTrader
from kalshi_weather.safety import SafetyViolationError
from test_pilot100_demo import pilot, settings, proposal, TK
from test_pilot_order_history import lost_ack

AT = "2026-12-16T13:00:00Z"
LATER = "2026-12-16T13:01:00Z"


@pytest.fixture
def account(tmp_path):
    cfg = BotSettings(_env_file=None, db_path=tmp_path/"transitions.sqlite")
    with DemoTrader(settings=cfg, dry_run=True) as trader:
        c = trader.demo_client = MagicMock()
        trader.dry_run = False
        c.is_trading_active.return_value = True
        c.get_balance.return_value = DemoBalance(100., 0., 0)
        c.get_positions.return_value = []
        c.get_fills.return_value = []
        c.get_settlements.return_value = []
        trader.storage.upsert_demo_order(dict(order_id="o", client_order_id="c", market_ticker=TK,
             side="ask", count=1, price=.20, fill_count=0, remaining_count=1, status="resting", created_at=AT))
        row = dict(order_id="o", client_order_id="c", ticker=TK, book_side="ask",
                   initial_count_fp="1", remaining_count_fp="0", fill_count_fp="0", status="canceled",
                   yes_price_dollars=".20", maker_fees_dollars="0", taker_fees_dollars="0",
                   created_time=AT, last_update_time=LATER)
        history, working = [row], []
        c.list_orders.side_effect = lambda **kw: working if kw.get("status") == "resting" else history
        yield trader, row, history, working


def order(trader):
    return tuple(trader.storage.conn.execute(
        "SELECT status,fill_count,remaining_count FROM demo_orders WHERE order_id='o'").fetchone())


def partial(trader, row):
    row["fill_count_fp"] = ".25"
    c = trader.demo_client
    c.get_positions.return_value = [dict(ticker=TK,position_fp="-.25")]
    c.get_fills.return_value = [dict(order_id="o",fill_id="f",ticker=TK,side="yes", action="sell",
        created_time=LATER, count_fp=".25",fee_cost="0",yes_price_dollars=".20",
        no_price_dollars=".80",is_taker=False,book_side="ask")]


@pytest.mark.parametrize("fault", ["omitted","still_open","late_fill","late_position","wrong_order",
    "contradictory_count","late_fee","duplicate","clock","reopened","unavailable","price","foreign","overfill"])
def test_do_not_release_unproved_orders_or_consume_incomplete_fills(account, fault):
    trader, row, history, working = account
    if fault == "omitted":
        history.clear()
    elif fault == "still_open":
        row.update(status="resting",remaining_count_fp="1")
    elif fault == "late_fill":
        row["fill_count_fp"] = ".25"
    elif fault == "late_position":
        partial(trader,row)
        trader.demo_client.get_positions.return_value = []
    elif fault == "wrong_order":
        row["client_order_id"] = "another"
    elif fault == "contradictory_count":
        row["fill_count"] = 1
    elif fault == "late_fee":
        row["taker_fees_dollars"] = ".01"
    elif fault == "duplicate":
        history.append(dict(row))
    elif fault == "clock":
        partial(trader,row)
        row["last_update_time"] = AT
    elif fault == "reopened":
        working.append(dict(row,status="resting",remaining_count_fp="1"))
    elif fault == "unavailable":
        trader.demo_client.list_orders.side_effect = [[], TimeoutError()]
    elif fault == "price":
        row["yes_price_dollars"] = ".24"
    elif fault == "foreign":
        row["subaccount_number"] = 2
    elif fault == "overfill":
        partial(trader,row)
        trader.demo_client.get_fills.return_value[0]["count_fp"] = ".50"
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok and trader._account_session is None
    assert order(trader) == ("resting", 0, 1)
    assert trader.storage.conn.execute("SELECT count(*) FROM demo_fills").fetchone()[0] == 0


def test_confirmed_empty_cancel_releases_only_after_history(account):
    trader, row, history, _ = account
    history.clear()
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok and order(trader) == ("resting",0,1)
    history.append(row)
    trader._reconcile_account()
    assert trader._last_reconciliation_ok and order(trader) == ("canceled",0,0)


def test_late_partial_can_reconcile_after_positions_and_receipt_catch_up(account):
    trader, row, history, working = account
    row.update(status="resting", remaining_count_fp=".75", fill_count_fp=".25")
    working.append(dict(row))
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok
    partial(trader,row)
    trader._reconcile_account()
    assert trader._last_reconciliation_ok and order(trader) == ("resting",.25,.75)
    working.clear()
    row.update(status="canceled", remaining_count_fp="0")
    trader._reconcile_account()
    assert trader._last_reconciliation_ok and order(trader) == ("canceled",.25,0)
    trader.demo_client.get_fills.return_value.clear()
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok and order(trader) == ("canceled",.25,0)


@pytest.mark.parametrize("change", [
    dict(maker_fill_cost_dollars=".80"), dict(taker_fill_cost_dollars=".01"),
    dict(last_update_time="2000-01-01T00:00:00Z"),dict(last_update_time="2040-01-01T00:00:00Z"),
])
def test_lost_ack_with_disputed_cash_or_clock_remains_pending(pilot, monkeypatch, change):
    trader, ex = pilot
    lost_ack(trader, monkeypatch)
    ex.orders["shadow-1"].update(change)
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready and len(trader.storage.get_pending_order_intents()) == 1


def test_archive_recovery_is_exact_and_overlapping_tiers_must_agree(account):
    trader, row, history, _ = account
    partial(trader,row)
    trader._reconcile_account()
    assert trader._last_reconciliation_ok
    c = trader.demo_client
    old = c.get_fills.return_value
    c.get_fills.return_value = []
    history.clear()
    c._paginate_cursor.side_effect = lambda path,**kw: old if path.endswith("fills") else [row]
    trader._reconcile_account()
    assert trader._last_reconciliation_ok and order(trader) == ("canceled",.25,0)
    assert c._paginate_cursor.call_count == 2
    c.get_fills.return_value = [dict(old[0],fill_id="other")]
    c._paginate_cursor.side_effect = None
    c._paginate_cursor.return_value = [*old, dict(old[0],fill_id="other",count_fp=".05")]
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok and "tiers disagree" in trader._last_reconciliation_error
    assert trader.storage.conn.execute("SELECT count(*) FROM demo_fills").fetchone()[0] == 1


def test_service_also_blocks_disappearing_order(account):
    from kalshi_weather.services import AccountReconciler, ExecutionClient
    trader, row, history, _ = account
    execution = ExecutionClient(trading_env="demo",client=trader.demo_client,dry_run=False)
    service = AccountReconciler(trader.storage, execution, trader.settings)
    history.clear()
    trader.demo_client._paginate_cursor.return_value = []
    result = service.reconcile()
    assert not result.reconciliation_ok and "terminal order" in result.reconciliation_error
    assert order(trader) == ("resting",0,1)
    history.append(row)
    assert service.reconcile().reconciliation_ok
    assert order(trader) == ("canceled",0,0)


@pytest.mark.parametrize("where",["orders","fills","positions","settlements"])
def test_foreign_subaccount_never_enters_pilot(pilot,where):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    r = ex.orders["shadow-1"]
    r.update(fill_count_fp="1", remaining_count_fp="0", status="executed")
    ex.fills = [dict(order_id="shadow-1",fill_id="f",book_side="ask",side="yes",action="sell",
                 ticker=TK,yes_price_dollars=".20",no_price_dollars=".80",count_fp="1",fee_cost="0",
                 is_taker=False,created_time=r["created_time"])]
    ex.cash = "99.20"
    ex.positions = [dict(ticker=TK,position_fp="-1")]
    if where=="settlements":
        ex.positions = []
        ex.settlements = [dict(ticker=TK,market_result="yes",yes_count_fp="0",no_count_fp="1",
            yes_total_cost_dollars="0",no_total_cost_dollars=".8",revenue_dollars="0",fee_cost="0",
            settled_time=r["created_time"])]
    target = r if where=="orders" else getattr(ex,where)[0]
    target["subaccount_number"] = 1
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready and not trader.storage.conn.execute("SELECT 1 FROM demo_fills").fetchone()


@pytest.mark.parametrize("change",[dict(created_time=AT),dict(side="no"),dict(action="buy")])
def test_old_fill_cannot_change_identity_or_move_between_risk_windows(account,change):
    trader, row, *_ = account
    partial(trader,row)
    trader._reconcile_account()
    assert trader._last_reconciliation_ok
    trader.demo_client.get_fills.return_value[0].update(change)
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok
    assert "Changed fill receipt" in trader._last_reconciliation_error


@pytest.mark.parametrize("change",[dict(market_result="yes"),dict(settled_time=AT),
                                 dict(revenue_dollars=".26"),dict(market_result="scalar")])
def test_invalid_payout_never_releases_risk(account,change):
    trader, row, *_ = account
    partial(trader,row)
    c = trader.demo_client
    c.get_positions.return_value = []
    settlement = dict(ticker=TK,market_result="no",yes_count_fp="0",no_count_fp=".25",
                      yes_total_cost_dollars="0",no_total_cost_dollars=".20",fee_cost="0",
                      revenue_dollars=".25",settled_time=LATER)
    c.get_settlements.return_value = [settlement | change]
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok and order(trader) == ("resting",0,1)
    c.get_settlements.return_value = [settlement]
    trader._reconcile_account()
    assert trader._last_reconciliation_ok and order(trader) == ("canceled",.25,0)


@pytest.mark.parametrize("value,expected",[(None,.25),("0",.25),("NaN",.25),("invalid",.25),(".20",.20)])
def test_service_reserves_full_face_value_when_open_exposure_is_unknown(account,value,expected):
    from kalshi_weather.services import AccountReconciler, ExecutionClient
    trader, row, *_ = account
    partial(trader,row)
    trader.demo_client.get_positions.return_value[0]["market_exposure_dollars"] = value
    execution = ExecutionClient(trading_env="demo",client=trader.demo_client,dry_run=False)
    state = AccountReconciler(trader.storage, execution, trader.settings).reconcile()
    assert state.reconciliation_ok and state.exposure_by_ticker[TK] == expected


def test_isolated_pilot_finds_archived_execution_and_rejects_later_omission(pilot):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    r = ex.orders["shadow-1"]
    r.update(fill_count_fp="1", remaining_count_fp="0", status="executed")
    ex.fills = [dict(order_id="shadow-1",fill_id="f",book_side="ask",side="yes",action="sell",
                 ticker=TK,yes_price_dollars=".20",no_price_dollars=".80",count_fp="1",fee_cost="0",
                 is_taker=False,created_time=r["created_time"])]
    ex.cash = "99.20"
    ex.positions = [dict(ticker=TK,position_fp="-1")]
    trader._reconcile_account()
    ex.archive.update(orders=[r], fills=ex.fills)
    ex.orders, ex.fills = {}, []
    trader._reconcile_account()
    assert trader._ready and sum(trader._risk.values()) == Decimal(".8")
    ex.archive["fills"] = []
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready


@pytest.mark.parametrize("fault", ["none", "delay", "missing", "history", "resting", "cancel"])
def test_graceful_drain_verifies_fill_since_previous_cycle(account, monkeypatch, fault):
    from kalshi_weather import live_trader
    from types import SimpleNamespace
    trader, row, history, working = account
    trader._full_strategy = trader._stop_requested = True
    monkeypatch.setattr(live_trader, "time", SimpleNamespace(sleep=lambda _: None))
    partial(trader, row)
    working.append(dict(row, status="resting", remaining_count_fp=".75"))
    client = trader.demo_client

    def cancel(**kwargs):
        if fault == "cancel":
            raise RuntimeError("no acknowledgement")
        if fault != "resting":
            working.clear()
        return dict(order_id="o", ticker=TK, reduced_by_fp=".75")

    client.cancel_order.side_effect = cancel
    if fault == "history":
        history.clear()
    receipts = client.get_fills.return_value
    attempts = []

    def fills(**kwargs):
        # No terminal upsert while the individual receipt is still in flight.
        assert order(trader) == ("resting", 0, 1)
        attempts.append(1)
        if fault == "missing" or (fault == "delay" and len(attempts) == 1):
            return []
        return receipts

    client.get_fills.side_effect = fills
    if fault in ("none", "delay"):
        result = live_trader.LiveTrader._drain_resting_quotes(trader)
        assert result.canceled == 1 and not result.failed
        assert order(trader) == ("canceled", .25, 0)
        assert trader.storage.conn.execute("SELECT sum(count) FROM demo_fills").fetchone()[0] == .25
        assert len(attempts) == (2 if fault == "delay" else 1)
    else:
        with pytest.raises(SafetyViolationError, match="unverified"):
            live_trader.LiveTrader._drain_resting_quotes(trader)
        assert order(trader) == ("resting", 0, 1)
    client.cancel_order.assert_called_once()
    client.create_order.assert_not_called()


@pytest.mark.parametrize("lag", ["working", "history", "persistent"])
def test_shutdown_waits_for_both_views_after_zero_fill_cancel(account, monkeypatch, lag):
    from types import SimpleNamespace
    from kalshi_weather import live_trader

    trader, terminal, history, working = account
    trader._full_strategy = trader._stop_requested = True
    client = trader.demo_client
    old = dict(terminal, status="resting", remaining_count_fp="1")
    working.append(old)

    def cancel(**kwargs):
        if lag != "working":
            working.clear()
            history[:] = [old]
        return dict(order_id="o", ticker=TK, reduced_by_fp="1")

    waits = []

    def wait(seconds):
        assert not trader._last_reconciliation_ok
        assert order(trader) == ("resting", 0, 1)
        waits.append(seconds)
        if lag != "persistent":
            working.clear()
            history[:] = [terminal]

    client.cancel_order.side_effect = cancel
    monkeypatch.setattr(live_trader, "time", SimpleNamespace(sleep=wait))
    drain = live_trader.LiveTrader._drain_resting_quotes
    if lag == "persistent":
        with pytest.raises(SafetyViolationError, match="unverified"):
            drain(trader)
        assert order(trader) == ("resting", 0, 1)
    else:
        assert drain(trader).canceled == 1
        assert order(trader) == ("canceled", 0, 0)
    assert waits == [1]
    assert client.get_fills.call_count == client.get_positions.call_count == 2
    assert not trader.storage.conn.execute("SELECT 1 FROM demo_fills").fetchall()
    client.cancel_order.assert_called_once()
    client.create_order.assert_not_called()


def test_pending_fill_does_not_cover_unrelated_cancellation(account):
    from kalshi_weather.fill_wakeup import FillWakeup

    trader, row, history, _ = account
    trader._full_strategy = True
    trader._fill_wakeup = wakeup = FillWakeup()
    partial(trader, row)
    wakeup.notify(dict(order_id="o", trade_id="f"))
    trader.storage.upsert_demo_order(dict(
        order_id="other", client_order_id="client", market_ticker=TK,
        side="ask", count=1, price=.20, fill_count=0, remaining_count=1,
        status="resting", created_at=AT))
    other = dict(row, order_id="other", client_order_id="client", fill_count_fp="0")
    history.append(dict(other, status="resting", remaining_count_fp="1"))

    # Only the unrelated cancellation is inconsistent. Do not consume the
    # valid fill or release either order until a complete snapshot agrees.
    trader._reconcile_account()
    assert not trader._last_reconciliation_ok and wakeup.pending
    assert trader._account_session is None
    client = trader.demo_client
    client.get_balance.assert_called_once()
    db = trader.storage.conn
    assert db.execute("SELECT COUNT(*) FROM demo_orders WHERE status='resting'").fetchone()[0] == 2
    assert not db.execute("SELECT 1 FROM demo_fills").fetchall()

    history[:] = [other, row]
    trader._reconcile_account()
    assert trader._last_reconciliation_ok and not wakeup.pending
    assert order(trader) == ("canceled", .25, 0)
    assert db.execute("SELECT COUNT(*) FROM demo_orders WHERE status='canceled'").fetchone()[0] == 2
    assert tuple(db.execute("SELECT COUNT(*), SUM(count) FROM demo_fills").fetchone()) == (1, .25)
    client.cancel_order.assert_not_called()
    client.create_order.assert_not_called()


@pytest.mark.parametrize("case", ["new", "legacy", "nearby", "different", "lost", "changed"])
def test_multi_contract_expiry_requires_exact_receipts_across_scans(account, case):
    trader, row, history, working = account
    db = trader.storage.conn
    db.execute("UPDATE demo_orders SET count=20,remaining_count=20")
    trader.storage.create_order_intent(client_order_id="c", trading_env="demo", market_ticker=TK,
        series_ticker=None, side="ask", price=.2, count=20, post_only=True, reduce_only=False,
        intent_key="multi")
    trader.storage.mark_order_intent_submitted("c", "o")
    partial(trader, row)
    client = trader.demo_client
    fills = client.get_fills.return_value
    fills[0]["count_fp"] = "2.00"
    fills.append(dict(fills[0], fill_id="g", count_fp="14.13"))
    client.get_positions.return_value[0]["position_fp"] = "-16.13"
    row.update(initial_count_fp="20.00", fill_count_fp="16.13")
    trader._reconcile_account()
    assert trader._last_reconciliation_ok
    legacy = db.execute("SELECT SUM(count) FROM demo_fills").fetchone()[0]
    assert legacy != 16.13
    if case == "new":
        assert order(trader) == ("canceled", 16.13, 0)
    else:
        value = {"nearby": 16.129999999999995, "different": 16.12}.get(case, legacy)
        db.execute("UPDATE demo_orders SET fill_count=?", (value,))
        if case == "lost":
            fills.pop()
        elif case == "changed":
            fills[0]["count_fp"], fills[1]["count_fp"] = "2.01", "14.12"
    before = order(trader)
    trader._reconcile_account()
    assert trader._last_reconciliation_ok == (case in ("new", "legacy"))
    assert order(trader) == before
    client.create_order.assert_not_called()
