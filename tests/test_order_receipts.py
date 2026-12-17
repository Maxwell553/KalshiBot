"""Exchange failure injection. No sockets, keys or shared ledger."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from kalshi_weather import order_receipts as receipts
from kalshi_weather.config import DEFAULT_DEMO_TRADING_BASE_URL, SafetyLimits
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.safety import (
    OrderSafetyContext, SafetyGuard, SafetyViolationError, cancel_all_resting_orders,
)
from kalshi_weather.scaling import LadderOrderSpec, plan_queue_preserving_ladder_actions
from kalshi_weather.services import AccountState, ExecutionClient, OrderManager
from kalshi_weather.storage import WeatherStorage


def rung(price=.22, level=1):
    return LadderOrderSpec("TEST", "SER", "EVENT", "KNYC", "NE", "TEMP_LONGSHOT_SELL",
                           level, "ask", price, 1, .05, round(1-price, 2))


def resting(**changes):
    return dict(order_id="one", ticker="TEST", book_side="ask", side="yes", action="sell",
                yes_price_dollars=".21", fill_count_fp="0.00", remaining_count_fp="1.00") | changes


@pytest.fixture
def setup(tmp_path):
    limits = SafetyLimits(trading_env="demo", kill_switch=False, kill_switch_file=tmp_path/"kill",
                          min_cash_reserve_dollars=.5, max_open_exposure_dollars=5,
                          max_single_market_exposure_dollars=2, max_orders_per_hour=10)
    guard = SafetyGuard(DEFAULT_DEMO_TRADING_BASE_URL, limits)
    api = MagicMock()
    store = WeatherStorage(tmp_path/"ledger.sqlite")
    execution = ExecutionClient(trading_env="demo", client=api, dry_run=False)
    service = OrderManager(storage=store, execution=execution, safety_guard=guard)
    trader = DemoTrader.__new__(DemoTrader)
    trader.demo_client = api
    trader.settings = SimpleNamespace(safety=limits)
    trader._trading_env = "demo"
    trader._last_reconciliation_error = None
    trader.storage = store
    trader.safety_guard = guard
    trader.ws_supervisor = None
    try:
        yield SimpleNamespace(api=api, store=store, service=service, trader=trader, guard=guard)
    finally:
        store.close()


def quote(setup, path, orders, desired, balance=100):
    kw = dict(desired_rungs=desired, cycle_bucket="cycle", hourly_orders_used=0, data_stale_reason=None)
    if path == "service":
        return setup.service.reconcile_ladder(
            resting_orders=orders, account=AccountState("demo", False, True, None, balance, 0), **kw)
    return setup.trader._reconcile_market_ladder(
        existing_resting=orders, proposal=SimpleNamespace(market_ticker="TEST", side="ask", model_prob=.12),
        now_iso="2026-12-16T20:00:00Z", total_exposure=0, market_exposure=0, balance=balance,
        realized_loss_today=0, intraday_drawdown_today=0, **kw)


@pytest.mark.parametrize("path", ["service", "daemon"])
@pytest.mark.parametrize("response", [
    TimeoutError("ack lost"), {}, {"order_id": "wrong"},
    {"order_id": "one", "fill_count": ".5", "remaining_count": ".5"},
])
def test_ambiguous_amendment_never_creates_replacement_or_next_level(setup, path, response):
    setup.api.amend_order.side_effect = [response]
    with pytest.raises(receipts.UncertainOrder, match="amendment"):
        quote(setup, path, [resting()], [rung(), rung(.3, 2)])
    setup.api.amend_order.assert_called_once()
    setup.api.cancel_order.assert_not_called()
    setup.api.create_order.assert_not_called()


@pytest.mark.parametrize("path", ["service", "daemon"])
def test_cancel_racing_a_fill_stops_replacement(setup, path):
    setup.api.cancel_order.return_value = {"order_id": "one", "reduced_by": ".75"}
    with pytest.raises(receipts.UncertainOrder):
        quote(setup, path, [resting()], [rung(.4)])
    setup.api.create_order.assert_not_called()


@pytest.mark.parametrize("path", ["service", "daemon"])
@pytest.mark.parametrize("bad", [
    {}, {"fill_count": "0"}, {"fill_count": 0, "remaining_count": "1.001"},
    {"fill_count": 0, "remaining_count": "1", "remaining_count_fp": "0"},
    {"fill_count": "NaN", "remaining_count": 1},
    {"fill_count": "1", "remaining_count": 0},
    {"fill_count": "0", "remaining_count": 1, "ticker": "OTHER"},
    {"fill_count": "0", "remaining_count": 1, "client_order_id": "OTHER"},
])
def test_bad_create_stays_pending_and_blocks_another_cycle(setup, path, bad):
    setup.api.create_order.return_value = {"order_id": "one", **bad}
    submit = setup.service.submit_idempotent if path == "service" else setup.trader._submit_order_idempotent
    kw = dict(ticker="TEST", series_ticker="SER", side="ask", contracts=1, yes_price=.22,
              post_only=True, safety_ctx=OrderSafetyContext(1, .78, 0, 0, 0))
    with pytest.raises(receipts.UncertainOrder):
        submit(**kw, cycle_bucket="cycle1")
    assert len(setup.store.get_pending_order_intents()) == 1
    assert not setup.store.conn.execute("SELECT 1 FROM demo_orders").fetchone()
    with pytest.raises(RuntimeError):
        submit(**kw, cycle_bucket="cycle2")
    setup.api.create_order.assert_called_once()


@pytest.mark.parametrize("path", ["service", "daemon"])
def test_cash_reserve_is_cumulative_and_order_is_durable(setup, path):
    setup.api.create_order.return_value = dict(order_id="new", remaining_count="1", fill_count="0")
    result = quote(setup, path, [], [rung(), rung(.3, 2)], balance=1.50)
    assert result["submitted"] == 1
    assert not setup.store.get_pending_order_intents()
    row = setup.store.conn.execute(
        "SELECT o.status, o.remaining_count, i.state FROM demo_orders o "
        "JOIN order_intents i USING(order_id) WHERE o.order_id='new'").fetchone()
    assert tuple(row) == ("resting", 1, "SUBMITTED")
    if path == "daemon":
        assert setup.store.conn.execute(
            "SELECT model_prob FROM order_intents WHERE order_id='new'").fetchone()[0] == .12


def test_service_counts_prior_rungs_in_market_cap(setup):
    setup.guard.limits.max_single_market_exposure_dollars = 1
    setup.api.create_order.return_value = dict(order_id="new", remaining_count="1", fill_count="0")
    with pytest.raises(SafetyViolationError):
        quote(setup, "service", [], [rung(), rung(.3, 2)])
    setup.api.create_order.assert_called_once()


def test_ladder_checks_market_size_and_direction_before_writes():
    def plan(*orders):
        return plan_queue_preserving_ladder_actions(desired_rungs=[rung()], resting_orders=orders)
    for orders in ([resting(ticker="OTHER")], [resting(), resting()], [resting(order_id="")]):
        with pytest.raises(receipts.UncertainOrder):
            plan(*orders)
    assert plan(resting(yes_price_dollars=".22")) == ([], [], [])
    bigger = resting(remaining_count_fp="2", yes_price_dollars=".22")
    assert plan(bigger) == ([bigger], [], [rung()])
    partial = resting(fill_count_fp=".5", remaining_count_fp=".5")
    assert plan(partial) == ([partial], [], [])
    aggressive = resting(yes_price_dollars=".23")
    assert plan(aggressive) == ([aggressive], [], [rung()])


def test_wire_protocol_for_amend_and_batch(setup):
    client = KalshiDemoClient.__new__(KalshiDemoClient)
    client.safety_guard = setup.guard
    client._request_json = MagicMock(return_value={"order_id": "one", "ts_ms": 1797480108148})
    client.amend_order(order_id="one", ticker="TEST", side="ask", contracts=1, yes_price=.22,
                       client_order_id="id", safety_ctx=OrderSafetyContext(1, .78, 0, 0, 0))
    client._request_json.assert_called_once_with(
        "POST", "/portfolio/events/orders/one/amend", write_ctx=OrderSafetyContext(1, .78, 0, 0, 0),
        json_body=dict(ticker="TEST", side="ask", count="1.00", price="0.2200",
                       exchange_index=-1, client_order_id="id"))
    ok = {"order_id": "one", "reduced_by": "1.00", "ts_ms": 1797480108148}
    client._request_json.return_value = {"orders": [ok]}
    assert receipts.cancel_batch(client, [resting()]) == {"one"}
    client._request_json.assert_called_with("DELETE", "/portfolio/events/orders/batched",
        json_body={"orders": [dict(order_id="one", market_ticker="TEST", exchange_index=-1, subaccount=0)]})
    for rows in ([ok, ok], [ok | {"market_ticker": "OTHER"}], [ok | {"reduced_by": ".9"}]):
        client._request_json.return_value = {"orders": rows}
        with pytest.raises(receipts.UncertainOrder):
            receipts.cancel_batch(client, [resting()])


def test_rate_limited_post_does_not_retry_without_reconciliation(setup):
    client = KalshiDemoClient.__new__(KalshiDemoClient)
    client.trading_session = object()
    client.is_trading_active = MagicMock(return_value=True)
    client.base_url = DEFAULT_DEMO_TRADING_BASE_URL
    client.safety_guard = setup.guard
    client._auth_headers = MagicMock(return_value={})
    client._pace = MagicMock()
    client._client = MagicMock()
    client._client.request.return_value = httpx.Response(429, request=httpx.Request("POST", client.base_url))
    with pytest.raises(httpx.HTTPStatusError):
        client._request_json("POST", "/portfolio/events/orders", write_ctx=OrderSafetyContext(1, .78, 0, 0, 0))
    client.is_trading_active.assert_called_once_with(require_fresh=True)
    client._client.request.assert_called_once()


def test_emergency_attempts_every_cancel_despite_uncertain_size(setup):
    broken = resting()
    del broken["remaining_count_fp"]
    setup.api.list_orders.return_value = [broken, resting(order_id="two")]
    setup.api.cancel_order.side_effect = [
        dict(order_id="one", reduced_by=1), dict(order_id="two", reduced_by=1)]
    result = cancel_all_resting_orders(setup.api, reason="emergency")
    assert result.failed == result.canceled == 1
    assert result.order_ids_canceled == ("two",)
    assert setup.api.cancel_order.call_count == 2


@pytest.mark.parametrize("change", [
    {"book_side": "bid"}, {"price": ".21"}, {"initial_count_fp": "3"}, {"post_only": False},
])
def test_mismatched_echoed_terms_do_not_complete_intent(setup, change):
    setup.api.create_order.return_value = dict(order_id="one", remaining_count="1", fill_count="0", **change)
    with pytest.raises(receipts.UncertainOrder):
        quote(setup, "service", [], [rung()])
    assert len(setup.store.get_pending_order_intents()) == 1


def test_exchange_id_collision_cannot_overwrite_prior_order(setup):
    setup.store.upsert_demo_order(dict(order_id="one", client_order_id="prior", market_ticker="OTHER",
                                       side="ask", price=.30, count=2, remaining_count=2, status="resting"))
    setup.api.create_order.return_value = dict(order_id="one", remaining_count="1", fill_count="0")
    with pytest.raises(receipts.UncertainOrder):
        quote(setup, "service", [], [rung()])
    assert len(setup.store.get_pending_order_intents()) == 1
    assert tuple(setup.store.conn.execute(
        "SELECT market_ticker,remaining_count FROM demo_orders WHERE order_id='one'").fetchone()) == ("OTHER", 2)


def test_failed_intent_update_rolls_back_order_and_retains_reservation(setup):
    import sqlite3
    setup.store.conn.execute("""
        CREATE TRIGGER fail_commit BEFORE UPDATE OF state ON order_intents
        WHEN NEW.state='SUBMITTED' BEGIN SELECT RAISE(ABORT, 'injected failure'); END
    """)
    setup.api.create_order.return_value = dict(order_id="one", remaining_count="1", fill_count="0")
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        quote(setup, "service", [], [rung()])
    assert len(setup.store.get_pending_order_intents()) == 1
    assert not setup.store.conn.execute("SELECT 1 FROM demo_orders").fetchone()


@pytest.mark.parametrize("ts", [None, True, 0, 1797480108, "1797480108148"])
def test_wire_create_needs_matching_engine_receipt(setup, ts):
    client = KalshiDemoClient.__new__(KalshiDemoClient)
    client.safety_guard = setup.guard
    client._request_json = MagicMock(return_value=dict(
        order_id="new", ts_ms=ts, remaining_count="1", fill_count="0"))
    with pytest.raises(receipts.UncertainOrder, match="timestamp"):
        client.create_order(ticker="TEST", side="ask", contracts=1, yes_price=.22,
                            post_only=True, safety_ctx=OrderSafetyContext(1, .78, 0, 0, 0))


def test_ioc_missing_final_quantity_does_not_imply_zero():
    with pytest.raises(receipts.UncertainOrder, match="remaining_count"):
        receipts.created(dict(order_id="one", fill_count="1"), ticker="TEST", client_id="id",
                         contracts=2, post_only=False, immediate=True)


def test_missing_fill_history_does_not_allow_amending_or_reposting():
    old = resting()
    del old["fill_count_fp"]
    assert plan_queue_preserving_ladder_actions(
        desired_rungs=[rung()], resting_orders=[old]) == ([old], [], [])


@pytest.mark.parametrize("change", [
    {"trading_env": "prod"}, {"dry_run": True}, {"balance_dollars": float("nan")},
    {"reconciliation_ok": False}, {"reconciliation_error": "incomplete page"},
])
def test_wrong_account_or_invalid_cash_cannot_cancel_or_quote(setup, change):
    account = AccountState("demo", False, True, None, 100, 0)
    for key, value in change.items():
        setattr(account, key, value)
    with pytest.raises(SafetyViolationError):
        setup.service.reconcile_ladder(desired_rungs=[rung(.4)], resting_orders=[resting()],
            account=account, hourly_orders_used=0, data_stale_reason=None, cycle_bucket="test")
    setup.api.cancel_order.assert_not_called()
    setup.api.create_order.assert_not_called()
