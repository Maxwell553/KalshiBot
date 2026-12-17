"""Exercise the execution supervisor without account access or real orders."""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from kalshi_weather.config import DEFAULT_DEMO_TRADING_BASE_URL as DEMO, SafetyLimits
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.kalshi_ws import (KalshiWebSocketClient, LiveExecutionSupervisor,
                                      LiveOrderbookState, RestingOrderWatch)
from kalshi_weather.safety import SafetyGuard, SafetyViolationError, OrderSafetyContext
from kalshi_weather.storage import WeatherStorage

CHANNELS = ("orderbook_delta", "trade", "ticker", "fill", "user_orders")


def ack(oid,tk):
    return dict(order_id=oid,ticker=tk,reduced_by_fp="1.00",ts_ms=1797470000000)


def guard(cancel=ack):
    return LiveExecutionSupervisor(trading_base_url=DEMO, safety_limits=SafetyLimits(_env_file=None),
                                   cancel_order_fn=cancel)


def send(sup,kind,body,sid=1,**kw):
    kw.setdefault("sending_ts_ms", int(time.time()*1000))
    asyncio.run(sup.ws_client._dispatch_message(dict(type=kind,msg=body,sid=sid,**kw)))


def subscribe(sup):
    for i,c in enumerate(CHANNELS,1):
        send(sup,"subscribed",dict(channel=c,sid=i))


def snapshot(sup,tk="A",seq=1):
    send(sup,"orderbook_snapshot",dict(market_ticker=tk,yes_dollars_fp=[["0.1850","5.00"]],
         no_dollars_fp=[["0.7550","5.00"]]),seq=seq)


def ready(sup):
    subscribe(sup)
    snapshot(sup)
    snapshot(sup,"B",seq=2)
    sup.protection.reconcile(sup.protection.account_epoch(),[])
    sup.require_healthy("A")


def watch(sup,tk="A"):
    sup.register_resting_order(RestingOrderWatch("order"+tk,tk,"ask",.25,.10))


def test_partial_execution_and_rest_race():
    sup=guard()
    ready(sup)
    watch(sup)
    prior=sup.protection.account_epoch()
    fill=dict(market_ticker="A",order_id="orderA",trade_id="trade",count_fp="1.00")
    send(sup,"fill",fill,sid=4)
    assert sup.toxic_watcher.watched_order_ids()=={"orderA"}
    for epoch,rows in [(prior,[fill]),(sup.protection.account_epoch(),[]),
                       (sup.protection.account_epoch(),[dict(fill,order_id="other")])]:
        sup.protection.reconcile(epoch,rows)
        with pytest.raises(SafetyViolationError):
            sup.require_healthy("B")
    sup.protection.reconcile(sup.protection.account_epoch(),[fill])
    sup.require_healthy("A")
    terminal=dict(order_id="orderA",ticker="A",remaining_count_fp="0.00",status="executed")
    for kw in (dict(ticker="B"),dict(remaining_count_fp="1"),dict(status="resting")):
        send(sup,"user_order",terminal|kw,sid=5)
        assert sup.toxic_watcher.watched_order_ids()=={"orderA"}
    send(sup,"user_order",terminal,sid=5)
    assert not sup.toxic_watcher.watched_order_ids()


@pytest.mark.parametrize("seq",[2,1,4,None,True])
def test_lost_duplicate_and_malformed_sequences_invalidate_entire_subscription(seq):
    api=MagicMock(side_effect=ack)
    sup=guard(api)
    ready(sup)
    watch(sup)
    watch(sup,"B")
    with pytest.raises(ConnectionError):
        send(sup,"orderbook_delta",dict(market_ticker="A",side="yes",price=20,delta=1),seq=seq)
    assert api.call_count==2 and not sup.get_live_mids() and not sup.ws_client.books
    assert sup.stats()["confirmed_cancels"]==2
    with pytest.raises(SafetyViolationError):
        sup.require_healthy("B")


@pytest.mark.parametrize("reply",[None,{},dict(order_id="other"),dict(reduced_by_fp="0"),dict(ts_ms=None),
                                  dict(status="resting"),dict(remaining_count_fp="1.00"),"timeout"])
def test_unconfirmed_cancel_retains_watch_and_blocks_all_markets(reply):
    def cancel(oid,tk):
        if reply=="timeout":
            raise TimeoutError()
        return ack(oid,tk)|reply if reply else reply
    sup=guard(cancel)
    ready(sup)
    watch(sup)
    assert sup.on_weather_event(fair_probs_by_ticker={"A":.28})==[]
    assert sup.stats()["unresolved_cancels"]==1 and sup.stats()["confirmed_cancels"]==0
    assert sup.toxic_watcher.watched_order_ids()=={"orderA"}
    with pytest.raises(SafetyViolationError):
        sup.require_healthy("B")
    send(sup,"user_order",dict(ticker="A",order_id="orderA",status="canceled",remaining_count_fp="0"),sid=5)
    assert sup.stats()["unresolved_cancels"]==0
    sup.require_healthy("B")


def test_old_depth_cannot_be_refreshed_by_trades_or_tickers(monkeypatch):
    sup=guard()
    ready(sup)
    watch(sup)
    from kalshi_weather import ws_protection
    now=ws_protection.time.monotonic()
    monkeypatch.setattr(ws_protection,"time",SimpleNamespace(monotonic=lambda:now+36))
    send(sup,"ticker",dict(market_ticker="A",yes_bid=19,yes_ask=23),sid=3)
    send(sup,"trade",dict(market_ticker="A",yes_price=20,count=1),sid=2)
    with pytest.raises(SafetyViolationError):
        sup.require_healthy("A")
    assert not sup.get_live_mids()
    sup._check_watches()
    assert sup.stats()["confirmed_cancels"]==1


def test_empty_snapshot_cannot_resurrect_ticker_and_disconnect_requires_new_account_read():
    sup=guard()
    ready(sup)
    assert sup.get_live_mids()=={"A":.215,"B":.215}
    send(sup,"orderbook_snapshot",dict(market_ticker="A",yes_dollars_fp=[],no_dollars_fp=[]),seq=3)
    send(sup,"ticker",dict(market_ticker="A",yes_bid=20,yes_ask=30),sid=3)
    assert sup.ws_client.books["A"].mid_price is None and "A" not in sup.get_live_mids()
    sup.ws_client._lose_protection()
    assert not sup.get_live_mids()
    sup.ws_client._last_seq_by_sid.clear()
    subscribe(sup)
    snapshot(sup)
    with pytest.raises(SafetyViolationError):
        sup.require_healthy("A")
    sup.protection.reconcile(sup.protection.account_epoch(),[])
    sup.require_healthy("A")


@pytest.mark.parametrize("change",[dict(delta_fp="NaN"),dict(delta_fp="-10"),dict(side="bad"),
                                   dict(price_dollars="2.1")])
def test_malformed_depth_loses_protection(change):
    sup=guard()
    ready(sup)
    with pytest.raises(ValueError):
        send(sup,"orderbook_delta",dict(market_ticker="A",price_dollars=".185",side="yes",delta_fp="2")|change,seq=3)
    assert not sup.get_live_mids()


def test_cent_and_fixed_point_prices_do_not_collapse():
    book=LiveOrderbookState("A")
    book.apply_snapshot(dict(yes=[[1,10]],no=[[92,10]]))
    assert book.best_yes_bid==.01
    book.apply_snapshot(dict(yes_dollars_fp=[[".0150","7"],[".0140","3"]],no_dollars_fp=[[".9740","2"]]))
    assert book.best_yes_bid==.015 and book.best_yes_ask==.026
    book.apply_delta(dict(price_dollars=".015",side="yes",delta_fp="-7"))
    assert book.best_yes_bid==.014


def test_guarded_trader_creates_no_intent_when_disconnected(tmp_path):
    sup=guard()
    obj=DemoTrader.__new__(DemoTrader)
    obj.demo_client=MagicMock()
    obj._trading_env="demo"
    obj.ws_supervisor=sup
    obj.settings=SimpleNamespace(strategy=SimpleNamespace(enable_ws_toxic_guard=True))
    obj.safety_guard=SafetyGuard(DEMO,SafetyLimits(_env_file=None))
    with WeatherStorage(tmp_path/"test.db") as obj.storage:
        with pytest.raises(SafetyViolationError,match="account reconciliation"):
            obj._submit_order_idempotent(ticker="A",series_ticker="A",side="ask",contracts=1,
                yes_price=.20,post_only=True,safety_ctx=OrderSafetyContext(1,.8,0,0,0),cycle_bucket="test")
        assert not obj.storage.get_pending_order_intents()
        obj.demo_client.create_order.assert_not_called()


@pytest.mark.parametrize("url,key",[("ws://127.0.0.1:1212","test"),("wss://invalid.example",None)])
def test_test_override_is_unsigned_and_loopback_only(url,key):
    with pytest.raises(SafetyViolationError):
        KalshiWebSocketClient(ws_url_override=url,api_key_id=key)


def test_refresh_request_never_renews_book_without_response(monkeypatch):
    from unittest.mock import AsyncMock
    from kalshi_weather import ws_protection
    sup=guard()
    ready(sup)
    sup.ws_client._subscribed_tickers=["A","B"]
    writer=MagicMock()
    writer.drain=AsyncMock()
    now=ws_protection.time.monotonic()
    monkeypatch.setattr(ws_protection,"time",SimpleNamespace(monotonic=lambda:now+36))
    asyncio.run(sup.ws_client._request_depth(writer))
    writer.write.assert_called_once()
    assert not sup.get_live_mids() and sup.ws_client.snapshot_requests==1
    snapshot(sup,"A",seq=3)
    assert set(sup.get_live_mids())=={"A"}


def test_empty_replacement_cancels_only_that_ticker():
    cancel=MagicMock(side_effect=ack)
    sup=guard(cancel)
    ready(sup)
    watch(sup)
    watch(sup,"B")
    send(sup,"orderbook_snapshot",dict(market_ticker="A",yes_dollars_fp=[],no_dollars_fp=[]),seq=3)
    cancel.assert_called_once_with("orderA","A")
    assert sup.toxic_watcher.watched_order_ids()=={"orderB"}


def test_cancellation_during_private_notification_is_not_submitted_twice():
    calls=[]
    def cancel(oid,tk):
        calls.append(oid)
        assert not sup.on_weather_event(fair_probs_by_ticker={tk:.35})
        with pytest.raises(SafetyViolationError):
            sup.require_healthy("B")
        return ack(oid,tk)
    sup=guard(cancel)
    ready(sup)
    watch(sup)
    assert len(sup.on_weather_event(fair_probs_by_ticker={"A":.3}))==1
    assert calls==["orderA"] and sup.stats()["confirmed_cancels"]==1


@pytest.mark.parametrize("delay",[None,True,6000,-2000])
def test_untrustworthy_exchange_time_cannot_refresh_depth(delay):
    sup=guard()
    ready(sup)
    watch(sup)
    stamp=int(time.time()*1000)-delay if type(delay) is int else delay
    with pytest.raises(ConnectionError,match="send time"):
        send(sup,"orderbook_delta",dict(market_ticker="A",price_dollars=".185",side="yes",delta_fp="2"),
             seq=3,sending_ts_ms=stamp)
    assert not sup.get_live_mids() and sup.stats()["confirmed_cancels"]==1


@pytest.mark.parametrize("terminal_first", [True, False])
def test_short_cancel_needs_rest_even_if_terminal_arrives_first(terminal_first):
    terminal = dict(ticker="A", order_id="orderA", status="canceled", remaining_count_fp="0")
    def cancel(oid, tk):
        if terminal_first:
            send(sup, "user_order", terminal, sid=5)
        return ack(oid, tk) | dict(reduced_by_fp="0.60")
    sup = guard(cancel)
    ready(sup)
    prior = sup.protection.account_epoch()
    sup.register_resting_order(RestingOrderWatch("orderA", "A", "ask", .25, .10, remaining_contracts=1))
    assert sup.on_weather_event(fair_probs_by_ticker={"A": .28}) == []
    assert sup.stats()["confirmed_cancels"] == 0
    if not terminal_first:
        assert sup.stats()["unresolved_cancels"] == 1
        send(sup, "user_order", terminal, sid=5)
    sup.protection.reconcile(prior, [])
    with pytest.raises(SafetyViolationError):
        sup.require_healthy("B")
    sup.protection.reconcile(sup.protection.account_epoch(), [])
    sup.require_healthy("B")


def test_known_fractional_remaining_can_be_canceled():
    from decimal import Decimal
    sup = guard(lambda oid, tk: ack(oid, tk) | dict(reduced_by_fp="0.60"))
    ready(sup)
    sup.register_resting_order(RestingOrderWatch("orderA", "A", "ask", .25, .10,
                                                remaining_contracts=Decimal(".60")))
    assert len(sup.on_weather_event(fair_probs_by_ticker={"A": .28})) == 1
    assert sup.stats()["confirmed_cancels"] == 1
    sup.require_healthy("B")


@pytest.mark.parametrize("fields", [dict(status="executed"), dict(status="filled", fill_count_fp="0"),
                                   dict(status="resting", fill_count_fp=".4"),
                                   dict(status="canceled", fill_count_fp="invalid")])
def test_order_update_can_precede_private_fill(fields):
    sup = guard()
    ready(sup)
    send(sup, "user_order", dict(ticker="A", order_id="orderA", **fields), sid=5)
    with pytest.raises(SafetyViolationError):
        sup.require_healthy("B")


def test_stalled_thread_cannot_keep_trading_or_revive_quotes_after_stop():
    cancel = MagicMock(side_effect=ack)
    sup = guard(cancel)
    ready(sup)
    watch(sup)
    sup._thread = MagicMock()
    sup._thread.is_alive.return_value = True
    sup._started = True
    sup.stop(join_timeout=0)
    assert not sup.get_live_mids()
    assert cancel.call_count == 1
    with pytest.raises(SafetyViolationError):
        sup.require_healthy("B")
    with pytest.raises(ConnectionError):
        subscribe(sup)
    with pytest.raises(SafetyViolationError):
        sup.start(market_tickers=["A"])
    # A create that was in flight during shutdown can acknowledge later.
    watch(sup, "B")
    assert cancel.call_count == 2
    assert not sup.toxic_watcher.watched_order_ids()


def test_supervisor_close_precedes_event_loop_stop_without_reconnecting(caplog):
    from unittest.mock import AsyncMock
    sup = guard()
    ready(sup)
    async def during_close(**kwargs):
        sup.protection.close()
        raise ConnectionError("late message during shutdown")
    sup.ws_client.stream_once = AsyncMock(side_effect=during_close)
    asyncio.run(sup.ws_client.run_forever(market_tickers=["A"],max_reconnects=2,
                                        base_reconnect_delay=.05))
    assert sup.ws_client.stream_once.await_count == 1
    assert sup.ws_client.reconnect_count == 0
    assert "reconnecting" not in caplog.text


def test_closed_stream_never_opens_another_socket(monkeypatch):
    from unittest.mock import AsyncMock
    connect=AsyncMock(side_effect=AssertionError("unexpected connection"))
    monkeypatch.setattr(asyncio,"open_connection",connect)
    sup=guard()
    sup.protection.close()
    assert asyncio.run(sup.ws_client.stream_once(market_tickers=["A"])) == 0
    connect.assert_not_awaited()
