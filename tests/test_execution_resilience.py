"""Synthetic exchange faults and pre-dispatch book checks. No keys or network."""
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import demo_trader, http_client
from kalshi_weather.demo_trader import DemoTrader, MakerWouldCross
from kalshi_weather.kalshi_public import KalshiPublicClient
from kalshi_weather.safety import OrderSafetyContext, SafetyViolationError


@pytest.fixture
def trader(monkeypatch):
    bot = object.__new__(DemoTrader)
    bot._full_strategy = True
    bot.demo_client = Mock()
    bot.demo_client.is_trading_active.return_value = True
    bot._trading_env = "demo"
    bot.settings = SimpleNamespace(strategy=SimpleNamespace(enable_live_informed_alpha=True))
    bot.storage = Mock()
    bot.safety_guard = Mock()
    bot.demo_public = Mock()
    monkeypatch.setattr(demo_trader, "time", SimpleNamespace(
        monotonic=lambda: 100., time=lambda: 500., sleep=Mock()))
    return bot


def test_restarts_reads_from_balance_and_rechecks_status_on_timeout(trader):
    client = trader.demo_client
    client.get_balance.side_effect = ["stale", "fresh"]
    client.get_positions.side_effect = [["old"], ["new"]]
    client.get_fills.side_effect = [httpx.ReadTimeout("late"), []]
    client.is_trading_active.side_effect = [True, False]
    session, _, balance, positions, *_ = trader._read_account_snapshot()
    assert session is None
    assert balance == "fresh" and positions == ["new"]
    assert client.list_orders.call_count == client.is_trading_active.call_count == 2
    client.create_order.assert_not_called()


@pytest.mark.parametrize("error,attempts", [
    (httpx.ConnectTimeout("offline"), 2), (httpx.RemoteProtocolError("lost"), 2),
    (ValueError("corrupt"), 1), (SafetyViolationError("paused"), 1),
])
def test_unrecovered_account_read_fails_closed(trader, error, attempts):
    trader.ws_supervisor = None
    trader.storage.get_pending_order_intents.return_value = []
    trader.demo_client.get_positions.side_effect = error
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(demo_trader.order_transitions, "awaiting_account", lambda *_: False)
        trader._reconcile_account()
    assert trader.demo_client.get_balance.call_count == attempts
    assert not trader._last_reconciliation_ok and trader._account_session is None
    trader.storage.upsert_demo_fills.assert_not_called()


def test_no_retry_on_shutdown_or_outside_full_strategy(trader):
    trader.demo_client.get_balance.side_effect = httpx.ReadTimeout("offline")
    for trader._full_strategy, trader._stop_requested in [(True, True), (False, False)]:
        with pytest.raises(httpx.ReadTimeout):
            trader._read_account_snapshot()
    assert trader.demo_client.get_balance.call_count == 2


def test_market_scan_reaches_second_page_and_deduplicates():
    http = Mock()
    http.get_json.side_effect = [
        dict(markets=[dict(ticker="A")], cursor="next"),
        dict(markets=[dict(ticker="A"), dict(ticker="B")], cursor=""),
    ]
    got = KalshiPublicClient(http_client=http).list_markets(series_ticker="SER", require_complete=True)
    assert got == [dict(ticker="A"), dict(ticker="B")]
    assert http.get_json.call_args.kwargs["params"]["cursor"] == "next"


@pytest.mark.parametrize("second", [
    dict(markets=[], cursor="next"), dict(markets=[], cursor="another"),
    dict(markets=[dict(ticker="A", changed=True)], cursor=""), dict(markets=[]),
    dict(markets=[None], cursor=""), dict(cursor=""),
])
def test_partial_or_inconsistent_scan_is_not_priced(second):
    http = Mock()
    http.get_json.side_effect = [dict(markets=[dict(ticker="A")], cursor="next"), second]
    with pytest.raises(ValueError):
        KalshiPublicClient(http_client=http).list_markets(
            series_ticker="SER", max_pages=2, require_complete=True)


@pytest.mark.parametrize("side,price,cross", [
    ("bid", .72, True), ("bid", .7199, False), ("ask", .68, True), ("ask", .6801, False),
])
def test_fixed_point_cross_check(side, price, cross):
    http = Mock()
    http.get_json.return_value = {"orderbook_fp": {
        "no_dollars": [["0.2800", "2.00"]], "yes_dollars": [["0.6800", "1.00"]]}}
    assert KalshiPublicClient(http_client=http).maker_would_cross("TEST", side, price, deadline=5) is cross


@pytest.mark.parametrize("levels", [None, [["NaN", "2"]], [[".10", "0"]], [[True]], [[".5", "inf"]]])
def test_malformed_opposite_quotes_are_not_treated_as_empty(levels):
    http = Mock()
    http.get_json.return_value = {"orderbook_fp": {"no_dollars": levels}}
    with pytest.raises(ValueError):
        KalshiPublicClient(http_client=http).maker_would_cross("TEST", "bid", .5, deadline=5)


def submit(bot, bucket="entry"):
    return bot._submit_order_idempotent(
        ticker="TEST", series_ticker="SER", side="bid", contracts=1, yes_price=.5,
        post_only=True, safety_ctx=OrderSafetyContext(1, .5, 0, 0, 0, quote_deadline_monotonic=103.),
        cycle_bucket=bucket)


@pytest.mark.parametrize("bucket", ["entry", "cycle-passivetp"])
@pytest.mark.parametrize("result,error", [(True, MakerWouldCross), (httpx.ReadTimeout("late"), SafetyViolationError)])
def test_blocked_maker_never_reserves_intent_or_posts(trader, bucket, result, error):
    trader.demo_public.maker_would_cross.side_effect = [result]
    with pytest.raises(error):
        submit(trader, bucket)
    trader.storage.create_order_intent.assert_not_called()
    trader.demo_client.create_order.assert_not_called()


def test_valid_book_preserves_earlier_deadline_and_never_retries_lost_post(trader):
    trader.demo_public.maker_would_cross.return_value = False
    trader.storage.create_order_intent.return_value = ({}, True)
    trader.demo_client.create_order.side_effect = httpx.ReadTimeout("lost ack")
    with pytest.raises(httpx.ReadTimeout):
        submit(trader)
    trader.demo_client.create_order.assert_called_once()
    args = trader.demo_client.create_order.call_args.kwargs
    assert args["safety_ctx"].quote_deadline_monotonic == 103
    assert args["post_only"] and args["yes_price"] == .5
    assert not trader._last_reconciliation_ok
    trader.storage.mark_order_intent_failed.assert_not_called()


def test_market_cooldown_survives_short_deadline_and_recovers(monkeypatch):
    t = [100.]
    monkeypatch.setattr(http_client, "time", SimpleNamespace(
        monotonic=lambda: t[0], sleep=lambda seconds: t.__setitem__(0, t[0]+seconds)))
    url = "https://example.test/markets"
    req = httpx.Request("GET", url)
    with http_client.RateLimitedHttpClient(user_agent="test", min_interval_seconds=.4,
                                          adaptive_pacing=True) as http:
        get = Mock(side_effect=[httpx.Response(429, headers={"Retry-After": "3"}, request=req)]
                   + [httpx.Response(200, json={}, request=req)] * 5)
        monkeypatch.setattr(http._client, "get", get)
        with pytest.raises(httpx.HTTPStatusError):
            http.get_json(url, deadline=102.)
        with pytest.raises(TimeoutError):
            http.get_json(url, deadline=101.)
        assert get.call_count == 1
        http.get_json("https://another.test/markets")
        assert t[0] == 100
        http.get_json(url)
        http.get_json(url)
        assert t[0] == pytest.approx(103.5)
        t[0] += 61
        http.get_json(url)
        http.get_json(url)
        assert t[0] == pytest.approx(164.9)


@pytest.mark.parametrize("started", [(40., 500.), (100., 440.), (101., 500.), (100., 501.)])
def test_expired_account_never_rechecks_books_or_reserves_more_intents(trader, started):
    trader._account_started = started
    trader._account_session = object()
    for bucket in ["entry", "cycle-passivetp", "other"]:
        with pytest.raises(SafetyViolationError, match="expired before book recheck"):
            submit(trader, bucket)
    assert trader._snapshot_expired and trader._account_session is None
    trader.demo_public.maker_would_cross.assert_not_called()
    trader.storage.create_order_intent.assert_not_called()
    trader.demo_client.create_order.assert_not_called()


def test_expiry_during_book_read_does_not_create_failed_intent(trader):
    trader._account_started = (40.01, 440.01)

    def slow_read(*args, **kwargs):
        trader._account_started = (39.9, 439.9)
        return False

    trader.demo_public.maker_would_cross.side_effect = slow_read
    with pytest.raises(SafetyViolationError, match="expired before intent creation"):
        submit(trader)
    trader.demo_public.maker_would_cross.assert_called_once()
    trader.storage.create_order_intent.assert_not_called()
    trader.demo_client.create_order.assert_not_called()


@pytest.fixture
def discovery(trader):
    trader.dry_run = trader._stop_requested = trader._transport_failure = False
    trader._account_started = (80., 480.)
    trader._account_session = trader.demo_client.trading_session
    trader._fill_wakeup = SimpleNamespace(pending=False)
    trader._last_reconciliation_ok = True
    trader._reconcile_account = Mock(return_value=(12., 35., ["new"], ["remaining"], 3, 3))
    return demo_trader.DemoCycleSummary(False, 45., 20., fills_reconciled=2, settlements_reconciled=2)


@pytest.mark.parametrize("started", [(80., 500.), (100., 480.), (42., 445.)])
def test_slow_discovery_replaces_whole_account_before_cancels(trader, discovery, started):
    trader._account_started = started
    assert trader._account_after_market_reads(discovery, ["old"], []) == (["new"], ["remaining"])
    trader._reconcile_account.assert_called_once_with()
    assert (discovery.balance_dollars, discovery.portfolio_value_dollars) == (12., 35.)
    assert (discovery.fills_reconciled, discovery.settlements_reconciled) == (5, 3)
    trader.demo_client.cancel_order.assert_not_called()
    trader.demo_client.create_order.assert_not_called()


def test_refresh_does_not_count_the_same_settlements_twice(trader, discovery):
    discovery.settlements_reconciled = 3
    assert trader._account_after_market_reads(discovery, [], []) is not None
    assert discovery.settlements_reconciled == 3
    assert discovery.fills_reconciled == 5


@pytest.mark.parametrize("fault", ["pending", "stop", "invalid", "old", "session", "no_start"])
@pytest.mark.parametrize("during", [False, True])
def test_refresh_failure_never_reuses_previous_account(trader, discovery, fault, during):
    def invalidate():
        if fault == "pending":
            trader._fill_wakeup.pending = True
        elif fault == "stop":
            trader._stop_requested = True
        elif fault == "invalid":
            trader._last_reconciliation_ok = False
        elif fault == "old":
            trader._account_started = (40., 440.)
        elif fault == "session":
            trader._account_session = object()
        else:
            trader._account_started = None
        return trader._reconcile_account.return_value

    if during:
        trader._reconcile_account.side_effect = invalidate
    else:
        invalidate()
    assert trader._account_after_market_reads(discovery, [], []) is None
    assert trader._reconcile_account.call_count == int(during)
    trader.demo_client.create_order.assert_not_called()
    trader.demo_client.cancel_order.assert_not_called()


@pytest.mark.parametrize("fresh,dry,full", [(True, False, True), (False, True, True), (False, False, False)])
def test_no_extra_read_on_fast_scans_or_other_modes(trader, discovery, fresh, dry, full):
    trader.dry_run = dry
    trader._full_strategy = full
    if fresh:
        trader._account_started = (80.01, 480.01)
    assert trader._account_after_market_reads(discovery, ["old"], ["working"]) == (["old"], ["working"])
    trader._reconcile_account.assert_not_called()


@pytest.mark.parametrize("bucket", ["entry", "cycle-passivetp"])
@pytest.mark.parametrize("event", ["fill", "disconnect", "shutdown"])
def test_interrupt_during_maker_book_read_never_reserves_an_intent(trader, bucket, event):
    from kalshi_weather.fill_wakeup import FillWakeup

    trader._fill_wakeup = wakeup = FillWakeup()
    wakeup.online.set()

    def interrupted(*args, **kwargs):
        if event == "fill":
            wakeup.notify({"order_id": "previous", "trade_id": "new"})
        elif event == "disconnect":
            wakeup.disconnected()
        else:
            trader._stop_requested = True
        return False

    trader.demo_public.maker_would_cross.side_effect = interrupted
    reason = "Shutdown" if event == "shutdown" else "Reconcile private fills"
    with pytest.raises(SafetyViolationError, match=reason):
        submit(trader, bucket)
    assert wakeup.pending == (event != "shutdown")
    trader.storage.create_order_intent.assert_not_called()
    trader.demo_client.create_order.assert_not_called()
