"""Exercise order dispatch races against local SQLite and a synthetic transport."""
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import kalshi_demo
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.safety import OrderSafetyContext, SafetyViolationError
from kalshi_weather.storage import WeatherStorage


@pytest.fixture
def bot(tmp_path, monkeypatch):
    obj = object.__new__(DemoTrader)
    obj._trading_env = "demo"
    obj._stop_requested = False
    obj.settings = SimpleNamespace(strategy=SimpleNamespace(enable_ws_toxic_guard=False))
    api = obj.demo_client = object.__new__(KalshiDemoClient)
    api.base_url = "https://example.invalid"
    api.budget = None
    api._pace = Mock()
    api._auth_headers = Mock(return_value={})
    api.is_trading_active = Mock(return_value=True)
    api.trading_session = object()
    api.safety_guard = obj.safety_guard = Mock(spec=["assert_venue", "check_order_allowed", "record_order_timestamp"])
    api._client = Mock()
    api.stop_requested = lambda: obj._stop_requested
    api._client.request.side_effect = httpx.ReadTimeout("ambiguous acknowledgment")
    monkeypatch.setattr(kalshi_demo, "time", SimpleNamespace(
        time=lambda: 1000, monotonic=lambda: 10., sleep=Mock()))
    with WeatherStorage(tmp_path / "ledger.sqlite") as obj.storage:
        yield obj


def send(bot, **kwargs):
    return bot._submit_order_idempotent(
        ticker="TEST", series_ticker="TEST", side="bid", contracts=1, yes_price=.5,
        post_only=True, safety_ctx=OrderSafetyContext(1, .5, 0, 0, 0),
        cycle_bucket="20261220T1700", **kwargs)


def test_expiry_race_never_leaves_a_phantom_intent(bot, monkeypatch):
    original = bot.storage.create_order_intent
    def slow_save(**kw):
        saved = original(**kw)
        monkeypatch.setattr(kalshi_demo.time, "time", lambda: 1100)
        return saved
    monkeypatch.setattr(bot.storage, "create_order_intent", slow_save)
    with pytest.raises(SafetyViolationError):
        send(bot, expiration_time=1050)
    assert not bot.storage.get_pending_order_intents(trading_env="demo")
    bot.demo_client._client.request.assert_not_called()


def test_shutdown_before_intent(bot):
    bot._stop_requested = True
    with pytest.raises(SafetyViolationError):
        send(bot)
    assert not bot.storage.conn.execute("SELECT 1 FROM order_intents").fetchall()
    bot.demo_client._client.request.assert_not_called()


@pytest.mark.parametrize("reduce", [False, True])
def test_stop_during_signing_forbids_order_post_but_permits_cancel(bot, reduce):
    api = bot.demo_client
    def stop(*args):
        bot._stop_requested = True
        return {}
    api._auth_headers.side_effect = stop
    with pytest.raises(SafetyViolationError):
        api._request_json("POST", "/portfolio/events/orders", json_body={"ticker": "TEST"},
                          write_ctx=SimpleNamespace(is_reduce_only=reduce))
    api._client.request.assert_not_called()
    api._client.request.side_effect = [httpx.Response(200, json={"ack": True})]
    assert api._request_json("DELETE", "/portfolio/events/orders/test") == {"ack": True}


def test_lost_post_is_still_pending_and_repeat_is_suppressed(bot):
    with pytest.raises(httpx.ReadTimeout):
        send(bot)
    with pytest.raises(RuntimeError, match="Duplicate order intent"):
        send(bot)
    assert len(bot.storage.get_pending_order_intents(trading_env="demo")) == 1
    bot.demo_client._client.request.assert_called_once()


@pytest.mark.parametrize("payload", [
    {"balance_dollars": "Infinity", "portfolio_value": 0},
    {"balance": True, "portfolio_value": 0},
    {"balance": 100, "portfolio_value_dollars": "NaN"},
    {"balance": 100}, {"balance_dollars": "bad", "balance": 100, "portfolio_value": 0},
    {"balance": 100, "portfolio_value": None},
])
def test_malformed_portfolio_never_supplies_risk_inputs(bot, payload):
    bot.demo_client._request_json = Mock(return_value=payload)
    with pytest.raises(RuntimeError):
        bot.demo_client.get_balance()


@pytest.mark.parametrize("payload", [
    dict(balance=105, portfolio_value=7),
    dict(balance_dollars="1.05", portfolio_value_dollars="0.0700"),
])
def test_supported_portfolio_formats(bot, payload):
    bot.demo_client._request_json = Mock(return_value=payload)
    bal = bot.demo_client.get_balance()
    assert (bal.balance_dollars, bal.portfolio_value_dollars) == (1.05, .07)


@pytest.mark.parametrize("header", ["120", "Thu, 01 Jan 2099 00:00:00 GMT"])
def test_long_rate_limit_never_retries_early(bot, header):
    api = bot.demo_client
    req = httpx.Request("GET", api.base_url + "/portfolio/orders")
    api._client.request.side_effect = [
        httpx.Response(429, request=req, headers={"Retry-After": header}),
        httpx.Response(200, request=req, json={"orders": [], "cursor": ""}),
    ]
    with pytest.raises(httpx.HTTPStatusError):
        api.list_orders()
    api._client.request.assert_called_once()


def test_nonobject_envelope_cannot_hide_duplicate_fields(bot):
    api = bot.demo_client
    req = httpx.Request("GET", api.base_url + "/portfolio/orders")
    api._client.request.side_effect = [httpx.Response(
        200, request=req, json=[["orders", [{"order_id": "opaque"}]], ["orders", []], ["cursor", ""]])]
    with pytest.raises(RuntimeError, match="object"):
        api.list_orders()


def test_no_redirect_payload_accepted_as_account_snapshot(bot):
    api = bot.demo_client
    req = httpx.Request("GET", api.base_url + "/portfolio/orders")
    api._client.request.side_effect = [httpx.Response(
        302, request=req, json={"orders": [], "cursor": ""})]
    with pytest.raises(httpx.HTTPStatusError):
        api.list_orders()


@pytest.mark.parametrize("side,action,book", [
    ("no", "buy", "ask"), ("no", "sell", "bid"),
    ("yes", "sell", "ask"), ("yes", "buy", "bid"),
    ("no", "buy", None), ("no", "sell", None),
])
@pytest.mark.parametrize("mode", ["closing", "adding", "excess", "close_window"])
def test_stale_cancel_classifies_yes_book_direction_and_size(bot, side, action, book, mode):
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 12, 20, 16, 30, tzinfo=timezone.utc)
    bot.settings.strategy = SimpleNamespace(stale_order_minutes=60, use_prod_reference_oracle=False,
                                            min_minutes_to_close=30)
    bot.settings.mirror_public_makers = False
    bot.settings.safety = SimpleNamespace(max_orders_per_hour=80)
    bot.demo_client = Mock()
    bot.demo_client.cancel_order.return_value = dict(order_id="old", ticker="TEST", reduced_by_fp="2")
    row = dict(order_id="old", ticker="TEST", created_time=(now-timedelta(hours=2)).isoformat(),
               client_order_id="old-client", initial_count_fp="2", remaining_count_fp="2",
               fill_count_fp="0", yes_price_dollars=".50", side=side, action=action)
    if book:
        row["book_side"] = book
    ask = (side == "no") == (action == "buy")
    qty = (1 if mode == "excess" else 2) * (1 if ask else -1) * (-1 if mode == "adding" else 1)
    mins = 10 if mode == "close_window" else 300
    canceled, remaining = bot._cancel_stale_orders(
        [row], {"TEST": (now+timedelta(minutes=mins)).isoformat()}, now,
        positions=[dict(ticker="TEST", position_fp=str(qty))])
    if mode == "closing":
        assert canceled == 0 and remaining == [row]
        bot.demo_client.cancel_order.assert_not_called()
    else:
        assert canceled == 1 and not remaining
        assert bot.storage.conn.execute("SELECT side FROM demo_orders").fetchone()[0] == ("ask" if ask else "bid")


@pytest.mark.parametrize("qty", [5, -5])
def test_competing_closes_cannot_jointly_reverse_inventory(qty):
    from itertools import permutations
    closes = [dict(order_id=str(i), created_time=f"2026-12-20T10:00:0{i}Z", remaining_count_fp=str(n))
              for i, n in enumerate([3, 4, 2, .25])]
    for order in permutations(closes):
        assert DemoTrader._excess_exit_ids(list(order), qty) == {"1", "3"}
    assert not DemoTrader._excess_exit_ids(closes[:2], 7)


@pytest.mark.parametrize("qty,book", [(0.75, "ask"), (-.75, "bid")])
def test_fractional_remainder_cannot_mask_new_exposure(qty, book):
    assert DemoTrader._resting_exit(dict(book_side=book, remaining_count_fp=".75"), qty)
    assert not DemoTrader._resting_exit(dict(book_side=book, remaining_count_fp=".76"), qty)
    assert not DemoTrader._resting_exit(dict(book_side=book), qty)


def test_signed_market_cursor_and_rate_limit(bot):
    api = bot.demo_client
    api.budget = Mock()
    req = httpx.Request("GET", "https://example.invalid/markets")
    first = {"ticker": "KXHIGH-A"}
    second = {"ticker": "KXHIGH-B"}
    api._client.request.side_effect = [
        httpx.Response(429, request=req, headers={"Retry-After": "3"}),
        httpx.Response(200, request=req, json={"cursor": "next", "markets": [first]}),
        httpx.Response(200, request=req, json={"cursor": "", "markets": [first, second]}),
    ]
    assert api.open_market_pages("KXHIGH") == [first, second]
    api.budget.defer.assert_called_once_with("signed-markets", 3)
    assert api.budget.acquire.call_count == 3
    for call in api._client.request.call_args_list:
        assert call.args == ("GET", str(req.url))
        assert call.kwargs["params"]["status"] == "open"
        assert call.kwargs["params"]["series_ticker"] == "KXHIGH"
    assert api._client.request.call_args.kwargs["params"]["cursor"] == "next"


@pytest.mark.parametrize("last", [
    {}, {"cursor": "next", "markets": []}, {"cursor": "", "markets": [None]},
    {"cursor": "", "markets": [{"ticker": "KXLOW-A"}]},
    {"cursor": "", "markets": [{"ticker": "KXHIGH-A", "different": True}]},
])
def test_bad_signed_sweep_cannot_return_first_page(bot, last):
    api = bot.demo_client
    api._request_json = Mock(side_effect=[
        {"cursor": "next", "markets": [{"ticker": "KXHIGH-A"}]}, last])
    with pytest.raises((ValueError, RuntimeError)):
        api.open_market_pages("KXHIGH")


def test_long_market_cooldown_blocks_subsequent_series(bot):
    api = bot.demo_client
    api.budget = Mock()
    api._client.request.side_effect = [httpx.Response(
        429, request=httpx.Request("GET", "https://example.invalid/markets"),
        headers={"Retry-After": "45"})]
    with pytest.raises(httpx.HTTPStatusError):
        api.open_market_pages("KXHIGH")
    api.budget.defer.assert_called_once_with("signed-markets", 45)
    api._client.request.assert_called_once()
