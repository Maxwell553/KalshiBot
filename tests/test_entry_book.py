"""Synthetic fixed-point books for changes during a maker decision."""
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather.alpha_strategy import AlphaStrategyConfig
from kalshi_weather.demo_trader import DemoTrader, MakerWouldCross
from kalshi_weather.entry_book import EntryBookCheck, EntryBookMoved
from kalshi_weather.kalshi_public import KalshiPublicClient
from kalshi_weather.safety import OrderSafetyContext, SafetyViolationError

CFG = AlphaStrategyConfig(max_maker_spread=.15, liquidity_clip_mult=2, rain_liquidity_clip_mult=4,
                          min_liquidity_clip_contracts=3, require_displayed_depth=True)


@pytest.fixture
def trader():
    bot = object.__new__(DemoTrader)
    bot._full_strategy = True
    bot._trading_env = "production"
    bot.settings = SimpleNamespace(strategy=SimpleNamespace(enable_live_informed_alpha=True))
    bot.storage = Mock()
    bot.safety_guard = Mock()
    bot.demo_client = Mock()
    bot.demo_public = KalshiPublicClient(http_client=Mock())
    bot.storage.create_order_intent.return_value = ({}, True)
    bot.demo_client.create_order.side_effect = httpx.ReadTimeout("mock post")
    return bot


def submit(bot, yes, no, *, side="bid", price=.59, contracts=39, meta=None, exit_order=False):
    bot.demo_public._http.get_json.return_value = {"orderbook_fp": {"yes_dollars": yes, "no_dollars": no}}
    check = EntryBookCheck(CFG, .58, .70, meta if meta is not None else {})
    return bot._submit_order_idempotent(
        ticker="TEST", series_ticker="KXHIGH", side=side, contracts=contracts, yes_price=price,
        post_only=True, safety_ctx=OrderSafetyContext(contracts, contracts, 0, 0, 0),
        cycle_bucket="test-passivetp" if exit_order else "test", entry_book=check,
    )


@pytest.mark.parametrize("yes,no,reason", [
    ([[".58", "28"]], [[".40", "1"]], "midpoint"),
    ([[".53", "28"]], [[".35", "1"]], "midpoint"),
    ([[".58", "19.49"]], [[".30", "1"]], "depth"),
    ([[".58", "28"]], [[".30", "75"]], "imbalance"),
    ([[".56", "28"]], [[".28", "1"]], "spread"),
    ([], [[".30", "1"]], "two-sided"),
    ([[".58", "28"]], [], "two-sided"),
])
def test_changed_book_skips_before_intent(trader, yes, no, reason):
    with pytest.raises(EntryBookMoved, match=reason):
        submit(trader, yes, no)
    trader.demo_public._http.get_json.assert_called_once()
    trader.storage.create_order_intent.assert_not_called()
    trader.demo_client.create_order.assert_not_called()


@pytest.mark.parametrize("side,price,yes,no,meta", [
    ("bid", .59, ".58", ".31", {"window_max_mid": .646}),
    ("bid", .59, ".58", ".31", {"prev_mid": .646}),
    ("ask", .69, ".59", ".30", {"window_min_mid": .634}),
    ("ask", .69, ".60", ".28", {}),
])
def test_recheck_includes_earlier_mid_and_rolling_extremes(trader, side, price, yes, no, meta):
    with pytest.raises(EntryBookMoved, match="midpoint"):
        submit(trader, [[yes, "28"]], [[no, "28"]], side=side, price=price, meta=meta)
    trader.storage.create_order_intent.assert_not_called()


def test_still_valid_quote_uses_exactly_one_read_and_does_not_retry_post(trader):
    meta = {}
    with pytest.raises(httpx.ReadTimeout):
        submit(trader, [[".49", "70"], [".57", "19.50"]], [[".31", "19"]], meta=meta)
    trader.demo_public._http.get_json.assert_called_once()
    trader.demo_client.create_order.assert_called_once()
    args = trader.demo_client.create_order.call_args.kwargs
    assert args["yes_price"] == .59 and args["post_only"]
    assert meta["recheck"]["bid"] == .57


def test_cross_still_takes_precedence(trader):
    with pytest.raises(MakerWouldCross):
        submit(trader, [], [[".41", "22"]])
    trader.storage.create_order_intent.assert_not_called()


def test_no_opening_guard_on_passive_closes(trader):
    with pytest.raises(httpx.ReadTimeout):
        submit(trader, [], [[".35", "1"]], exit_order=True)
    trader.demo_client.create_order.assert_called_once()


@pytest.mark.parametrize("bad", [None, [[".58","NaN"]], [[".58","0"]], [[".58"]]])
def test_malformed_same_side_cannot_be_used_as_depth(trader, bad):
    with pytest.raises(SafetyViolationError, match="book recheck"):
        submit(trader, bad, [[".30", "22"]])
    trader.storage.create_order_intent.assert_not_called()


@pytest.mark.parametrize("size,contracts,valid", [("19.49", 39, False), ("19.50", 39, True), (".1", 3, True)])
def test_ask_recheck_uses_no_bid_size_and_keeps_configured_floor(trader, size, contracts, valid):
    with pytest.raises(httpx.ReadTimeout if valid else EntryBookMoved):
        submit(trader, [[".58", ".1"]], [[".30", size]], side="ask", price=.69, contracts=contracts)
    assert trader.demo_client.create_order.call_count == int(valid)


def test_rain_uses_its_own_clip(trader):
    from decimal import Decimal

    verify = EntryBookCheck(CFG, .58, .70, {}).verify
    yes = (Decimal(".58"), Decimal("2.50"))
    no = (Decimal(".30"), Decimal("2.00"))
    verify(yes, no, side="bid", series="KXRAIN", contracts=10)
    with pytest.raises(EntryBookMoved, match="depth"):
        verify(yes, no, side="bid", series="KXRAIN", contracts=11)
