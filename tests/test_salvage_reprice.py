"""Offline capacity checks for discretionary salvage replacements."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from kalshi_weather.demo_trader import DemoTrader


def quote(ticker, side, price, count=1):
    return dict(order_id=ticker, ticker=ticker, book_side=side,
                yes_price_dollars=str(price), remaining_count_fp=str(count))


@pytest.fixture
def trader():
    obj = object.__new__(DemoTrader)
    obj.settings = SimpleNamespace(
        safety=SimpleNamespace(max_orders_per_hour=100, max_single_market_exposure_dollars=25,
                               min_cash_reserve_dollars=2),
        strategy=SimpleNamespace(max_region_exposure_dollars=40, max_dollars_per_trade=24),
    )
    return obj


def case(qty=2, **overrides):
    close = quote("A", "ask" if qty > 0 else "bid", .71 if qty > 0 else .29)
    return dict(order=close, qty=qty, target_yes=.70 if qty > 0 else .30,
                active_resting=[close], pos_qty_by_ticker={"A": qty},
                market_exposure=4, region_exposure=8, balance=10,
                total_room=.01, hourly_orders_used=0) | overrides


@pytest.mark.parametrize("qty", [2, -2])
@pytest.mark.parametrize("free, fits", [(-.23, False), (0, False), (.0099, False), (.01, True), (.90, True)])
def test_project_only_confirmable_room_for_one_contract(trader, qty, free, fits):
    args = case(qty, total_room=free)
    original = deepcopy(args)
    assert trader._salvage_reprice_fits(**args) is fits
    assert args == original


@pytest.mark.parametrize("qty", [1, -1])
def test_salvage_still_improves_touch_when_room_returns(trader, qty):
    args = case(qty, total_room=-.23)
    bid, ask = (.68, .71) if qty > 0 else (.29, .32)
    price = float(args["order"]["yes_price_dollars"])
    assert trader._salvage_quote_is_behind_touch(qty, price, bid, ask)
    target = trader._compute_passive_salvage_yes_price(
        qty=qty, eff_salvage_hold=.69, best_yes_bid=bid, best_yes_ask=ask)
    assert target == args["target_yes"]
    assert not trader._salvage_reprice_fits(**args)
    args["total_room"] = .05
    assert trader._salvage_reprice_fits(**args)


@pytest.mark.parametrize("change", [
    dict(balance=2.29), dict(market_exposure=25), dict(region_exposure=40),
    dict(hourly_orders_used=55), dict(qty=.75),
])
def test_preemption_cannot_bypass_local_or_hourly_limits(trader, change):
    args = case(**change)
    args["active_resting"].append(quote("B", "bid", .60, 5))
    assert not trader._salvage_reprice_fits(**args)


def test_only_one_eligible_opener_counts_and_no_other_close_is_sacrificed(trader):
    args = case(total_room=-.23)
    orders = args["active_resting"]
    positions = args["pos_qty_by_ticker"]
    positions.update(B=-10, C=10)
    orders.extend([quote("B", "bid", .80, 7), quote("C", "ask", .10, 8)])
    assert trader._largest_preemptible_order(orders, positions) is None
    orders.extend([quote("D", "bid", .15), quote("E", "ask", .84)])
    assert not trader._salvage_reprice_fits(**args)
    orders.append(quote("F", "ask", .70))
    assert trader._largest_preemptible_order(orders, positions) is orders[-1]
    assert trader._salvage_reprice_fits(**args)


def test_fractional_remainder_only_releases_remaining_principal(trader):
    args = case(total_room=.15)
    args["order"].update(initial_count_fp="2", remaining_count_fp=".50")
    assert not trader._salvage_reprice_fits(**args)
    args["total_room"] = .16
    assert trader._salvage_reprice_fits(**args)


def test_passive_clip_matches_exposure_check_at_each_cent_boundary():
    fit = DemoTrader._passive_contracts_that_fit
    for cents in range(6, 94):
        target = cents / 100
        room = 95 - (94.99 - (1 - (cents + 1) / 100))
        assert fit(room, 1 - target) == 1
        for cost in (target, 1 - target):
            for count in (1, 2, 10, 60):
                available = round(count * cost, 4)
                assert fit(available, cost) == count
                assert fit(available - .0001, cost) == count - 1


@pytest.mark.parametrize("invalid", [0, -.5, float("inf"), float("nan")])
def test_passive_clip_requires_positive_finite_inputs(invalid):
    fit = DemoTrader._passive_contracts_that_fit
    assert fit(invalid, .30) == fit(.30, invalid) == 0


def test_discretionary_reprice_cannot_release_room_after_account_expiry(trader):
    trader._full_strategy = True
    trader._account_started = (0., 0.)
    trader._account_session = object()
    assert not trader._salvage_reprice_fits(**case(total_room=10))
    assert trader._snapshot_expired


@pytest.mark.parametrize("qty,price,target,bid,ask", [
    (8, .72, .62, .58, .63), (-8, .28, .38, .37, .42),
])
def test_large_in_band_salvage_move_checks_capacity_first(trader, qty, price, target, bid, ask):
    action = trader._passive_exit_price_action(
        mode="PASSIVE-SALVAGE", qty=qty, price=price, target=target, bid=bid, ask=ask)
    assert action == "check_capacity"
    close = quote("A", "ask" if qty > 0 else "bid", price, 8)
    args = case(qty, order=close, target_yes=target, total_room=-18.14,
                active_resting=[close, quote("B", "bid", .50, 4)])
    assert not trader._salvage_reprice_fits(**args)
    args.update(total_room=0, active_resting=[close])
    assert trader._salvage_reprice_fits(**args)


@pytest.mark.parametrize("mode,qty,price,target,bid,ask,expected", [
    ("PASSIVE-SALVAGE", 8, .79, .62, .58, .63, "cancel"),
    ("PASSIVE-SALVAGE", -8, .21, .38, .37, .42, "cancel"),
    ("PASSIVE-SALVAGE", 8, .52, .62, .50, .63, "cancel"),
    ("PASSIVE-SALVAGE", -8, .48, .38, .37, .50, "cancel"),
    ("PASSIVE-SALVAGE", 8, .62, .62, .58, .63, "keep"),
    ("PASSIVE-SALVAGE", 8, .72, .71, .65, .72, "check_capacity"),
    ("PASSIVE-TP-RW", 8, .72, .62, .58, .63, "cancel"),
    ("PASSIVE-TP", -8, .28, .38, .37, .42, "cancel"),
])
def test_other_exit_price_checks_are_preserved(trader, mode, qty, price, target, bid, ask, expected):
    assert trader._passive_exit_price_action(
        mode=mode, qty=qty, price=price, target=target, bid=bid, ask=ask) == expected
