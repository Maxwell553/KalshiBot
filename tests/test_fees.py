"""Unit tests for Kalshi exact taker & maker fee calculations (July 2026 fee schedule)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from kalshi_weather.fees import (
    compute_fee,
    compute_maker_fee,
    compute_taker_fee,
    net_ev_per_contract,
)


# Exact rows from Kalshi's official July 2026 General Trading Fees Table
@pytest.mark.parametrize(
    "price,expected_1ct,expected_100ct",
    [
        ("0.01", "0.01", "0.07"),
        ("0.05", "0.01", "0.34"),
        ("0.10", "0.01", "0.63"),
        ("0.15", "0.01", "0.90"),
        ("0.20", "0.02", "1.12"),
        ("0.25", "0.02", "1.32"),
        ("0.30", "0.02", "1.47"),
        ("0.35", "0.02", "1.60"),
        ("0.40", "0.02", "1.68"),
        ("0.45", "0.02", "1.74"),
        ("0.50", "0.02", "1.75"),
        ("0.55", "0.02", "1.74"),
        ("0.60", "0.02", "1.68"),
        ("0.65", "0.02", "1.60"),
        ("0.70", "0.02", "1.47"),
        ("0.75", "0.02", "1.32"),
        ("0.80", "0.02", "1.12"),
        ("0.85", "0.01", "0.90"),
        ("0.90", "0.01", "0.63"),
        ("0.95", "0.01", "0.34"),
        ("0.99", "0.01", "0.07"),
    ],
)
def test_taker_fee_matches_official_kalshi_table(
    price: str, expected_1ct: str, expected_100ct: str
) -> None:
    assert compute_taker_fee(1, Decimal(price)) == Decimal(expected_1ct)
    assert compute_taker_fee(100, Decimal(price)) == Decimal(expected_100ct)


def test_maker_fee_zero_for_weather_quadratic_series() -> None:
    # All 49 daily weather series have fee_type='quadratic' -> $0 maker fee
    assert compute_maker_fee(100, 0.50, fee_type="quadratic") == Decimal("0.00")
    assert compute_fee(50, 0.42, is_maker=True, fee_type="quadratic") == Decimal("0.00")

    # Series with maker fees use 0.0175 * C * P * (1-P), rounded up to next cent
    # 100 * 0.0175 * 0.5 * 0.5 = 0.4375 -> $0.44
    assert compute_maker_fee(100, 0.50, fee_type="quadratic_with_maker_fees") == Decimal("0.44")
    # Combo maker fees use 0.035 * C * P * (1-P) -> 0.875 -> $0.88
    assert compute_maker_fee(100, 0.50, fee_type="quadratic_with_combo_maker_fees") == Decimal("0.88")


def test_fee_symmetry_and_net_ev() -> None:
    # Buying YES at 0.30 with model prob 0.40: raw EV = 0.10, taker fee for 100ct = $1.47 ($0.0147/ct)
    ev_taker = net_ev_per_contract(
        model_prob_yes=0.40,
        yes_price=0.30,
        side="bid",
        contracts=100,
        is_maker=False,
        fee_type="quadratic",
    )
    assert abs(ev_taker - (0.10 - 0.0147)) < 1e-6

    # Maker BUY YES on quadratic weather series pays $0 fee -> net EV = 0.10
    ev_maker = net_ev_per_contract(
        model_prob_yes=0.40,
        yes_price=0.30,
        side="bid",
        contracts=100,
        is_maker=True,
        fee_type="quadratic",
    )
    assert abs(ev_maker - 0.10) < 1e-6

    # Selling YES at 0.70 when model prob is 0.60: raw EV = 0.10, same fee symmetry
    ev_ask = net_ev_per_contract(
        model_prob_yes=0.60,
        yes_price=0.70,
        side="ask",
        contracts=100,
        is_maker=False,
        fee_type="quadratic",
    )
    assert abs(ev_ask - ev_taker) < 1e-6


def test_fee_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_taker_fee(-1, 0.5)
    with pytest.raises(ValueError):
        compute_taker_fee(1, 1.05)
    with pytest.raises(ValueError):
        compute_maker_fee(1, 0.5, fee_type="unknown_type")
