"""Exact Kalshi taker and maker fee calculations (verified against July 2026 Fee Schedule).

Verified source: `https://kalshi.com/docs/kalshi-fee-schedule.pdf` (7.7.26 update) and
`GET /trade-api/v2/series` (`fee_type`, `fee_multiplier`).

Formulas (with Decimal exact arithmetic, rounded UP to the next cent `$0.01`):
- Taker fee: `ceil_cent(M * 0.07 * C * P * (1 - P))`
- Maker fee:
  - `fee_type == "quadratic"` (all 49 discovered daily weather series): `$0.00` (`M_maker = 0`)
  - `fee_type == "quadratic_with_maker_fees"`: `ceil_cent(M * 0.0175 * C * P * (1 - P))`
  - `fee_type == "quadratic_with_combo_maker_fees"`: `ceil_cent(M * 0.035 * C * P * (1 - P))`

Note: Using `Decimal` avoids IEEE-754 floating-point pitfalls where e.g.
`0.07 * 100 * 0.5 * 0.5` could overshoot `1.75` by `1e-16` and wrongly round up to `$1.76`.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING

TAKER_RATE = Decimal("0.07")
MAKER_RATE = Decimal("0.0175")
COMBO_MAKER_RATE = Decimal("0.035")
CENT = Decimal("0.01")
ZERO = Decimal("0.00")
ONE = Decimal("1")


def _to_dec(value: float | int | str | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _ceil_to_cent(amount: Decimal) -> Decimal:
    if amount <= ZERO:
        return ZERO
    return amount.quantize(CENT, rounding=ROUND_CEILING)


def compute_taker_fee(
    contracts: int | float | Decimal,
    price: float | Decimal,
    *,
    fee_multiplier: float | Decimal = 1.0,
) -> Decimal:
    """Compute exact Kalshi taker fee in dollars, rounded up to the next cent.

    Matches every entry in Kalshi's July 2026 General Trading Fees Table.
    """
    c = _to_dec(contracts)
    p = _to_dec(price)
    m = _to_dec(fee_multiplier)

    if c < ZERO:
        raise ValueError(f"contracts must be non-negative, got {contracts}")
    if p < ZERO or p > ONE:
        raise ValueError(f"price must be within [0, 1], got {price}")
    if m < ZERO:
        raise ValueError(f"fee_multiplier must be non-negative, got {fee_multiplier}")

    if c == ZERO or m == ZERO or p == ZERO or p == ONE:
        return ZERO

    raw = m * TAKER_RATE * c * p * (ONE - p)
    return _ceil_to_cent(raw)


def compute_maker_fee(
    contracts: int | float | Decimal,
    price: float | Decimal,
    *,
    fee_type: str = "quadratic",
    fee_multiplier: float | Decimal = 1.0,
) -> Decimal:
    """Compute exact Kalshi maker fee in dollars for a series `fee_type`.

    Standard `quadratic` series (including all daily weather series KXHIGH*, KXLOWT*,
    KXRAIN) charge $0.00 maker fee.
    """
    c = _to_dec(contracts)
    p = _to_dec(price)
    m = _to_dec(fee_multiplier)

    if c < ZERO:
        raise ValueError(f"contracts must be non-negative, got {contracts}")
    if p < ZERO or p > ONE:
        raise ValueError(f"price must be within [0, 1], got {price}")
    if m < ZERO:
        raise ValueError(f"fee_multiplier must be non-negative, got {fee_multiplier}")

    if c == ZERO or m == ZERO or p == ZERO or p == ONE:
        return ZERO

    ft = (fee_type or "quadratic").strip().lower()
    if ft == "quadratic":
        return ZERO
    if ft == "quadratic_with_maker_fees":
        return _ceil_to_cent(m * MAKER_RATE * c * p * (ONE - p))
    if ft == "quadratic_with_combo_maker_fees":
        return _ceil_to_cent(m * COMBO_MAKER_RATE * c * p * (ONE - p))
    if ft == "flat":
        return ZERO
    raise ValueError(f"Unsupported Kalshi fee_type: {fee_type!r}")


def compute_fee(
    contracts: int | float | Decimal,
    price: float | Decimal,
    *,
    is_maker: bool,
    fee_type: str = "quadratic",
    fee_multiplier: float | Decimal = 1.0,
) -> Decimal:
    """Compute exact total order fee in dollars for either maker or taker execution."""
    if is_maker:
        return compute_maker_fee(
            contracts, price, fee_type=fee_type, fee_multiplier=fee_multiplier
        )
    return compute_taker_fee(contracts, price, fee_multiplier=fee_multiplier)


def fee_per_contract(
    contracts: int,
    price: float,
    *,
    is_maker: bool,
    fee_type: str = "quadratic",
    fee_multiplier: float = 1.0,
) -> float:
    """Return effective fee per contract in dollars for an order of size `contracts`."""
    if contracts <= 0:
        return 0.0
    total = compute_fee(
        contracts,
        price,
        is_maker=is_maker,
        fee_type=fee_type,
        fee_multiplier=fee_multiplier,
    )
    return float(total) / contracts


def net_ev_per_contract(
    *,
    model_prob_yes: float,
    yes_price: float,
    side: str,
    contracts: int,
    is_maker: bool,
    fee_type: str = "quadratic",
    fee_multiplier: float = 1.0,
) -> float:
    """Expected net profit per contract in dollars after exact Kalshi fees.

    `side`:
    - `"bid"` (buy YES at `yes_price`): raw EV = `model_prob_yes - yes_price`
    - `"ask"` (sell YES at `yes_price`, equiv. buy NO at `1 - yes_price`):
      raw EV = `(1 - model_prob_yes) - (1 - yes_price) = yes_price - model_prob_yes`
    Note that `P * (1 - P)` is symmetric under `P -> 1 - P`, so YES/NO fees are identical.
    """
    fee_pc = fee_per_contract(
        contracts,
        yes_price,
        is_maker=is_maker,
        fee_type=fee_type,
        fee_multiplier=fee_multiplier,
    )
    if side == "bid":
        return (model_prob_yes - yes_price) - fee_pc
    if side == "ask":
        return (yes_price - model_prob_yes) - fee_pc
    raise ValueError(f"side must be 'bid' or 'ask', got {side!r}")
