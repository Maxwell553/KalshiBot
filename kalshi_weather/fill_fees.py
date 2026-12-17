"""Order-scoped fee simulation for replay. Does not change live risk reserves.

Reference: https://docs.kalshi.com/getting_started/fee_rounding.md
Use the recorded fee for actual accounting. Precision is an explicit account
assumption. One accumulator belongs to exactly one order, even if liquidity
changes. Pass fills in exchange execution order, including partial fills.
"""
from dataclasses import dataclass
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR, localcontext

DIRECT = D("0.0001")
NON_DIRECT = D("0.01")
MICRO = D("0.000001")
TAKER = D(".07")
ZERO = D(0)


@dataclass(frozen=True)
class Fee:
    trade: D
    rounding: D
    rebate: D
    carry: D

    @property
    def net(self):
        return self.trade+self.rounding-self.rebate


def charge(revenue, model_fee, *, precision, carry=ZERO):
    """Use signed revenue, so purchases have a negative cash flow."""
    if (not all(isinstance(x,D) and x.is_finite() for x in (revenue,model_fee,precision,carry))
            or precision not in (DIRECT,NON_DIRECT) or model_fee<0 or carry<0
            or revenue!=revenue.quantize(MICRO) or carry!=carry.quantize(MICRO)):
        raise ValueError("Invalid cash, fee, precision or rounding balance")
    with localcontext() as ctx:
        ctx.prec = 48
        grid = DIRECT if precision==DIRECT else NON_DIRECT
        trade = model_fee.quantize(MICRO,rounding=ROUND_CEILING)
        delta = revenue-trade
        rounding = delta-delta.quantize(grid,rounding=ROUND_FLOOR)
        pool = carry+rounding
        rebate = min(pool,trade+rounding).quantize(grid,rounding=ROUND_FLOOR)
        return Fee(trade,rounding,rebate,pool-rebate)


def fill(qty, price, *, action, taker, precision, carry=ZERO, multiplier=D(1), maker_rate=ZERO):
    """Quadratic fees for one execution at a single price. Use the transacted side's price."""
    if (not all(isinstance(x,D) and x.is_finite() for x in (qty,price,multiplier,maker_rate))
            or not 0<qty or not 0<=price<=1 or multiplier<0 or maker_rate<0
            or qty!=qty.quantize(NON_DIRECT) or price!=price.quantize(DIRECT)
            or action not in ("buy","sell") or type(taker)!=bool):
        raise ValueError("Invalid quadratic fill")
    with localcontext() as ctx:
        ctx.prec = 48
        revenue = (-qty if action=="buy" else qty)*price
        raw = (TAKER if taker else maker_rate)*multiplier*qty*price*(1-price)
        return charge(revenue,raw,precision=precision,carry=carry)


def direct_taker(qty,price):
    """Single simulated buy, first and only execution on a direct member order."""
    return fill(D(qty),price,action="buy",taker=True,precision=DIRECT).net
