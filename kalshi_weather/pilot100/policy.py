"""One frozen research profile. No settings here modify the running bot."""
from dataclasses import asdict, dataclass
from decimal import Decimal
import json

from kalshi_weather.config import StrategyConfig


@dataclass(frozen=True)
class Limits:
    bankroll: int = 100
    total_loss: int = 20
    daily_loss: int = 5
    open_risk: int = 5
    region: int = 2
    market: int = 1
    hourly: int = 10
    ttl_seconds: int = 900
    max_snapshot_age: int = 600


LIMITS = Limits()


def strategy() -> StrategyConfig:
    # Pass every setting explicitly so neither .env nor exported values change the replay.
    fields = StrategyConfig.model_fields
    values = {name: field.default for name, field in fields.items()}
    values.update(allow_taker=False, maker_safety_margin=0.02, kelly_fraction=0.15,
                  max_dollars_per_trade=LIMITS.market, max_region_exposure_dollars=LIMITS.region,
                  stale_order_minutes=LIMITS.ttl_seconds // 60, max_clip_contracts_per_level=1,
                  use_prod_reference_oracle=False, aggressive_longshot_maker=True,
                  trade_rain_markets=False, enable_scaled_channels=False, ladder_levels=1,
                  enable_favorite_buy_maker=False, enable_dsm_bond_channel=False)
    return StrategyConfig(_env_file=None, **{fields[k].alias or k: v for k, v in values.items()})


def profile() -> dict:
    return {"limits_usd_or_units": asdict(LIMITS), "strategy": strategy().model_dump(),
            "contracts": 1, "side": "ask", "exit": "settlement"}


def matches_profile(saved, expected):
    """Require the same serialized strategy, including numeric and boolean types."""
    return json.dumps(saved, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)


def entry_block(*, cost: Decimal, settled_equity: Decimal, open_risk: Decimal,
                region_risk: Decimal, gross_daily_losses: Decimal, hourly_orders: int,
                existing: bool) -> str | None:
    """Additional risk checks for one proposed entry, expressed in dollars.

    Settled equity excludes unrealized gains. Open risk includes every filled,
    pending and resting order, with fees, including unresolved submissions.
    This calculation does not replace the trader's mandatory SafetyGuard.
    """
    amounts = (cost, settled_equity, open_risk, region_risk, gross_daily_losses)
    if (any(not isinstance(v, Decimal) or not v.is_finite() or v < 0 for v in amounts)
            or not cost or type(hourly_orders) is not int or hourly_orders < 0
            or type(existing) is not bool or region_risk > open_risk):
        return "invalid_account_state"
    if existing:
        return "existing_order_or_position"
    if hourly_orders >= LIMITS.hourly:
        return "hourly_limit"
    if cost > LIMITS.market or region_risk+cost > LIMITS.region:
        return "market_or_region"
    if open_risk+cost > LIMITS.open_risk:
        return "open_risk"
    if gross_daily_losses+open_risk+cost > LIMITS.daily_loss:
        return "daily_loss_budget"
    if settled_equity-open_risk-cost < LIMITS.bankroll-LIMITS.total_loss:
        return "experiment_floor"
    return None


# A maker ask between 5 and 25 cents costs at least 75 cents per contract.
# The research and rehearsal profiles retain their original, smaller budgets.
FUNDED_CONTRACTS = int(Decimal(LIMITS.bankroll) // Decimal(".75"))


def funded_strategy():
    return strategy().model_copy(update={
        "enable_ws_toxic_guard": True,
        "max_dollars_per_trade": float(LIMITS.bankroll),
        "max_region_exposure_dollars": float(LIMITS.bankroll),
        "max_clip_contracts_per_level": FUNDED_CONTRACTS,
    })
