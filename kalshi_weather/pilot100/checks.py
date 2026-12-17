"""Local rehearsal checks only. Never reads a key file or calls an account endpoint."""
from contextlib import closing
from pathlib import Path
import sqlite3

from kalshi_weather.config import BotSettings
from kalshi_weather.safety import assert_demo_trading_url, is_kill_switch_engaged, SafetyViolationError
from .policy import LIMITS, strategy


def config_issues(settings: BotSettings) -> list[str]:
    safety = settings.safety
    limits = {
        "max_contracts_per_order": 1,
        "max_open_exposure_dollars": LIMITS.open_risk,
        "max_single_market_exposure_dollars": LIMITS.market,
        "max_daily_loss_dollars": LIMITS.daily_loss,
        "max_orders_per_hour": LIMITS.hourly,
    }
    issues = []
    if settings.mirror_public_makers is not False:
        issues.append("Public maker mirroring is outside this frozen demo pilot")
    try:
        assert_demo_trading_url(settings.trading_base_url)
    except (SafetyViolationError, ValueError):
        issues.append("Rehearsal requires a demo URL")
    if safety.trading_env != "demo" or safety.live_production_confirmation.strip():
        issues.append("Rehearsal requires demo mode with live confirmation blank")
    if is_kill_switch_engaged(safety)[0]:
        issues.append("Kill switch engaged")
    for field, cap in limits.items():
        value = getattr(safety, field)
        if (type(value) not in (float, int) or not 0 < value <= cap
                or field in ("max_contracts_per_order", "max_orders_per_hour") and type(value) is not int):
            issues.append(f"{field} must be positive and at most {cap}")
    if (type(safety.min_cash_reserve_dollars) not in (float, int)
            or not LIMITS.bankroll-LIMITS.total_loss <= safety.min_cash_reserve_dollars < LIMITS.bankroll):
        issues.append("Rehearsal requires an $80 minimum cash reserve and less than $100")
    for field, expected in strategy().model_dump().items():
        actual = getattr(settings.strategy, field)
        if type(actual) is not type(expected) or actual != expected:
            issues.append(f"{field} differs from replay (expected {expected})")
    return issues


def activity(db: Path, environment: str) -> dict:
    if environment not in ("demo", "production"):
        raise ValueError("Unexpected environment")
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        row = conn.execute("""
            SELECT COUNT(*), COUNT(DISTINCT f.order_id),
                   COALESCE(SUM(CASE WHEN o.order_id IS NULL THEN 1 ELSE 0 END),0),
                   COALESCE(SUM(f.is_taker),0), COALESCE(SUM(f.fee_dollars),0)
            FROM demo_fills f LEFT JOIN demo_orders o
              ON f.order_id=o.order_id AND f.trading_env=o.trading_env
            WHERE f.trading_env=?""", (environment,)).fetchone()
        return dict(fills=row[0], orders_with_fills=row[1], unmatched_fills=row[2],
                    taker_fills=row[3], fees_dollars=round(row[4], 4))


def check(settings: BotSettings) -> dict:
    issues = config_issues(settings)
    ledger = activity(settings.db_path, "demo")
    if ledger["unmatched_fills"]:
        issues.append("Demo history has fills without matching local orders. Reconcile or isolate before rehearsal.")
    return dict(rehearsal_issues=issues, demo_history=ledger, live_authorized=False,
                verification_needed=[
                    "Dedicated account and clean ledger with exactly $100 starting equity",
                    "Prove the $80 floor and $5 daily budget include pending and partially filled orders",
                    "Verify exchange expiry, post-only entries and settlement-only exits against the replay",
                    "Test restart, duplicate submission, disconnect, stale data and cancel-all on demo",
                    "Measure forward fills and markouts for frozen signals on production market data",
                ])


def rehearse() -> dict:
    """Exercise actual SafetyGuard against synthetic orders, never an exchange."""
    from dataclasses import replace
    from decimal import Decimal as D
    from kalshi_weather.config import DEFAULT_DEMO_TRADING_BASE_URL, SafetyLimits
    from kalshi_weather.safety import OrderSafetyContext, SafetyGuard
    from .policy import entry_block

    # Keep inherited kill switches, including the real switch file.
    limits = SafetyLimits(trading_env="demo", live_production_confirmation="",
                          max_contracts_per_order=1, max_single_market_exposure_dollars=LIMITS.market,
                          max_open_exposure_dollars=LIMITS.open_risk, max_orders_per_hour=LIMITS.hourly,
                          max_daily_loss_dollars=LIMITS.daily_loss,
                          min_cash_reserve_dollars=LIMITS.bankroll-LIMITS.total_loss)
    guard = SafetyGuard(DEFAULT_DEMO_TRADING_BASE_URL, limits)
    ctx = OrderSafetyContext(contracts=1, order_max_loss_dollars=.85,
                             current_open_exposure_dollars=0, orders_placed_last_hour=0,
                             realized_daily_loss_dollars=0)
    tests = {
        "one_contract": {}, "oversize": dict(contracts=2),
        "same_market": dict(current_market_exposure_dollars=.5),
        "pending_risk": dict(current_open_exposure_dollars=4.25),
        "stale": dict(data_stale_reason="synthetic stale feed"),
        "disconnected": dict(reconciliation_failed_reason="synthetic outage"),
        "daily_stop": dict(realized_daily_loss_dollars=5),
        "drawdown_stop": dict(intraday_drawdown_dollars=5),
        "hourly_cap": dict(orders_placed_last_hour=10),
    }
    passed = {}
    for name, changes in tests.items():
        try:
            guard.check_order_allowed(replace(ctx, **changes))
            passed[name] = name == "one_contract"
        except SafetyViolationError:
            passed[name] = name != "one_contract"
    # Synthetic kill switch is confined to a separate in-memory instance.
    stopped = SafetyGuard(DEFAULT_DEMO_TRADING_BASE_URL, limits.model_copy(update={"kill_switch": True}))
    try:
        stopped.check_order_allowed(ctx)
        passed["kill_switch"] = False
    except SafetyViolationError:
        passed["kill_switch"] = True
    state = dict(cost=D(".85"), settled_equity=D("100"), open_risk=D("0"),
                 region_risk=D("0"), gross_daily_losses=D("0"), hourly_orders=0, existing=False)
    for name, change in [
        ("experiment_floor", {"settled_equity": D("80.84")}),
        ("daily_loss_budget", {"gross_daily_losses": D("4.16")}),
        ("market_or_region", {"region_risk": D("1.16"), "open_risk": D("1.16")}),
    ]:
        passed[name] = entry_block(**{**state, **change}) == name
    return dict(synthetic_checks=passed, passed=all(passed.values()), live_authorized=False)
