"""Use the isolated trial ledger for a production candidate. Never trust a saved status JSON."""
from decimal import Decimal, InvalidOperation

from kalshi_weather.safety import SafetyViolationError

from .policy import LIMITS


def require_order_scope(*, side, price, contracts, post_only, reduce_only, ticker):
    try:
        px = Decimal(str(price))
        if (side == "ask" and type(contracts) is int and contracts == 1
                and post_only is True and reduce_only is False and px.is_finite()
                and Decimal(".05") <= px <= Decimal(".25")
                and isinstance(ticker, str) and ticker.startswith(("KXHIGH", "KXLOWT"))):
            return
    except InvalidOperation:
        pass
    raise SafetyViolationError("Order outside the one-contract maker-only temperature pilot")


def check_launch(settings):
    """Re-evaluate the on-disk candidate, without opening a trading client or creating a ledger."""
    from kalshi_weather.graduation import evaluate_graduation_protocol
    from kalshi_weather.lockbox import LockboxLedger
    from kalshi_weather.scaling import MarkoutMonitor

    from . import candidate_review, forward, observer

    path = observer.LEDGER
    if path.is_symlink() or not path.is_file() or path.resolve() == settings.db_path.resolve():
        raise SafetyViolationError("Missing or unsafe isolated pilot ledger")
    with LockboxLedger(path, read_only=True) as ledger:
        runs = ledger.list_runs()
        if len(runs) != 1 or runs[0]["strategy_name"] != forward.PROTOCOL:
            raise SafetyViolationError("No unique frozen pilot candidate")
        grade = ledger.grade(runs[0]["lockbox_id"])
    if grade.capital_dollars != LIMITS.bankroll:
        raise SafetyViolationError("Unexpected frozen bankroll")
    # Matching receipts from an independently verified protected shadow run are
    # required. A config toggle, a public observer or a successful socket probe
    # cannot serve as that evidence. Never infer it from the current connection.
    status = evaluate_graduation_protocol(
        settings=settings, lockbox_grade=grade, markout_monitor=MarkoutMonitor(),
        ws_toxic_guard_verified=False,
    )
    report = candidate_review.review_live_candidate(
        settings=settings, graduation_status=status, db_path=settings.db_path,
        strict_trial=True, require_production_venue=True, allow_ws_guard_override=True,
    )
    return status, report


def require_launch(settings):
    try:
        status, report = check_launch(settings)
        if (not status.gate1.passed or status.gate2.metrics.get("operational_ok") is not True
                or status.recommended_max_bankroll_dollars != LIMITS.bankroll
                or status.current_stage != "MICRO_LIVE_ELIGIBLE" or report.compatible is not True
                or any(f.blocking for f in report.findings)):
            raise SafetyViolationError("Pilot blocked by graduation or operational review. Use shadow mode.")
    except SafetyViolationError:
        raise
    except Exception as exc:
        raise SafetyViolationError("Unable to verify the frozen pilot or account. Trading blocked.") from exc
