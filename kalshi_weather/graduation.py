"""Programmatic 3-Gate Real-Money Graduation Protocol.

Enforces disciplined capital scaling strictly on live proof:
- Gate 1 — Production Shadow ($0):
    Requires >= 30 forward post-freeze days in an immutable hash-chained Lockbox against
    live Production books, strictly positive 95% CI, and realistic queue/WS toxic guard.
- Gate 2 — Micro-Live Pilot (up to the tested bankroll, capped at $1,000):
    Live real money, maker-only (`allow_taker=False`), single-level L1 (`ladder_levels=1`),
    strict <= $25 daily stop. Proves live fill rates, zero settlement accounting discrepancies,
    and realized live markouts matching the simulator before scaling.
- Gate 3 — Segmented Scaling ($5k -> $25k -> $50k+):
    Unlocks deeper ladder levels (L2/L3) and additional channels (`TEMP_LONGSHOT_SELL`,
    `KXRAIN_SELL`, `KXRAIN_BUY`, `TEMP_FAVORITE_BUY`, `DSM_BOND`) ONE segment at a time,
    strictly gated by each segment's live realized markout and portfolio drawdown history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from math import isfinite, fsum
from typing import Any

from kalshi_weather.config import BotSettings
from kalshi_weather.execution_proof import ExecutionProof
from kalshi_weather.realized_capacity import summarize as realized_capacity
from kalshi_weather.backtest import bootstrap_ci
from kalshi_weather.lockbox import LockboxGrade
from kalshi_weather.safety import SafetyGuard, SafetyViolationError
from kalshi_weather.scaling import FillMarkoutRecord, MarkoutMonitor


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class GateEvaluation:
    gate: str
    passed: bool
    blockers: tuple[str, ...]
    metrics: dict[str, Any]


@dataclass(frozen=True)
class GraduationStatus:
    current_stage: str  # "SHADOW_ONLY", "MICRO_LIVE_ELIGIBLE", "SEGMENTED_SCALING", "FULL_SCALE_50K_PLUS"
    recommended_max_bankroll_dollars: float
    recommended_ladder_levels: int
    unlocked_segments: tuple[str, ...]
    gate1: GateEvaluation
    gate2: GateEvaluation
    gate3: GateEvaluation
    live_authorized: bool = field(default=False, init=False)


@dataclass(frozen=True)
class CapacityEvidence:
    """Reconciled fixed-capital forward record for a particular frozen candidate.

    The caller must supply the complete series after all fees and costs from
    the production book. No extrapolating smaller fills to the proposed size.
    """
    lockbox_id: str
    capital_dollars: float
    source: str
    daily_net: tuple[tuple[date, float], ...]


def _confirmed_orders(grade: LockboxGrade) -> bool:
    counts = (grade.missed_signal_slots, grade.signal_sweeps, grade.model_selected_orders, grade.committed_orders, grade.pending_confirmations, grade.verified_shadow_fills,
              grade.manual_fills, grade.forward_trades_total, grade.forward_trades_settled,
              grade.forward_calendar_days, grade.forward_city_days)
    return (all(type(n) is int and n >= 0 for n in counts)
            and grade.signal_sweeps >= grade.forward_calendar_days > 0
            and grade.model_selected_orders == grade.committed_orders
            and grade.pending_confirmations == grade.manual_fills == grade.missed_signal_slots == 0
            and 0 < grade.verified_shadow_fills == grade.forward_trades_total <= grade.committed_orders
            and max(grade.forward_calendar_days, grade.forward_city_days) <= grade.forward_trades_total)


def _settlement_window(grade, minimum):
    """Validate the full UTC calendar, including idle days. The grade rounds total net to cents."""
    first = date.fromisoformat(grade.freeze_date_utc) + timedelta(days=1)
    rows = grade.settlement_daily_net
    if (not isinstance(rows, tuple) or len(rows) < max(2, minimum)
            or len(rows) != (datetime.now(timezone.utc).date() - first).days
            or not _finite_number(grade.capital_dollars) or grade.capital_dollars <= 0
            or any(not isinstance(row, tuple) or len(row) != 2
                   or row[0] != (first + timedelta(days=i)).isoformat()
                   or not _finite_number(row[1]) or row[1] < -grade.capital_dollars
                   for i, row in enumerate(rows))):
        raise ValueError("Incomplete settlement calendar")
    if (not _finite_number(grade.partial_day_net) or not _finite_number(grade.forward_net_pnl_dollars)
            or abs(fsum(pnl for _, pnl in rows) + grade.partial_day_net
                   - grade.forward_net_pnl_dollars) > .005000001):
        raise ValueError("Settlement cash differs from frozen net")
    return tuple((first + timedelta(days=i), pnl) for i, (_, pnl) in enumerate(rows))


def _pilot_daily_check(grade, minimum, blockers):
    """Cluster by payment date as well as city. Charge today's losses without banking its gains."""
    try:
        rows = _settlement_window(grade, minimum)
        values = [pnl for _, pnl in rows]
        low, high = bootstrap_ci(values)
        best = max(range(len(rows)), key=values.__getitem__)
        residual = fsum(v for i, v in enumerate(values) if i != best)
        conservative = residual + min(grade.partial_day_net, 0)
        if low is None or low <= 0:
            blockers.append("The full UTC settlement-day mean needs a positive lower 95% confidence bound.")
        if conservative <= 0:
            blockers.append("Pilot profit must survive removing the best day and charging current-day losses.")
        return dict(days=len(rows), net_dollars=fsum(values), daily_mean_ci95_dollars=[low, high],
                    best_day_utc=rows[best][0].isoformat(), net_without_best_day_dollars=residual,
                    partial_day_net_dollars=grade.partial_day_net,
                    net_without_best_day_after_partial_loss_dollars=conservative)
    except (ValueError, TypeError, ArithmeticError):
        blockers.append("Complete, reconciled post-freeze UTC settlement days through yesterday required.")
        return None


def assess_capacity(evidence: CapacityEvidence | None, grade: LockboxGrade | None,
                    proposed: float) -> GateEvaluation:
    """Require return on full allocated capital, including all idle days."""
    blockers = []
    metrics = {"source": "production_shadow", "required_daily_pct": 3.0, "proposed_capital_dollars": proposed}
    if (evidence is None or grade is None or evidence.lockbox_id != grade.lockbox_id
            or not _finite_number(proposed) or not _finite_number(grade.capital_dollars)
            or not _finite_number(evidence.capital_dollars)
            or type(grade.target_forward_days) is not int or grade.target_forward_days < 1
            or evidence.source != "production_shadow" or not _confirmed_orders(grade)
            or evidence.source != grade.evidence_scope or grade.capital_dollars != proposed
            or grade.integrity_valid is not True or grade.ready_for_promotion is not True or grade.blockers
            or not 0 < grade.forward_trades_settled == grade.forward_trades_total
            or not _finite_number(grade.required_cash_dollars) or not 0 < grade.required_cash_dollars <= proposed
            or evidence.capital_dollars != proposed
            or proposed <= 0):
        blockers.append("Missing candidate-specific forward capacity evidence at this bankroll.")
    else:
        try:
            rows = _settlement_window(grade, max(30, grade.target_forward_days))
        except (TypeError, ValueError, ArithmeticError):
            return GateEvaluation("PORTFOLIO_CAPACITY", False,
                                  ("Incomplete or unreconciled UTC settlement history.",), metrics)
        if (not isinstance(evidence.daily_net, tuple) or evidence.daily_net != rows
                or any(not _finite_number(pnl) for _, pnl in evidence.daily_net)):
            blockers.append("Daily returns differ from the official settlement ledger.")
        else:
            returns = [100 * pnl / proposed for _, pnl in rows]
            mean = fsum(returns) / len(rows)
            low, high = bootstrap_ci(returns)
            best = max(range(len(rows)), key=returns.__getitem__)
            remaining = fsum(pnl for i, (_, pnl) in enumerate(rows) if i != best)
            metrics.update(days=len(rows), mean_daily_pct=mean, daily_mean_ci95_pct=[low, high],
                           days_meeting_target=sum(r >= 3.0 for r in returns),
                           best_day_utc=rows[best][0].isoformat(),
                           net_without_best_day_dollars=remaining,
                           mean_without_best_day_pct=100 * remaining / proposed / (len(rows) - 1))
            if mean < 3.0 or low is None or low <= 0:
                blockers.append("Mean daily return below 3% or no positive lower confidence bound.")
            after_loss = Decimal(str(remaining)) + min(Decimal(str(grade.partial_day_net)), Decimal(0))
            metrics["net_without_best_day_after_partial_loss_dollars"] = float(after_loss)
            if after_loss < Decimal(str(proposed)) * Decimal(".03") * (len(rows) - 1):
                blockers.append("Daily mean falls below 3% after removing the best day and charging current-day losses.")
    return GateEvaluation("PORTFOLIO_CAPACITY", not blockers, tuple(blockers), metrics)


def evaluate_gate1_shadow(
    lockbox_grade: LockboxGrade | None,
    *,
    ws_toxic_guard_verified: bool,
    min_forward_days: int = 30,
    min_city_days: int = 200,
) -> GateEvaluation:
    """Gate 1 — Production Shadow ($0): verify >= 30 forward days & positive CI before risking $1."""
    blockers: list[str] = []
    if lockbox_grade is None:
        return GateEvaluation(
            gate="GATE_1_PRODUCTION_SHADOW",
            passed=False,
            blockers=("No active immutable Lockbox shadow experiment found.",),
            metrics={},
        )
    if any(type(n) is not int or n < 0 for n in (
            lockbox_grade.forward_trades_total, lockbox_grade.forward_trades_settled,
            lockbox_grade.forward_calendar_days, lockbox_grade.forward_city_days,
            lockbox_grade.target_forward_days, lockbox_grade.target_city_days)):
        return GateEvaluation(gate="GATE_1_PRODUCTION_SHADOW", passed=False,
                              blockers=("Invalid forward counts or targets.",), metrics={})
    try:
        freeze = date.fromisoformat(lockbox_grade.freeze_date_utc)
        if (freeze.isoformat() != lockbox_grade.freeze_date_utc
                or (datetime.now(timezone.utc).date() - freeze).days < lockbox_grade.forward_calendar_days):
            blockers.append("Forward days exceed available post-freeze history.")
    except (TypeError, ValueError):
        blockers.append("Invalid freeze date.")
    if lockbox_grade.integrity_valid is not True:
        blockers.append("Lockbox hash-chain integrity verification FAILED.")
    if lockbox_grade.missed_signal_slots:
        blockers.append("Scheduled model sweeps are missing. Cannot rule out selective observation.")
    if not _confirmed_orders(lockbox_grade):
        blockers.append("Missing or incomplete model decisions, pre-trade commitments or public execution evidence.")
    if (lockbox_grade.evidence_scope != "production_shadow"
            or not _finite_number(lockbox_grade.capital_dollars)
            or not _finite_number(lockbox_grade.required_cash_dollars)
            or not 0 < lockbox_grade.required_cash_dollars <= lockbox_grade.capital_dollars):
        blockers.append("Missing funded production shadow record at the frozen bankroll.")
    if lockbox_grade.ready_for_promotion is not True or lockbox_grade.blockers:
        blockers.extend(lockbox_grade.blockers or ("Frozen validation requirements not met.",))
    min_forward_days = max(min_forward_days, lockbox_grade.target_forward_days)
    min_city_days = max(min_city_days, lockbox_grade.target_city_days)
    if not 0 < lockbox_grade.forward_trades_settled == lockbox_grade.forward_trades_total:
        blockers.append("Complete forward settlements are required.")
    ci = lockbox_grade.city_day_pnl_95pct_ci
    valid_ci = isinstance(ci, tuple) and len(ci) == 2 and all(map(_finite_number, ci)) and ci[0] <= ci[1]
    if not (_finite_number(lockbox_grade.forward_net_pnl_dollars)
            and lockbox_grade.forward_net_pnl_dollars > 0 and valid_ci):
        blockers.append("Invalid forward metrics or nonpositive net P&L.")
    if lockbox_grade.forward_calendar_days < min_forward_days:
        blockers.append(
            f"Forward shadow days {lockbox_grade.forward_calendar_days} < {min_forward_days}."
        )
    if lockbox_grade.forward_city_days < min_city_days:
        blockers.append(
            f"Forward city-days {lockbox_grade.forward_city_days} < {min_city_days}."
        )
    if valid_ci and ci[0] <= 0.0:
        blockers.append(
            f"Forward 95% CI lower bound ({lockbox_grade.city_day_pnl_95pct_ci[0]:+.4f}) <= 0."
        )
    settlement_check = _pilot_daily_check(lockbox_grade, min_forward_days, blockers)
    if ws_toxic_guard_verified is not True:
        blockers.append("WS toxic-flow guard not verified in shadow run.")

    return GateEvaluation(
        gate="GATE_1_PRODUCTION_SHADOW",
        passed=len(blockers) == 0,
        blockers=tuple(blockers),
        metrics={
            "lockbox_id": lockbox_grade.lockbox_id,
            "settlement_check": settlement_check,
            "signal_sweeps": lockbox_grade.signal_sweeps,
            "missed_signal_slots": lockbox_grade.missed_signal_slots,
            "model_selected_orders": lockbox_grade.model_selected_orders,
            "committed_orders": lockbox_grade.committed_orders,
            "pending_confirmations": lockbox_grade.pending_confirmations,
            "verified_shadow_fills": lockbox_grade.verified_shadow_fills,
            "manual_fills": lockbox_grade.manual_fills,
            "forward_calendar_days": lockbox_grade.forward_calendar_days,
            "forward_city_days": lockbox_grade.forward_city_days,
            "forward_net_pnl_dollars": lockbox_grade.forward_net_pnl_dollars,
            "city_day_pnl_95pct_ci": list(ci) if valid_ci else None,
        },
    )


def _mark_state(r: FillMarkoutRecord, now: datetime) -> str:
    """A still-open observation window is different from a permanently missed one."""
    try:
        executed = r.execution_time()
        deadline = executed + timedelta(minutes=10)
        if executed > now or not _finite_number(r.fee_dollars) or r.fee_dollars < 0:
            return "invalid"
        if r.markout_5m is None:
            if r.markout_5m_started_at is not None or r.markout_5m_observed_at is not None:
                return "invalid"
            if r.settlement_pnl_pc is not None or now > deadline:
                return "missed"
            return "pending"
        if (not _finite_number(r.markout_5m) or r.side not in ("bid", "ask")
                or not 0 < r.fill_price + (r.markout_5m if r.side == "bid" else -r.markout_5m) < 1):
            return "invalid"
        start = datetime.fromisoformat(r.markout_5m_started_at)
        end = datetime.fromisoformat(r.markout_5m_observed_at)
        if executed + timedelta(minutes=5) <= start <= end <= min(now, deadline):
            return "timed"
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return "invalid"


def _five_minute_evidence(records, now):
    counts = dict(timed=0, pending=0, missed=0, invalid=0)
    sizes = dict.fromkeys(counts, Decimal(0))
    net = Decimal(0)
    for r in records:
        state = _mark_state(r, now)
        qty = Decimal(str(r.contracts))
        counts[state] += 1
        sizes[state] += qty
        if state == "timed":
            net += Decimal(str(r.markout_5m)) * qty - Decimal(str(r.fee_dollars))
    complete = bool(records) and counts["timed"] == len(records)
    return (float(net / sizes["timed"]) if complete else None,
            dict(fills=counts, contracts={k:float(v) for k,v in sizes.items()}))


def _five_minute_net(records: list[FillMarkoutRecord]) -> float | None:
    return _five_minute_evidence(records, datetime.now(timezone.utc))[0]


def _review_private_cash(proof, grade, capital, daily_limit):
    from kalshi_weather.settlement_stops import review

    if not _finite_number(daily_limit) or daily_limit <= 0:
        raise ValueError("Invalid daily stop")
    now = datetime.now(timezone.utc)
    observed = datetime.fromisoformat(proof.observed)
    if observed > now or observed.astimezone(timezone.utc).date() != now.date():
        raise ValueError("Private account proof has a different review date")
    history, reasons = realized_capacity(proof.receipts, grade.freeze_date_utc, now.date(),
                                         capital, grade.target_forward_days)
    history.update(review(proof.orders, proof.receipts, proof.confirmed_receipts, proof.observed,
                          min(daily_limit, 25.0)))
    return history, reasons


def evaluate_gate2_micro_live(
    *,
    settings: BotSettings,
    live_fills_count: int,
    live_settled_markets: int,
    live_mean_markout_dollars: float,
    sim_mean_markout_dollars: float,
    settlement_discrepancies: int,
    max_realized_drawdown_pct: float,
    min_live_fills: int = 25,
    min_live_settled: int = 15,
    max_markout_slippage_dollars: float = 0.02,
    lockbox_grade: LockboxGrade | None = None,
    markout_monitor: MarkoutMonitor | None = None,
    execution_proof: ExecutionProof | None = None,
) -> GateEvaluation:
    """Check execution constraints, including the stricter frozen $100 demo profile."""
    blockers: list[str] = []
    counts = (live_fills_count, live_settled_markets, settlement_discrepancies,
              min_live_fills, min_live_settled)
    values = (live_mean_markout_dollars, sim_mean_markout_dollars, max_realized_drawdown_pct,
              settings.safety.max_daily_loss_dollars, max_markout_slippage_dollars)
    if (any(type(n) is not int or n < 0 for n in counts)
            or live_settled_markets > live_fills_count or not all(map(_finite_number, values))
            or max_realized_drawdown_pct < 0 or max_markout_slippage_dollars < 0):
        return GateEvaluation("GATE_2_MICRO_LIVE_PILOT", False,
                              ("Invalid live counts, risk or execution metrics.",), {})
    if not 0 < settings.safety.max_daily_loss_dollars <= 25.0 + 1e-9:
        blockers.append(
            f"Gate 2 requires max_daily_loss_dollars <= $25.00 (got ${settings.safety.max_daily_loss_dollars:.2f})."
        )
    try:
        SafetyGuard(settings.trading_base_url, settings.safety).assert_startup_safe()
    except (SafetyViolationError, ValueError, OSError):
        blockers.append("Trading host, environment or kill switch failed startup checks.")
    records = markout_monitor.records if markout_monitor is not None else []
    verified = type(execution_proof) is ExecutionProof and execution_proof.matches(lockbox_grade, records)
    if (records or live_fills_count or execution_proof is not None) and not verified:
        blockers.append("Private executions are not reconciled to this frozen strategy and order history.")
    pilot = False
    if lockbox_grade is not None:
        from kalshi_weather import shadow_orders
        from kalshi_weather.lockbox import compute_config_hash, package_sources
        from kalshi_weather.pilot100 import checks, forward, policy
        capital = lockbox_grade.capital_dollars
        if not _finite_number(capital) or capital <= 0:
            blockers.append("Invalid frozen bankroll.")
        elif capital <= policy.LIMITS.bankroll or lockbox_grade.strategy_name == forward.PROTOCOL:
            pilot = True
            blockers.extend(checks.config_issues(settings))
            if any(r.fee_dollars != 0 for r in records):
                blockers.append("The frozen $100 pilot requires confirmed zero maker fees on every fill.")
            if any(r.side != "ask" or not _finite_number(r.contracts) or not 0 < r.contracts <= 1
                   or r.segment != "TEMP_LONGSHOT_SELL"
                   or not isinstance(r.market_ticker, str) or not r.market_ticker.startswith(("KXHIGH","KXLOWT"))
                   or not _finite_number(r.fill_price) or not .05 <= r.fill_price <= .25 for r in records):
                blockers.append("Execution outside the one-contract temperature pilot.")
            try:
                expected = compute_config_hash(dict(forward.config(), sources=package_sources(),
                                                    order_protocol=shadow_orders.PROTOCOL))
            except (ValueError, OSError):
                expected = None
            if (capital != policy.LIMITS.bankroll or lockbox_grade.strategy_name != forward.PROTOCOL
                    or expected is None or lockbox_grade.config_hash != expected):
                blockers.append("Frozen $100 strategy, bankroll or source files differ from the evaluated pilot.")
    if settings.strategy.allow_taker is not False:
        blockers.append("Gate 2 micro-live pilot must be maker-only (allow_taker=False).")
    if type(settings.strategy.ladder_levels) is not int or settings.strategy.ladder_levels != 1:
        blockers.append(f"Gate 2 micro-live pilot must run single-level L1 (got ladder_levels={settings.strategy.ladder_levels}).")
    if settlement_discrepancies > 0:
        blockers.append(f"Unresolved settlement discrepancies ({settlement_discrepancies}). Check the weather source audit.")
    if live_mean_markout_dollars < sim_mean_markout_dollars - max_markout_slippage_dollars:
        blockers.append(
            f"Live markout (${live_mean_markout_dollars:+.4f}/ct) lags simulator (${sim_mean_markout_dollars:+.4f}/ct) by > ${max_markout_slippage_dollars:.2f}."
        )
    # Even an unfinished execution sample must observe the daily stop.
    # A caller may supply a more conservative drawdown, never a smaller one.
    private_risk = None
    if verified and lockbox_grade is not None:
        try:
            history, _ = _review_private_cash(execution_proof, lockbox_grade,
                                              lockbox_grade.capital_dollars, settings.safety.max_daily_loss_dollars)
            private_risk = {k:history[k] for k in (
                "today_gross_loss_dollars", "max_realized_drawdown_pct", "proposed_capital_dollars",
                "max_confirmation_delay_seconds", "late_loss_received_today_dollars", "settlement_stop")}
            max_realized_drawdown_pct = max(max_realized_drawdown_pct, history["max_realized_drawdown_pct"])
            if history["settlement_stop"]["orders_at_or_after_stop"]:
                blockers.append("Private order intent or acceptance at or after a daily settlement stop.")
            if history["settlement_stop"]["reached_today"]:
                blockers.append("Private gross settlement losses reached the daily stop.")
            if pilot:
                from kalshi_weather.private_reservations import review
                exposure = review(execution_proof.orders, execution_proof.confirmed_receipts, lockbox_grade.freeze_date_utc,
                                  execution_proof.observed, settings.safety)
                private_risk["reservations"] = exposure
                if exposure["breaches"]:
                    blockers.append("Private pilot order risk exceeded the available budget or pilot terms.")
                if not exposure["room_for_minimum_order"]:
                    blockers.append("No room for another minimum-size pilot order at review time.")
        except (ValueError, TypeError, ArithmeticError):
            blockers.append("Private risk window could not be verified.")
    if max_realized_drawdown_pct > 10.0:
        blockers.append(f"Pilot max drawdown {max_realized_drawdown_pct:.1f}% exceeds 10.0% cap.")

    net_5m = coverage_5m = None
    if records or live_fills_count or (min_live_fills == 0 and min_live_settled == 0):
        # A caller-supplied aggregate cannot stand in for the actual fill sample.
        try:
            cash = _settled_cash(records)
            net_5m, coverage_5m = _five_minute_evidence(records, datetime.now(timezone.utc))
            if coverage_5m["fills"]["missed"] or coverage_5m["fills"]["invalid"]:
                blockers.append("Missing or invalid five-minute measurement after execution. "
                                "An unfinished pilot cannot recover a closed observation window.")
            if (not records or len(records) != live_fills_count
                    or len({r.market_ticker for r in records if r.settlement_pnl_pc is not None})
                    != live_settled_markets):
                blockers.append("Pilot counts disagree with the execution records.")
            elif live_fills_count < min_live_fills or live_settled_markets < min_live_settled:
                if any(not r.fill_id or r.fee_dollars is None for r in records):
                    blockers.append("Incomplete fill identities or fees during pilot collection.")
            elif net_5m is None or any(not r.fill_id or r.settlement_pnl_pc is None for r in records):
                blockers.append("Every pilot fill needs an ID, fee, settlement and timed five-minute mark.")
            else:
                measured = fsum(r.markout_5m * r.contracts for r in records) / fsum(r.contracts for r in records)
                if abs(measured - live_mean_markout_dollars) > .000005001:
                    blockers.append("Reported live markout differs from the contract-weighted five-minute mean.")
                if net_5m <= 0 or sim_mean_markout_dollars <= 0:
                    blockers.append("Positive five-minute markout after fees and positive simulated markout required.")
                if sum(net for markets in cash.values() for net in markets.values()) <= 0:
                    blockers.append("Pilot settlements are not profitable after fees.")
        except (ValueError, TypeError, ArithmeticError):
            blockers.append("Invalid pilot execution evidence.")
    operational_ok = not blockers
    if live_fills_count < min_live_fills:
        blockers.append(f"Live pilot fills {live_fills_count} < required {min_live_fills}.")
    if live_settled_markets < min_live_settled:
        blockers.append(f"Live settled markets {live_settled_markets} < required {min_live_settled}.")
    return GateEvaluation(
        gate="GATE_2_MICRO_LIVE_PILOT",
        passed=len(blockers) == 0,
        blockers=tuple(blockers),
        metrics={
            "operational_ok": operational_ok,
            "private_risk": private_risk,
            "five_minute_coverage": coverage_5m,
            "executions_verified": verified,
            "live_fills_count": live_fills_count,
            "live_settled_markets": live_settled_markets,
            "live_mean_markout_dollars": round(live_mean_markout_dollars, 5),
            "five_minute_net_per_contract": net_5m,
            "sim_mean_markout_dollars": round(sim_mean_markout_dollars, 5),
            "settlement_discrepancies": settlement_discrepancies,
            "max_realized_drawdown_pct": round(max_realized_drawdown_pct, 2),
        },
    )


def _settled_cash(records: list[FillMarkoutRecord]) -> dict[str, dict[str, Decimal]]:
    """Group partial executions by their shared payout before removing a winner."""
    cash: dict[str, dict[str, Decimal]] = {}
    seen: set[str] = set()
    outcomes: dict[str, int] = {}
    for r in records:
        if (not isinstance(r.market_ticker, str) or not r.market_ticker.strip()
                or not isinstance(r.fill_id, str) or r.fill_id != r.fill_id.strip()
                or r.side not in ("bid", "ask") or r.fill_id in seen
                or not _finite_number(r.contracts) or r.contracts <= 0
                or not _finite_number(r.fill_price) or not 0 <= r.fill_price <= 1
                or (r.fee_dollars is not None and
                    (not _finite_number(r.fee_dollars) or r.fee_dollars < 0))):
            raise ValueError("Invalid or repeated execution in scaling evidence.")
        if r.fill_id:
            seen.add(r.fill_id)
        if r.settlement_pnl_pc is None:
            continue
        sign = 1 if r.side == "bid" else -1
        possible = [y for y in (0, 1) if round(sign * (y - r.fill_price), 5) == r.settlement_pnl_pc]
        if (not _finite_number(r.settlement_pnl_pc) or len(possible) != 1
                or outcomes.setdefault(r.market_ticker, possible[0]) != possible[0]):
            raise ValueError("Inconsistent settlement in scaling evidence.")
        if r.fee_dollars is not None:
            markets = cash.setdefault(r.segment, {})
            net = Decimal(str(r.settlement_pnl_pc)) * Decimal(str(r.contracts)) - Decimal(str(r.fee_dollars))
            markets[r.market_ticker] = markets.get(r.market_ticker, Decimal(0)) + net
    return cash


def evaluate_gate3_segmented_scaling(
    *,
    markout_monitor: MarkoutMonitor,
    max_realized_drawdown_pct: float,
    candidate_segments: tuple[str, ...] = (
        "TEMP_LONGSHOT_SELL",
        "KXRAIN_SELL",
        "KXRAIN_BUY",
        "TEMP_FAVORITE_BUY",
        "DSM_BOND",
    ),
    min_segment_samples: int = 12,
    max_drawdown_pct_cap: float = 8.0,
    max_daily_loss_dollars: float = 25.0,
    capacity_evidence: CapacityEvidence | None = None,
    lockbox_grade: LockboxGrade | None = None,
    execution_proof: ExecutionProof | None = None,
) -> tuple[GateEvaluation, tuple[str, ...], int, float]:
    """Gate 3 — Segmented Scaling ($5k -> $25k -> $50k+): unlock channels & ladder levels one segment at a time."""
    unlocked: list[str] = []
    blockers: list[str] = []
    seg_details: dict[str, Any] = {}

    if (not _finite_number(max_realized_drawdown_pct) or not _finite_number(max_drawdown_pct_cap)
            or max_realized_drawdown_pct < 0 or max_drawdown_pct_cap <= 0
            or type(min_segment_samples) is not int or min_segment_samples < 1):
        blockers.append("Invalid risk or sample requirement for scaling.")
    elif max_realized_drawdown_pct > max_drawdown_pct_cap:
        blockers.append(
            f"Portfolio drawdown {max_realized_drawdown_pct:.2f}% exceeds Gate 3 cap {max_drawdown_pct_cap:.1f}%."
        )

    records = markout_monitor.records
    try:
        cash = _settled_cash(records)
        summaries = markout_monitor.summary_by_segment()
    except (AttributeError, ValueError, TypeError, ArithmeticError) as exc:
        blockers.append(f"Cannot verify execution evidence. {exc}")
        ev = GateEvaluation("GATE_3_SEGMENTED_SCALING", False, tuple(blockers),
                            {"segments": {}, "unlocked_count": 0})
        return ev, (), 1, 0.0
    for seg in dict.fromkeys(candidate_segments):
        th = markout_monitor.get_segment_throttle(seg)
        stats = summaries.get(seg, {})
        settled_markets = stats.get("settled_markets", 0)
        net_pc = stats.get("contract_weighted_settled_net_pc")
        segment_records = [r for r in records if r.segment == seg]
        identified = all(r.fill_id and r.fee_dollars is not None and r.settlement_pnl_pc is not None
                         for r in segment_records)
        net_5m = _five_minute_net(segment_records)
        markets = cash.get(seg, {}) if identified else {}
        best = max(markets, key=markets.get) if markets else None
        residual = sum(markets.values(), Decimal(0)) - markets[best] if best else None
        # Multiple partial executions on one ticker share a single final payout.
        # A rising mid or a missing fee must never establish profitable capacity.
        seg_ok = (
            not blockers
            and th.status == "HEALTHY"
            and identified
            and net_5m is not None and net_5m > 0
            and residual is not None and residual > 0
            and settled_markets >= min_segment_samples
            and net_pc is not None and isfinite(net_pc) and net_pc > 0
            and th.sample_count >= min_segment_samples
            and th.mean_markout_dollars > 0.0
            and max_realized_drawdown_pct <= max_drawdown_pct_cap
        )
        seg_details[seg] = {
            "samples": th.sample_count,
            "settled_markets": settled_markets,
            "contract_weighted_settled_net_pc": net_pc,
            "five_minute_net_per_contract": net_5m,
            "identified_fills_with_fees": identified and bool(stats),
            "best_settled_market": best,
            "net_without_best_market_dollars": float(residual) if residual is not None else None,
            "mean_markout_dollars": th.mean_markout_dollars,
            "status": th.status,
            "unlocked": seg_ok,
        }
        if seg_ok:
            unlocked.append(seg)

    if not unlocked:
        blockers.append(
            f"No segments have >= {min_segment_samples} distinct settled markets with identified fills, positive timed five-minute marks after fees, positive net after removing the best market and healthy rolling performance."
        )

    n_un = len(unlocked)
    if n_un >= 4 and max_realized_drawdown_pct <= 5.0:
        rec_bankroll = 50000.0
        rec_levels = 3
    elif n_un >= 2:
        rec_bankroll = 25000.0
        rec_levels = 2
    elif n_un == 1:
        rec_bankroll = 5000.0
        rec_levels = 2
    else:
        rec_bankroll = 1000.0
        rec_levels = 1

    verified = type(execution_proof) is ExecutionProof and execution_proof.matches(lockbox_grade, records)
    if not verified:
        blockers.append("Missing reconciled candidate-specific private execution sample.")
    # Capacity belongs to the entire tested mix. A profitable channel omitted
    # from the live sample cannot subsidize the recommendation for another.
    observed = {(r.market_ticker.partition("-")[0], r.segment, r.side) for r in records}
    if (lockbox_grade is None or not observed or tuple(sorted(observed)) != lockbox_grade.settled_scope
            or tuple(sorted({item[0] for item in observed})) != lockbox_grade.series_covered
            or {item[1] for item in observed} != set(unlocked)):
        blockers.append("The scaled mix must match all settled shadow series, segments and sides.")
    capacity = assess_capacity(capacity_evidence, lockbox_grade, rec_bankroll)
    blockers.extend(capacity.blockers)
    # Paper returns cannot supply the missing dollars of a smaller private
    # execution sample. Both series use the same capital and UTC calendar.
    realized = None
    if verified and lockbox_grade is not None:
        try:
            if any(order.status == "resting" for order in execution_proof.orders):
                blockers.append("Outstanding private order risk cannot establish completed capacity.")
            realized, reasons = _review_private_cash(execution_proof, lockbox_grade, rec_bankroll,
                                                       max_daily_loss_dollars)
            blockers.extend(reasons)
            stop = realized["settlement_stop"]
            if stop["orders_at_or_after_stop"] or stop["reached_today"]:
                blockers.append("Private settlement stop reached today or followed by new orders.")
            from kalshi_weather.private_reservations import funding, order_coverage
            coverage = order_coverage(execution_proof.orders, lockbox_grade.committed_orders)
            realized["order_coverage"] = coverage
            if not coverage["complete"]:
                blockers.append("Private orders must cover every frozen decision at the planned size, "
                                "by modeled arrival and through fill or verified expiry.")
            cash = funding(execution_proof.orders, execution_proof.confirmed_receipts, rec_bankroll)
            realized["funding"] = cash
            if not cash["fully_funded"]:
                blockers.append("Private orders required more starting cash than the proposed bankroll.")
            if cash["outstanding_dollars"]:
                blockers.append("Private cash is still reserved at the end of the sample.")
            if ({r.market_ticker for r in records} != {row[1] for row in execution_proof.receipts}
                    or any(r.settlement_pnl_pc is None for r in records)):
                blockers.append("Unsettled private executions cannot establish portfolio capacity.")
            if (_finite_number(max_drawdown_pct_cap) and
                    realized["max_realized_drawdown_pct"] > min(max_drawdown_pct_cap,
                                                              5. if rec_bankroll >= 50000 else 8.)):
                blockers.append("Private settlement drawdown exceeds the proposed portfolio limit.")
        except (ValueError, TypeError, ArithmeticError, OverflowError):
            blockers.append("Private settlement timing or amounts cannot be verified.")
    if blockers:
        rec_bankroll, rec_levels = 0.0, 1
        unlocked.clear()
        for detail in seg_details.values():
            detail["unlocked"] = False
    ev = GateEvaluation(
        gate="GATE_3_SEGMENTED_SCALING",
        passed=len(blockers) == 0,
        blockers=tuple(blockers),
        metrics={"segments": seg_details, "unlocked_count": len(unlocked), "capacity": capacity.metrics,
                 "realized_capacity": realized, "executions_verified": verified},
    )
    return ev, tuple(unlocked), rec_levels, rec_bankroll


def evaluate_graduation_protocol(
    *,
    settings: BotSettings,
    lockbox_grade: LockboxGrade | None,
    markout_monitor: MarkoutMonitor,
    ws_toxic_guard_verified: bool,
    live_fills_count: int = 0,
    live_settled_markets: int = 0,
    live_mean_markout_dollars: float = 0.0,
    sim_mean_markout_dollars: float = 0.0,
    settlement_discrepancies: int = 0,
    max_realized_drawdown_pct: float = 0.0,
    capacity_evidence: CapacityEvidence | None = None,
    execution_proof: ExecutionProof | None = None,
) -> GraduationStatus:
    """Research recommendations only. This evaluation never authorizes any orders."""
    g1 = evaluate_gate1_shadow(
        lockbox_grade,
        ws_toxic_guard_verified=ws_toxic_guard_verified,
    )
    g2 = evaluate_gate2_micro_live(
        settings=settings,
        execution_proof=execution_proof,
        markout_monitor=markout_monitor,
        lockbox_grade=lockbox_grade,
        live_fills_count=live_fills_count,
        live_settled_markets=live_settled_markets,
        live_mean_markout_dollars=live_mean_markout_dollars,
        sim_mean_markout_dollars=sim_mean_markout_dollars,
        settlement_discrepancies=settlement_discrepancies,
        max_realized_drawdown_pct=max_realized_drawdown_pct,
    )
    g3, unlocked, rec_levels, rec_bankroll = evaluate_gate3_segmented_scaling(
        markout_monitor=markout_monitor,
        max_daily_loss_dollars=settings.safety.max_daily_loss_dollars,
        execution_proof=execution_proof,
        max_realized_drawdown_pct=max_realized_drawdown_pct,
        capacity_evidence=capacity_evidence,
        lockbox_grade=lockbox_grade,
    )

    # An unfinished sample can justify further measurement. A failed operational
    # constraint or discrepancy must instead block new exposure.
    if not g1.passed or g2.metrics.get("operational_ok") is not True:
        return GraduationStatus(
            current_stage="SHADOW_ONLY",
            recommended_max_bankroll_dollars=0.0,
            recommended_ladder_levels=1,
            unlocked_segments=(),
            gate1=g1,
            gate2=g2,
            gate3=g3,
        )
    if not g2.passed or not g3.passed:
        return GraduationStatus(
            current_stage="MICRO_LIVE_ELIGIBLE",
            recommended_max_bankroll_dollars=min(1000.0, lockbox_grade.capital_dollars),
            recommended_ladder_levels=1,
            unlocked_segments=(),
            gate1=g1,
            gate2=g2,
            gate3=g3,
        )
    if g3.passed and rec_bankroll >= 50000.0:
        stage = "FULL_SCALE_50K_PLUS"
    else:
        stage = "SEGMENTED_SCALING"
    return GraduationStatus(
        current_stage=stage,
        recommended_max_bankroll_dollars=rec_bankroll,
        recommended_ladder_levels=rec_levels,
        unlocked_segments=unlocked,
        gate1=g1,
        gate2=g2,
        gate3=g3,
    )
