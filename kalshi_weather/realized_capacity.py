"""Measure private settlement performance separately from public paper executions."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal as D

from .backtest import bootstrap_ci
from .shadow_orders import instant

TARGET = D(".03")


def cash_receipts(settled):
    """One receipt per market, including the automatic redemption of paired contracts.

    Called only on reconciled settlement rows. Account comparison already checks
    both side costs, fill quantities, fees, results, timestamps and net cash.
    """
    from .account_audit import number
    rows = []
    for ticker, s in settled.items():
        yes, no, yc, nc, fees, revenue = (number(s[k]) for k in (
            "yes_count_fp","no_count_fp","yes_total_cost_dollars","no_total_cost_dollars",
            "fee_cost","revenue_dollars"))
        net = revenue + min(yes,no) - yc - nc - fees
        rows.append((instant(s["settled_time"]).isoformat(), ticker, str(net), str(fees)))
    return tuple(sorted(rows))


def summarize(receipts, freeze, today, proposed, required_days):
    """Full UTC settlement days since freeze, with no credit for partial-day gains.

    Track realized peak-to-trough drawdown through today's last settlement too.
    Receipts sharing a timestamp clear together, independent of page order.
    """
    start = date.fromisoformat(freeze) + timedelta(days=1)
    days = (today-start).days
    if days < 0 or days > 100000 or type(required_days) is not int or required_days < 1:
        raise ValueError("Invalid private return window")
    capital = D(str(proposed))
    if not capital.is_finite() or capital <= 0:
        raise ValueError("Invalid private return denominator")
    daily = [D(0)] * days
    events = defaultdict(D)
    seen, paid = set(), set()
    fees = partial = gross_loss = D(0)
    for stamp, tk, net, fee in receipts:
        ts = instant(stamp)
        i = (ts.date()-start).days
        value, charge = D(net), D(fee)
        if (not tk or tk in seen or not value.is_finite() or not charge.is_finite()
                or charge < 0 or not 0 <= i <= days):
            raise ValueError("Invalid private settlement date, identity or amount")
        seen.add(tk)
        events[ts] += value
        fees += charge
        if i == days:
            partial += value
            gross_loss += max(D(0), -value)
        else:
            daily[i] += value
            paid.add(i)
    equity = peak = capital
    drawdown = D(0)
    for ts in sorted(events):
        equity += events[ts]
        peak = max(peak,equity)
        drawdown = max(drawdown,100*(peak-equity)/peak)

    net = sum(daily,D(0))
    best = max(range(days),key=daily.__getitem__) if days else None
    residual = net-daily[best] if best is not None else D(0)
    after_loss = residual + min(partial, D(0))
    mean = 100*net/capital/days if days else None
    trimmed = 100*residual/capital/(days-1) if days>1 else None
    low, high = bootstrap_ci([float(100*v/capital) for v in daily])
    metrics = dict(source="production_settlements", proposed_capital_dollars=proposed,
                   required_daily_pct=3.0, days=days, settlement_days=len(paid), idle_days=days-len(paid),
                   markets=len(seen), net_dollars=float(net), partial_day_net_dollars=float(partial),
                   today_gross_loss_dollars=float(gross_loss),
                   all_settlement_fees_dollars=float(fees), max_realized_drawdown_pct=float(drawdown),
                   mean_daily_pct=float(mean) if mean is not None else None, daily_mean_ci95_pct=[low,high],
                   best_day_utc=(start+timedelta(days=best)).isoformat() if best is not None else None,
                   days_meeting_target=sum(v>=TARGET*capital for v in daily),
                   net_without_best_day_dollars=float(residual),
                   net_without_best_day_after_partial_loss_dollars=float(after_loss),
                   mean_without_best_day_pct=float(trimmed) if trimmed is not None else None,
                   daily_net=[((start+timedelta(days=i)).isoformat(),float(v)) for i,v in enumerate(daily)])
    blockers = []
    if days < max(30,required_days):
        blockers.append("Private settlement window is shorter than the required forward period.")
    if not seen or net < capital*TARGET*days or low is None or low <= 0:
        blockers.append("Private daily return below 3% at the proposed bankroll or no positive lower bound.")
    if trimmed is None or after_loss < capital*TARGET*(days-1):
        blockers.append("Private daily return falls below 3% after removing the best day and charging current-day losses.")
    return metrics, blockers
