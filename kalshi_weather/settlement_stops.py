"""Reconstruct the private gross settlement stop at each UTC order boundary.

This is a necessary check on historical cash receipts. It cannot certify
intraday mark-to-market risk or identify unrecorded account activity.
"""

from collections import defaultdict
from decimal import Decimal as D

from .account_audit import number
from .shadow_orders import instant, require


def _crossings(events, cap):
    totals = defaultdict(D)
    hits = {}
    for at, loss in sorted(events):
        day = at.date()
        totals[day] += loss
        if totals[day] >= cap:
            hits.setdefault(day, at)
    return hits, totals


def review(orders, receipts, confirmed, observed, limit):
    """Charge a loss once on its official day and again if learned on a later day.

    Orders that were already open before the threshold are not new submissions.
    An equal-time intent or exchange acceptance has no proven priority. Report
    late data separately from orders sent after the loss was already known.
    """
    cutoff = instant(observed)
    cap = number(limit)
    require(cap > 0, "Invalid stop")
    official = {}
    for stamp, tk, amount, fee in receipts:
        at = instant(stamp)
        require(tk and tk not in official and at <= cutoff, "Invalid official settlement")
        official[tk] = (at, number(amount, signed=True), number(fee))
    charged = []
    learned = []
    delayed = D(0)
    delay = 0.0
    for stamp, tk, amount, fee in confirmed:
        require(tk in official, "Missing or repeated settlement")
        paid, net, fees = official.pop(tk)
        received = instant(stamp)
        require(
            paid <= received <= cutoff and net == number(amount, signed=True) and fees == number(fee),
            "Invalid settlement confirmation",
        )
        delay = max(delay, (received - paid).total_seconds())
        if net >= 0:
            continue
        charged.append((paid, -net))
        learned.append((received, -net))
        if received.date() != paid.date():
            charged.append((received, -net))
            if received.date() == cutoff.date():
                delayed -= net
    require(not official, "Missing local confirmation")
    stopped, totals = _crossings(charged, cap)
    known, _ = _crossings(learned, cap)
    seen = set()
    first = None
    counts = defaultdict(int)
    for order in orders:
        at, created = instant(order.intent), instant(order.created)
        require(
            order.order_id and order.order_id not in seen and at <= created <= cutoff, "Invalid order timing"
        )
        seen.add(order.order_id)
        points = [t for t in (at, created) if t.date() in stopped and t >= stopped[t.date()]]
        if not points:
            continue
        t = points[0]
        first = t if first is None else min(first, t)
        if at.date() in known and at > known[at.date()]:
            counts["known"] += 1
        elif t == stopped[t.date()] or t == known.get(t.date()):
            counts["tie"] += 1
        elif t == created and at != created:
            counts["in_flight"] += 1
        else:
            counts["delayed"] += 1
    today = cutoff.date()
    return dict(
        max_confirmation_delay_seconds=delay,
        late_loss_received_today_dollars=float(delayed),
        today_gross_loss_dollars=float(totals[today]),
        settlement_stop=dict(
            limit_dollars=float(cap),
            days_reached=len(stopped),
            reached_today=today in stopped,
            peak_gross_loss_dollars=float(max(totals.values())),
            orders_reviewed=len(seen),
            orders_at_or_after_stop=sum(counts.values()),
            intents_after_known_stop=counts["known"],
            tied_orders=counts["tie"],
            in_flight_orders=counts["in_flight"],
            delayed_information_orders=counts["delayed"],
            first_affected_utc=first.isoformat() if first else None,
            stop_times_utc=[t.isoformat() for t in stopped.values()],
        ),
    )
