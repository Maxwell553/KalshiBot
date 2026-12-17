"""Read-only public price/volume stress for offline replay. No account interface."""
from collections import deque
from decimal import Decimal as D
from itertools import groupby
from math import isfinite

WINDOW = 60
LAG = 2
NEAR = D(".01")
IMBALANCE = D(".45")
MIN_TIMES = 3
BURST = D(75)


def alarms(side, limit, rows, start, end):
    """Yield adverse trades near the quote, using only prints through each timestamp.

    Process an entire timestamp as one event so trade-ID tie sorting cannot change
    the decision. This is a trade-based proxy, not reconstructed level-two depth.
    """
    if side not in ("bid","ask") or not 0 < limit < 1:
        raise ValueError("Invalid pressure quote")
    price = D(str(limit))
    adverse = "yes" if side=="ask" else "no"
    window = deque()
    last = None
    for t, batch in groupby(rows, key=lambda p:p[0]):
        if t < start:
            continue
        if t >= end:
            break
        if not isfinite(t) or (last is not None and t<=last):
            raise ValueError("Invalid trade sequence")
        last = t
        toward = away = D(0)
        near = False
        for _,who,px,n,_ in batch:
            p, size = D(str(px)), D(str(n))
            if (who not in ("yes","no") or not p.is_finite() or not 0<=p<=1
                    or not size.is_finite() or size<=0):
                raise ValueError("Invalid pressure trade")
            if who == adverse:
                toward += size
                near |= p >= price-NEAR if side=="ask" else p <= price+NEAR
            else:
                away += size
        while window and window[0][0] <= t-WINDOW:
            window.popleft()
        window.append((t,toward,away,near))
        if not near:
            continue
        same = sum(r[1] for r in window)
        other = sum(r[2] for r in window)
        observations = sum(r[1]>0 for r in window)
        burst = sum(r[1] for r in window if r[0]>t-15)
        if (observations>=MIN_TIMES or burst>=BURST) and same-other>=IMBALANCE*(same+other):
            yield t


def reject_before_entry(q, rows, coverage):
    """Do not expose sizing to later prints or labels."""
    end = q["ready"]-LAG
    start = end-WINDOW
    if not coverage or not coverage[0]<=start<end<=coverage[1]:
        raise ValueError("Missing prior minute")
    return next(alarms(q.get("side","ask"),q["limit"],rows,start,end),None) is not None


def after_arrival(q, rows, case, seconds, coverage):
    """Keep the triggering trade and every trade through cancel confirmation.

    Recompute pressure with the preceding minute at each trade. Never shorten
    the original collateral hold. No risk is freed by an inferred cancellation.
    """
    if seconds is None:
        return rows, None
    if type(seconds) not in (float,int) or not isfinite(seconds) or seconds<=0:
        raise ValueError("A positive cancellation delay is required")
    arrival = q["ready"]+case.latency
    end = min(q["expires"],q["ready"]+case.ttl)
    if not coverage or coverage[0]>arrival-WINDOW or coverage[1]<end:
        raise ValueError("Missing cancellation window")
    events = alarms(q.get("side","ask"), q["limit"], rows, arrival-WINDOW, end)
    signal = next((t for t in events if t>arrival),None)
    if signal is None or signal+seconds>=end:
        return rows, None
    confirm = signal+seconds
    return [r for r in rows if r[0]<=confirm], dict(signal=signal, confirm=confirm)
