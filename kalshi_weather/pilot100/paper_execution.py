"""Execution sensitivity for historical orders. No historical run can qualify the pilot."""
from datetime import datetime, timezone
from math import isfinite

from kalshi_weather import shadow_orders
from .inputs import fingerprint
from .settlement_clock import RECEIPT_CLOCK, validate_clock
from .tape import book_windows


def verify_archive(data, raw):
    """Old archives start at readiness. Their missing earlier prints cannot imply a quiet book."""
    spans = book_windows(data)
    trades = raw["trades"]
    digest = fingerprint(data)
    if (raw.get("book_windows") != spans or set(spans) != set(trades)
            or raw.get("signals_sha256") != digest or raw.get("tape_sha256") != fingerprint(trades)
            or raw.get("coverage_sha256") != fingerprint([digest,spans,trades])):
        raise ValueError("Incomplete or changed book-to-expiry history")
    if validate_clock(data) != RECEIPT_CLOCK:
        raise ValueError("Paper comparison needs settlement receipt times")
    seen = set()
    for tk, rows in trades.items():
        lo, hi = spans[tk]
        if not isinstance(rows,list) or rows != sorted(rows):
            raise ValueError("Unordered public history")
        for t, side, px, qty, uid in rows:
            if (not shadow_orders.number(t,6) or not lo <= t <= hi or side not in ("yes","no")
                    or not shadow_orders.number(px,4) or not 0 < px < 1
                    or not shadow_orders.number(qty,4) or qty <= 0
                    or type(uid) is not str or not uid.strip() or uid in seen):
                raise ValueError("Invalid or repeated trade in paper comparison")
            seen.add(uid)
    return spans


def paper_match(q, trades, expires, used):
    """Use the identical public trade-through rule as the forward journal."""
    ready = q["ready"]
    start = q.get("book_requested", q["snapshot"])
    if (q.get("side","ask")!="ask" or not shadow_orders.number(q["limit"],2)
            or not .05 <= q["limit"] <= .25 or not isfinite(start)
            or not start <= ready or not ready+3 < expires <= ready+900):
        raise ValueError("Invalid historical paper order")
    def utc(stamp):
        return datetime.fromtimestamp(stamp,timezone.utc)
    order = dict(book_requested=utc(start).isoformat(), expires=utc(expires).isoformat(),
                 side="ask", limit_price=q["limit"], contracts=1)
    rows = [row for row in trades if int(start) <= row[0] <= int(expires)+1]
    matches = shadow_orders.match(order, utc(ready), rows, used)
    prices = {row[4]:row[2] for row in rows}
    veto = [uid for t,side,px,_,uid in rows
            if start <= t <= ready+3 and side=="yes" and px >= q["limit"]]
    fills = [dict(time=t, qty=float(n), trade_id=uid, print_price=prices[uid]) for t,uid,n in matches]
    return fills, veto
