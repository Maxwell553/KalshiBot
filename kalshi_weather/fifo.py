"""Causal FIFO replay. Exchange timestamps determine trade eligibility.
Receipt timestamps determine when an order could have observed depth.
"""
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal as D, InvalidOperation

from .fill_fees import DIRECT, fill
from .kalshi_ws import LiveOrderbookState


def _number(value, grid):
    x = D(str(value))
    if not x.is_finite() or x <= 0 or x != x.quantize(grid):
        raise ValueError("Invalid fixed-point value")
    return x


def _trade(payload):
    """Normalize a trade. A YES bid aggressor takes the passive YES ask."""
    tid = payload.get("trade_id")
    if (not isinstance(tid, str) or not tid.strip()
            or payload.get("is_block_trade", False) is not False):
        return None
    sides = {payload[k] for k in ("taker_side", "taker_outcome_side") if k in payload}
    if "taker_book_side" in payload:
        sides.add({"bid":"yes", "ask":"no"}.get(payload["taker_book_side"]))
    if sides not in ({"yes"}, {"no"}):
        return None
    price = (_number(payload["yes_price_dollars"], DIRECT) if "yes_price_dollars" in payload
             else _number(payload["yes_price"], D(1))/100)
    if price >= 1 or ("no_price_dollars" in payload and
                      price + _number(payload["no_price_dollars"], DIRECT) != 1):
        return None
    qty = _number(payload.get("count_fp", payload.get("count")), D(".01"))
    # For old second-resolution records use the earliest possible match
    # for entry and the latest possible match for cancellation.
    coarse = "ts_ms" not in payload
    stamp = payload["ts" if coarse else "ts_ms"]
    if type(stamp) is not int or stamp < 0:
        return None
    ms = stamp * (1000 if coarse else 1)
    return tid, ("ask" if "yes" in sides else "bid"), price, qty, ms, coarse


def _validate(q, cancels, default_latency):
    latency = default_latency if q.cancel_latency_ms is None else q.cancel_latency_ms
    cancel = cancels.get(q.order_id, q.cancel_requested_ts_ms)
    if (not q.order_id or not q.market_ticker or q.side not in ("ask", "bid")
            or type(q.entry_ts_ms) is not int or q.entry_ts_ms < 0
            or type(latency) is not int or latency < 0
            or (cancel is not None and (type(cancel) is not int or cancel < 0))):
        raise ValueError("Invalid passive order")
    try:
        px = _number(q.limit_price, DIRECT)
        qty = _number(q.contracts, D(".01"))
    except InvalidOperation as exc:
        raise ValueError("Invalid passive order") from exc
    if px >= 1:
        raise ValueError("Invalid limit")
    return replace(q, cancel_latency_ms=latency, cancel_requested_ts_ms=cancel,
                   limit_price=px, remaining_contracts=qty, queue_ahead=D(0))


def _expired(q, ts):
    return (q.cancel_requested_ts_ms is not None and
            ts >= q.cancel_requested_ts_ms + q.cancel_latency_ms)


def _entry(q, book, last_depth, orders, max_age):
    if q.cancel_requested_ts_ms is not None and q.cancel_requested_ts_ms <= q.entry_ts_ms:
        return "canceled_before_entry"
    if not book or not book.has_snapshot or book.mid_price is None or book.best_yes_bid >= book.best_yes_ask:
        return "missing_or_crossed_depth"
    if q.entry_ts_ms - last_depth > max_age:
        return "stale_depth"
    bid = q.side == "bid"
    px = float(q.limit_price)
    if (px >= book.best_yes_ask if bid else px <= book.best_yes_bid):
        return "post_only_cross"
    for other in orders:
        if (other.side != q.side and other.remaining_contracts and not _expired(other, q.entry_ts_ms)
                and (q.limit_price >= other.limit_price if bid else q.limit_price <= other.limit_price)):
            return "self_cross"
    depth = book.yes_bids if bid else book.no_bids
    q.queue_ahead = D(str(depth.get(px if bid else round(1-px,4), 0)))
    orders.append(q)
    return None


def _allocate(orders, trade, received):
    tid, side, price, available, ms, coarse = trade
    end = min(received, ms+999) if coarse else ms
    eligible = [q for q in orders if q.side == side and q.remaining_contracts
                and q.entry_ts_ms < ms and not _expired(q, end)
                and (price >= q.limit_price if side == "ask" else price <= q.limit_price)]
    eligible.sort(key=lambda q: (q.limit_price if side=="ask" else -q.limit_price, q.entry_ts_ms))
    # Orders at the touch share external depth. Even if the print runs out,
    # update subsequent orders for the same external contracts already traded.
    external = D(0)
    for q in eligible:
        through = q.limit_price != price
        if through:
            q.queue_ahead = D(0)
        else:
            ahead = max(D(0), q.queue_ahead-external)
            consumed = min(ahead, available)
            external += consumed
            available -= consumed
            q.queue_ahead = ahead-consumed
        qty = min(q.remaining_contracts, available)
        if qty:
            available -= qty
            q.remaining_contracts -= qty
            flight = q.cancel_requested_ts_ms is not None and ms >= q.cancel_requested_ts_ms
            yield q, tid, ms, qty, through, flight


def _grade(sim, matches, mids, outcomes):
    from .backtest import SimulatedFill

    carry = defaultdict(lambda: D(0))
    for q, tid, ms, qty, through, flight in matches:
        tk = q.market_ticker
        target = ms + sim.toxic_lookahead_ms
        series = mids[tk]
        idx = bisect_left(series, (target,))
        mid = mark = toxic = pnl = None
        px = q.limit_price
        sign = 1 if q.side == "bid" else -1
        if idx < len(series) and series[idx][0]-target <= max(1000, sim.toxic_lookahead_ms//2):
            mid = series[idx][1]
            mark = round(sign*(mid-float(px)), 6)
            toxic = mark <= -sim.toxic_jump_threshold
        result = outcomes.get(tk)
        if result in ("yes", "no"):
            pnl = float(sign*qty*(int(result=="yes")-px))
        fee = fill(qty, px, action="buy" if sign==1 else "sell", taker=False,
                   precision=DIRECT, carry=carry[q.order_id], maker_rate=D(str(sim.maker_rate)))
        carry[q.order_id] = fee.carry
        yield SimulatedFill(q.order_id, tk, q.side, q.segment, float(px), float(qty), ms,
                            through, flight, mid, mark, toxic, pnl, tid, float(fee.net))


def _aggregate(rows):
    graded = [f for f in rows if f.markout_dollars is not None]
    settled = [f for f in rows if f.settled_pnl_dollars is not None]
    weight = sum(f.contracts for f in graded)
    net = sum(f.settled_pnl_dollars-f.fee_dollars for f in settled)
    return dict(fills=len(rows), contracts=round(sum(f.contracts for f in rows),2),
                settled_contracts=round(sum(f.contracts for f in settled),2),
                fees_dollars=round(sum(f.fee_dollars for f in rows),6),
                settled_net_pnl_dollars=round(net,6) if rows and len(rows)==len(settled) else None,
                mean_markout_dollars=round(sum(f.markout_dollars*f.contracts for f in graded)/weight,6)
                if weight else None)


def replay(sim, tape_events, quotes, cancels, outcomes):
    pending = sorted((_validate(q, cancels, sim.cancel_latency_ms) for q in quotes),
                     key=lambda q:q.entry_ts_ms)
    ids = {q.order_id for q in pending}
    if len(ids) != len(pending) or not ids.issuperset(cancels):
        raise ValueError("Duplicate or unknown order ID")
    books, last_depth, seen, last_seq = {}, {}, {}, {}
    orders, mids = defaultdict(list), defaultdict(list)
    denied, ignored = Counter(), Counter()
    matches = []
    entry = 0
    connections = set()
    last_trade = {}
    for ev in sorted(tape_events, key=lambda e:e.ts_ms):
        ts, tk, p = ev.ts_ms, ev.market_ticker, ev.payload
        if (type(ts) is not int or ts < 0 or not tk or not isinstance(p, dict)
                or p.get("market_ticker", tk) != tk):
            raise ValueError("Invalid tape envelope")
        connections.add(getattr(ev, "connection_id", None))
        if len(connections) > 1:
            raise ValueError("Split the tape by connection before replay")
        if (getattr(ev, "connection_id", None) and ev.event_type in ("orderbook_snapshot", "orderbook_delta")
                and (ev.seq is None or ev.sending_ts_ms is None)):
            raise ValueError("Missing recorded depth sequence or timestamp")
        if getattr(ev, "seq", None) is not None:
            if type(ev.sid) is not int or type(ev.seq) is not int or (
                    ev.sid in last_seq and ev.seq != last_seq[ev.sid]+1):
                raise ValueError("Broken tape sequence")
            last_seq[ev.sid] = ev.seq
        # Do not credit a trade at the exact entry time. Apply depth received
        # at that instant before deciding whether the order would cross.
        while entry < len(pending) and pending[entry].entry_ts_ms < ts:
            q = pending[entry]
            t = q.market_ticker
            reason = _entry(q, books.get(t), last_depth.get(t), orders[t], sim.max_book_age_ms)
            if reason:
                denied[reason] += 1
            entry += 1
        if ev.event_type in ("orderbook_snapshot", "orderbook_delta"):
            book = books.setdefault(tk, LiveOrderbookState(tk))
            if ev.event_type == "orderbook_snapshot":
                book.apply_snapshot(p, now_mono=ts/1000)
            elif book.has_snapshot:
                # A negative delta may describe the same execution as a trade.
                # Only public prints spend the external queue of active orders.
                book.apply_delta(p, now_mono=ts/1000)
            else:
                raise ValueError("Delta without initial snapshot")
            sent = getattr(ev, "sending_ts_ms", None)
            if sent is not None and (type(sent) is not int or not -1000 <= ts-sent <= 5000):
                raise ValueError("Unreliable depth timestamp")
            source_time = ts if sent is None else min(ts, sent)
            if source_time < last_depth.get(tk, 0):
                raise ValueError("Reversed depth timestamp")
            last_depth[tk] = source_time
            if book.mid_price is not None and book.best_yes_bid < book.best_yes_ask:
                # A delayed pre-horizon update is not a later observation.
                mids[tk].append((source_time, book.mid_price))
        elif ev.event_type == "trade":
            try:
                trade = _trade(p)
            except (ValueError, TypeError, InvalidOperation, KeyError):
                trade = None
            if trade is None:
                ignored["unsupported_trade"] += 1
                continue
            tid, _, _, _, ms, _ = trade
            if tid in seen:
                if seen[tid] != (tk, trade):
                    raise ValueError("Conflicting public trade ID")
                ignored["duplicate_trade"] += 1
                continue
            seen[tid] = (tk, trade)
            if ms > ts or ms < last_trade.get(tk, 0):
                ignored["unreliable_trade_clock"] += 1
                continue
            last_trade[tk] = ms
            matches.extend(_allocate(orders[tk], trade, ts))
        elif ev.event_type != "ticker":
            raise ValueError("Unknown tape event")
    if entry < len(pending):
        denied["outside_tape"] = len(pending)-entry
    # Settlement labels and future midpoints are first read after matching ends.
    fills = list(_grade(sim, matches, mids, outcomes))
    benign = _aggregate([f for f in fills if f.is_toxic is False])
    toxic = _aggregate([f for f in fills if f.is_toxic is True])
    ungraded = _aggregate([f for f in fills if f.is_toxic is None])
    graded = benign["fills"] + toxic["fills"]
    total = _aggregate(fills)
    return dict(quotes_submitted=len(quotes), total_fills=len(fills), rejections=dict(denied),
                total_contracts_filled=total["contracts"], ignored=dict(ignored),
                cancel_latency_ms=sim.cancel_latency_ms, maker_rate=sim.maker_rate,
                cancel_flight_fills=sum(f.was_in_cancel_flight for f in fills),
                benign=benign, toxic=toxic, ungraded=ungraded, total=total,
                toxic_fill_share_pct=round(100*toxic["fills"]/graded,2) if graded else None,
                fills=fills)
