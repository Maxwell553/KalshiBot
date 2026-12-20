"""Evidence for sizing only. Never present a one-sided bound as a midpoint or a fill."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import re
import sqlite3


def opening_evidence(db: sqlite3.Connection, env: str):
    """Resolve the original role before any partial fills. Client IDs are opaque."""
    entries, resting = set(), {}
    for oid, key, ticker, side, price, count, created, status, fid, filled in db.execute("""
        SELECT o.order_id, i.intent_key, i.market_ticker, i.side, i.price, i.count,
               i.created_at, o.status, f.fill_id, f.created_time FROM demo_orders o
        JOIN order_intents i USING (trading_env, order_id, client_order_id, market_ticker)
        LEFT JOIN demo_fills f ON f.trading_env=o.trading_env AND f.order_id=o.order_id
          AND f.market_ticker=o.market_ticker AND f.is_taker=0 AND f.yes_price=o.price
          AND f.count>0 AND f.count<=o.count
        WHERE o.trading_env=? AND o.post_only=1 AND i.post_only=1
          AND i.state IN ('SUBMITTED','RECONCILED') AND i.reduce_only=0 AND o.side=i.side
          AND i.count=o.count AND i.price=o.price AND o.side IN ('bid','ask')
          AND (o.status='resting' OR f.fill_id IS NOT NULL)
    """, (env,)):
        prefix = f"{ticker}:{side}:{price:.4f}:{int(count)}:"
        if not key.startswith(prefix) or not re.fullmatch(
                r"L[0-9]+:O:[0-9]{8}T[0-9]{4}", key[len(prefix):]):
            continue
        try:
            a = datetime.fromisoformat(created)
            if not a.tzinfo:
                continue
            if status == 'resting':
                resting[oid] = (ticker, side, price)
            if fid:
                b = datetime.fromisoformat(filled)
                if b.tzinfo and a <= b:
                    entries.add(fid)
        except (ValueError, TypeError):
            continue
    return entries, resting


def opening_fills(db: sqlite3.Connection, env: str) -> set[str]:
    return opening_evidence(db, env)[0]


def adverse_bound(side, price, bid, ask):
    """A bidless book caps long value at the ask, an askless book bounds short value."""
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (bid, ask, price)):
        return None
    if side == 'bid' and bid == 0 and 0 < ask < price < 1:
        return round(ask - price, 5)
    if side == 'ask' and ask == 1 and 0 < price < bid < 1:
        return round(price - bid, 5)
    return None


def horizon(start, received, filled):
    if any(v.tzinfo is None for v in (start, received, filled)):
        return None
    first, last = (start - filled).total_seconds(), (received - filled).total_seconds()
    for minutes, end in ((1, 180), (5, 600), (30, 2700)):
        if minutes * 60 <= first <= last <= end:
            return minutes
    return None


def observe_bounds(db, env, records, batches):
    """Keep the first explicit adverse bound in each window separately from trading evidence."""
    pending = []
    for start, observed, books in sorted(batches, key=lambda b: b[1]):
        for rec in records:
            if not rec.fill_id or rec.market_ticker not in books or rec.settlement_pnl_pc is not None:
                continue
            bid, ask = books[rec.market_ticker]
            window = horizon(start, observed, rec.execution_time())
            if window and adverse_bound(rec.side, rec.fill_price, bid, ask) is not None:
                pending.append((env, rec.fill_id, rec.market_ticker, window, start.isoformat(),
                                observed.isoformat(), bid, ask))
    if pending:
        with db:
            db.executemany("""
                INSERT INTO maker_loss_bounds
                (trading_env,fill_id,market_ticker,minutes,started,observed,bid,ask)
                VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(trading_env,fill_id,minutes) DO NOTHING
            """, pending)


def load_bounds(db, env, records, *, now=None):
    """Validate persisted clocks against the actual execution before using a risk signal."""
    now = now or datetime.now(timezone.utc)
    by_id = {r.fill_id: r for r in records}
    bounds = {}
    for fid, ticker, window, start, observed, bid, ask in db.execute("""
        SELECT fill_id,market_ticker,minutes,started,observed,bid,ask
        FROM maker_loss_bounds WHERE trading_env=?
    """, (env,)):
        rec = by_id.get(fid)
        if rec is None or rec.settlement_pnl_pc is not None:
            continue
        value = adverse_bound(rec.side, rec.fill_price, bid, ask)
        if (rec.market_ticker != ticker or value is None or window != horizon(
                datetime.fromisoformat(start), datetime.fromisoformat(observed), rec.execution_time())
                or datetime.fromisoformat(observed) > now):
            raise ValueError("Invalid one-sided fill evidence")
        bounds[fid, window] = value
    return bounds
