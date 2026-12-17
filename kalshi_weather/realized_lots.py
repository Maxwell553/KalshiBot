"""UTC realization of FIFO exits and lifetime binary settlement receipts."""
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from decimal import Decimal as D
import json


def utc(value):
    if not isinstance(value, str):
        raise ValueError("Missing execution or settlement clock")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Execution or settlement clock requires a time zone")
    return stamp.astimezone(timezone.utc)


def amount(value):
    if value is None or not D(str(value)).is_finite():
        raise ValueError("Missing or invalid ledger amount")
    return D(str(value))


def direction(row):
    # The V2 legacy sell/no combination can describe an ask. Use the explicit
    # order book direction when available, before interpreting legacy fields.
    raw = json.loads(row["raw_json"] or "{}")
    if "book_side" in raw:
        if raw["book_side"] not in ("bid", "ask"):
            raise ValueError("Unrecognized execution direction")
        return raw["book_side"]
    side, action = (str(row[k] or "").lower().strip() for k in ("side","action"))
    if side in ("bid","ask"):
        return side
    if side in ("yes","no","") and action in ("buy","sell"):
        return "bid" if (side != "no") == (action == "buy") else "ask"
    if side in ("buy","sell"):
        return "bid" if side == "buy" else "ask"
    raise ValueError("Unrecognized execution direction")


@dataclass(frozen=True)
class Lot:
    ticker: str
    fill_id: str
    stamp: datetime
    side: str
    qty: D
    price: D  # cost of the acquired outcome, before fees
    fee: D

    @property
    def cost(self):
        return self.qty*self.price + self.fee

    def take(self, qty):
        if qty == self.qty:
            return self, None
        fee = self.fee*qty/self.qty
        return replace(self, qty=qty, fee=fee), replace(self, qty=self.qty-qty, fee=self.fee-fee)


def match(db, env, day):
    """Return all closed pairs and remaining positions through the given UTC day."""
    pending = defaultdict(deque)
    pairs, trades = [], []
    for row in db.execute("""SELECT fill_id, market_ticker, created_time, side, action, count,
                      yes_price, no_price, fee_dollars, raw_json FROM demo_fills WHERE trading_env=?""", (env,)):
        at = utc(row["created_time"])
        if at.date() > day:
            continue
        side = direction(row)
        yes = amount(row["yes_price"]) if row["yes_price"] is not None else 1-amount(row["no_price"])
        qty, fee = amount(row["count"]), amount(row["fee_dollars"])
        if not row["market_ticker"] or not row["fill_id"] or not 0 <= yes <= 1 or qty <= 0 or fee < 0:
            raise ValueError("Invalid execution economics")
        trades.append(Lot(row["market_ticker"], row["fill_id"], at, side,
                          qty, yes if side == "bid" else 1-yes, fee))
    for lot in sorted(trades, key=lambda x: (x.stamp, x.fill_id)):
        queue = pending[lot.ticker]
        while lot and queue and queue[0].side != lot.side:
            oldest = queue.popleft()
            qty = min(oldest.qty, lot.qty)
            entry, leftover = oldest.take(qty)
            exit_lot, lot = lot.take(qty)
            pairs.append((entry, exit_lot, qty-entry.cost-exit_lot.cost))
            if leftover:
                queue.appendleft(leftover)
        if lot:
            queue.append(lot)
    return pairs, [lot for queue in pending.values() for lot in queue]


def closed_today(db, env, day, excluded):
    day = date.fromisoformat(day)
    pairs, _ = match(db, env, day)
    return sum((net for _, exit_lot, net in pairs
                if exit_lot.stamp.date() == day and exit_lot.ticker not in excluded), D(0))


def daily(db, env, day):
    """A market receipt covers its entire history, including earlier exits.

    Recognize a paired gain/loss when it closes. On the settlement day leave
    same-day exits in the receipt and remove only earlier days' realizations.
    """
    day = date.fromisoformat(day)
    receipts = {}
    for row in db.execute("""SELECT market_ticker, settled_time, net_pnl_dollars
                             FROM demo_settlements WHERE trading_env=?""", (env,)):
        if utc(row["settled_time"]).date() == day:
            tk = row["market_ticker"]
            if not tk or tk in receipts:
                raise ValueError("Missing or duplicate settlement identity")
            receipts[tk] = amount(row["net_pnl_dollars"])
    pairs, _ = match(db, env, day)
    prior = exits = D(0)
    for _, close, net in pairs:
        if close.ticker in receipts:
            if close.stamp.date() < day:
                prior += net
        elif close.stamp.date() == day:
            exits += net
    return sum(receipts.values(), D(0)) - prior, exits, prior
