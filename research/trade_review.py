"""Read-only round trips and exit diagnostics. Never imported by the trader."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import sqlite3
import tempfile
import time

from kalshi_weather.maker_feedback import adverse_bound, horizon, opening_fills

D = Decimal
ZERO = D(0)


def instant(value: str) -> datetime:
    ts = datetime.fromisoformat(value)
    if ts.tzinfo is None:
        raise ValueError("Timezone required")
    return ts.astimezone(timezone.utc)


def number(value) -> D:
    n = D(str(value))
    if not n.is_finite():
        raise ValueError("Non-finite amount")
    return n


@dataclass(frozen=True)
class Leg:
    at: datetime
    amount: D  # signed YES contracts
    price: D
    fee: D
    station: str
    kind: str
    mark5: D | None
    mark30: D | None
    one_sided: tuple[tuple[datetime, int, D], ...] = ()


@dataclass
class Trade:
    ticker: str
    entries: list[Leg] = field(default_factory=list)
    exits: list[Leg] = field(default_factory=list)
    quantity: D = ZERO
    cash: D = ZERO
    settled: datetime | None = None
    basis: D = ZERO

    @property
    def realized(self):
        # Cash tracks signed YES flows. For a short, each open NO
        # contract also ties up one dollar against the sale proceeds.
        return self.cash + min(self.quantity, ZERO) + self.basis

    @property
    def closed(self):
        return self.quantity == 0

    @property
    def end(self):
        return self.settled or (self.exits[-1].at if self.closed else None)

    @property
    def risk(self):
        return sum(abs(x.amount) * (x.price if x.amount > 0 else 1 - x.price)
                   for x in self.entries)

    def apply(self, leg):
        opening = self.quantity * leg.amount >= 0
        if opening != (leg.kind == "entry") or (not opening and abs(leg.amount) > abs(self.quantity)):
            raise ValueError("Inconsistent inventory or reversal")
        if opening:
            self.basis += abs(leg.amount) * (leg.price if leg.amount > 0 else 1 - leg.price) + leg.fee
        else:
            # Use the weighted cost immediately before this exit. A later
            # top-up must never change realized profit on a previous sale.
            self.basis *= (self.quantity + leg.amount) / self.quantity
        (self.entries if opening else self.exits).append(leg)
        self.quantity += leg.amount
        self.cash -= leg.amount * leg.price + leg.fee


# Use left joins so missing rows cannot silently remove a loss. Avoid scanning
# the decision history or loading raw venue payloads on every refresh.
FILLS = """
SELECT f.fill_id, f.order_id, f.market_ticker, f.created_time, f.count, f.is_taker,
       f.yes_price, f.no_price, f.fee_dollars, f.side, f.action,
       i.side AS direction, i.price, i.count AS size, i.created_at, i.reduce_only,
       i.intent_key, i.state, o.side AS order_side, o.price AS limit_px, o.count AS order_size,
       m.station_icao, m.side AS mark_side, m.contracts, m.fill_price, m.fill_ts,
       m.markout_5m, m.markout_5m_started_at, m.markout_5m_observed_at, m.markout_30m
FROM demo_fills f
LEFT JOIN order_intents i USING(trading_env, market_ticker, order_id)
LEFT JOIN demo_orders o USING(trading_env, market_ticker, order_id, client_order_id)
LEFT JOIN live_fill_markouts m USING(trading_env, market_ticker, fill_id)
WHERE f.trading_env=?
"""


def marks(row, at, now):
    """Use the existing signed mid moves only if linked to this execution."""
    try:
        if (row["mark_side"] != row["direction"] or row["contracts"] != row["count"]
                or row["fill_price"] != row["yes_price"] or instant(row["fill_ts"]) != at):
            return None, None
        short = long = None
        if row["markout_5m"] is not None:
            start = instant(row["markout_5m_started_at"])
            end = instant(row["markout_5m_observed_at"])
            if start <= end <= now and 300 <= (start - at).total_seconds() <= (end - at).total_seconds() <= 600:
                short = number(row["markout_5m"])
        if row["markout_30m"] is not None and (now - at).total_seconds() >= 1800:
            long = number(row["markout_30m"])
        sign = 1 if row["direction"] == "bid" else -1
        return tuple(v if v is not None and 0 < number(row["yes_price"]) + sign * v < 1 else None
                     for v in (short, long))
    except (TypeError, ValueError, InvalidOperation):
        return None, None


def one_sided_quotes(row, at, now, books):
    """Validate adverse quotes against a verified opening fill, independently of midpoints."""
    for quote in books:
        try:
            started = instant(quote["started"])
            received = instant(quote["observed"])
            minutes = horizon(started, received, at)
            if (received > now or minutes is None or minutes != quote["minutes"]
                    or quote["market_ticker"] != row["market_ticker"]):
                continue
            move = adverse_bound(row["direction"], row["yes_price"], quote["bid"], quote["ask"])
            if move is not None:
                yield received, minutes, number(move)
        except (TypeError, ValueError, OverflowError, InvalidOperation):
            continue


def reconstruct(ticker, rows, entries, settlement, now, books):
    trades = []
    seen = set()
    filled = defaultdict(Decimal)
    previous = None
    for at, r in sorted(((instant(r["created_time"]), r) for r in rows), key=lambda item: item[0]):
        qty, price, fee = map(number, (r["count"], r["yes_price"], r["fee_dollars"]))
        side = r["direction"]
        bid = side == "bid"
        filled[r["order_id"]] += qty
        if (not ticker or not r["fill_id"] or r["fill_id"] in seen or not r["order_id"]
                or r["state"] not in ("SUBMITTED", "RECONCILED")
                or side not in ("bid", "ask") or side != r["order_side"]
                or r["size"] != r["order_size"] or r["price"] != r["limit_px"]
                or not 0 < qty <= filled[r["order_id"]] <= number(r["size"])
                or not 0 < number(r["price"]) < 1 or r["reduce_only"] not in (0, 1)
                or not 0 < price < 1 or number(r["no_price"]) + price != 1 or fee < 0
                or (r["side"], r["action"]) != (("yes", "buy") if bid else ("no", "sell"))
                or (price - number(r["price"])) * (1 if bid else -1) > 0
                or instant(r["created_at"]) > at or at > now or r["is_taker"] not in (0, 1)
                or (previous and previous.at == at and (previous.amount > 0) != bid)):
            raise ValueError("Incomplete or contradictory execution")
        seen.add(r["fill_id"])
        if r["reduce_only"]:
            kind = "reduce"
        elif (r["intent_key"] or "").endswith("-passivetp"):
            kind = "passive"
        elif r["fill_id"] in entries or r["is_taker"]:
            kind = "entry"
        else:
            raise ValueError("Unverified maker entry")
        quotes = ()
        if kind == "entry" and not r["is_taker"]:
            quotes = tuple(one_sided_quotes(r, at, now, books.get(r["fill_id"], ())))
        previous = Leg(at, qty if bid else -qty, price, fee, r["station_icao"] or "?",
                       kind, *marks(r, at, now), quotes)
        if not trades or trades[-1].closed:
            trades.append(Trade(ticker))
        trades[-1].apply(previous)
    if settlement:
        result, stamp, net = settlement
        when = instant(stamp)
        if result not in ("yes", "no") or not previous.at <= when <= now:
            raise ValueError("Unknown or mistimed settlement")
        final = trades[-1]
        if not final.closed:
            final.cash += final.quantity * (result == "yes")
            final.quantity = final.basis = ZERO
            final.settled = when
        if abs(sum(t.cash for t in trades) - number(net)) > D("0.00005"):
            raise ValueError("Settlement disagrees with fills")
    return trades


def snapshot(path, env, now=None):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        entries = opening_fills(db, env)
        books = defaultdict(list)
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='maker_loss_bounds'").fetchone():
            for quote in db.execute("SELECT * FROM maker_loss_bounds WHERE trading_env=?", (env,)):
                books[quote["fill_id"]].append(quote)
        groups = defaultdict(list)
        for row in db.execute(FILLS, (env,)):
            groups[row["market_ticker"]].append(row)
        paid = {ticker: (result, stamp, net) for ticker, result, stamp, net in db.execute(
            """SELECT market_ticker, market_result, settled_time, net_pnl_dollars
               FROM demo_settlements WHERE trading_env=?""", (env,))}
    now = now or datetime.now(timezone.utc)
    excluded = len(paid.keys() - groups.keys())
    trades = []
    for ticker, rows in groups.items():
        try:
            trades.extend(reconstruct(ticker, rows, entries, paid.get(ticker), now, books))
        except (TypeError, ValueError, InvalidOperation):
            excluded += 1
    return sorted(trades, key=lambda t: t.entries[0].at), excluded


def movement(legs, horizon):
    """Dollar change in value relative to executions. Require complete coverage."""
    if not legs or any(getattr(x, horizon) is None for x in legs):
        return None
    return sum(abs(x.amount) * getattr(x, horizon) for x in legs)


def cash(value):
    return "—" if value is None else f"{value:+.2f}"


def summary(trades):
    closed = [t.cash for t in trades if t.closed]
    net = sum(closed, ZERO)
    wins = sum(p > 0 for p in closed)
    losses = sum(p < 0 for p in closed)
    return (f"{len(closed)} closed ({wins} wins, {losses} losses, {len(closed)-wins-losses} flat), "
            f"{len(trades)-len(closed)} open. Net {cash(net)}. "
            f"Excluding largest winner {cash(net-max([ZERO, *closed]))}.")


def attribution(trades, excluded):
    """Use the full ledger to explain cash without inventing a current mark."""
    if excluded:
        return "Cash attribution unavailable until every market can be reconstructed."
    active = [t for t in trades if not t.closed]
    closed = sum((t.cash for t in trades if t.closed), ZERO)
    partial = sum((t.realized for t in active), ZERO)
    remaining = sum((t.basis for t in active), ZERO)
    lines = [
        f"Closed net {cash(closed)} · Partial exits on open trades {cash(partial)} · "
        f"Remaining cost {remaining:.2f} · Trading cash change {cash(closed + partial - remaining)}",
        "",
        "All trades since inception. Weighted average cost includes entry fees. "
        "Partial exits include exit fees. Add the current inventory value to trading cash change "
        "to estimate P&L at the same instant. Transfers are excluded.",
    ]
    partials = [t for t in active if t.exits]
    if partials:
        lines.extend(["", "| Market | Partial net | Remaining cost |", "|---|---:|---:|"])
        for t in sorted(partials, key=lambda t: t.realized):
            lines.append(f"| {t.ticker} | {cash(t.realized)} | {t.basis:.2f} |")
    return "\n".join(lines)


def report(trades, excluded, since, now, env):
    current = [t for t in trades if t.entries[0].at >= since]
    prior = [t for t in trades if t.entries[0].at < since and (not t.closed or t.end >= since)]
    lines = [
        f"# Trade review · {env}",
        f"Updated {now.isoformat(timespec='seconds')} · Entries since {since.isoformat()}",
        f"**{excluded} markets excluded** for missing or inconsistent evidence.",
        "## New trades", summary(current),
        "## Carried positions", summary(prior),
        "Closed results include all fees and the entire trade from first fill. "
        "Open trades contribute no profit or loss here. All amounts are USD.",
        "## Lifetime cash attribution", attribution(trades, excluded),
        "## Passive exits",
        "Each row compares the actual sale or cover to the later midpoint for the same quantity. "
        "Positive favors exiting. Negative favors holding. This ignores queue, liquidity, fees "
        "on a later exit and capital freed. It cannot establish an executable alternative.",
    ]
    lines = ["\n\n".join(lines), "",
        "| Group | Window | Complete trades | Exit better | Hold better | Difference | Without biggest move |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in (("Winning", [t for t in current if t.closed and t.cash > 0]),
                        ("Losing", [t for t in current if t.closed and t.cash < 0]),
                        ("All including carried and partial", prior + current)):
        baskets = [[leg for leg in t.exits if leg.kind == "passive" and leg.at >= since] for t in group]
        baskets = [legs for legs in baskets if legs]
        for h, window in (("mark5", "5–10m"), ("mark30", "30–45m")):
            moves = [v for legs in baskets if (v := movement(legs, h)) is not None]
            total = sum(moves) if moves else None
            robust = total - max(moves, key=abs) if len(moves) > 1 else None
            lines.append(f"| {name} | {window} | {len(moves)}/{len(baskets)} | "
                         f"{sum(v>0 for v in moves)} | {sum(v<0 for v in moves)} | "
                         f"{cash(total)} | {cash(robust)} |")
    quotes = [(received, period, t.ticker, leg, delta) for t in prior + current
              for leg in t.entries for received, period, delta in leg.one_sided]
    if quotes:
        lines += [
            "\n## One-sided books after maker entries\n",
            "A missing bid leaves only the ask to value a long. A missing ask leaves only the bid "
            "to value a short. Each row shows the adverse move at that quote for the original fill "
            "quantity, before fees. These estimates are separate from midpoint moves and realized "
            "results. They do not imply an executable exit. Windows can overlap across fills.\n",
            "| Received UTC | Market | Fill UTC | Missing | Window | Qty | Move at quote ($) |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for received, period, ticker, leg, delta in sorted(quotes, key=lambda item: item[0], reverse=True):
            missing = "bid" if leg.amount > 0 else "ask"
            lines.append(f"| {received:%m-%d %H:%M:%S} | {ticker} | {leg.at:%m-%d %H:%M:%S} | "
                         f"{missing} | {period}m | {abs(leg.amount):f} | {cash(abs(leg.amount)*delta)} |")
    lines += [
        "\n## Trade details\n",
        "Times are UTC. Prices use YES cents. Entry and exit moves are signed dollar changes "
        "at 5–10 and 30–45 minutes, weighted by executed quantity. Missing windows stay blank. "
        "Rows include every leg, including fills before the cutoff for carried positions. "
        "Exposure sums entry costs before any sales, including top-ups.\n",
        "| First fill | Station | Market | Side | Entry qty | Avg ¢ | Exposure | Entry moves | "
        "Close | Exit moves | Minutes | Remaining YES | Net |",
        "|---|---|---|---|---:|---:|---:|---|---|---|---:|---:|---:|",
    ]
    for t in reversed(prior + current):
        first = t.entries[0]
        size = sum(abs(x.amount) for x in t.entries)
        avg = sum(abs(x.amount) * x.price for x in t.entries) * 100 / size
        side = "buy" if first.amount > 0 else "sell"
        duration = f"{(t.end-first.at).total_seconds()/60:.1f}" if t.closed else "—"
        kinds = sorted({x.kind for x in t.exits})
        if t.settled:
            kinds.append("settled")
        if not t.closed:
            kinds.append("open")
        entry, exit_move = [" / ".join(cash(movement(legs, h)) for h in ("mark5", "mark30"))
                            for legs in (t.entries, t.exits)]
        label = "carried " if first.at < since else ""
        lines.append(f"| {label}{first.at:%m-%d %H:%M:%S} | {first.station} | {t.ticker} | {side} | "
                     f"{size:f} | {avg:.2f} | {t.risk:.2f} | {entry} | {', '.join(kinds)} | {exit_move} | "
                     f"{duration} | {t.quantity:f} | {cash(t.cash if t.closed else None)} |")
    return "\n".join(lines) + "\n"


def publish(target, content):
    """Replace only our own private report, including on interrupted writes."""
    if target.is_symlink() or target.suffix != ".md":
        raise ValueError("Expected a Markdown report")
    if target.exists():
        with target.open("rb") as src:
            if not src.readline(100).startswith(b"# Trade review "):
                raise ValueError("Refusing to replace an unrelated file")
    f = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            f.write(content)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--env", default="demo", choices=["demo", "production"])
    parser.add_argument("--since", type=instant, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", type=int, metavar="SECONDS")
    args = parser.parse_args()
    if args.watch is not None and args.watch < 30:
        parser.error("Minimum refresh interval is 30 seconds")
    if args.db.resolve() == args.output.resolve():
        parser.error("Output must differ from input")
    while True:
        try:
            trades, excluded = snapshot(args.db, args.env)
            text = report(trades, excluded, args.since, datetime.now(timezone.utc), args.env)
            publish(args.output, text)
        except sqlite3.OperationalError:
            if not args.watch or not args.db.is_file():
                raise
            print("Ledger unavailable, retaining the previous timestamped report", flush=True)
        if not args.watch:
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
