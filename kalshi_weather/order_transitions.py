"""Validate account transitions before a missing working order can release risk."""
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal as D
from decimal import InvalidOperation

from . import demo_cancellations
from .account_audit import keyed, number, timestamp, _local_fill_total
from .order_receipts import quantity, UncertainOrder
from .order_changes import effective


class FillSnapshotMismatch(UncertainOrder):
    """Working and historical views may straddle a fill. Neither is authoritative alone."""

    def __init__(self, order_ids, reason="Working order list and history disagree"):
        super().__init__(reason)
        self.order_ids = frozenset(order_ids)


class SettlementSnapshotMismatch(UncertainOrder):
    """A newly verified settlement occurred after the account read started."""

    def __init__(self, receipts):
        super().__init__("Settlement during account read")
        self.receipts = receipts


class WorkingSetMismatch(FillSnapshotMismatch):
    """The two exchange reads disagree on which orders are resting."""


def require(ok, reason):
    if not ok:
        raise UncertainOrder(reason)


def _earlier_partial(working, history, filled, initial):
    """A balanced, earlier quantity can justify a reread, never release risk."""
    mutable = {"fill_count_fp", "fill_count", "remaining_count_fp", "remaining_count",
               "maker_fill_cost_dollars", "taker_fill_cost_dollars",
               "maker_fees_dollars", "taker_fees_dollars", "last_update_time"}
    if ({k: v for k, v in working.items() if k not in mutable}
            != {k: v for k, v in history.items() if k not in mutable}):
        return False
    earlier = quantity(working, "fill_count")
    return earlier < filled and earlier + quantity(working, "remaining_count") == initial


def position_risk(row):
    """Reserve full face value when open risk is unknown. Never use this as a mark."""
    qty = abs(number(row.get("position_fp", row.get("position", 0)), signed=True))
    for field, scale in (("market_exposure_dollars", 1), ("market_exposure", 100)):
        if row.get(field) is not None:
            try:
                exposure = abs(number(row[field], signed=True)) / scale
            except (ValueError, InvalidOperation):
                return float(qty)
            return float(exposure or qty)
    return float(qty)


def with_archive(client, name, rows, expected):
    """Read the other tier only when an expected receipt is missing."""
    key = {"orders":"order_id", "fills":"fill_id"}[name]
    current = keyed(rows, key)
    if expected <= current.keys():
        return rows
    page = client._paginate_cursor("/historical/"+name, result_key=name, base_params={"limit":200})
    require(isinstance(page, list), "Invalid historical account page")
    older = keyed(page, key)
    require(all(current[k] == older[k] for k in current.keys() & older.keys()),
            "Account history tiers disagree")
    return list((older | current).values())


def fill_history(client, db, env, rows):
    known = keyed(db.execute("SELECT * FROM demo_fills WHERE trading_env=?", (env,)), "fill_id")
    if not known:
        return rows
    merged = with_archive(client, "fills", rows, known.keys())
    require(known.keys() <= {f["fill_id"] for f in merged}, "Missing previously recorded fill")
    return merged


def awaiting_account(db, env):
    """Capture the specific non-passive submissions that predate the first cash read."""
    return keyed(db.execute("""SELECT * FROM order_intents WHERE trading_env=?
                               AND state='SUBMITTED' AND post_only=0""", (env,)), "order_id")


def owned_orders(db, env):
    """An empty cancellation with a durable intent still requires its exchange receipt."""
    return keyed(db.execute("""SELECT * FROM order_intents WHERE trading_env=?
                               AND state IN ('SUBMITTED','RECONCILED')""", (env,)), "order_id")


def confirm_cash(db, env, waiting, before, after):
    require(number(before) == number(after), "Cash changed during order reconciliation")
    require({k:dict(v) for k,v in awaiting_account(db, env).items()} ==
            {k:dict(v) for k,v in waiting.items()}, "Submissions changed during account scan")


def finish_scan(db, env, waiting):
    """Only release the reservations checked by this scan, after persisting its fills."""
    if not waiting:
        return
    with db:
        for oid, intent in waiting.items():
            updated = db.execute("""UPDATE order_intents SET state='RECONCILED', updated_at=?
                WHERE trading_env=? AND client_order_id=? AND order_id=?
                AND state='SUBMITTED' AND post_only=0 AND updated_at=?""",
                (datetime.now(timezone.utc).isoformat(), env, intent["client_order_id"], oid, intent["updated_at"]))
            require(updated.rowcount == 1, "Submission changed before account confirmation")


def economics(row, fills, now):
    """Check reported maker/taker charges independently and bound the execution clock."""
    created = timestamp(row["created_time"]) if row.get("created_time") else None
    updated = timestamp(row["last_update_time"]) if row.get("last_update_time") else None
    if created is not None:
        require(created <= now, "Future order time")
    if updated is not None:
        require(created is not None and created <= updated <= now, "Invalid order update time")
    fees, costs = defaultdict(D), defaultdict(D)
    for f in fills:
        when = timestamp(f["created_time"])
        require(created is not None and created <= when <= (updated or now),
                "Fill outside exchange order chronology")
        kind = "taker" if f["is_taker"] else "maker"
        price = f["yes_price_dollars" if f["book_side"] == "bid" else "no_price_dollars"]
        costs[kind] += quantity(f, "count")*number(price)
        fees[kind] += number(f["fee_cost"])
    for kind in ("maker","taker"):
        cost, fee = kind+"_fill_cost_dollars", kind+"_fees_dollars"
        if cost in row:
            require(number(row[cost]) == costs[kind], "Order cost differs from fill receipts")
        if fee in row or fills or row["status"] != "resting":
            require(number(row[fee]) == fees[kind], "Order fee differs from fill receipts")


def verify(db, env, orders, working, fills, positions, settlements, *, now=None, snapshot_started=None):
    """Account-wide conservation plus identity checks for orders carrying or releasing risk."""
    now = now or datetime.now(timezone.utc)
    local = keyed(db.execute("SELECT * FROM demo_orders WHERE trading_env=?", (env,)), "order_id")
    changes = effective(db, env)
    pending = keyed(db.execute("SELECT * FROM order_intents WHERE trading_env=? AND state='PENDING'",
                               (env,)), "client_order_id")
    remote, active = keyed(orders, "order_id"), keyed(working, "order_id")
    different = active.keys() ^ {k for k, v in remote.items() if v["status"] == "resting"}
    if different:
        raise WorkingSetMismatch(different)
    paid = keyed(settlements, "ticker")
    settled_before = keyed(db.execute(
        "SELECT * FROM demo_settlements WHERE trading_env=?", (env,)), "market_ticker")
    require(settled_before.keys() <= paid.keys(), "Missing previously recorded settlement")
    for tk, prior in settled_before.items():
        p = paid[tk]
        require(prior["market_result"] == p["market_result"] and
                timestamp(prior["settled_time"]) == timestamp(p["settled_time"]) and
                number(prior["revenue_dollars"]) == number(p["revenue_dollars"]),
                "Changed settlement receipt")
    actual = keyed(positions, "ticker")
    known = keyed(db.execute("SELECT * FROM demo_fills WHERE trading_env=?", (env,)), "fill_id")
    received = keyed(fills,"fill_id")
    require(known.keys() <= received.keys(), "Missing previously recorded fill")
    for fid, prior in known.items():
        f = received[fid]
        require((prior["order_id"], prior["market_ticker"], prior["side"], prior["action"],
                 prior["is_taker"], timestamp(prior["created_time"])) ==
                (f["order_id"], f["ticker"], f["side"], f["action"], f["is_taker"], timestamp(f["created_time"]))
                and tuple(number(prior[k]) for k in ("count","yes_price","no_price","fee_dollars")) ==
                (quantity(f,"count"), number(f["yes_price_dollars"]), number(f["no_price_dollars"]),
                 number(f["fee_cost"])), "Changed fill receipt")
    by_order, net = defaultdict(list), defaultdict(D)
    counts, costs, fees = defaultdict(D), defaultdict(D), defaultdict(D)
    for f in received.values():
        oid, tk, side = f["order_id"], f["ticker"], f["book_side"]
        require(oid in remote and side in ("bid", "ask"), "Fill without order history")
        n = quantity(f, "count")
        require(n > 0 and type(f["is_taker"]) is bool and
                number(f["yes_price_dollars"]) + number(f["no_price_dollars"]) == 1,
                "Invalid fill receipt")
        if tk in paid:
            require(timestamp(f["created_time"]) <= timestamp(paid[tk]["settled_time"]) <= now,
                    "Invalid settlement chronology")
        px = number(f["yes_price_dollars" if side == "bid" else "no_price_dollars"])
        by_order[oid].append(f)
        net[tk] += n if side == "bid" else -n
        counts[tk,side] += n
        costs[tk,side] += n*px
        fees[tk] += number(f["fee_cost"])
    overlapping = {}
    for tk in net.keys() | actual.keys():
        if tk in paid:
            p = paid[tk]
            require(p["market_result"] in ("yes", "no") and
                    number(p["revenue_dollars"]) == max(0, net[tk] if p["market_result"] == "yes" else -net[tk]),
                    "Incorrect settlement payout")
            require((counts[tk,"bid"], counts[tk,"ask"], costs[tk,"bid"], costs[tk,"ask"], fees[tk]) ==
                    tuple(number(p[k]) for k in ("yes_count_fp","no_count_fp","yes_total_cost_dollars",
                                                 "no_total_cost_dollars","fee_cost")),
                    "Settlement does not cover recorded fills")
        expected = D(0) if tk in paid else net[tk]
        reported = number(actual[tk]["position_fp"], signed=True) if tk in actual else D(0)
        if (snapshot_started is not None and tk in paid and tk not in settled_before
                and timestamp(paid[tk]["settled_time"]).timestamp() >= snapshot_started):
            # Balance is fetched first. Even a zero position can be paired
            # with pre-settlement cash. Check every other invariant before
            # requesting a fresh sample, including the rest of the portfolio.
            require(reported in (D(0), net[tk]), "Position and fill history disagree")
            overlapping[tk] = dict(paid[tk])
        elif reported != expected:
            # Inventory is read before receipts. Only a delta explained exactly
            # by new receipts on this ticker can justify another complete read.
            new = [f for fid, f in received.items() if fid not in known and f["ticker"] == tk]
            delta = sum((quantity(f, "count") * (1 if f["book_side"] == "bid" else -1)
                         for f in new), D(0))
            reason = "Position and fill history disagree"
            if tk not in paid and reported + delta == expected:
                raise FillSnapshotMismatch({f["order_id"] for f in new}, reason)
            raise UncertainOrder(reason)

    owned = owned_orders(db, env)
    owners = {i["client_order_id"]:oid for oid,i in owned.items()}
    for oid,r in remote.items():
        require(owners.get(r.get("client_order_id"),oid) == oid, "Client order ID was reused")
    required = {oid for oid,o in local.items() if o["status"] == "resting" or o["fill_count"]}
    required.update(owned)
    required.update(oid for oid,o in remote.items()
                    if o.get("client_order_id") in pending or quantity(o, "fill_count"))
    partial_changes = set()
    for oid in required | active.keys() | by_order.keys():
        require(oid in remote, "Missing terminal order evidence")
        row = remote[oid]
        cid = row["client_order_id"]
        prior = local.get(oid)
        original = prior or pending.get(cid)
        require(original is not None and isinstance(cid, str) and cid.strip(), "Order has no local owner")
        tk, side = row["ticker"], row.get("book_side", row.get("side"))
        price = number(row["yes_price_dollars"])
        initial, filled, remaining = (quantity(row,k) for k in ("initial_count","fill_count","remaining_count"))
        intent = owned.get(oid) or pending.get(cid)
        if intent is not None:
            require((intent["client_order_id"],intent["market_ticker"],intent["side"],
                     number(intent["count"]),number(intent["price"]),intent["post_only"]) ==
                    (cid,tk,side,initial,number(original["price"]),original["post_only"])
                    and row.get("reduce_only",bool(intent["reduce_only"])) is bool(intent["reduce_only"])
                    and row.get("post_only",bool(intent["post_only"])) is bool(intent["post_only"])
                    and not (intent["reduce_only"] and remaining), "Order conflicts with reserved intent")
        if oid in owned:
            require(prior and row.get("created_time") and (prior["status"] == "resting" or
                    (_local_fill_total(db, env, oid, prior["fill_count"], filled, initial) and
                     number(prior["remaining_count"]) == remaining)),
                    "Terminal quantities differ from acknowledgement")
        require((tk, side, cid, initial, price) ==
                (original["market_ticker"], original["side"], original["client_order_id"],
                 number(original["count"]), changes[oid][0] if oid in changes else number(original["price"])),
                "Changed order terms")
        require(0 < price < 1 and initial > 0 and side in ("bid","ask") and (
            (row["status"] == "resting" and remaining > 0 and filled+remaining == initial)
            or (row["status"] == "canceled" and not remaining and filled < initial)
            or (row["status"] == "executed" and not remaining and filled == initial)),
            "Inconsistent terminal quantities")
        if prior:
            require(number(prior["fill_count"]) <= filled+D("2e-14") or
                    _local_fill_total(db, env, oid, prior["fill_count"], filled, initial),
                    "Reported fill count decreased")
            require(prior["status"] == "resting" or prior["status"] == row["status"],
                    "Previously terminal order changed")
        if oid in active:
            require(tk not in paid, "Changed or settled working order")
            if active[oid] != row:
                require(_earlier_partial(active[oid], row, filled, initial), "Changed or settled working order")
                partial_changes.add(oid)
        receipts = by_order[oid]
        received_qty = sum((quantity(f, "count") for f in receipts), D(0))
        if received_qty < filled:
            raise FillSnapshotMismatch({oid}, "Missing fill receipt")
        require(received_qty == filled, "Missing fill receipt")
        for f in receipts:
            px = number(f["yes_price_dollars"])
            if oid in changes:
                require(timestamp(f["created_time"]).timestamp()*1000 >= changes[oid][1],
                        "Fill predates price amendment")
            require(f["ticker"] == tk and f["book_side"] == side and
                    (px <= price if side == "bid" else px >= price)
                    and not (original["post_only"] and f["is_taker"]), "Fill conflicts with order terms")
        economics(row, receipts, now)
    if partial_changes:
        raise FillSnapshotMismatch(partial_changes)
    if overlapping:
        raise SettlementSnapshotMismatch(overlapping)


def verified_expiry_counts(verified_orders):
    """Annotate timing only after check_account has proven ownership and every fill.

    An update in the expiry millisecond does not establish who canceled it.
    Missing optional expiration data must not block reconciliation.
    """
    result = {}
    for row in verified_orders:
        if row.get("status") != "canceled" or not row.get("expiration_time"):
            continue
        try:
            expiry = timestamp(row["expiration_time"])
            updated = timestamp(row["last_update_time"])
            if (timestamp(row["created_time"]) < expiry
                    and 0 <= (updated - expiry).total_seconds() < .001
                    and quantity(row, "remaining_count") == 0):
                result[row["order_id"]] = float(quantity(row, "fill_count"))
        except (KeyError, ValueError, TypeError, OverflowError, UncertainOrder):
            continue
    return result


def check_account(client, db, env, working, fills, positions, settlements, *, snapshot_started=None):
    required = {r[0] for r in db.execute("""SELECT order_id FROM demo_orders WHERE trading_env=?
               AND (status='resting' OR fill_count>0)""", (env,))}
    required.update(f["order_id"] for f in fills)
    owned = owned_orders(db, env)
    required.update(owned)
    if env == "demo":
        required.update(demo_cancellations.expected(db))
    rows = with_archive(client, "orders", client.list_orders(status=None), required)
    # A previously reconciled empty cancellation can vanish from both history tiers.
    # Never use retained terms to release risk, resolve a submission, or replace a fill.
    prior = []
    if env == "production":
        from .cash_observations import prior_empty_cancellations
        missing = owned.keys() - {r["order_id"] for r in rows}
        if missing:
            require(missing.isdisjoint(r["order_id"] for r in [*working, *fills]),
                    "Missing active or filled order history")
            prior = prior_empty_cancellations(db, missing)
    verify(db, env, [*rows, *prior], working, fills, positions, settlements,
           snapshot_started=snapshot_started)
    # Only the current exchange responses may be observed again or confirm a new order.
    if env == "demo":
        demo_cancellations.observe(db, rows)
    return rows
