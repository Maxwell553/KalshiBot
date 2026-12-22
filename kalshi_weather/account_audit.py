"""Read-only reconciliation of the configured account against one ledger snapshot.

Requires complete history. A truncated response, activity during collection, or an
exchange history cutoff can block the audit. Never infer missing executions.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal as D

from . import demo_cancellations
from .order_receipts import UncertainOrder, quantity
from .order_changes import effective


def number(value, *, signed=False):
    n = D(str(value))
    if not n.is_finite() or (n < 0 and not signed) or abs(n)>D("1e15"):
        raise ValueError("Invalid account amount")
    return n


def _consistent_quantity(row, key):
    try:
        return quantity(row, key) == number(row[key+"_fp"])
    except (UncertainOrder, KeyError):
        return False


def _local_total(value, exchange, initial):
    # Only local SQLite REAL aggregates may have representation noise. The
    # individual fill rows and the exchange totals still have to agree exactly.
    value = number(value)
    return value == exchange or (initial == 1 and exchange == exchange.quantize(D(".01"))
                                 and abs(value-exchange) <= D("2e-14"))


def _local_fill_total(db, env, oid, value, exchange, initial):
    if _local_total(value, exchange, initial):
        return True
    # Older multi-contract orders used SQLite SUM on REALs. Accept only the
    # exact reproducible aggregate of the same receipts, never a nearby number.
    # The caller separately verifies receipt identities, terms and signed totals.
    if initial <= 1 or not 0 < exchange <= initial:
        return False
    params = (env, oid)
    source = " FROM demo_fills WHERE trading_env=? AND order_id=?"
    legacy = db.execute("SELECT SUM(COALESCE(count, 0.0))" + source, params).fetchone()[0]
    if legacy is None or number(legacy) != number(value):
        return False
    rows = db.execute("SELECT count" + source, params)
    return sum((number(r[0]) for r in rows), D(0)) == exchange


def timestamp(value):
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("Missing exchange timezone")
    return t


def keyed(rows, key):
    result = {}
    for row in rows:
        k = row[key]
        if not isinstance(k,str) or not k.strip() or k in result:
            raise ValueError(f"Invalid or duplicate {key}")
        if "subaccount_number" in row.keys() and row["subaccount_number"] != 0:
            raise ValueError("Unexpected subaccount")
        result[k] = row
    return result


def _zero_cancel_cost(row, *, exchange):
    if exchange:
        return (number(row["maker_fees_dollars"]) == number(row["taker_fees_dollars"]) == 0
                and all(number(row[k]) == 0 for k in
                        ("maker_fill_cost_dollars", "taker_fill_cost_dollars") if k in row))
    return number(row["fee_dollars"]) == 0 and row["avg_fill_price"] is None


def _empty_cancel(row, *, exchange):
    """Only internally consistent one-sided gaps can be classed as zero activity."""
    if row["status"] != "canceled" or not _zero_cancel_cost(row, exchange=exchange):
        return False
    cid = row["client_order_id"]
    if not isinstance(cid, str) or not cid.strip():
        return False
    if exchange:
        if not all(_consistent_quantity(row, k) for k in ("initial_count", "fill_count", "remaining_count")):
            return False
        if row.get("last_update_time") and timestamp(row["last_update_time"]) < timestamp(row["created_time"]):
            return False
        return (row["book_side"] in ("bid", "ask") and 0 < number(row["yes_price_dollars"]) < 1
                and number(row["initial_count_fp"]) > 0
                and number(row["fill_count_fp"]) == number(row["remaining_count_fp"]) == 0)
    return (row["side"] in ("bid", "ask") and 0 < number(row["price"]) < 1
            and number(row["count"]) > 0 and number(row["fill_count"]) == number(row["remaining_count"]) == 0)


def _possible_expiry(local, remote, price):
    """Describe an observed discrepancy only. Never authorize release of reserved cash.

    Local creation times can be truncated to seconds. A terminal update in the
    expiration second is consistent with expiry, but does not prove the cause.
    """
    try:
        created = timestamp(remote["created_time"])
        recorded = timestamp(local["created_at"])
        expiry = timestamp(remote["expiration_time"])
        updated = timestamp(remote["last_update_time"])
        return (local["status"] == "resting" and _empty_cancel(remote, exchange=True)
                and _zero_cancel_cost(local, exchange=False)
                and recorded in (created, created.replace(microsecond=0))
                and created < expiry <= updated and (updated-expiry).total_seconds() < 1
                and (local["market_ticker"], local["client_order_id"], local["side"]) ==
                    (remote["ticker"], remote["client_order_id"], remote["book_side"])
                and number(local["fill_count"]) == 0
                and number(local["count"]) == number(local["remaining_count"]) == number(remote["initial_count_fp"])
                and price == number(remote["yes_price_dollars"]))
    except (KeyError, TypeError, ValueError, ArithmeticError, OverflowError):
        return False


@dataclass(frozen=True)
class AccountEvidence:
    orders: list
    fills: list
    settlements: list
    positions: list
    resting: list
    venue: str | None = None

    @classmethod
    def fetch(cls, client):
        # A separate resting snapshot catches changes during a paginated read.
        venue = getattr(client, "base_url", None)
        evidence = cls(client.list_orders(status=None), client.get_fills(), client.get_settlements(),
                       client.get_positions(count_filter="position"), client.list_orders(status="resting"),
                       venue=venue)
        if venue != getattr(client, "base_url", None):
            raise ValueError("Account venue changed during collection")
        return evidence


def compare(conn, env, evidence):
    if env not in ("production","demo"):
        raise ValueError("Unexpected environment")
    orders = keyed(evidence.orders,"order_id")
    fills = keyed(evidence.fills,"fill_id")
    settlements = keyed(evidence.settlements,"ticker")
    resting = keyed(evidence.resting,"order_id")
    positions = keyed(evidence.positions,"ticker")
    local_orders = keyed(conn.execute("SELECT * FROM demo_orders WHERE trading_env=?",(env,)),"order_id")
    changes = effective(conn, env)
    local_fills = keyed(conn.execute("SELECT * FROM demo_fills WHERE trading_env=?",(env,)),"fill_id")
    local_settled = keyed(conn.execute("SELECT * FROM demo_settlements WHERE trading_env=?",(env,)),"market_ticker")
    errors, warnings = Counter(), Counter()
    if env == "demo" and not demo_cancellations.consistent(conn, orders):
        errors["changed_demo_cancel_history"] += 1
    partial = []
    expiry_candidates = 0
    def check(flag, label):
        if not flag:
            errors[label] += 1

    unresolved = conn.execute("""SELECT count(*) FROM order_intents i WHERE trading_env=?
        AND (state NOT IN ('SUBMITTED','RECONCILED','FAILED')
          OR (state='SUBMITTED' AND post_only=0)
          OR (state='FAILED' AND (order_id IS NOT NULL OR EXISTS (
              SELECT 1 FROM demo_orders o WHERE o.client_order_id=i.client_order_id
              AND o.trading_env=i.trading_env)))
          OR (state IN ('SUBMITTED','RECONCILED') AND NOT EXISTS (
              SELECT 1 FROM demo_orders o WHERE o.order_id=i.order_id AND o.client_order_id=i.client_order_id
              AND o.trading_env=i.trading_env AND o.market_ticker=i.market_ticker AND o.side=i.side
              AND o.price=i.price AND o.count=i.count AND o.post_only=i.post_only)))""",
        (env,)).fetchone()[0]
    if unresolved:
        errors["unresolved_intents"] += unresolved
    check({oid for oid,o in orders.items() if o["status"]=="resting"}==set(resting),"changed_resting_inventory")
    qty, fees, weighted, net = (defaultdict(D) for _ in range(4))
    counts, costs, paid = (defaultdict(D) for _ in range(3))
    for fid in set(fills)^set(local_fills):
        errors["missing_local_fill" if fid in fills else "missing_exchange_fill"] += 1
    for fid,f in fills.items():
        oid, tk, side = f["order_id"], f["ticker"], f["book_side"]
        n,p,no,fee = (number(f[k]) for k in ("count_fp","yes_price_dollars","no_price_dollars","fee_cost"))
        check(_consistent_quantity(f,"count") and n>0 and p+no==1
              and type(f["is_taker"]) is bool and side in ("bid","ask"),"invalid_fill")
        qty[oid] += n
        fees[oid] += fee
        weighted[oid] += n*p
        net[tk] += n if side=="bid" else -n
        counts[tk,side] += n
        costs[tk,side] += n*(p if side=="bid" else no)
        paid[tk] += fee
        if oid not in orders or oid not in local_orders:
            errors["orphan_fill"] += 1
        else:
            o = orders[oid]
            limit = number(o["yes_price_dollars"])
            check(tk==o["ticker"] and side==o["book_side"] and (p<=limit if side=="bid" else p>=limit)
                  and timestamp(o["created_time"])<=timestamp(f["created_time"]),"order_fill_conflict")
            check(not (local_orders[oid]["post_only"] and f["is_taker"]),"post_only_taker")
        if fid in local_fills:
            r = local_fills[fid]
            check((r["order_id"],r["market_ticker"],r["side"],r["action"],r["is_taker"])==
                  (oid,tk,f["side"],f["action"],f["is_taker"]) and
                  timestamp(r["created_time"])==timestamp(f["created_time"]) and
                  tuple(number(r[k]) for k in ("count","yes_price","no_price","fee_dollars"))==(n,p,no,fee),
                  "changed_fill")
    exchange_clients = {o["client_order_id"] for o in orders.values()}
    local_clients = {o["client_order_id"] for o in local_orders.values()}
    locally_filled = {f["order_id"] for f in local_fills.values()}
    for oid in set(orders)|set(local_orders):
        o,l = orders.get(oid),local_orders.get(oid)
        if not o or not l:
            r = o or l
            other_clients = local_clients if o else exchange_clients
            empty = (not qty[oid] and oid not in locally_filled
                     and r["client_order_id"] not in other_clients
                     and _empty_cancel(r, exchange=o is not None))
            label = "missing_local_order" if o else "missing_exchange_order"
            if empty:
                warnings[label+"_empty_cancel"] += 1
            else:
                errors[label] += 1
            continue
        status = o["status"]
        total,filled,rem,limit = (number(o[k]) for k in
                    ("initial_count_fp","fill_count_fp","remaining_count_fp","yes_price_dollars"))
        if status == "canceled" and not filled:
            check(_zero_cancel_cost(o, exchange=True) and _zero_cancel_cost(l, exchange=False),
                  "empty_cancel_cost")
            if (l["status"] == "resting" and oid not in resting and oid not in locally_filled
                    and not qty[oid] and _possible_expiry(l, o, changes[oid][0] if oid in changes else number(l["price"]))):
                expiry_candidates += 1
        check(total>0 and 0<limit<1 and filled<=total and o["book_side"] in ("ask","bid") and
              ((status=="resting" and rem>0 and rem+filled==total)
               or (status=="canceled" and rem==0 and filled<total)
               or (status=="executed" and rem==0 and filled==total)), "invalid_exchange_order")
        check((l["market_ticker"],l["client_order_id"],l["side"])==
              (o["ticker"],o["client_order_id"],o["book_side"]) and
              (number(l["count"]),changes[oid][0] if oid in changes else number(l["price"])) == (total,limit) and
              _local_fill_total(conn, env, oid, l["fill_count"], filled, total) and
              _local_total(l["remaining_count"],rem,total),
              "order_terms")
        for page in (o,resting[oid]) if oid in resting else (o,):
            check(all(_consistent_quantity(page,k) for k in ("initial_count","fill_count","remaining_count")),
                  "inconsistent_order_quantity")
        if oid in resting:
            check(all(resting[oid][k]==o[k] for k in ("status","client_order_id","ticker","book_side",
                  "remaining_count_fp","initial_count_fp","fill_count_fp","yes_price_dollars")),"changed_resting_order")
        check(qty[oid]==filled and fees[oid]==number(l["fee_dollars"])==
              number(o["maker_fees_dollars"])+number(o["taker_fees_dollars"]),"order_totals")
        if filled>0:
            check(l["avg_fill_price"] is not None and
                  abs(number(l["avg_fill_price"])*filled-weighted[oid])<=filled*D(".000005"),"average_price")
        if l["status"]=="executed" and status=="canceled" and 0<filled<total and not rem:
            partial.append(oid)
            errors["partial_cancellation_marked_executed"] += 1
        else:
            check(l["status"]==status,"order_status")

    for tk in set(settlements)^set(local_settled):
        errors["settlement_inventory"] += 1
    for tk,s in settlements.items():
        yes,no,y_cost,n_cost,fee,rev = (number(s[k]) for k in ("yes_count_fp","no_count_fp",
                 "yes_total_cost_dollars","no_total_cost_dollars","fee_cost","revenue_dollars"))
        if tk in local_settled:
            r = local_settled[tk]
            check(tuple(number(r[k]) for k in ("yes_count","no_count","yes_total_cost_dollars",
                  "no_total_cost_dollars","fee_cost_dollars","revenue_dollars"))==(yes,no,y_cost,n_cost,fee,rev)
                  and r["market_result"]==s["market_result"] and timestamp(r["settled_time"])==timestamp(s["settled_time"])
                  and abs(number(r["net_pnl_dollars"],signed=True)-(rev+min(yes,no)-y_cost-n_cost-fee))<=D(".00005"),
                  "settlement_terms")
        check(net.pop(tk,D(0))==yes-no,"settled_inventory")
        check((counts[tk,"bid"],counts[tk,"ask"],costs[tk,"bid"],costs[tk,"ask"],paid[tk])==
              (yes,no,y_cost,n_cost,fee),"settled_fill_totals")
    actual = {tk:number(p["position_fp"],signed=True) for tk,p in positions.items()}
    for tk in set(actual)|set(net):
        check(actual.get(tk,0)==net.get(tk,0),"position_inventory")
    return dict(matched=not errors,environment=env,exchange_orders=len(orders),local_orders=len(local_orders),
                exchange_fills=len(fills),local_fills=len(local_fills),settlements=len(settlements),
                resting=len(resting),positions=len(positions),errors=dict(errors),warnings=dict(warnings),
                possible_unreconciled_zero_fill_expirations=expiry_candidates),tuple(partial)
