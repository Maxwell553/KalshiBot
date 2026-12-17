"""Reconstruct pilot risk and scalable cash requirements from verified private orders.

A profitable payout cannot retrospectively fund the order that earned it.
Each request uses its entire limit liability from local intent until confirmed
cancellation or expiry. Filled contracts stay reserved through settlement.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal as D

from .account_audit import number
from .pilot100.policy import LIMITS, entry_block
from .shadow_orders import ARRIVAL_DELAY, instant, require
from .strategy import get_station_region


@dataclass(frozen=True)
class Reservation:
    order_id: str
    ticker: str
    station: str
    side: str
    price: str
    initial: str
    filled: str
    status: str
    intent: str
    created: str
    expires: str
    released: str
    fees: str
    fee_budget: str = "0"
    committed_at: str | None = None
    planned_contracts: str | None = None
    cancellation_update: str | None = None
    cancellation_received: str | None = None


def reservations(orders, intents, commitments, candidates, observed, fills, cancellations=None):
    """Called only for reconciled tickets. Never deduct a future cancellation early."""
    latest_fill = {}
    for fill in fills.values():
        oid = fill["order_id"]
        at = instant(fill["created_time"])
        latest_fill[oid] = max(latest_fill.get(oid, at), at)
    rows = []
    for oid, order in sorted(orders.items()):
        cid = order["client_order_id"]
        q, committed = commitments[candidates[cid]]
        created = instant(order["created_time"])
        expires = instant(q["expires"])
        release = expires
        update = None
        received = None
        if order["status"] == "canceled":
            # Without a reliable update clock we know it was gone only at
            # the time of the review or its original expiration, whichever came first.
            release = min(expires, observed)
            if order.get("last_update_time") is not None:
                update = instant(order["last_update_time"])
                require(latest_fill.get(oid, created) <= update <= observed,
                        "Cancellation clock inconsistent with execution")
                release = min(release, update)
            if cancellations is not None:
                received = cancellations[oid]
                require(latest_fill.get(oid, created) <= received <= observed,
                        "Cancellation received before last fill or after review")
        rows.append(Reservation(
            oid, order["ticker"], q["station_icao"], order["book_side"],
            str(number(order["yes_price_dollars"])), str(number(order["initial_count_fp"])),
            str(number(order["fill_count_fp"])), order["status"], intents[oid],
            created.isoformat(), expires.isoformat(), release.isoformat(),
            str(number(order["maker_fees_dollars"])+number(order["taker_fees_dollars"])),
            str(number(q.get("fee_dollars", 0))), committed.isoformat(), str(number(q["contracts"])),
            update.isoformat() if update is not None else None,
            received.isoformat() if received is not None else None))
    return tuple(rows)


def order_coverage(rows, expected):
    """Compare verified, unique private tickets with the entire frozen decision set.

    ExecutionProof already checks that every client ID names one commitment
    and occurs once. A smaller private sample still informs actual risk and
    cash, but cannot establish capacity for a strategy it did not execute.
    """
    missing = expected - len(rows)
    late = resized = early = unknown = resting = empty = 0
    for row in rows:
        late += instant(row.created) > instant(row.committed_at) + ARRIVAL_DELAY
        resized += number(row.initial) != number(row.planned_contracts)
        resting += row.status == "resting"
        if row.status == "canceled":
            empty += number(row.filled) == 0
            if row.cancellation_update is None:
                unknown += 1
            elif instant(row.cancellation_update) < instant(row.expires):
                early += 1
    return dict(committed=expected, submitted=len(rows), missing=missing, late=late, resized=resized,
                early_cancellations=early, unknown_cancellation_times=unknown, resting=resting,
                zero_fill_cancellations=empty,
                complete=expected > 0 and not any((missing, late, resized, early, unknown, resting)))


def funding(rows, receipts, proposed):
    """Lower bound on required starting cash under full limit reservations.

    Use the greater of the committed fee allowance and the reconciled charge
    as a conservative debit. Keep both legs of a paired market reserved until
    its one net settlement. Never use a same-instant credit to fund a debit.
    """
    capital = number(proposed)
    require(capital > 0, "Invalid starting cash")
    debits, credits, held = defaultdict(D), defaultdict(D), defaultdict(D)
    latest = {}
    for row in rows:
        at, created = instant(row.intent), instant(row.created)
        initial, filled, px = map(number, (row.initial, row.filled, row.price))
        require(at <= created and initial > 0 and filled <= initial and 0 < px < 1
                and row.side in ("ask", "bid"), "Invalid private funding terms")
        unit = 1 - px if row.side == "ask" else px
        fee = max(number(row.fees), number(row.fee_budget))
        debits[at] += initial * unit + fee
        if row.status == "canceled":
            released = instant(row.cancellation_received or row.released)
            require(released >= created, "Premature cancellation credit")
            credits[released] += (initial - filled) * unit + (D(0) if filled else fee)
        if filled:
            held[row.ticker] += filled * unit + fee
            latest[row.ticker] = max(created, latest.get(row.ticker, created))

    net_total = D(0)
    for stamp, ticker, net, _ in receipts:
        at, value = instant(stamp), number(net, signed=True)
        cost = held.pop(ticker, D(0))
        require(cost > 0 and at >= latest[ticker] and cost + value >= 0,
                "Invalid or duplicate funding receipt")
        credits[at] += cost + value
        net_total += value

    used = peak = D(0)
    for at in sorted(debits.keys() | credits.keys()):
        used += debits[at]
        peak = max(peak, used)
        used -= credits[at]
    outstanding = used + net_total
    require(outstanding >= 0, "Unbalanced private funding")
    return dict(required_starting_cash=float(peak), minimum_unreserved_dollars=float(capital - peak),
                outstanding_dollars=float(outstanding), fully_funded=peak <= capital)


def review(rows, receipts, freeze, observed, limits):
    """Check historical order decisions and the remaining capacity at the snapshot."""
    cutoff = instant(observed)
    first = date.fromisoformat(freeze)
    timeline = defaultdict(list)
    violations = Counter()
    first_violation = None
    working = 0

    def flag(reason, at):
        nonlocal first_violation
        violations[reason] += 1
        if first_violation is None or at < first_violation:
            first_violation = at

    filled_risk = {}
    for row in rows:
        at, created, expires, release = map(instant, (row.intent,row.created,row.expires,row.released))
        initial, filled, px = map(number, (row.initial,row.filled,row.price))
        require(first < at.date() and at <= created <= cutoff and created < expires
                and created <= release <= expires and 0 <= filled <= initial and initial > 0
                and ((row.status == "executed" and filled == initial)
                     or (row.status == "resting" and filled < initial)
                     or (row.status == "canceled" and filled < initial and release <= cutoff)),
                "Invalid private order window")
        if (initial != 1 or row.side != "ask" or not row.ticker.startswith(("KXHIGH","KXLOWT"))
                or not D(".05") <= px <= D(".25") or px != px.quantize(D(".01"))
                or number(row.fees) or number(row.fee_budget) or not row.station
                or expires-created>timedelta(seconds=LIMITS.ttl_seconds)):
            flag("outside_pilot", at)
        unit = 1-px if row.side == "ask" else px
        cost = unit*initial + max(number(row.fees), number(row.fee_budget))
        timeline[at].append(("enter",row,cost))
        filled_risk[row.order_id] = filled*unit
        if row.status == "canceled":
            if row.cancellation_received is not None:
                release = instant(row.cancellation_received)
                require(created <= release <= cutoff, "Invalid cancellation receipt time")
            timeline[release].append(("return",row,(initial-filled)*unit))
        elif row.status == "resting":
            working += 1
            require(expires>cutoff, "Expired order still resting")
    for stamp,ticker,net,fee in receipts:
        at = instant(stamp)
        require(at<=cutoff and not number(fee), "Late or fee-bearing pilot receipt")
        timeline[at].append(("settle",ticker,number(net,signed=True)))

    capital = D(LIMITS.bankroll)
    equity = minimum = capital
    peak = largest_region = peak_budget = D(0)
    max_hourly = 0
    recent = deque()
    active, settled = {}, set()
    by_ticker = defaultdict(set)
    regions, losses = defaultdict(D), defaultdict(D)
    open_risk = D(0)
    open_cap = D(str(limits.max_open_exposure_dollars))
    daily_cap = D(str(limits.max_daily_loss_dollars))
    market_cap = D(str(limits.max_single_market_exposure_dollars))
    reserve = D(str(limits.min_cash_reserve_dollars))
    for at, events in sorted(timeline.items()):
        # An equal-time release has no demonstrated priority over a new order.
        while recent and recent[0] <= at-timedelta(hours=1):
            recent.popleft()
        for kind, row, value in events:
            if kind != "enter":
                continue
            region = get_station_region(row.station)
            tk = row.ticker
            reason = entry_block(cost=value, settled_equity=equity, open_risk=open_risk,
                region_risk=regions[region], gross_daily_losses=losses[at.date()],
                hourly_orders=len(recent), existing=bool(by_ticker[tk]) or tk in settled)
            if reason:
                flag(reason,at)
            if value>market_cap or open_risk+value>open_cap:
                flag("configured_exposure",at)
            if open_risk+value+losses[at.date()]>daily_cap:
                flag("configured_daily_budget",at)
            if equity-open_risk-value<reserve:
                flag("cash_reserve",at)
            if len(recent)>=limits.max_orders_per_hour:
                flag("configured_hourly_limit",at)
            require(row.order_id not in active,"Duplicate reservation")
            active[row.order_id] = (region,value)
            by_ticker[tk].add(row.order_id)
            recent.append(at)
            regions[region] += value
            open_risk += value
            peak = max(peak,open_risk)
            largest_region = max(largest_region,regions[region])
            peak_budget = max(peak_budget,open_risk+losses[at.date()])
            minimum = min(minimum,equity-open_risk)
            max_hourly = max(max_hourly,len(recent))
        for kind,row,value in events:
            if kind != "return":
                continue
            region, amount = active[row.order_id]
            require(value <= amount, "Invalid cancellation release")
            open_risk -= value
            regions[region] -= value
            if amount == value:
                del active[row.order_id]
                by_ticker[row.ticker].remove(row.order_id)
            else:
                active[row.order_id] = (region,amount-value)
        for kind,tk,value in events:
            if kind != "settle":
                continue
            require(tk not in settled and by_ticker[tk], "Missing private reservation for settlement")
            settled.add(tk)
            released = D(0)
            # A settlement may be observed before the unfilled remainder's
            # cancellation. The payout releases only the filled collateral.
            for oid in tuple(by_ticker[tk]):
                region, held = active[oid]
                amount = filled_risk[oid]
                require(amount <= held, "Invalid filled collateral")
                if held == amount:
                    del active[oid]
                    by_ticker[tk].remove(oid)
                else:
                    active[oid] = (region, held-amount)
                regions[region] -= amount
                open_risk -= amount
                released += amount
            require(released > 0 and value >= -released,"Settlement exceeds reserved cost")
            equity += value
            losses[at.date()] += max(D(0),-value)
        minimum = min(minimum,equity-open_risk)
        peak_budget = max(peak_budget,open_risk+losses[at.date()])

    require(open_risk == sum(regions.values()) == sum(v for _,v in active.values()),
            "Unbalanced private exposure")
    remaining = min(open_cap-open_risk,daily_cap-losses[cutoff.date()]-open_risk,
                    equity-open_risk-reserve)
    # The least expensive permitted order sells YES at 25 cents. Distinguish
    # temporary exhaustion from a breach when all previous orders fit.
    while recent and recent[0] <= cutoff-timedelta(hours=1):
        recent.popleft()
    available = min(market_cap, remaining) >= D(".75") and len(recent) < limits.max_orders_per_hour
    return dict(orders=len(rows),working_orders=working,peak_open_dollars=float(peak),
                room_for_minimum_order=available,recent_orders=len(recent),
                peak_region_dollars=float(largest_region),peak_hourly_orders=max_hourly,
                peak_daily_budget_used_dollars=float(peak_budget),minimum_unreserved_dollars=float(minimum),
                open_dollars=float(open_risk),remaining_risk_budget_dollars=float(remaining),
                first_breach_utc=first_violation.isoformat() if first_violation else None,
                breaches=dict(sorted(violations.items())))
