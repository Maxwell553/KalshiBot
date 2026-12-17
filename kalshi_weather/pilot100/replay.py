"""Single-contract SELL YES tape replay, with reservations made before observing any fills."""
from collections import Counter, deque
from dataclasses import asdict, dataclass
from decimal import Decimal
from heapq import heappop, heappush

from kalshi_weather.backtest import bootstrap_ci
from .policy import LIMITS, entry_block, matches_profile, profile
from .settlement_clock import available_at, validate_clock

D = Decimal


@dataclass(frozen=True)
class Scenario:
    name: str
    latency: float = 2
    extra_ahead: int = 0
    through_only: bool = False
    cost_cents: int = 0
    ttl: int = LIMITS.ttl_seconds

    def __post_init__(self):
        if (not 0 <= self.latency < self.ttl <= 3600 or self.extra_ahead < 0
                or self.cost_cents < 0):
            raise ValueError("Invalid timing, queue or cost stress")


SCENARIOS = (
    Scenario("displayed_queue"),
    Scenario("trade_through", through_only=True),
    Scenario("slow_and_costly", latency=30, extra_ahead=10, cost_cents=2),
    Scenario("short_lived", ttl=180),
    Scenario("hour_rest", ttl=3600),
)

PAPER = Scenario("paper_timing", latency=3, through_only=True)


def match(q: dict, trades: list, case: Scenario) -> list:
    """YES takers lift resting asks. Fill at our limit, never at a more favorable print."""
    ahead = D(str(q["ahead"])) + case.extra_ahead
    left = D(1)
    fills = []
    for stamp, taker, price, size, trade_id in trades:
        if stamp <= q["ready"] + case.latency:
            continue
        if stamp >= min(q["expires"], q["ready"] + case.ttl):
            break
        if taker != "yes" or price < q["limit"]:
            continue
        volume = D(str(size))
        if price == q["limit"]:
            if case.through_only:
                continue
            consumed = min(volume, ahead)
            volume -= consumed
            ahead -= consumed
        else:
            # A higher YES execution trades through our ask. Count only its actual size.
            ahead = D(0)
        qty = min(left, volume)
        if qty > 0:
            # Preserve exact collateral for remainders that a JSON float
            # cannot represent. Ordinary fixed-point trade sizes stay numeric.
            value = float(qty)
            fills.append(dict(time=stamp, qty=value if D(str(value)) == qty else str(qty),
                              trade_id=trade_id, print_price=price))
            left -= qty
        if left == 0:
            break
    return fills


def replay(data: dict, tape: dict, case: Scenario, *, archive=None) -> dict:
    paper = case == PAPER
    if paper:
        from .paper_execution import verify_archive, paper_match
        if archive is None or archive.get("trades") != tape:
            raise ValueError("Missing paper tape provenance")
        verify_archive(data,archive)
    elif case.name == PAPER.name or archive is not None:
        raise ValueError("Wrong scenario for paper comparison")
    if not matches_profile(data["profile"], profile()):
        raise ValueError("Profile changed. Rebuild the signal set.")
    clock = validate_clock(data)
    quotes = sorted(data["quotes"], key=lambda q: (q["ready"], -q["edge"], q["ticker"]))
    tickers = {q["ticker"] for q in quotes}
    if not quotes or set(tape) != tickers:
        raise ValueError("Missing signals or incomplete tape coverage")
    for rows in tape.values():
        for stamp, side, px, qty, uid in rows:
            if (not 0 < qty < float("inf") or not 0 <= px <= 1 or not uid
                    or side not in ("yes", "no") or not 0 <= stamp < float("inf")):
                raise ValueError("Malformed tape row")
        if rows != sorted(rows) or len({r[4] for r in rows}) != len(rows):
            raise ValueError("Unordered or duplicate trade IDs")

    pending, busy, recent = [], set(), deque()
    risk = D(0)
    region_risk, losses, daily, skips = Counter(), Counter(), Counter(), Counter()
    equity = peak = D(LIMITS.bankroll)
    max_risk = max_dd = D(0)
    ledger = []
    used = set()
    last_batch = confirm_after = None
    for day in data.get("target_calendar", ()):
        daily[day] = D(0)
    for q in quotes:
        daily[q["day"]] = D(0)

    def release(now):
        nonlocal risk, equity, peak, max_dd
        while pending and pending[0][0] <= now:
            when, _, tk, region, amount, pnl, day, done, settled = heappop(pending)
            risk -= amount
            region_risk[region] -= amount
            if done:
                busy.remove(tk)
            # A late loss consumes the current budget when it first becomes
            # observable. P&L and cash change only once, including at midnight.
            if pnl < 0:
                for budget_day in {int(settled // 86400), int(when // 86400)}:
                    losses[budget_day] -= pnl
            daily[day] += pnl
            equity += pnl
            # No decision or intermediate equity mark exists within a single
            # timestamp. Gross daily losses above still include every losing leg.
            if not pending or pending[0][0] != when:
                peak = max(peak, equity)
                max_dd = max(max_dd, peak - equity)

    for i, q in enumerate(quotes):
        now, tk, region = q["ready"], q["ticker"], q["region"]
        expires = min(q["expires"], now + case.ttl)
        if not (0 < q["limit"] < 1 and q["ahead"] >= 0 and now < expires <= q["settle"]
                and q["result"] in ("yes", "no")):
            raise ValueError("Malformed quote")
        release(now)
        if paper and last_batch is not None and last_batch != now and now < confirm_after:
            # The observer cannot open a new sweep with any outstanding confirmation.
            skips["awaiting_confirmation"] += 1
            continue
        while recent and recent[0] <= now - 3600:
            recent.popleft()
        cost = 1 - D(str(q["limit"])) + D(case.cost_cents)/100
        blocked = entry_block(
            cost=cost, settled_equity=equity, open_risk=risk,
            region_risk=D(region_risk[region]), gross_daily_losses=D(losses[int(now // 86400)]),
            hourly_orders=len(recent), existing=tk in busy)
        if blocked:
            skips[blocked] += 1
            continue

        # Commit full collateral before looking at the future trade tape. A partial
        # fill releases its unfilled balance only at expiry. Outcomes affect later
        # decisions exclusively through release() after both settlement and local receipt.
        busy.add(tk)
        recent.append(now)
        risk += cost
        region_risk[region] += cost
        max_risk = max(max_risk, risk)
        extras = {}
        release_at = expires
        if paper:
            # The first-day observer waits 30 seconds after expiry plus one second.
            # This is the earliest planned read, not an assumed network receipt.
            release_at += 31
            if release_at >= q["settle"]:
                raise ValueError("Confirmation overlaps settlement")
            confirm_after = max(confirm_after or 0, release_at)
            last_batch = now
            fills, veto = paper_match(q,tape[tk],expires,used)
            extras = dict(arrival_touch_ids=veto, confirmation_from=release_at)
        else:
            fills = match(q, tape[tk], case)
        qty = sum((D(str(f["qty"])) for f in fills), D(0))
        pnl = qty * (int(q["result"] == "no") - cost)
        heappush(pending, (release_at, 2*i, tk, region, cost*(1-qty), D(0), q["day"], not qty, q["settle"]))
        if qty:
            heappush(pending, (available_at(q), 2*i+1, tk, region, cost*qty, pnl, q["day"], True, q["settle"]))
        ledger.append(dict(**q, cancel_at=expires, fills=fills, filled=float(qty),
                           risk_reserved=float(cost), net=float(pnl), **extras))
    release(float("inf"))
    assert not busy and risk == 0 and equity == LIMITS.bankroll + sum(daily.values())
    filled = [r for r in ledger if r["fills"]]
    marks = []
    for r in filled:
        # Use the first later snapshot *started* 15-30 minutes after the last fill.
        # Never pass these diagnostic marks back into quote or allocation decisions.
        ts = r["fills"][-1]["time"]
        for start, ready, bid, ask in data["books"][r["ticker"]]:
            if ts + 900 <= start and ready <= min(ts + 1800, r["settle"]):
                r["mid_markout"] = round(r["limit"] - (bid+ask)/2, 5)
                marks.append(r["mid_markout"])
                break
    pnl_by_day = {d: round(float(v), 6) for d, v in sorted(daily.items())}
    timing = {}
    if paper:
        timing = dict(coverage_sha256=archive["coverage_sha256"],
                      orders_touched_before_arrival=sum(bool(r["arrival_touch_ids"]) for r in ledger),
                      orders_with_exact_book_clock=sum("book_requested" in r for r in ledger),
                      eligible_for_promotion=False, live_authorized=False)
    return dict(scenario=asdict(case), settlement_clock=clock, orders=len(ledger), fills=len(filled), **timing,
                contracts=round(sum(r["filled"] for r in filled), 4),
                target_days=len(daily), filled_days=len({r["day"] for r in filled}),
                net_dollars=round(float(equity-LIMITS.bankroll), 6),
                max_reserved_dollars=float(max_risk), settled_drawdown_dollars=float(max_dd),
                by_target_day=pnl_by_day, skipped=dict(skips),
                mean_day_bootstrap_95=bootstrap_ci(list(pnl_by_day.values())),
                markout_orders=len(marks), mean_mid_markout=round(sum(marks)/len(marks), 5) if marks else None,
                ledger=ledger)
