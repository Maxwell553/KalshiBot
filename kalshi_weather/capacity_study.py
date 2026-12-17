"""Conservative offline capacity study for the frozen Kalshi temperature pilot.

Evaluates actual frozen `data/pilot100/dec16` signals and public trade prints across
account sizes ($100, $1,000, $5,000, $10,000, $25,000, $50,000) against a 3%/day
full-account return benchmark ($1,500/day at $50,000).

Design principles:
- Offline and read-only only (never trades, never reads credentials or `.env`, never
  modifies databases or daemon state).
- Strictly separates the **unchanged frozen pilot** from **explicitly hypothetical
  scaled execution** (both restricted to the exact frozen signals and observed prints;
  no fill extrapolation, no parameter tuning to `dec16`, no claim of live validation).
- Enforces actual YES-aggressor direction, global single consumption of trade prints,
  displayed queue priority, latency, quote expiry, partial fills, worst-case pending
  collateral reservation, exchange settlement timing, adverse execution costs, and
  contiguous zero-trade calendar days.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import sqlite3
import statistics
from typing import Any, Mapping, Sequence

from kalshi_weather import trade_pressure
from kalshi_weather.backtest import bootstrap_ci
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.policy import LIMITS, matches_profile, profile as frozen_pilot_profile
from kalshi_weather.pilot100.replay import Scenario
from kalshi_weather.pilot100.settlement_clock import available_at, validate_clock
from kalshi_weather.scaling import ScalingProfile

D = Decimal

DEFAULT_RUN_DIR = Path("data/pilot100/dec16")
DEFAULT_BANKROLLS: tuple[int, ...] = (100, 1000, 5000, 10000, 25000, 50000)
TARGET_DAILY_RETURN_PCT = 3.0

# Exact two-sided 95% Student-t critical values (alpha = 0.05) for small df.
_T_CRIT_95: dict[int, float] = {
    1: 12.70620,
    2: 4.30265,
    3: 3.18245,
    4: 2.77645,
    5: 2.57058,
    6: 2.44691,
    7: 2.36462,
    8: 2.30600,
    9: 2.26216,
    10: 2.22814,
    11: 2.20099,
    12: 2.17881,
    13: 2.16037,
    14: 2.14479,
    15: 2.13145,
    16: 2.11991,
    17: 2.10982,
    18: 2.10092,
    19: 2.09302,
    20: 2.08596,
    25: 2.05954,
    30: 2.04227,
    40: 2.02108,
    60: 2.00030,
    120: 1.97993,
}

STUDY_EXECUTION_SCENARIOS: tuple[Scenario, ...] = (
    Scenario("displayed_queue", latency=2, extra_ahead=0, through_only=False, cost_cents=0, ttl=900),
    Scenario("trade_through", latency=2, extra_ahead=0, through_only=True, cost_cents=0, ttl=900),
    Scenario("slow_and_costly", latency=30, extra_ahead=10, through_only=False, cost_cents=2, ttl=900),
    Scenario("severe_adverse", latency=30, extra_ahead=25, through_only=False, cost_cents=4, ttl=900),
    Scenario("short_lived", latency=2, extra_ahead=0, through_only=False, cost_cents=0, ttl=180),
    Scenario("hour_rest", latency=2, extra_ahead=0, through_only=False, cost_cents=0, ttl=3600),
)

DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Historical research reuses dates seen in development. Forward validation is still required.",
    "Weather across nearby cities can be correlated. Confidence intervals are exploratory.",
    "Zero fill extrapolation: fills are capped strictly at observed public YES-aggressor "
    "prints consumed at most once; larger hypothetical resting orders would likely alter "
    "order-book behavior, attract front-running, or experience worse adverse selection.",
    "Unobserved arrival queue: `ahead` uses the displayed ask size at collection completion "
    "(not true exchange queue position at order arrival) and cannot prove post-only acceptance "
    "or cancel-race outcomes.",
    "Settlement-only exits and binary tail concentration: single winning positions flipping "
    "to losses can wipe out multi-day P&L, especially when hypothetical order sizes scale up.",
    "Partial collection on some dates. Missing or stale sweeps cannot generate signals.",
    "Hypothetical scaled tracks alter pilot sizing/caps solely for capacity bounding and "
    "have zero live or demo exchange authorization.",
)


@dataclass(frozen=True)
class CapacityPolicy:
    """Risk, sizing, and order-rate policy for a single capacity-study track."""

    name: str
    is_hypothetical: bool
    description: str
    bankroll_dollars: Decimal
    market_cap_dollars: Decimal
    region_cap_dollars: Decimal
    open_risk_cap_dollars: Decimal
    daily_loss_cap_dollars: Decimal
    equity_floor_dollars: Decimal
    hourly_order_limit: int | None
    fixed_single_contract: bool
    kelly_fraction_high: float = 0.15
    kelly_fraction_low: float = 0.105  # 0.15 * 0.70 from strategy.py
    max_contracts_per_order: int | None = None

    def __post_init__(self) -> None:
        if self.bankroll_dollars <= 0:
            raise ValueError("bankroll_dollars must be positive")
        for label, val in (
            ("market_cap_dollars", self.market_cap_dollars),
            ("region_cap_dollars", self.region_cap_dollars),
            ("open_risk_cap_dollars", self.open_risk_cap_dollars),
            ("daily_loss_cap_dollars", self.daily_loss_cap_dollars),
            ("equity_floor_dollars", self.equity_floor_dollars),
        ):
            if not val.is_finite() or val < 0:
                raise ValueError(f"{label} must be finite and non-negative")
        if self.equity_floor_dollars > self.bankroll_dollars:
            raise ValueError("equity_floor_dollars cannot exceed bankroll_dollars")
        if self.hourly_order_limit is not None and self.hourly_order_limit < 1:
            raise ValueError("hourly_order_limit must be >= 1 when set")
        if self.max_contracts_per_order is not None and self.max_contracts_per_order < 1:
            raise ValueError("max_contracts_per_order must be >= 1 when set")


def build_unchanged_pilot_policy(bankroll_dollars: int | float | Decimal) -> CapacityPolicy:
    """Exact frozen $100 pilot rules applied unchanged inside an account of `bankroll_dollars`."""
    b = D(str(bankroll_dollars))
    if b < D(LIMITS.total_loss):
        raise ValueError(f"bankroll_dollars ({b}) must be >= frozen pilot total_loss ({LIMITS.total_loss})")
    return CapacityPolicy(
        name="unchanged_pilot",
        is_hypothetical=False,
        description=(
            "Exact frozen pilot100 limits held fixed (1 contract/order, $1 market, $2 region, "
            "$5 open risk, $5 daily loss budget, $20 total loss limit, 10 orders/rolling hour) "
            "evaluated on full-account equity."
        ),
        bankroll_dollars=b,
        market_cap_dollars=D(LIMITS.market),
        region_cap_dollars=D(LIMITS.region),
        open_risk_cap_dollars=D(LIMITS.open_risk),
        daily_loss_cap_dollars=D(LIMITS.daily_loss),
        equity_floor_dollars=b - D(LIMITS.total_loss),
        hourly_order_limit=LIMITS.hourly,
        fixed_single_contract=True,
        max_contracts_per_order=1,
    )


def build_hypothetical_proportional_policy(bankroll_dollars: int | float | Decimal) -> CapacityPolicy:
    """Explicitly hypothetical scaling: pilot100 percentage caps + frozen Kelly + 10/hr cap."""
    b = D(str(bankroll_dollars))
    return CapacityPolicy(
        name="hypothetical_proportional_pilot",
        is_hypothetical=True,
        description=(
            "EXPLICITLY HYPOTHETICAL: scales frozen pilot100 dollar caps proportionally to "
            "bankroll (1% market, 2% region, 5% open risk, 5% daily loss, 20% total-loss floor) "
            "with frozen fractional Kelly (0.15 KXHIGH / 0.105 KXLOWT) and unchanged 10/hr cap "
            "on the frozen signals and public tape."
        ),
        bankroll_dollars=b,
        market_cap_dollars=b * D(LIMITS.market) / D(LIMITS.bankroll),
        region_cap_dollars=b * D(LIMITS.region) / D(LIMITS.bankroll),
        open_risk_cap_dollars=b * D(LIMITS.open_risk) / D(LIMITS.bankroll),
        daily_loss_cap_dollars=b * D(LIMITS.daily_loss) / D(LIMITS.bankroll),
        equity_floor_dollars=b * (D(LIMITS.bankroll) - D(LIMITS.total_loss)) / D(LIMITS.bankroll),
        hourly_order_limit=LIMITS.hourly,
        fixed_single_contract=False,
        max_contracts_per_order=None,
    )


def build_hypothetical_scaling_profile_policy(bankroll_dollars: int | float | Decimal) -> CapacityPolicy:
    """Explicitly hypothetical scaling using the repository's existing ScalingProfile budgets."""
    b = D(str(bankroll_dollars))
    sp = ScalingProfile.for_bankroll(float(b), ladder_levels=1)
    return CapacityPolicy(
        name="hypothetical_scaling_profile",
        is_hypothetical=True,
        description=(
            "EXPLICITLY HYPOTHETICAL: applies ScalingProfile.for_bankroll percentage caps and "
            "per-order clip caps (no 10/hr order cap, 20% worst-case daily/total loss floor) "
            "with frozen fractional Kelly on the frozen signals and public tape."
        ),
        bankroll_dollars=b,
        market_cap_dollars=b * D(str(sp.max_market_pct)),
        region_cap_dollars=b * D(str(sp.max_region_pct)),
        open_risk_cap_dollars=b * D(str(sp.max_total_pct)),
        daily_loss_cap_dollars=b * D("0.20"),
        equity_floor_dollars=b * D("0.80"),
        hourly_order_limit=None,
        fixed_single_contract=False,
        max_contracts_per_order=int(sp.max_clip_contracts_per_level),
    )


def t_critical_95(df: int) -> float | None:
    """Return two-sided 95% Student-t critical value for `df >= 1`."""
    if df < 1:
        return None
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 120:
        return 1.95996
    keys = sorted(_T_CRIT_95)
    lo = max(k for k in keys if k < df)
    hi = min(k for k in keys if k > df)
    frac = (df - lo) / (hi - lo)
    return round(_T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo]), 5)


def contiguous_calendar_days(days: Sequence[str]) -> list[str]:
    """Expand ISO date strings into a sorted contiguous daily calendar including zero-signal gaps."""
    if not days:
        return []
    parsed = sorted({date.fromisoformat(str(d)) for d in days})
    start, end = parsed[0], parsed[-1]
    out: list[str] = []
    cur = start
    while cur <= end:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def inspect_sqlite_collection_days_readonly(db_path: Path | str) -> list[str]:
    """Read-only SQLite inspection of succeeded collector UTC dates. Never creates or mutates DB."""
    path = Path(db_path)
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT substr(started_at, 1, 10) "
            "FROM collector_runs "
            "WHERE status = 'succeeded' AND markets_logged > 0 "
            "ORDER BY 1"
        ).fetchall()
    return [str(r[0]) for r in rows if r and r[0]]


def load_pilot_artifacts(
    run_dir: Path | str = DEFAULT_RUN_DIR,
    *,
    verify_profile: bool = True,
) -> tuple[dict[str, Any], dict[str, list[list[Any]]], dict[str, str]]:
    """Load and cryptographically verify offline `signals.json` and `tape.json`."""
    folder = Path(run_dir)
    signals_path = folder / "signals.json"
    tape_path = folder / "tape.json"
    if not signals_path.exists() or not tape_path.exists():
        raise FileNotFoundError(
            f"Expected signals.json and tape.json under {folder}"
        )

    signals_data = json.loads(signals_path.read_text(encoding="utf-8"))
    tape_doc = json.loads(tape_path.read_text(encoding="utf-8"))
    if not isinstance(tape_doc, dict) or not {"trades", "tape_sha256", "signals_sha256"} <= tape_doc.keys():
        raise ValueError("Missing tape or signal SHA-256 provenance")
    trades = tape_doc["trades"]

    sig_sha = fingerprint(signals_data)
    tape_sha = fingerprint(trades)
    if tape_doc["signals_sha256"] != sig_sha:
        raise ValueError("signals.json SHA-256 does not match tape.json signals_sha256")
    if tape_doc["tape_sha256"] != tape_sha:
        raise ValueError("tape.json trades SHA-256 does not match tape.json tape_sha256")
    if verify_profile and not matches_profile(signals_data.get("profile"), frozen_pilot_profile()):
        raise ValueError("Frozen pilot profile mismatch in signals.json")

    return signals_data, trades, {"signals_sha256": sig_sha, "tape_sha256": tape_sha}


def _validate_inputs(
    data: Mapping[str, Any],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    *,
    verify_profile: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Decimal]]:
    if verify_profile and not matches_profile(data.get("profile"), frozen_pilot_profile()):
        raise ValueError("Profile changed. Frozen pilot profile required.")
    raw_quotes = data.get("quotes")
    if not isinstance(raw_quotes, list) or not raw_quotes:
        raise ValueError("Missing signals: quotes list is empty.")

    quotes = sorted(raw_quotes, key=lambda q: (q["ready"], -q["edge"], q["ticker"]))
    tickers = {q["ticker"] for q in quotes}
    if set(tape) != tickers:
        raise ValueError("Incomplete or mismatched tape coverage for signal tickers.")

    remaining_print_qty: dict[str, Decimal] = {}
    for tk, rows in tape.items():
        prev_row: tuple[Any, ...] | None = None
        for row in rows:
            if len(row) != 5:
                raise ValueError(f"Malformed tape row for {tk}: expected 5 fields")
            stamp, side, px, qty, uid = row
            if (
                not isinstance(stamp, (int, float))
                or not math.isfinite(stamp)
                or stamp < 0
                or side not in ("yes", "no")
                or not isinstance(px, (int, float))
                or not math.isfinite(px)
                or not 0.0 <= px <= 1.0
                or not isinstance(qty, (int, float))
                or not math.isfinite(qty)
                or qty <= 0.0
                or not uid
                or not isinstance(uid, str)
            ):
                raise ValueError(f"Malformed tape row for {tk}: {row!r}")
            row_key = (stamp, side, px, qty, uid)
            if prev_row is not None and row_key < prev_row:
                raise ValueError(f"Unordered tape rows for {tk}")
            prev_row = row_key
            if uid in remaining_print_qty:
                raise ValueError(f"Duplicate trade_id across tape: {uid}")
            remaining_print_qty[uid] = D(str(qty))

    for q in quotes:
        if q.get("side", "ask") not in ("ask", "bid") or (verify_profile and q.get("side", "ask") != "ask"):
            raise ValueError("Invalid side for this study")
        limit = q.get("limit")
        ahead = q.get("ahead")
        ready = q.get("ready")
        expires = q.get("expires")
        settle = q.get("settle")
        fair = q.get("fair")
        if (
            not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or not 0.0 < limit < 1.0
            or not isinstance(ahead, (int, float))
            or not math.isfinite(ahead)
            or ahead < 0.0
            or not isinstance(ready, (int, float))
            or not isinstance(expires, (int, float))
            or not isinstance(settle, (int, float))
            or not (ready < expires <= settle)
            or q.get("result") not in ("yes", "no")
            or not isinstance(fair, (int, float))
            or not math.isfinite(fair)
            or not 0.0 <= fair <= 1.0
        ):
            raise ValueError(f"Malformed quote: {q!r}")
        date.fromisoformat(str(q["day"]))

    return quotes, remaining_print_qty


def _cost(q: Mapping[str, Any]) -> Decimal:
    px = D(str(q["limit"]))
    return px if q.get("side") == "bid" else D(1) - px


def _won(q: Mapping[str, Any]) -> bool:
    return q["result"] == ("yes" if q.get("side") == "bid" else "no")


def _compatible(q: Mapping[str, Any], taker: str, yes_price: float) -> bool:
    if q.get("side") == "bid":
        return taker == "no" and yes_price <= q["limit"]
    return taker == "yes" and yes_price >= q["limit"]


def arrival_touch_ids(quote, trades, case, mode, coverage):
    """Stress execution after commitment. Never expose this result to sizing.

    A matching public trade before arrival is consistent with a stale quote,
    but is not proof a post-only request would have been rejected. Reserve the
    entire order through expiry even when no fills are credited in this case.
    """
    if mode is None:
        return []
    ready = quote["ready"]
    arrival = ready + case.latency
    if mode == "transit":
        since = ready
    elif mode == "feed_gap":
        # Same two seconds excluded from the historical volume and stale filters.
        since = ready - 2
    elif mode in ("book", "after_minute"):
        since = quote.get("book_requested", quote["snapshot"])
        if not quote["snapshot"] <= since <= quote.get("book_received", since) <= ready:
            raise ValueError("Bad book clock")
        if mode == "after_minute":
            # Sensitivity to legacy timestamps truncated to the start minute.
            since = quote.get("book_received", min(ready, quote["snapshot"] + 60))
    else:
        raise ValueError("Unknown arrival stress")
    tk = quote["ticker"]
    if not coverage or tk not in coverage:
        raise ValueError("Missing pre-entry coverage")
    start, end = coverage[tk]
    if not (math.isfinite(start) and math.isfinite(end)
            and start <= since <= ready <= arrival < min(quote["expires"], ready + case.ttl) <= end):
        raise ValueError("Incomplete pre-entry or execution coverage")
    return [uid for ts, side, price, _, uid in trades
            if since <= ts <= arrival and _compatible(quote, side, price)]


def match_resting_ask(
    quote: Mapping[str, Any],
    trades: Sequence[Sequence[Any]],
    case: Scenario,
    *,
    requested_contracts: int | Decimal,
    remaining_print_qty: dict[str, Decimal],
) -> list[dict[str, Any]]:
    """Match a SELL YES ask by default, or a BUY YES bid for two-sided research.

    Enforces:
    - Asks need a YES taker at or above the limit. Bids need a NO taker at or below it.
    - Latency & expiry: strictly `ready + latency < stamp < min(expires, ready + ttl)`.
    - Displayed queue: `ahead + extra_ahead` depleted at `price == limit` (or skipped if
      `through_only=True`); a trade through the limit clears queue ahead and fills only up
      to that print's actual remaining volume.
    - Single consumption of prints: mutates `remaining_print_qty[trade_id]` so no print
      quantity can ever be filled twice across orders.
    - Execution price is always our resting `limit` (never improved to a higher print).
    """
    left = D(str(requested_contracts))
    if left <= 0:
        return []
    ahead = D(str(quote["ahead"])) + D(case.extra_ahead)
    start_ts = quote["ready"] + case.latency
    cancel_at = min(quote["expires"], quote["ready"] + case.ttl)
    limit_px = quote["limit"]
    fills: list[dict[str, Any]] = []

    # Canonical tape sorting is ascending in YES price. A sweeping NO
    # taker consumes the highest YES bids first. At identical timestamps
    # charge the at-limit queue before crediting lower trade-through prints.
    if quote.get("side") == "bid":
        trades = sorted((r for r in trades if start_ts < r[0] < cancel_at),
                        key=lambda r: (r[0], -r[2]))
    for stamp, taker, price, _size, trade_id in trades:
        if stamp <= start_ts:
            continue
        if stamp >= cancel_at:
            break
        if not _compatible(quote, taker, price):
            continue
        avail = remaining_print_qty.get(trade_id, D(0))
        if avail <= 0:
            continue
        if price == limit_px:
            if case.through_only:
                continue
            consumed_queue = min(avail, ahead)
            avail -= consumed_queue
            ahead -= consumed_queue
            remaining_print_qty[trade_id] -= consumed_queue
        else:
            ahead = D(0)
        qty = min(left, avail)
        if qty > 0:
            remaining_print_qty[trade_id] -= qty
            fills.append(
                {
                    "time": stamp,
                    "qty": float(qty),
                    "qty_dec": qty,
                    "trade_id": trade_id,
                    "print_price": price,
                }
            )
            left -= qty
        if left == 0:
            break
    return fills


def _decide_order_size(
    *,
    quote: Mapping[str, Any],
    policy: CapacityPolicy,
    cost_pc: Decimal,
    settled_equity: Decimal,
    open_risk: Decimal,
    region_risk: Decimal,
    gross_daily_losses: Decimal,
    hourly_orders: int,
    existing: bool,
) -> tuple[int, str | None]:
    """Return `(requested_contracts, block_reason)` using strict pre-tape worst-case accounting."""
    amounts = (cost_pc, settled_equity, open_risk, region_risk, gross_daily_losses)
    if (
        any(not isinstance(v, Decimal) or not v.is_finite() or v < 0 for v in amounts)
        or cost_pc <= 0
        or type(hourly_orders) is not int
        or hourly_orders < 0
        or type(existing) is not bool
        or region_risk > open_risk
    ):
        return 0, "invalid_account_state"
    if existing:
        return 0, "existing_order_or_position"
    if policy.hourly_order_limit is not None and hourly_orders >= policy.hourly_order_limit:
        return 0, "hourly_limit"

    rem_market = policy.market_cap_dollars
    rem_region = policy.region_cap_dollars - region_risk
    rem_open = policy.open_risk_cap_dollars - open_risk
    rem_daily = policy.daily_loss_cap_dollars - gross_daily_losses - open_risk
    rem_floor = settled_equity - open_risk - policy.equity_floor_dollars
    rem_cash = settled_equity - open_risk

    if cost_pc > rem_market or cost_pc > rem_region:
        return 0, "market_or_region"
    if cost_pc > rem_open:
        return 0, "open_risk"
    if cost_pc > rem_daily:
        return 0, "daily_loss_budget"
    if cost_pc > rem_floor or cost_pc > rem_cash:
        return 0, "experiment_floor"

    # Optional, pre-decision volume cap for offline experiments. This can
    # only reduce approved size, never grant capital or relax a risk check.
    clip = quote.get("liquidity_clip")
    if "liquidity_clip" in quote:
        if type(clip) is not int or clip < 0:
            raise ValueError("liquidity_clip must be a nonnegative integer")
        if clip == 0:
            return 0, "liquidity_clip"
    if policy.fixed_single_contract:
        return 1, None

    # Hypothetical fractional-Kelly sizing using exact frozen strategy fractions
    # (no re-tuning: 0.15 for KXHIGH, 0.105 = 0.15 * 0.70 for KXLOWT).
    tk = str(quote["ticker"])
    buying = quote.get("side") == "bid"
    k_frac = policy.kelly_fraction_high
    if not buying and tk.startswith("KXLOWT"):
        k_frac = policy.kelly_fraction_low
    if not buying and tk.startswith("KXRAIN"):
        k_frac *= 0.60
    base_cost = float(quote["limit"]) if buying else 1.0 - float(quote["limit"])
    win_prob = float(quote["fair"]) if buying else 1.0 - float(quote["fair"])
    edge = win_prob - base_cost
    if edge <= 0.0:
        return 0, "kelly_zero"
    full_kelly = edge / max(1.0 - base_cost, 0.02)
    kelly_dollars = D(str(round(float(settled_equity) * k_frac * full_kelly, 8)))

    budget = min(kelly_dollars, rem_market, rem_region, rem_open, rem_daily, rem_floor, rem_cash)
    if budget < cost_pc:
        return 0, "kelly_zero"

    qty = int(budget // cost_pc)
    if clip is not None:
        qty = min(qty, clip)
    if policy.max_contracts_per_order is not None:
        qty = min(qty, policy.max_contracts_per_order)
    if qty <= 0:
        return 0, "kelly_zero"
    return qty, None


def _compute_primary_binding_constraint(
    *,
    policy: CapacityPolicy,
    skips: Mapping[str, int],
    requested_contracts: Decimal,
    filled_contracts: Decimal,
) -> str:
    if not policy.is_hypothetical:
        return "frozen_pilot_fixed_dollar_caps"
    fill_ratio = float(filled_contracts / requested_contracts) if requested_contracts > 0 else 0.0
    if fill_ratio < 0.05 and filled_contracts > 0:
        # Tape filled < 5% of requested resting contracts -> public liquidity is binding.
        if skips.get("hourly_limit", 0) > 0:
            return "public_tape_liquidity_and_hourly_limit"
        if skips.get("daily_loss_budget", 0) + skips.get("open_risk", 0) + skips.get("experiment_floor", 0) > 50:
            return "public_tape_liquidity_and_pending_collateral_lockup"
        return "public_tape_liquidity_ceiling"
    if skips:
        top_reason = max(skips.items(), key=lambda kv: kv[1])[0]
        return f"risk_or_order_cap:{top_reason}"
    return "signal_count"


def simulate_capacity(
    data: Mapping[str, Any],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    policy: CapacityPolicy,
    case: Scenario,
    *,
    calendar_days: Sequence[str] | None = None,
    verify_profile: bool = True,
    target_daily_return_pct: float = TARGET_DAILY_RETURN_PCT,
    include_ledger: bool = False,
    arrival_stress: str | None = None,
    coverage: Mapping[str, Sequence[float]] | None = None,
    pressure_delay: float | None = None,
) -> dict[str, Any]:
    """Run one conservative offline capacity simulation for `(policy, case)`."""
    if pressure_delay is not None and (verify_profile or not coverage or arrival_stress!="book"):
        raise ValueError("Trade-pressure research requires coverage, book veto and a separate profile")
    quotes, remaining_print_qty = _validate_inputs(data, tape, verify_profile=verify_profile)
    clock = validate_clock(data)
    original_print_qty = dict(remaining_print_qty)

    all_days_input = list(calendar_days) if calendar_days is not None else []
    all_days_input.extend(str(q["day"]) for q in quotes)
    study_days = contiguous_calendar_days(all_days_input)
    signal_day_set = {str(q["day"]) for q in quotes}

    settle_utc_days_raw = [
        datetime.fromtimestamp(q["settle"], timezone.utc).strftime("%Y-%m-%d") for q in quotes
    ]
    settlement_days = contiguous_calendar_days(settle_utc_days_raw)

    pending: list[tuple[Any, ...]] = []
    busy: set[str] = set()
    recent: deque[float] = deque()
    risk = D(0)
    region_risk: Counter[str] = Counter()
    losses: Counter[int] = Counter()
    daily_target: dict[str, Decimal] = {d: D(0) for d in study_days}
    daily_settle: dict[str, Decimal] = {d: D(0) for d in settlement_days}
    skips: Counter[str] = Counter()

    equity = peak = policy.bankroll_dollars
    max_risk = max_dd = D(0)
    ledger: list[dict[str, Any]] = []

    requested_contracts_total = D(0)
    filled_contracts_total = D(0)
    filled_collateral_total = D(0)
    adverse_cost_paid_total = D(0)
    orders_fully_filled = 0
    orders_partially_filled = 0
    orders_unfilled = 0

    def release(now_ts: float) -> None:
        nonlocal risk, equity, peak, max_dd
        while pending and pending[0][0] <= now_ts:
            when, _seq, tk, reg, amount, pnl, tday, sday, done, settled = heappop(pending)
            risk -= amount
            region_risk[reg] -= amount
            if done:
                busy.remove(tk)
            if pnl < 0:
                # Preserve exchange-date accounting while also charging the
                # risk budget on the UTC day the result was first received.
                losses[int(settled // 86400)] -= pnl
                if int(when // 86400) != int(settled // 86400):
                    losses[int(when // 86400)] -= pnl
            daily_target[tday] += pnl
            if sday in daily_settle:
                daily_settle[sday] += pnl
            equity += pnl
            # No decision or intermediate equity mark exists within a single
            # timestamp. Gross daily losses above still include every losing leg.
            if not pending or pending[0][0] != when:
                peak = max(peak, equity)
                max_dd = max(max_dd, peak - equity)

    for i, q in enumerate(quotes):
        now = float(q["ready"])
        tk = str(q["ticker"])
        region = str(q["region"])
        expires = min(float(q["expires"]), now + case.ttl)
        if not (now < expires <= float(q["settle"])):
            raise ValueError(f"Invalid order timing window on {tk}")

        release(now)
        while recent and recent[0] <= now - 3600:
            recent.popleft()

        cost_pc = _cost(q) + D(case.cost_cents) / D(100)
        qty_req, blocked = _decide_order_size(
            quote=q,
            policy=policy,
            cost_pc=cost_pc,
            settled_equity=equity,
            open_risk=risk,
            region_risk=D(region_risk[region]),
            gross_daily_losses=D(losses[int(now // 86400)]),
            hourly_orders=len(recent),
            existing=tk in busy,
        )
        if blocked is not None:
            skips[blocked] += 1
            continue

        order_reserved = cost_pc * D(qty_req)
        busy.add(tk)
        recent.append(now)
        risk += order_reserved
        region_risk[region] += order_reserved
        max_risk = max(max_risk, risk)
        requested_contracts_total += D(qty_req)

        touched = arrival_touch_ids(q, tape[tk], case, arrival_stress, coverage)
        execution, alarm = (tape[tk], None) if touched else trade_pressure.after_arrival(
            q, tape[tk], case, pressure_delay, coverage.get(tk) if coverage else None)
        raw_fills = [] if touched else match_resting_ask(
            q,
            execution,
            case,
            requested_contracts=qty_req,
            remaining_print_qty=remaining_print_qty,
        )
        qty_filled = sum((f["qty_dec"] for f in raw_fills), D(0))
        fills_clean = [
            {
                "time": f["time"],
                "qty": f["qty"],
                "trade_id": f["trade_id"],
                "print_price": f["print_price"],
            }
            for f in raw_fills
        ]

        if qty_filled == 0:
            orders_unfilled += 1
        elif qty_filled < D(qty_req):
            orders_partially_filled += 1
        else:
            orders_fully_filled += 1

        filled_contracts_total += qty_filled
        filled_collateral_total += qty_filled * cost_pc
        adverse_cost_paid_total += qty_filled * (D(case.cost_cents) / D(100))

        pnl = qty_filled * (D(int(_won(q))) - cost_pc)
        settle_day_utc = datetime.fromtimestamp(q["settle"], timezone.utc).strftime("%Y-%m-%d")

        # Unfilled collateral stays locked until cancel_at; filled collateral waits for the result receipt.
        heappush(
            pending,
            (
                expires,
                2 * i,
                tk,
                region,
                cost_pc * (D(qty_req) - qty_filled),
                D(0),
                str(q["day"]),
                settle_day_utc,
                qty_filled == 0,
                q["settle"],
            ),
        )
        if qty_filled > 0:
            heappush(
                pending,
                (
                    available_at(q),
                    2 * i + 1,
                    tk,
                    region,
                    cost_pc * qty_filled,
                    pnl,
                    str(q["day"]),
                    settle_day_utc,
                    True,
                    q["settle"],
                ),
            )

        ledger.append(
            {
                **q,
                **({"arrival_touch_ids": touched} if arrival_stress is not None else {}),
                **({"pressure_alarm": alarm} if pressure_delay is not None else {}),
                "cancel_at": expires,
                "requested_contracts": qty_req,
                "fills": fills_clean,
                "filled": float(qty_filled),
                "risk_reserved": float(order_reserved),
                "filled_collateral": float(qty_filled * cost_pc),
                "net": float(pnl),
            }
        )

    release(float("inf"))

    # Strict post-run invariants
    if busy or risk != 0 or any(v != 0 for v in region_risk.values()):
        raise AssertionError("Post-run exposure invariant violated: unreleased collateral or ticker lock")
    if equity != policy.bankroll_dollars + sum(daily_target.values(), D(0)):
        raise AssertionError("Post-run equity conservation invariant violated")
    for uid, rem in remaining_print_qty.items():
        if rem < 0 or rem > original_print_qty[uid]:
            raise AssertionError(f"Single-print consumption invariant violated on trade_id={uid}")

    # Diagnostic later-book mid markouts (never fed back into decisions)
    filled_rows = [r for r in ledger if r["fills"]]
    marks: list[float] = []
    books_map = data.get("books") or {}
    for r in filled_rows:
        ts = r["fills"][-1]["time"]
        for start, ready, bid, ask in books_map.get(r["ticker"], ()):
            if ts + 900 <= start and ready <= min(ts + 1800, r["settle"]):
                sign = -1 if r.get("side") == "bid" else 1
                r["mid_markout"] = round(sign * (r["limit"] - (bid + ask) / 2.0), 5)
                marks.append(r["mid_markout"])
                break

    bankroll_f = float(policy.bankroll_dollars)
    n_days = len(study_days)
    pnl_by_day = {d: round(float(daily_target[d]), 6) for d in study_days}
    daily_vals = [pnl_by_day[d] for d in study_days]
    daily_returns_pct = {
        d: round((pnl_by_day[d] / bankroll_f) * 100.0, 6) for d in study_days
    }
    ret_vals = [daily_returns_pct[d] for d in study_days]

    net_dollars = float(equity - policy.bankroll_dollars)
    mean_daily_dollars = net_dollars / n_days if n_days > 0 else 0.0
    mean_daily_return_pct = (mean_daily_dollars / bankroll_f) * 100.0
    target_daily_dollars = bankroll_f * (target_daily_return_pct / 100.0)

    boot_dollars = bootstrap_ci(daily_vals)
    boot_ret_pct: tuple[float | None, float | None] = (
        (
            round((boot_dollars[0] / bankroll_f) * 100.0, 6),
            round((boot_dollars[1] / bankroll_f) * 100.0, 6),
        )
        if boot_dollars[0] is not None and boot_dollars[1] is not None
        else (None, None)
    )

    std_ret = statistics.stdev(ret_vals) if n_days >= 2 else None
    sem_ret = (std_ret / math.sqrt(n_days)) if std_ret is not None else None
    t_crit = t_critical_95(n_days - 1) if n_days >= 2 else None
    t_ci_ret: tuple[float | None, float | None] = (
        (
            round(mean_daily_return_pct - t_crit * sem_ret, 6),
            round(mean_daily_return_pct + t_crit * sem_ret, 6),
        )
        if sem_ret is not None and t_crit is not None
        else (None, None)
    )

    # Single-winner flip stress applies symmetrically to YES and NO positions.
    winning_fills = [r for r in filled_rows if _won(r) and r["filled"] > 0]
    if winning_fills:
        biggest_win = max(winning_fills, key=lambda r: r["filled"])
        flip_swing = -float(biggest_win["filled"])  # win -> loss loses $1.00 per contract
        largest_win_ticker = str(biggest_win["ticker"])
        largest_win_contracts = round(float(biggest_win["filled"]), 4)
    else:
        flip_swing = 0.0
        largest_win_ticker = None
        largest_win_contracts = 0.0
    net_if_largest_win_flips = round(net_dollars + flip_swing, 6)
    daily_ret_if_largest_win_flips = (
        round((net_if_largest_win_flips / n_days / bankroll_f) * 100.0, 6) if n_days > 0 else 0.0
    )

    order_days = len({str(r["day"]) for r in ledger})
    filled_days = len({str(r["day"]) for r in filled_rows})
    zero_trade_days = n_days - filled_days
    zero_signal_days = n_days - len(signal_day_set & set(study_days))

    avg_daily_collateral = float(filled_collateral_total) / n_days if n_days > 0 else 0.0
    contract_fill_rate = (
        float(filled_contracts_total / requested_contracts_total)
        if requested_contracts_total > 0
        else 0.0
    )

    out: dict[str, Any] = {
        "policy": policy.name,
        "is_hypothetical": policy.is_hypothetical or pressure_delay is not None,
        **({"pressure_delay": pressure_delay} if pressure_delay is not None else {}),
        "policy_description": policy.description,
        "validated": False,
        "live_authorized": False,
        "scenario": asdict(case),
        "bankroll_dollars": bankroll_f,
        "target_daily_return_pct": target_daily_return_pct,
        "target_daily_dollars": round(target_daily_dollars, 4),
        "calendar_days": n_days,
        "signal_days": len(signal_day_set & set(study_days)),
        "order_days": order_days,
        "filled_days": filled_days,
        "zero_trade_days": zero_trade_days,
        "zero_signal_days": zero_signal_days,
        "settlement_clock": clock,
        "orders": len(ledger),
        "fills": len(filled_rows),
        "orders_fully_filled": orders_fully_filled,
        "orders_partially_filled": orders_partially_filled,
        "orders_unfilled": orders_unfilled,
        "requested_contracts": round(float(requested_contracts_total), 4),
        "filled_contracts": round(float(filled_contracts_total), 4),
        "contract_fill_rate": round(contract_fill_rate, 6),
        "total_filled_collateral_dollars": round(float(filled_collateral_total), 4),
        "avg_daily_filled_collateral_dollars": round(avg_daily_collateral, 4),
        "avg_daily_capital_utilization_pct": round((avg_daily_collateral / bankroll_f) * 100.0, 6),
        "adverse_cost_paid_dollars": round(float(adverse_cost_paid_total), 4),
        "net_dollars": round(net_dollars, 6),
        "mean_daily_dollars": round(mean_daily_dollars, 6),
        "mean_daily_return_pct": round(mean_daily_return_pct, 6),
        "median_daily_return_pct": round(statistics.median(ret_vals), 6) if ret_vals else 0.0,
        "min_daily_return_pct": round(min(ret_vals), 6) if ret_vals else 0.0,
        "max_daily_return_pct": round(max(ret_vals), 6) if ret_vals else 0.0,
        "std_daily_return_pct": round(std_ret, 6) if std_ret is not None else None,
        "shortfall_vs_target_daily_return_pct": round(target_daily_return_pct - mean_daily_return_pct, 6),
        "shortfall_vs_target_daily_dollars": round(target_daily_dollars - mean_daily_dollars, 4),
        "target_multiple_required": (
            round(target_daily_dollars / mean_daily_dollars, 2) if mean_daily_dollars > 0 else None
        ),
        "days_meeting_target": sum(1 for v in ret_vals if v >= target_daily_return_pct),
        "mean_daily_dollars_bootstrap_95": list(boot_dollars),
        "mean_daily_return_pct_bootstrap_95": list(boot_ret_pct),
        "mean_daily_return_pct_t_ci95": list(t_ci_ret),
        "target_exceeds_bootstrap_ci95_upper": bool(
            boot_ret_pct[1] is not None and target_daily_return_pct > boot_ret_pct[1]
        ),
        "target_exceeds_t_ci95_upper": bool(
            t_ci_ret[1] is not None and target_daily_return_pct > t_ci_ret[1]
        ),
        "largest_win_ticker": largest_win_ticker,
        "largest_win_contracts": largest_win_contracts,
        "largest_win_flip_swing_dollars": round(flip_swing, 4),
        "net_dollars_if_largest_win_flips": net_if_largest_win_flips,
        "mean_daily_return_pct_if_largest_win_flips": daily_ret_if_largest_win_flips,
        "max_reserved_dollars": round(float(max_risk), 4),
        "peak_utilization_pct": round((float(max_risk) / bankroll_f) * 100.0, 6),
        "settled_drawdown_dollars": round(float(max_dd), 6),
        "settled_drawdown_pct": round((float(max_dd) / bankroll_f) * 100.0, 6),
        "by_target_day_dollars": pnl_by_day,
        "by_target_day_return_pct": daily_returns_pct,
        "settlement_calendar_days": len(settlement_days),
        "by_settlement_day_dollars": {
            d: round(float(daily_settle[d]), 6) for d in settlement_days
        },
        "skipped": dict(sorted(skips.items())),
        "primary_binding_constraint": _compute_primary_binding_constraint(
            policy=policy,
            skips=skips,
            requested_contracts=requested_contracts_total,
            filled_contracts=filled_contracts_total,
        ),
        "markout_orders": len(marks),
        "mean_mid_markout": round(sum(marks) / len(marks), 5) if marks else None,
        "unique_prints_consumed": sum(
            1 for uid, rem in remaining_print_qty.items() if rem < original_print_qty[uid]
        ),
    }
    if arrival_stress is not None:
        out["arrival_stress"] = arrival_stress
        out["orders_touched_before_arrival"] = sum(bool(r["arrival_touch_ids"]) for r in ledger)
    if include_ledger:
        out["ledger"] = ledger
    return out


def compute_tape_liquidity_ceiling(
    data: Mapping[str, Any],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    case: Scenario,
    *,
    calendar_days: Sequence[str] | None = None,
    verify_profile: bool = True,
) -> dict[str, Any]:
    """Measure uncapped chronological matching and a separate optimistic profit bound.

    Ignores all risk/hourly caps and collateral lockup to establish an upper bound on
    what exists in the public tape for the frozen quotes, while STILL enforcing:
    - actual aggressor direction and compatible price,
    - single consumption of every print by `trade_id`,
    - latency, quote expiry, displayed queue (`ahead + extra_ahead`), and `cost_cents`.
    This ceiling is NOT an achievable live strategy; it bounds the maximum volume
    present in the historical tape without extrapolating fills.
    """
    quotes, remaining_print_qty = _validate_inputs(data, tape, verify_profile=verify_profile)
    days_in = list(calendar_days) if calendar_days is not None else []
    days_in.extend(str(q["day"]) for q in quotes)
    study_days = contiguous_calendar_days(days_in)

    daily_contracts: dict[str, Decimal] = {d: D(0) for d in study_days}
    daily_collateral: dict[str, Decimal] = {d: D(0) for d in study_days}
    daily_pnl: dict[str, Decimal] = {d: D(0) for d in study_days}
    tickers_with_fill: set[str] = set()
    prints_used = 0
    total_yes_prints = 0
    total_no_prints = 0
    for rows in tape.values():
        for _st, side, _px, _qty, _uid in rows:
            if side == "yes":
                total_yes_prints += 1
            else:
                total_no_prints += 1

    # Give every compatible print the best possible payout less collateral,
    # free priority and a win, without using outcomes.
    # This mathematical bound applies only to the recorded prints and quotes.
    best_by_print: dict[str, Decimal] = {}
    for q in quotes:
        begin = q["ready"] + case.latency
        end = min(q["expires"], q["ready"] + case.ttl)
        for stamp, side, price, qty, uid in tape[q["ticker"]]:
            if begin < stamp < end and _compatible(q, side, price):
                profit = (D(1) - _cost(q)) * D(str(qty))
                best_by_print[uid] = max(best_by_print.get(uid, D(0)), profit)

    # Walk quotes chronologically; each print can be consumed at most once across all quotes.
    for q in quotes:
        tk = str(q["ticker"])
        cost_pc = _cost(q) + D(case.cost_cents) / D(100)
        fills = match_resting_ask(
            q,
            tape[tk],
            case,
            requested_contracts=D("1000000000"),
            remaining_print_qty=remaining_print_qty,
        )
        qty = sum((f["qty_dec"] for f in fills), D(0))
        if qty > 0:
            tickers_with_fill.add(tk)
            prints_used += len(fills)
            d = str(q["day"])
            daily_contracts[d] += qty
            daily_collateral[d] += qty * cost_pc
            daily_pnl[d] += qty * (D(int(_won(q))) - cost_pc)

    n_days = len(study_days)
    tot_cts = sum(daily_contracts.values(), D(0))
    tot_col = sum(daily_collateral.values(), D(0))
    tot_pnl = sum(daily_pnl.values(), D(0))
    mean_daily_pnl = float(tot_pnl) / n_days if n_days > 0 else 0.0
    return {
        "scenario": asdict(case),
        "is_hypothetical_upper_bound": True,
        "calendar_days": n_days,
        "filled_days": sum(1 for v in daily_contracts.values() if v > 0),
        "zero_trade_days": sum(1 for v in daily_contracts.values() if v == 0),
        "tickers_total": len({q["ticker"] for q in quotes}),
        "tickers_with_eligible_prints": len(tickers_with_fill),
        "total_tape_yes_prints": total_yes_prints,
        "total_tape_no_prints": total_no_prints,
        "eligible_prints_consumed": prints_used,
        "total_eligible_contracts": round(float(tot_cts), 4),
        "total_eligible_collateral_dollars": round(float(tot_col), 4),
        "avg_daily_collateral_dollars": round(float(tot_col) / n_days, 4) if n_days > 0 else 0.0,
        "total_net_dollars": round(float(tot_pnl), 4),
        "all_wins_free_queue_bound_per_day": float(sum(best_by_print.values(), D(0)) / n_days),
        "mean_daily_dollars": round(mean_daily_pnl, 4),
        "mean_daily_return_pct_on_50k": round((mean_daily_pnl / 50000.0) * 100.0, 6),
        "shortfall_vs_1500_per_day_dollars": round(1500.0 - mean_daily_pnl, 4),
        "by_target_day": {
            d: {
                "contracts": round(float(daily_contracts[d]), 4),
                "collateral_dollars": round(float(daily_collateral[d]), 4),
                "net_dollars": round(float(daily_pnl[d]), 4),
            }
            for d in study_days
        },
    }


def run_capacity_study(
    run_dir: Path | str = DEFAULT_RUN_DIR,
    *,
    bankrolls: Sequence[int] = DEFAULT_BANKROLLS,
    scenarios: Sequence[Scenario] = STUDY_EXECUTION_SCENARIOS,
    calendar_days: Sequence[str] | None = None,
    sqlite_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the complete offline capacity study on frozen pilot signals and public tape."""
    signals_data, trades, hashes = load_pilot_artifacts(run_dir, verify_profile=True)
    return run_capacity_study_from_data(
        signals_data,
        trades,
        bankrolls=bankrolls,
        scenarios=scenarios,
        calendar_days=calendar_days,
        hashes=hashes,
        source_dir=str(run_dir),
        sqlite_path=sqlite_path,
    )


def run_capacity_study_from_data(
    signals_data: Mapping[str, Any],
    trades: Mapping[str, Sequence[Sequence[Any]]],
    *,
    bankrolls: Sequence[int] = DEFAULT_BANKROLLS,
    scenarios: Sequence[Scenario] = STUDY_EXECUTION_SCENARIOS,
    calendar_days: Sequence[str] | None = None,
    hashes: Mapping[str, str] | None = None,
    source_dir: str = "in-memory",
    sqlite_path: Path | str | None = None,
    verify_profile: bool = True,
) -> dict[str, Any]:
    """Run the full capacity study directly on in-memory offline fixtures."""
    calendar_days = list(calendar_days or ()) + list(signals_data.get("target_calendar", ()))
    builders = (
        ("unchanged_pilot", False, build_unchanged_pilot_policy),
        ("hypothetical_proportional_pilot", True, build_hypothetical_proportional_policy),
        ("hypothetical_scaling_profile", True, build_hypothetical_scaling_profile_policy),
    )

    tracks: dict[str, dict[str, Any]] = {}
    for track_name, is_hyp, builder in builders:
        by_scenario: dict[str, list[dict[str, Any]]] = {}
        for case in scenarios:
            rows = []
            for b in bankrolls:
                pol = builder(b)
                rows.append(
                    simulate_capacity(
                        signals_data,
                        trades,
                        pol,
                        case,
                        calendar_days=calendar_days,
                        verify_profile=verify_profile,
                    )
                )
            by_scenario[case.name] = rows
        tracks[track_name] = {
            "is_hypothetical": is_hyp,
            "by_scenario": by_scenario,
        }

    ceilings = {
        case.name: compute_tape_liquidity_ceiling(
            signals_data,
            trades,
            case,
            calendar_days=calendar_days,
            verify_profile=verify_profile,
        )
        for case in scenarios
    }

    quotes = signals_data["quotes"]
    study_days = contiguous_calendar_days(
        list(calendar_days or ()) + [str(q["day"]) for q in quotes]
    )
    readonly_db_days: list[str] | None = None
    if sqlite_path is not None:
        readonly_db_days = inspect_sqlite_collection_days_readonly(sqlite_path)

    return {
        "study": "pilot100_offline_capacity_study",
        "validated": False,
        "live_authorized": False,
        "source_dir": source_dir,
        "point_in_time_audit": signals_data.get("point_in_time_audit"),
        "hashes": dict(hashes or {}),
        "target_daily_return_pct": TARGET_DAILY_RETURN_PCT,
        "bankrolls": [int(b) for b in bankrolls],
        "dataset": {
            "signals": len(quotes),
            "tickers": len({q["ticker"] for q in quotes}),
            "public_trades_in_windows": sum(len(v) for v in trades.values()),
            "sweeps": signals_data.get("sweeps"),
            "excluded_sweeps": signals_data.get("excluded_sweeps"),
            "calendar_days": len(study_days),
            "date_range": [study_days[0], study_days[-1]] if study_days else [],
            "readonly_sqlite_collector_days": readonly_db_days,
        },
        "tape_liquidity_ceiling": ceilings,
        "unchanged_pilot": tracks["unchanged_pilot"],
        "hypothetical_scaled_execution": {
            "hypothetical_proportional_pilot": tracks["hypothetical_proportional_pilot"],
            "hypothetical_scaling_profile": tracks["hypothetical_scaling_profile"],
        },
        "limitations": list(DEFAULT_LIMITATIONS),
    }


def format_capacity_report(study: Mapping[str, Any]) -> str:
    """Format a concise, transparent text/markdown summary of the offline capacity study."""
    ds = study["dataset"]
    audit = study.get("point_in_time_audit") or {}
    timing = ("Recorded during signal generation. Historical diagnostics only."
              if audit.get("counts") else "Unavailable. Legacy signal timing is unverified.")
    lines: list[str] = [
        "# Conservative Offline Capacity Study — Frozen Pilot",
        "",
        f"- **Forecast timing audit** — {timing}",
        f"- **Excluded sweeps** — {ds['excluded_sweeps']} of {ds['sweeps']}.",
        f"- **Source:** `{study['source_dir']}` | **Validated:** `{study['validated']}` | **Live authorized:** `{study['live_authorized']}`",
        f"- **Dataset:** {ds['signals']} frozen quotes across {ds['tickers']} tickers, "
        f"{ds['public_trades_in_windows']} public trades, {ds['calendar_days']} contiguous target days "
        f"({ds['date_range'][0]} to {ds['date_range'][1]}).",
        f"- **Benchmark:** Full-account daily return vs **{study['target_daily_return_pct']:.1f}%/day** ($1,500/day at $50,000).",
        "",
        "## 1. Uncapped replay with recorded trade direction, queue and timing",
        "",
        "| Execution Scenario | Filled Days (Zero-Trade) | Eligible Contracts | Total Collateral | Total Net P&L | Mean $/Day | Mean %/Day on $50k | Gap vs $1,500/Day |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, ceil in study["tape_liquidity_ceiling"].items():
        lines.append(
            f"| `{cname}` | {ceil['filled_days']}/{ceil['calendar_days']} ({ceil['zero_trade_days']}) "
            f"| {ceil['total_eligible_contracts']:.2f} "
            f"| ${ceil['total_eligible_collateral_dollars']:.2f} "
            f"| ${ceil['total_net_dollars']:+.2f} "
            f"| ${ceil['mean_daily_dollars']:+.2f} "
            f"| {ceil['mean_daily_return_pct_on_50k']:+.4f}% "
            f"| -${ceil['shortfall_vs_1500_per_day_dollars']:.2f} |"
        )

    primary = study["tape_liquidity_ceiling"].get("displayed_queue")
    if primary:
        lines.extend(["", f"Even with free queue priority, zero fees and every compatible trade winning, "
                      f"the frozen 15-minute quotes could earn at most "
                      f"${primary['all_wins_free_queue_bound_per_day']:.2f} per day on this tape. "
                      "This bound covers only the recorded signal windows."])

    def _append_track_table(title: str, rows: Sequence[Mapping[str, Any]]) -> None:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Bankroll | Target $/Day (3%) | Orders (Filled / Partial) | Contracts Filled / Req | Peak Reserved | Zero-Trade Days | Net P&L | Mean $/Day | Mean %/Day | 95% Boot CI (%/Day) | 95% t-CI (%/Day) | Largest-Win Flip Net |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            bci = r["mean_daily_return_pct_bootstrap_95"]
            tci = r["mean_daily_return_pct_t_ci95"]
            bci_s = f"[{bci[0]:+.4f}%, {bci[1]:+.4f}%]" if bci[0] is not None else "n/a"
            tci_s = f"[{tci[0]:+.4f}%, {tci[1]:+.4f}%]" if tci[0] is not None else "n/a"
            lines.append(
                f"| ${r['bankroll_dollars']:,.0f} "
                f"| ${r['target_daily_dollars']:,.2f} "
                f"| {r['orders']} ({r['fills']} / {r['orders_partially_filled']}) "
                f"| {r['filled_contracts']:.2f} / {r['requested_contracts']:.0f} "
                f"| ${r['max_reserved_dollars']:,.2f} "
                f"| {r['zero_trade_days']}/{r['calendar_days']} "
                f"| ${r['net_dollars']:+.2f} "
                f"| ${r['mean_daily_dollars']:+.2f} "
                f"| {r['mean_daily_return_pct']:+.4f}% "
                f"| {bci_s} "
                f"| {tci_s} "
                f"| ${r['net_dollars_if_largest_win_flips']:+.2f} |"
            )

    _append_track_table(
        "2. Unchanged Frozen Pilot (`displayed_queue` — Primary)",
        study["unchanged_pilot"]["by_scenario"]["displayed_queue"],
    )
    if "slow_and_costly" in study["unchanged_pilot"]["by_scenario"]:
        _append_track_table(
            "2b. Unchanged Frozen Pilot (`slow_and_costly` — 30s Delay, +10 Queue, 2c Adverse Cost)",
            study["unchanged_pilot"]["by_scenario"]["slow_and_costly"],
        )

    hyp = study["hypothetical_scaled_execution"]
    _append_track_table(
        "3. EXPLICITLY HYPOTHETICAL Scaled Execution — Proportional Pilot Caps (`displayed_queue`)",
        hyp["hypothetical_proportional_pilot"]["by_scenario"]["displayed_queue"],
    )
    if "slow_and_costly" in hyp["hypothetical_proportional_pilot"]["by_scenario"]:
        _append_track_table(
            "3b. EXPLICITLY HYPOTHETICAL — Proportional Pilot Caps (`slow_and_costly`)",
            hyp["hypothetical_proportional_pilot"]["by_scenario"]["slow_and_costly"],
        )
    _append_track_table(
        "4. EXPLICITLY HYPOTHETICAL Scaled Execution — ScalingProfile Caps (`displayed_queue`)",
        hyp["hypothetical_scaling_profile"]["by_scenario"]["displayed_queue"],
    )
    if "slow_and_costly" in hyp["hypothetical_scaling_profile"]["by_scenario"]:
        _append_track_table(
            "4b. EXPLICITLY HYPOTHETICAL — ScalingProfile Caps (`slow_and_costly`)",
            hyp["hypothetical_scaling_profile"]["by_scenario"]["slow_and_costly"],
        )

    lines.extend(
        [
            "",
            "## 5. Execution & Adverse-Cost Stress Matrix (`$100` vs `$50,000`)",
            "",
            "| Track | Scenario | $100 Net (%/Day) | $50k Filled Cts | $50k Net ($/Day) | $50k Mean %/Day | $50k 95% t-CI (%/Day) | $50k Settled DD |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    stress_tracks = (
        ("unchanged_pilot", study["unchanged_pilot"]),
        ("hyp_proportional", hyp["hypothetical_proportional_pilot"]),
        ("hyp_scaling_profile", hyp["hypothetical_scaling_profile"]),
    )
    for tlabel, tdata in stress_tracks:
        for sname, srows in tdata["by_scenario"].items():
            r100 = next((r for r in srows if r["bankroll_dollars"] == 100.0), None)
            r50k = next((r for r in srows if r["bankroll_dollars"] == 50000.0), None)
            if r100 is None or r50k is None:
                continue
            tci = r50k["mean_daily_return_pct_t_ci95"]
            tci_s = f"[{tci[0]:+.4f}%, {tci[1]:+.4f}%]" if tci[0] is not None else "n/a"
            lines.append(
                f"| `{tlabel}` | `{sname}` "
                f"| ${r100['net_dollars']:+.2f} ({r100['mean_daily_return_pct']:+.4f}%) "
                f"| {r50k['filled_contracts']:.2f} "
                f"| ${r50k['net_dollars']:+.2f} (${r50k['mean_daily_dollars']:+.2f}) "
                f"| {r50k['mean_daily_return_pct']:+.4f}% "
                f"| {tci_s} "
                f"| ${r50k['settled_drawdown_dollars']:.2f} |"
            )

    lines.extend(["", "## 6. Key Limitations & Non-Validation Notice", ""])
    for item in study["limitations"]:
        lines.append(f"- {item}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Conservative offline capacity study on frozen pilot100 artifacts (read-only)."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Path to frozen pilot100 run folder containing signals.json and tape.json",
    )
    parser.add_argument(
        "--sqlite-readonly",
        type=Path,
        default=None,
        help="Optional SQLite DB path for read-only collector-day metadata cross-check",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured JSON instead of markdown summary",
    )
    args = parser.parse_args(argv)
    result = run_capacity_study(
        args.run_dir,
        sqlite_path=args.sqlite_readonly,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_capacity_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
