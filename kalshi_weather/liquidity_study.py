"""Offline liquidity-aware prospective order-sizing research on frozen `expanded_dec16`.

Compares a single predeclared prospective size rule (no parameter tuning) against both the
full baseline and a coverage-matched baseline on `data/pilot100/expanded_dec16` using the
existing `capacity_study` simulator and its `liquidity_clip` quote hook:

- **Predeclared rule (`clip`)**: For each candidate quote at timestamp `ready`, clip order
  size to at most `floor(10% * V_15m)`, where `V_15m` is previously observed same-ticker
  public contract volume strictly inside `[ready - 900s, ready)`. If the preceding 15-minute
  window `[ready - 900s, ready]` is not fully covered without gaps by the actually fetched
  tape segments (`pilot100.tape.windows`), set `liquidity_clip = 0` (blocked).
- **Coverage-matched baseline (`coverage_matched_baseline`)**: Identical budgets, calendar,
  and coverage gate (`liquidity_clip = 0` whenever `[ready - 900s, ready]` lacks full tape
  coverage), but omits the 10% volume cap on fully covered quotes. Isolates the pure 10%
  sizing rule from the `pilot100.tape.windows` coverage-selection artifact.
- **Full baseline (`baseline`)**: Unmodified frozen quotes (no `liquidity_clip`), identical
  budgets and eight contiguous calendar dates (`2026-12-08` through `2026-12-15`).

Strict offline, anti-lookahead, and accounting invariants:
- Strictly offline and read-only: never accesses network, credentials, `.env`, shared DBs,
  or live/demo order endpoints, and never writes to the run directory.
- Uses ONLY tape segments actually covered (`pilot100.tape.windows`), never current
  (`stamp == ready`) or later (`stamp > ready`) prints, and never future outcomes.
- Identical risk/order budgets across all three tracks for `$100`, `$5,000`, and `$50,000`
  under `displayed_queue` and `slow_and_costly`.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from kalshi_weather import capacity_study as cap
from kalshi_weather import expanded_replay as er
from kalshi_weather.pilot100.replay import Scenario
from kalshi_weather.pilot100.tape import windows as tape_windows

D = Decimal

DEFAULT_RUN_DIR = Path("data/pilot100/expanded_dec16")
DEFAULT_BANKROLLS: tuple[int, ...] = (100, 5000, 50000)
DEFAULT_SCENARIO_NAMES: tuple[str, ...] = ("displayed_queue", "slow_and_costly")

# Predeclared prospective rule parameters (fixed before evaluation; never tuned).
LOOKBACK_SECONDS: float = 900.0  # 15 minutes
CLIP_VOLUME_FRACTION: Decimal = D("0.10")  # at most 10% of preceding 15m public volume

TRACK_ORDER: tuple[str, ...] = (
    "baseline",
    "coverage_matched_baseline",
    "clip",
)

LIQUIDITY_STUDY_LIMITATIONS: tuple[str, ...] = (
    "Coverage-window selection artifact: `pilot100.tape.windows` starts each ticker's fetched "
    "tape at `floor(min(ready))` (the first candidate quote on that ticker), so the first "
    "quote on every ticker (277 quotes) plus 55 partial-coverage quotes (<900s after first "
    "quote) cannot have 15 minutes of prior tape. Comparing `clip` directly to `baseline` "
    "without `coverage_matched_baseline` confounds sizing with dropping those 332 early quotes.",
    "High path-dependency and binary concentration across only 8 calendar dates overlapping "
    "development: single `KXRAIN` markets swinging hundreds of dollars (e.g., `CMH` -$266 "
    "dropped by coverage, `ABQ` +$625 unlocked in `coverage_matched_baseline`, `SFO` -$449 "
    "shrunk by `clip`) dominate aggregate P&L and leave 95% t-intervals wide and crossing zero.",
    "Severe opportunity starvation on thin temperature markets: under a fixed 10% 15-minute "
    "volume cap, any ticker with <10 contracts traded in the prior 15 minutes receives "
    "`clip = 0`, zeroing out 86.4% of all candidates (and 94.8% of `TEMP_LONGSHOT_SELL`) "
    "and leaving a $50,000 account with only ~$320–$329 peak reserved capital.",
    "Historical tape replay assumptions: fills rely on displayed snapshot-completion queue "
    "(`ahead`), zero standard quadratic maker fees, settlement-only exits, and observed public "
    "prints consumed at most once; prints cannot prove post-only acceptance, true arrival queue "
    "rank, cancel-race survival, or counterfactual market impact.",
    "Offline research only: validated=False and live_authorized=False; no parameter tuning "
    "was performed and no independent forward performance has been established.",
)


@dataclass(frozen=True)
class QuoteCoverageDiagnostic:
    """Strictly causal preceding-window tape coverage and volume audit for one quote."""

    ticker: str
    ready: float
    window_start: float
    window_end: float
    covered_seconds: float
    full_coverage: bool
    coverage_status: str  # "full", "partial_gap", or "uncovered"
    observed_volume_contracts: Decimal
    liquidity_clip: int


def merge_covered_segments(
    segments: Sequence[tuple[float, float]] | Sequence[Sequence[float]],
) -> tuple[tuple[float, float], ...]:
    """Validate, sort, and merge overlapping or touching covered `[start, end]` intervals."""
    normalized: list[tuple[float, float]] = []
    for seg in segments:
        if len(seg) != 2:
            raise ValueError(f"Covered segment must have 2 bounds, got {seg!r}")
        lo, hi = float(seg[0]), float(seg[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"Invalid covered segment bounds: ({lo!r}, {hi!r})")
        normalized.append((lo, hi))
    if not normalized:
        return ()
    normalized.sort()
    merged: list[tuple[float, float]] = [normalized[0]]
    for lo, hi in normalized[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def build_covered_segments_from_windows(
    data: Mapping[str, Any],
) -> dict[str, tuple[tuple[float, float], ...]]:
    """Derive actual covered tape segments per ticker directly from `pilot100.tape.windows`."""
    raw = tape_windows(dict(data))
    return {
        str(tk): merge_covered_segments([(float(bounds[0]), float(bounds[1]))])
        for tk, bounds in raw.items()
    }


def _interval_coverage(
    merged_segments: Sequence[tuple[float, float]],
    window_start: float,
    window_end: float,
) -> tuple[bool, float]:
    """Return `(is_fully_covered_without_gaps, covered_seconds)` for `[window_start, window_end]`."""
    if window_end <= window_start:
        raise ValueError("window_end must be strictly greater than window_start")
    covered = 0.0
    full = False
    for seg_lo, seg_hi in merged_segments:
        if seg_hi <= window_start:
            continue
        if seg_lo >= window_end:
            break
        if seg_lo <= window_start and window_end <= seg_hi:
            full = True
        ov_lo = max(seg_lo, window_start)
        ov_hi = min(seg_hi, window_end)
        if ov_hi > ov_lo:
            covered += ov_hi - ov_lo
    return full, covered


def _stamp_in_segments(
    merged_segments: Sequence[tuple[float, float]],
    stamp: float,
) -> bool:
    """Return True iff `stamp` lies within one of the closed merged covered segments."""
    for seg_lo, seg_hi in merged_segments:
        if stamp < seg_lo:
            return False
        if seg_lo <= stamp <= seg_hi:
            return True
    return False


def compute_preceding_volume_and_clip(
    *,
    ticker: str,
    ready: float,
    trades: Sequence[Sequence[Any]],
    trade_timestamps: Sequence[float],
    merged_segments: Sequence[tuple[float, float]],
    lookback_seconds: float = LOOKBACK_SECONDS,
    volume_fraction: Decimal = CLIP_VOLUME_FRACTION,
) -> QuoteCoverageDiagnostic:
    """Compute strictly causal preceding public contract volume and integer `liquidity_clip`.

    Rules enforced:
    - Window is `[ready - lookback_seconds, ready)`.
    - Current (`stamp == ready`) and later (`stamp > ready`) prints are NEVER counted.
    - Prints before `ready - lookback_seconds` are NEVER counted.
    - Only tape segments actually covered (`merged_segments`) are valid. Any leading,
      interior, or trailing gap inside `[ready - lookback_seconds, ready]` yields
      `full_coverage=False` and `liquidity_clip=0`.
    - When fully covered, `liquidity_clip = floor(volume_fraction * observed_volume)` using
      exact `Decimal` arithmetic.
    """
    if not math.isfinite(ready):
        raise ValueError(f"Non-finite ready timestamp: {ready!r}")
    if not math.isfinite(lookback_seconds) or lookback_seconds <= 0.0:
        raise ValueError(f"lookback_seconds must be finite and > 0, got {lookback_seconds!r}")
    if not isinstance(volume_fraction, Decimal) or not volume_fraction.is_finite() or volume_fraction < 0:
        raise ValueError(f"volume_fraction must be finite non-negative Decimal, got {volume_fraction!r}")

    w_start = float(ready) - float(lookback_seconds)
    w_end = float(ready)
    full_cov, cov_sec = _interval_coverage(merged_segments, w_start, w_end)

    if full_cov:
        status = "full"
    elif cov_sec > 0.0:
        status = "partial_gap"
    else:
        status = "uncovered"

    # Even for diagnostic volume reporting, strictly restrict to [w_start, ready) AND covered segments.
    obs_vol = D(0)
    if cov_sec > 0.0 and trades:
        idx = bisect_left(trade_timestamps, w_start)
        n = len(trades)
        while idx < n:
            stamp, _side, _px, qty, _uid = trades[idx]
            stamp_f = float(stamp)
            if stamp_f >= w_end:  # NEVER current (== ready) or later (> ready) prints!
                break
            if stamp_f >= w_start and _stamp_in_segments(merged_segments, stamp_f):
                obs_vol += D(str(qty))
            idx += 1

    if not full_cov:
        clip = 0
    else:
        clip = int((obs_vol * volume_fraction) // D(1))

    return QuoteCoverageDiagnostic(
        ticker=ticker,
        ready=w_end,
        window_start=w_start,
        window_end=w_end,
        covered_seconds=round(cov_sec, 6),
        full_coverage=full_cov,
        coverage_status=status,
        observed_volume_contracts=obs_vol,
        liquidity_clip=clip,
    )


def build_study_policy(bankroll_dollars: int) -> cap.CapacityPolicy:
    """Build identical proportional risk/order budgets matching `expanded_replay.study`."""
    base = cap.build_hypothetical_proportional_policy(bankroll_dollars)
    return replace(
        base,
        name="expanded_maker",
        max_contracts_per_order=1 if int(bankroll_dollars) == 100 else None,
        description=(
            "Research only. 1% market, 2% region, 5% open and daily, "
            "80% floor, 10 orders/hour. One contract maximum at $100."
        ),
    )


def _policy_budget_snapshot(policy: cap.CapacityPolicy) -> dict[str, Any]:
    """Serialize exact policy budget fields for identical-budget verification."""
    return {
        "bankroll_dollars": str(policy.bankroll_dollars),
        "market_cap_dollars": str(policy.market_cap_dollars),
        "region_cap_dollars": str(policy.region_cap_dollars),
        "open_risk_cap_dollars": str(policy.open_risk_cap_dollars),
        "daily_loss_cap_dollars": str(policy.daily_loss_cap_dollars),
        "equity_floor_dollars": str(policy.equity_floor_dollars),
        "hourly_order_limit": policy.hourly_order_limit,
        "fixed_single_contract": policy.fixed_single_contract,
        "kelly_fraction_high": policy.kelly_fraction_high,
        "kelly_fraction_low": policy.kelly_fraction_low,
        "max_contracts_per_order": policy.max_contracts_per_order,
    }


def _validate_expanded_dataset(
    data: Mapping[str, Any],
    cases: Sequence[Scenario],
) -> list[str]:
    """Validate frozen expanded research dataset invariants (identical to `expanded_replay.study`)."""
    profile = data.get("profile") or {}
    if (
        profile.get("research_only") is not True
        or profile.get("live_authorized") is not False
        or not (data.get("point_in_time_audit") or {}).get("counts")
        or not data.get("target_calendar")
    ):
        raise ValueError("Missing research-only profile, point-in-time audit, or frozen calendar")
    calendar = [str(d) for d in data["target_calendar"]]
    if calendar != cap.contiguous_calendar_days(calendar):
        raise ValueError("Calendar must be contiguous and include zero-signal days")
    for q in data.get("quotes", ()):
        if (
            str(q["day"]) not in calendar
            or q.get("side") not in ("bid", "ask")
            or not 0 <= q["ready"] - q["snapshot"] <= 601
            or not q["ready"] < q["expires"] <= q["settle"]
            or not 0 <= q["bid"] < q["ask"] <= 1
            or not (
                q["bid"] < q["limit"] <= q["ask"]
                if q["side"] == "ask"
                else q["bid"] <= q["limit"] < q["ask"]
            )
        ):
            raise ValueError(f"Invalid research quote: {q!r}")
    max_ttl = data.get("max_ttl")
    for case in cases:
        if max_ttl is None or case.ttl > max_ttl:
            raise ValueError(f"Insufficient tape coverage for scenario {case.name} (ttl={case.ttl})")
    return calendar


def annotate_quotes_for_tracks(
    data: Mapping[str, Any],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    *,
    covered_segments: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    lookback_seconds: float = LOOKBACK_SECONDS,
    volume_fraction: Decimal = CLIP_VOLUME_FRACTION,
) -> tuple[dict[str, dict[str, Any]], list[QuoteCoverageDiagnostic]]:
    """Produce quote datasets for `baseline`, `coverage_matched_baseline`, and `clip`."""
    if covered_segments is None:
        seg_map = build_covered_segments_from_windows(data)
    else:
        seg_map = {str(tk): merge_covered_segments(segs) for tk, segs in covered_segments.items()}

    # Pre-index sorted timestamps per ticker once for deterministic bisect lookups.
    ts_by_ticker: dict[str, list[float]] = {}
    for tk, rows in tape.items():
        stamps = [float(r[0]) for r in rows]
        if any(stamps[i] > stamps[i + 1] for i in range(len(stamps) - 1)):
            raise ValueError(f"Unordered tape rows for {tk}")
        ts_by_ticker[str(tk)] = stamps

    baseline_quotes: list[dict[str, Any]] = []
    cov_matched_quotes: list[dict[str, Any]] = []
    clip_quotes: list[dict[str, Any]] = []
    diagnostics: list[QuoteCoverageDiagnostic] = []

    for q in data["quotes"]:
        tk = str(q["ticker"])
        diag = compute_preceding_volume_and_clip(
            ticker=tk,
            ready=float(q["ready"]),
            trades=tape.get(tk, ()),
            trade_timestamps=ts_by_ticker.get(tk, ()),
            merged_segments=seg_map.get(tk, ()),
            lookback_seconds=lookback_seconds,
            volume_fraction=volume_fraction,
        )
        diagnostics.append(diag)

        q_base = dict(q)
        q_base.pop("liquidity_clip", None)
        baseline_quotes.append(q_base)

        q_cov = dict(q_base)
        if not diag.full_coverage:
            q_cov["liquidity_clip"] = 0
        cov_matched_quotes.append(q_cov)

        q_clip = dict(q_base)
        q_clip["liquidity_clip"] = diag.liquidity_clip
        clip_quotes.append(q_clip)

    variants = {
        "baseline": {**data, "quotes": baseline_quotes},
        "coverage_matched_baseline": {**data, "quotes": cov_matched_quotes},
        "clip": {**data, "quotes": clip_quotes},
    }
    return variants, diagnostics


def verify_reservation_timeline(ledger, policy, case):
    """Rebuild risk from a sorted schedule, independent of the simulator's heap.

    Starts reserve the entire request. Expiry frees just the unfilled balance.
    A filled remainder is unavailable until the receipt. Releases precede
    decisions at the same timestamp, preserving submission order within a sweep.
    """
    events = []
    previous = -math.inf
    for i, row in enumerate(ledger):
        start, expiry, settle = row["ready"], row["cancel_at"], row["settle"]
        received = row.get("available_at", settle)
        if (not all(type(t) in (int,float) and math.isfinite(t) for t in (start,expiry,settle,received))
                or not previous <= start < expiry <= settle <= received
                or expiry != min(row["expires"], start+case.ttl)):
            raise AssertionError("Invalid reservation clock")
        previous = start
        n = row["requested_contracts"]
        bid = row.get("side","ask") == "bid"
        px = D(str(row["limit"]))
        unit = (px if bid else 1-px) + D(case.cost_cents)/100
        if (type(n) is not int or n < 1 or not 0 < px < 1 or row.get("side","ask") not in ("bid","ask")
                or row["result"] not in ("yes","no") or not row["ticker"] or not row["region"]):
            raise AssertionError("Invalid order economics")
        filled = D(0)
        for fill in row["fills"]:
            size = D(str(fill["qty"]))
            if not (start+case.latency < fill["time"] < expiry and 0 < size <= n-filled):
                raise AssertionError("Invalid fill clock or quantity")
            filled += size
        won = row["result"] == ("yes" if bid else "no")
        pnl = filled * (int(won)-unit)
        events.append((start, 1, i, n*unit, D(0)))
        events.append((expiry, 0, i, -(n-filled)*unit, D(0)))
        if filled:
            events.append((received, 0, i, -filled*unit, pnl))

    open_by_market, regions, losses = Counter(), Counter(), Counter()
    recent = deque()
    total = peak = D(0)
    equity = policy.bankroll_dollars
    for at, opening, i, delta, pnl in sorted(events):
        row = ledger[i]
        tk, region = row["ticker"], row["region"]
        day = int(at//86400)
        if opening:
            while recent and recent[0] <= at-3600:
                recent.popleft()
            recent.append(at)
            if policy.hourly_order_limit is not None and len(recent)>policy.hourly_order_limit:
                raise AssertionError("Rolling order budget exceeded")
            if open_by_market[tk] or delta>policy.market_cap_dollars:
                raise AssertionError("Overlapping or oversized market position")
        open_by_market[tk] += delta
        regions[region] += delta
        total += delta
        equity += pnl
        if pnl < 0:
            # No earlier decisions may be amended when a late result arrives.
            losses[day] -= pnl
        peak = max(peak,total)
        if min(open_by_market[tk],regions[region],total) < 0:
            raise AssertionError("Negative collateral")
        if opening and (regions[region] > policy.region_cap_dollars or total > policy.open_risk_cap_dollars
                        or total+losses[day] > policy.daily_loss_cap_dollars
                        or equity-total < max(D(0),policy.equity_floor_dollars)):
            raise AssertionError("Entry exceeds regional, portfolio, loss or cash budget")
    if total or any(regions.values()) or any(open_by_market.values()):
        raise AssertionError("Unreleased risk")
    return peak


def verify_ledger_budget_accounting(
    *,
    result: Mapping[str, Any],
    ledger: Sequence[Mapping[str, Any]],
    policy: cap.CapacityPolicy,
    case: Scenario,
) -> None:
    """Assert exact collateral, clip, cap, and P&L conservation invariants on one simulated run."""
    peak = verify_reservation_timeline(ledger, policy, case)
    if round(float(peak), 4) != float(result["max_reserved_dollars"]):
        raise AssertionError("Reported peak differs from reconstructed collateral")
    cost_adj = D(case.cost_cents) / D(100)
    total_net = D(0)
    total_req = 0
    total_filled = D(0)

    for order in ledger:
        req = int(order["requested_contracts"])
        if req < 1:
            raise AssertionError(f"Submitted order must request >= 1 contract, got {req}")
        if "liquidity_clip" in order:
            clip_val = order["liquidity_clip"]
            if type(clip_val) is not int or clip_val < 1:
                raise AssertionError(f"Submitted order had invalid liquidity_clip={clip_val!r}")
            if req > clip_val:
                raise AssertionError(f"Order requested {req} > liquidity_clip {clip_val}")
        if policy.max_contracts_per_order is not None and req > policy.max_contracts_per_order:
            raise AssertionError(
                f"Order requested {req} > policy.max_contracts_per_order {policy.max_contracts_per_order}"
            )

        px = D(str(order["limit"]))
        base_cost = px if order.get("side") == "bid" else D(1) - px
        cost_pc = base_cost + cost_adj
        expected_reserved = cost_pc * D(req)
        if expected_reserved > policy.market_cap_dollars:
            raise AssertionError(
                f"Order reserved {expected_reserved} > market_cap {policy.market_cap_dollars}"
            )
        if abs(float(expected_reserved) - float(order["risk_reserved"])) > 1e-6:
            raise AssertionError("Order risk_reserved disagrees with exact Decimal cost * requested_contracts")

        qty_filled = sum((D(str(f["qty"])) for f in order["fills"]), D(0))
        if qty_filled > D(req):
            raise AssertionError(f"Order filled {qty_filled} > requested {req}")
        won = order["result"] == ("yes" if order.get("side") == "bid" else "no")
        expected_pnl = qty_filled * (D(int(won)) - cost_pc)
        if abs(float(expected_pnl) - float(order["net"])) > 1e-6:
            raise AssertionError("Order net P&L disagrees with exact Decimal settlement math")

        total_net += expected_pnl
        total_req += req
        total_filled += qty_filled

    if float(result["max_reserved_dollars"]) > float(policy.open_risk_cap_dollars) + 1e-9:
        raise AssertionError(
            f"Peak reserved {result['max_reserved_dollars']} exceeded open_risk_cap {policy.open_risk_cap_dollars}"
        )
    if abs(float(total_net) - float(result["net_dollars"])) > 1e-4:
        raise AssertionError("Ledger net P&L sum disagrees with portfolio net_dollars")
    if abs(sum(float(v) for v in result["by_target_day_dollars"].values()) - float(result["net_dollars"])) > 1e-4:
        raise AssertionError("Daily P&L sum disagrees with portfolio net_dollars")
    if int(round(float(result["requested_contracts"]))) != total_req:
        raise AssertionError("Ledger requested_contracts sum disagrees with portfolio summary")
    if abs(float(total_filled) - float(result["filled_contracts"])) > 1e-3:
        raise AssertionError("Ledger filled_contracts sum disagrees with portfolio summary")


def _select_causality_cutoffs(quotes: Sequence[Mapping[str, Any]]) -> list[float]:
    """Select deterministic cutoffs spanning before-first-settlement and interior settlement times."""
    settles = sorted({float(cap.available_at(q)) for q in quotes})
    if not settles:
        return []
    cutoffs: list[float] = [settles[0] - 1.0]
    if len(settles) >= 2:
        for frac in (0.0, 0.25, 0.50, 0.75):
            idx = min(len(settles) - 2, int(frac * (len(settles) - 1)))
            c = settles[idx]
            if c not in cutoffs:
                cutoffs.append(c)
    return sorted(cutoffs)


def _order_decisions_up_to(
    ledger: Sequence[Mapping[str, Any]],
    cutoff: float,
) -> list[tuple[Any, ...]]:
    """Extract exact order decisions with `ready <= cutoff` for causal invariance checks."""
    return [
        (
            str(o["ticker"]),
            float(o["ready"]),
            str(o["side"]),
            float(o["limit"]),
            int(o["requested_contracts"]),
            round(float(o["risk_reserved"]), 8),
            o.get("liquidity_clip"),
            float(o["filled"]),
            tuple(
                (float(f["time"]), float(f["qty"]), str(f["trade_id"]), float(f["print_price"]))
                for f in o["fills"]
            ),
        )
        for o in ledger
        if float(o["ready"]) <= cutoff
    ]


def verify_no_lookahead(
    data: Mapping[str, Any],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    *,
    covered_segments: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    lookback_seconds: float = LOOKBACK_SECONDS,
    volume_fraction: Decimal = CLIP_VOLUME_FRACTION,
    bankrolls: Sequence[int] = (100, 50000),
    cutoffs: Sequence[float] | None = None,
) -> bool:
    """Programmatically verify zero lookahead in clips, post-cancel prints, and future outcomes.

    Checks:
    1. **Clip causality**: injecting huge prints at `stamp == T` and `stamp > T` never changes
       any quote's `(full_coverage, observed_volume_contracts, liquidity_clip)` for `ready <= T`
       (checked per-ticker at `max(ready)` and at every cutoff `T`).
    2. **Post-cancel print invariance**: appending huge trades strictly after every ticker's
       final `cancel_at` (without changing outcomes) leaves all clips and every simulated order,
       fill, contract count, peak reserved, and net P&L bit-for-bit identical across all 3 tracks.
    3. **Multi-cutoff future-outcome causality**: across several cutoffs `T` (including strictly
       before the first available result), flipping `result` ONLY for quotes with `available_at > T` leaves
       every order decision with `ready <= T` bit-for-bit identical across all 3 tracks (while
       allowing past settled outcomes `available_at <= T` to legitimately update equity/budgets).
    """
    primary_case = cap.STUDY_EXECUTION_SCENARIOS[0]
    seg_map = (
        build_covered_segments_from_windows(data)
        if covered_segments is None
        else {str(tk): merge_covered_segments(segs) for tk, segs in covered_segments.items()}
    )

    base_variants, base_diags = annotate_quotes_for_tracks(
        data,
        tape,
        covered_segments=seg_map,
        lookback_seconds=lookback_seconds,
        volume_fraction=volume_fraction,
    )

    max_ready_by_tk: dict[str, float] = {}
    max_cancel_by_tk: dict[str, float] = {}
    for q in data["quotes"]:
        tk = str(q["ticker"])
        r = float(q["ready"])
        c = min(float(q["expires"]), r + primary_case.ttl)
        max_ready_by_tk[tk] = max(max_ready_by_tk.get(tk, -1.0), r)
        max_cancel_by_tk[tk] = max(max_cancel_by_tk.get(tk, -1.0), c)

    # Check 1: Full clip invariance against current (stamp == max_ready) and later prints per ticker.
    mut_tape_curr: dict[str, list[list[Any]]] = {
        str(tk): [list(row) for row in rows] for tk, rows in tape.items()
    }
    for tk, rows in mut_tape_curr.items():
        mr = max_ready_by_tk.get(tk)
        if mr is not None:
            rows.append([mr, "yes", 0.50, 99999.0, f"no-lookahead-exact-ready-{tk}"])
            rows.append([mr + 0.5, "no", 0.50, 99999.0, f"no-lookahead-after-ready-{tk}"])
            rows.sort()

    _, mut_diags_curr = annotate_quotes_for_tracks(
        data,
        mut_tape_curr,
        covered_segments=seg_map,
        lookback_seconds=lookback_seconds,
        volume_fraction=volume_fraction,
    )
    if [(d.full_coverage, d.observed_volume_contracts, d.liquidity_clip) for d in base_diags] != [
        (d.full_coverage, d.observed_volume_contracts, d.liquidity_clip) for d in mut_diags_curr
    ]:
        return False

    # Pre-run base ledgers once per (bankroll, track) for Checks 2 and 3.
    calendar = [str(d) for d in data["target_calendar"]]
    base_sims: dict[tuple[int, str], dict[str, Any]] = {}
    for bank in bankrolls:
        pol = build_study_policy(int(bank))
        for track in TRACK_ORDER:
            base_sims[(int(bank), track)] = cap.simulate_capacity(
                base_variants[track],
                tape,
                pol,
                primary_case,
                calendar_days=calendar,
                verify_profile=False,
                include_ledger=True,
            )

    # Check 2: Full end-to-end invariance against post-cancel prints ALONE (outcomes untouched).
    mut_tape_post: dict[str, list[list[Any]]] = {
        str(tk): [list(row) for row in rows] for tk, rows in tape.items()
    }
    for tk, rows in mut_tape_post.items():
        mc = max_cancel_by_tk.get(tk)
        if mc is not None:
            rows.append([mc + 60.0, "yes", 0.99, 50000.0, f"no-lookahead-post-cancel-{tk}"])
            rows.append([mc + 61.0, "no", 0.01, 50000.0, f"no-lookahead-post-cancel-no-{tk}"])
            rows.sort()

    post_variants, post_diags = annotate_quotes_for_tracks(
        data,
        mut_tape_post,
        covered_segments=seg_map,
        lookback_seconds=lookback_seconds,
        volume_fraction=volume_fraction,
    )
    if [(d.full_coverage, d.observed_volume_contracts, d.liquidity_clip) for d in base_diags] != [
        (d.full_coverage, d.observed_volume_contracts, d.liquidity_clip) for d in post_diags
    ]:
        return False

    for bank in bankrolls:
        pol = build_study_policy(int(bank))
        for track in TRACK_ORDER:
            r0 = base_sims[(int(bank), track)]
            r1 = cap.simulate_capacity(
                post_variants[track],
                mut_tape_post,
                pol,
                primary_case,
                calendar_days=calendar,
                verify_profile=False,
                include_ledger=True,
            )
            for field in (
                "orders",
                "fills",
                "requested_contracts",
                "filled_contracts",
                "max_reserved_dollars",
                "net_dollars",
            ):
                if r0[field] != r1[field]:
                    return False
            if _order_decisions_up_to(r0["ledger"], float("inf")) != _order_decisions_up_to(
                r1["ledger"], float("inf")
            ):
                return False

    # Check 3: Multi-cutoff future-outcome causality (including strictly before first settlement).
    selected_cutoffs = list(cutoffs) if cutoffs is not None else _select_causality_cutoffs(data["quotes"])
    for cutoff in selected_cutoffs:
        # 3a. Clip causality up to cutoff T against prints at stamp == T and stamp > T.
        mut_tape_cut: dict[str, list[list[Any]]] = {
            str(tk): [list(row) for row in rows] for tk, rows in tape.items()
        }
        for tk, rows in mut_tape_cut.items():
            rows.append([cutoff, "yes", 0.50, 99999.0, f"cut-exact-{cutoff}-{tk}"])
            rows.append([cutoff + 0.5, "no", 0.50, 99999.0, f"cut-after-{cutoff}-{tk}"])
            rows.sort()
        _, cut_diags = annotate_quotes_for_tracks(
            data,
            mut_tape_cut,
            covered_segments=seg_map,
            lookback_seconds=lookback_seconds,
            volume_fraction=volume_fraction,
        )
        for d0, d1 in zip(base_diags, cut_diags):
            if d0.ready <= cutoff and (
                d0.full_coverage,
                d0.observed_volume_contracts,
                d0.liquidity_clip,
            ) != (
                d1.full_coverage,
                d1.observed_volume_contracts,
                d1.liquidity_clip,
            ):
                return False

        # 3b. Flip outcomes ONLY for quotes settling strictly after cutoff (`available_at > cutoff`)
        #     and verify every order decision with `ready <= cutoff` is identical across all 3 tracks.
        flipped_quotes = [
            (
                {**q, "result": ("no" if q["result"] == "yes" else "yes")}
                if float(cap.available_at(q)) > cutoff
                else dict(q)
            )
            for q in data["quotes"]
        ]
        flipped_data = {**data, "quotes": flipped_quotes}
        flipped_variants, _ = annotate_quotes_for_tracks(
            flipped_data,
            tape,
            covered_segments=seg_map,
            lookback_seconds=lookback_seconds,
            volume_fraction=volume_fraction,
        )
        for bank in bankrolls:
            pol = build_study_policy(int(bank))
            for track in TRACK_ORDER:
                r0 = base_sims[(int(bank), track)]
                r1 = cap.simulate_capacity(
                    flipped_variants[track],
                    tape,
                    pol,
                    primary_case,
                    calendar_days=calendar,
                    verify_profile=False,
                    include_ledger=True,
                )
                if _order_decisions_up_to(r0["ledger"], cutoff) != _order_decisions_up_to(
                    r1["ledger"], cutoff
                ):
                    return False

    return True


def _summarize_coverage(
    quotes: Sequence[Mapping[str, Any]],
    diagnostics: Sequence[QuoteCoverageDiagnostic],
) -> dict[str, Any]:
    """Summarize tape coverage and clip eligibility overall and by strategy segment."""
    status_counts = Counter(d.coverage_status for d in diagnostics)
    full_vol_zero = sum(1 for d in diagnostics if d.full_coverage and d.observed_volume_contracts == 0)
    full_clip_zero = sum(1 for d in diagnostics if d.full_coverage and d.liquidity_clip == 0)
    full_clip_pos = sum(1 for d in diagnostics if d.full_coverage and d.liquidity_clip >= 1)
    pos_clips = sorted(d.liquidity_clip for d in diagnostics if d.liquidity_clip >= 1)

    by_seg: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total_candidates": 0,
            "full_coverage": 0,
            "partial_gap": 0,
            "uncovered": 0,
            "full_with_vol_gt_0": 0,
            "clip_ge_1": 0,
        }
    )
    for q, d in zip(quotes, diagnostics):
        seg = er.segment(q)
        row = by_seg[seg]
        row["total_candidates"] += 1
        if d.coverage_status == "full":
            row["full_coverage"] += 1
        elif d.coverage_status == "partial_gap":
            row["partial_gap"] += 1
        else:
            row["uncovered"] += 1
        if d.full_coverage and d.observed_volume_contracts > 0:
            row["full_with_vol_gt_0"] += 1
        if d.liquidity_clip >= 1:
            row["clip_ge_1"] += 1

    total = len(diagnostics)
    return {
        "total_candidates": total,
        "full_coverage_candidates": status_counts["full"],
        "full_coverage_pct": round((status_counts["full"] / total) * 100.0, 2) if total else 0.0,
        "partial_gap_candidates": status_counts["partial_gap"],
        "uncovered_candidates": status_counts["uncovered"],
        "insufficient_coverage_total": status_counts["partial_gap"] + status_counts["uncovered"],
        "full_coverage_zero_volume": full_vol_zero,
        "full_coverage_clip_zero": full_clip_zero,
        "clip_ge_1_candidates": full_clip_pos,
        "clip_ge_1_pct": round((full_clip_pos / total) * 100.0, 2) if total else 0.0,
        "nonzero_clip_min": pos_clips[0] if pos_clips else None,
        "nonzero_clip_median": pos_clips[len(pos_clips) // 2] if pos_clips else None,
        "nonzero_clip_max": pos_clips[-1] if pos_clips else None,
        "by_segment": {k: dict(v) for k, v in sorted(by_seg.items())},
    }


def _resolve_scenarios(scenario_names: Sequence[str]) -> tuple[Scenario, ...]:
    by_name = {c.name: c for c in cap.STUDY_EXECUTION_SCENARIOS}
    out: list[Scenario] = []
    for name in scenario_names:
        if name not in by_name:
            raise ValueError(f"Unknown capacity_study scenario: {name!r}")
        out.append(by_name[name])
    return tuple(out)


def run_liquidity_study_from_data(
    data: Mapping[str, Any],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    *,
    bankrolls: Sequence[int] = DEFAULT_BANKROLLS,
    scenario_names: Sequence[str] = DEFAULT_SCENARIO_NAMES,
    covered_segments: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    lookback_seconds: float = LOOKBACK_SECONDS,
    volume_fraction: Decimal = CLIP_VOLUME_FRACTION,
    hashes: Mapping[str, str] | None = None,
    source_dir: str = "in-memory",
    run_invariance_check: bool = True,
) -> dict[str, Any]:
    """Run the offline liquidity-aware sizing comparison on in-memory frozen artifacts."""
    cases = _resolve_scenarios(scenario_names)
    calendar = _validate_expanded_dataset(data, cases)

    variants, diagnostics = annotate_quotes_for_tracks(
        data,
        tape,
        covered_segments=covered_segments,
        lookback_seconds=lookback_seconds,
        volume_fraction=volume_fraction,
    )
    coverage_summary = _summarize_coverage(data["quotes"], diagnostics)

    invariance_ok = (
        verify_no_lookahead(
            data,
            tape,
            covered_segments=covered_segments,
            lookback_seconds=lookback_seconds,
            volume_fraction=volume_fraction,
            bankrolls=bankrolls,
        )
        if run_invariance_check
        else None
    )

    budgets_by_bankroll = {
        str(int(b)): _policy_budget_snapshot(build_study_policy(int(b))) for b in bankrolls
    }

    rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for case in cases:
        for bank in bankrolls:
            bank_i = int(bank)
            policy = build_study_policy(bank_i)
            budget_snap = _policy_budget_snapshot(policy)
            track_results: dict[str, dict[str, Any]] = {}

            for track in TRACK_ORDER:
                sim = cap.simulate_capacity(
                    variants[track],
                    tape,
                    policy,
                    case,
                    calendar_days=calendar,
                    verify_profile=False,
                    include_ledger=True,
                )
                ledger = sim.pop("ledger")
                verify_ledger_budget_accounting(
                    result=sim, ledger=ledger, policy=policy, case=case
                )
                segments = er.summarize_ledger(ledger)
                if abs(sum(s["net"] for s in segments.values()) - float(sim["net_dollars"])) > 1e-4:
                    raise AssertionError("Segment attribution disagrees with settled portfolio")

                sim["track"] = track
                sim["budget"] = budget_snap
                sim["segments"] = segments
                rows.append(sim)
                track_results[track] = sim

            # Explicit identical-budget & identical-calendar verification across all 3 tracks
            for track in TRACK_ORDER:
                if track_results[track]["budget"] != budget_snap:
                    raise AssertionError(f"Budget mismatch on track={track}")
                if track_results[track]["calendar_days"] != len(calendar):
                    raise AssertionError(f"Calendar length mismatch on track={track}")

            b_row = track_results["baseline"]
            cm_row = track_results["coverage_matched_baseline"]
            cl_row = track_results["clip"]
            comparisons.append(
                {
                    "scenario": case.name,
                    "bankroll_dollars": bank_i,
                    "baseline_net_dollars": b_row["net_dollars"],
                    "coverage_matched_net_dollars": cm_row["net_dollars"],
                    "clip_net_dollars": cl_row["net_dollars"],
                    "coverage_selection_delta_net_dollars": round(
                        cm_row["net_dollars"] - b_row["net_dollars"], 6
                    ),
                    "pure_clip_delta_net_dollars": round(
                        cl_row["net_dollars"] - cm_row["net_dollars"], 6
                    ),
                    "total_clip_vs_baseline_delta_net_dollars": round(
                        cl_row["net_dollars"] - b_row["net_dollars"], 6
                    ),
                    "pure_clip_delta_drawdown_dollars": round(
                        cl_row["settled_drawdown_dollars"] - cm_row["settled_drawdown_dollars"], 6
                    ),
                    "pure_clip_delta_peak_reserved_dollars": round(
                        cl_row["max_reserved_dollars"] - cm_row["max_reserved_dollars"], 4
                    ),
                    "pure_clip_delta_filled_contracts": round(
                        cl_row["filled_contracts"] - cm_row["filled_contracts"], 4
                    ),
                }
            )

    return {
        "study": "pilot100_liquidity_aware_sizing_study",
        "validated": False,
        "live_authorized": False,
        "source_dir": source_dir,
        "hashes": dict(hashes or {}),
        "rule": {
            "lookback_seconds": float(lookback_seconds),
            "volume_fraction": float(volume_fraction),
            "insufficient_coverage_clip": 0,
            "coverage_source": "pilot100.tape.windows" if covered_segments is None else "custom_segments",
            "window_semantics": "[ready - lookback_seconds, ready) strictly excluding current/later prints",
            "tuned": False,
        },
        "no_lookahead_verified": invariance_ok,
        "calendar": calendar,
        "calendar_days": len(calendar),
        "bankrolls": [int(b) for b in bankrolls],
        "scenarios": [asdict(c) for c in cases],
        "tracks": list(TRACK_ORDER),
        "budgets_by_bankroll": budgets_by_bankroll,
        "dataset": {
            "signals": len(data["quotes"]),
            "tickers": len(tape),
            "public_trades": sum(len(v) for v in tape.values()),
            "date_range": [calendar[0], calendar[-1]] if calendar else [],
        },
        "coverage_summary": coverage_summary,
        "results": rows,
        "comparisons": comparisons,
        "limitations": list(LIQUIDITY_STUDY_LIMITATIONS),
    }


def run_liquidity_study(
    run_dir: Path | str = DEFAULT_RUN_DIR,
    *,
    bankrolls: Sequence[int] = DEFAULT_BANKROLLS,
    scenario_names: Sequence[str] = DEFAULT_SCENARIO_NAMES,
    covered_segments: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    run_invariance_check: bool = True,
) -> dict[str, Any]:
    """Load verified frozen artifacts read-only and run the liquidity-aware sizing study."""
    folder = Path(run_dir)
    data, tape, hashes = cap.load_pilot_artifacts(folder, verify_profile=False)
    return run_liquidity_study_from_data(
        data,
        tape,
        bankrolls=bankrolls,
        scenario_names=scenario_names,
        covered_segments=covered_segments,
        hashes=hashes,
        source_dir=str(folder),
        run_invariance_check=run_invariance_check,
    )


def format_liquidity_report(study: Mapping[str, Any]) -> str:
    """Format a deterministic, concise Markdown report including poor-result diagnostics."""
    ds = study["dataset"]
    cov = study["coverage_summary"]
    rule = study["rule"]
    days = study["calendar"]
    lines: list[str] = [
        "# Offline Liquidity-Aware Order-Sizing Study",
        "",
        f"- **Source:** `{study['source_dir']}` | **Validated:** `{study['validated']}` | **Live authorized:** `{study['live_authorized']}`",
        f"- **Calendar:** `{days[0]}` through `{days[-1]}` (`{study['calendar_days']}` contiguous dates including zero-trade days)",
        f"- **Dataset:** {ds['signals']:,} candidate quotes across {ds['tickers']} tickers and {ds['public_trades']:,} public trades",
        (
            f"- **Predeclared rule (untuned):** `liquidity_clip = floor({rule['volume_fraction']*100:.0f}% * V_prev_{rule['lookback_seconds']/60:.0f}m)` "
            f"over `{rule['window_semantics']}` inside `{rule['coverage_source']}`; `0` for insufficient coverage."
        ),
        f"- **No-lookahead invariance check:** `{'PASS' if study['no_lookahead_verified'] else ('SKIPPED' if study['no_lookahead_verified'] is None else 'FAIL')}`",
        "",
        "## 1. Tape Coverage & Clip Eligibility (`pilot100.tape.windows`)",
        "",
        (
            f"- Full 15m prior coverage: **{cov['full_coverage_candidates']} / {cov['total_candidates']}** "
            f"({cov['full_coverage_pct']:.1f}%) | Insufficient coverage (`clip=0`): "
            f"**{cov['insufficient_coverage_total']}** ({cov['uncovered_candidates']} first-quote uncovered, "
            f"{cov['partial_gap_candidates']} partial/leading gap)."
        ),
        (
            f"- Among fully covered quotes: **{cov['full_coverage_clip_zero']}** receive `clip = 0` "
            f"({cov['full_coverage_zero_volume']} had 0 volume, {cov['full_coverage_clip_zero'] - cov['full_coverage_zero_volume']} "
            f"had 0 < vol < 10), leaving only **{cov['clip_ge_1_candidates']} / {cov['total_candidates']}** "
            f"({cov['clip_ge_1_pct']:.1f}%) candidates eligible to quote (`clip >= 1`, min/med/max = "
            f"{cov['nonzero_clip_min']}/{cov['nonzero_clip_median']}/{cov['nonzero_clip_max']})."
        ),
        "",
        "| Segment | Candidates | Full 15m Cov | Partial Gap | Uncovered | Full Cov Vol > 0 | `clip >= 1` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seg, srow in cov["by_segment"].items():
        lines.append(
            f"| `{seg}` | {srow['total_candidates']} | {srow['full_coverage']} | "
            f"{srow['partial_gap']} | {srow['uncovered']} | {srow['full_with_vol_gt_0']} | {srow['clip_ge_1']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Portfolio Comparison (Identical Budgets, 8 Calendar Dates)",
            "",
            "| Scenario | Account | Track | Fills / Sent | Contracts (Fill Rate) | Peak Reserved | Settled DD | Net P&L | Mean $/Day | Mean %/Day | 95% t-CI (%/Day) | Largest-Win Flip |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in study["results"]:
        lo, hi = r["mean_daily_return_pct_t_ci95"]
        ci = f"[{lo:+.3f}%, {hi:+.3f}%]" if lo is not None else "n/a"
        lines.append(
            f"| `{r['scenario']['name']}` | ${r['bankroll_dollars']:,.0f} | `{r['track']}` "
            f"| {r['fills']} / {r['orders']} "
            f"| {r['filled_contracts']:,.2f} ({r['contract_fill_rate']*100:.1f}%) "
            f"| ${r['max_reserved_dollars']:,.2f} "
            f"| ${r['settled_drawdown_dollars']:,.2f} "
            f"| ${r['net_dollars']:+,.2f} "
            f"| ${r['mean_daily_dollars']:+,.2f} "
            f"| {r['mean_daily_return_pct']:+.4f}% "
            f"| {ci} "
            f"| ${r['net_dollars_if_largest_win_flips']:+,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Effect Decomposition: Coverage Selection vs Pure 10% Volume Clip",
            "",
            "| Scenario | Account | Baseline Net | Cov-Matched Net | Clip Net | Coverage Delta (`CM - Base`) | Pure Clip Delta (`Clip - CM`) | Pure Clip DD Delta | Pure Clip Peak-Res Delta |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in study["comparisons"]:
        lines.append(
            f"| `{c['scenario']}` | ${c['bankroll_dollars']:,.0f} "
            f"| ${c['baseline_net_dollars']:+,.2f} "
            f"| ${c['coverage_matched_net_dollars']:+,.2f} "
            f"| ${c['clip_net_dollars']:+,.2f} "
            f"| ${c['coverage_selection_delta_net_dollars']:+,.2f} "
            f"| ${c['pure_clip_delta_net_dollars']:+,.2f} "
            f"| ${c['pure_clip_delta_drawdown_dollars']:+,.2f} "
            f"| ${c['pure_clip_delta_peak_reserved_dollars']:+,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Segment Attribution at $50,000",
            "",
            "| Scenario | Track | Segment | Orders | Fills | Contracts | Net P&L |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in study["results"]:
        if int(round(float(r["bankroll_dollars"]))) != 50000:
            continue
        for seg in sorted(cov["by_segment"]):
            a = r["segments"].get(seg, {})
            lines.append(
                f"| `{r['scenario']['name']}` | `{r['track']}` | `{seg}` "
                f"| {int(a.get('orders', 0))} | {int(a.get('fills', 0))} "
                f"| {float(a.get('contracts', 0.0)):,.2f} | ${float(a.get('net', 0.0)):+,.2f} |"
            )

    lines.extend(["", "## 5. Limitations & Non-Validation Notice", ""])
    for item in study["limitations"]:
        lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline liquidity-aware prospective order-sizing study on frozen expanded_dec16."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Path to frozen expanded pilot run directory containing signals.json and tape.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full deterministic JSON output instead of Markdown report.",
    )
    parser.add_argument(
        "--skip-invariance-check",
        action="store_true",
        help="Skip programmatic no-lookahead invariance verification.",
    )
    args = parser.parse_args(argv)
    result = run_liquidity_study(
        args.run_dir,
        run_invariance_check=not args.skip_invariance_check,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(format_liquidity_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
