"""Offline study of simultaneous temperature bracket full-set taker arbitrage on `market_snapshots`.

Evaluates whether simultaneous full-set taker arbitrage across complete temperature bracket
partitions (`BUY_ALL_YES` and `SELL_ALL_YES` / `BUY_ALL_NO`) has meaningful capacity on
collected public `market_snapshots` in read-only SQLite (`mode=ro`).

Strict correctness, anti-lookahead, and fail-closed invariants:
- Opens SQLite strictly read-only (`file:<path>?mode=ro`, `PRAGMA query_only = ON`).
- Fails closed on any missing or inconsistent metadata: missing station mapping, missing
  series fee schedule, unparseable target date, incomplete bracket count vs `markets` table,
  non-active status, missing or passed `close_time`, missing/unsupported `strike_type` or
  strike bounds, inconsistent temperature metric/unit rules, partition gaps or overlaps,
  missing/crossed/out-of-range prices, or missing/sub-1 top-of-book sizes.
- Evaluates BOTH arbitrage directions (`BUY_ALL_YES` and `SELL_ALL_YES`) using exact
  `Decimal` arithmetic and per-leg Kalshi taker fees rounded UP to `$0.01`
  (`compute_taker_fee` per leg).
- Uses ZERO future results (`settlements`, `markets.result`, or future snapshots) in
  opportunity detection or sizing.
- Prevents stacking stale repeated liquidity via strict chronological **one-shot**
  deduplication (at most ONE execution per `(event_ticker, direction)`, taking the FIRST
  chronological profitable snapshot — never cherry-picking a later peak snapshot).
- Quantifies conservative daily capacity (net profit $/day and deployable capital $/day)
  across all observed calendar days (including zero-opportunity days) against `$1,500/day`,
  and quantifies non-atomic leg risk (1-leg-miss worst-case loss and unwind cost),
  next-snapshot latency survival, and within-pass `list_markets` vs `get_orderbook` drift.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

from kalshi_weather.fees import compute_taker_fee

TARGET_DAILY_CAPACITY_DOLLARS = Decimal("1500.00")
ZERO = Decimal("0.00")
ONE = Decimal("1.00")

_MONTH_MAP: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_EVENT_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})$")
_TEMP_SERIES_PREFIXES = ("KXHIGH", "KXLOW")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketMetadata:
    ticker: str
    series_ticker: str
    event_ticker: str
    strike_type: str | None
    floor_strike: float | None
    cap_strike: float | None
    rules_primary: str | None
    yes_sub_title: str | None


@dataclass(frozen=True)
class SnapshotLeg:
    snapshot_ts: str
    market_ticker: str
    series_ticker: str
    event_ticker: str
    status: str | None
    yes_bid: float | None
    yes_bid_size: float | None
    yes_ask: float | None
    yes_ask_size: float | None
    close_time: str | None
    ob_best_yes_bid: float | None = None
    ob_best_yes_bid_size: float | None = None
    ob_best_yes_ask: float | None = None
    ob_best_yes_ask_size: float | None = None


@dataclass(frozen=True)
class PartitionValidationResult:
    valid: bool
    reason: str
    event_ticker: str
    series_ticker: str
    station_icao: str | None
    target_date: str | None
    unit_step: float | None  # 1.0 (deg F integer) or 0.1 (deg C tenths)
    metric_kind: str | None  # "HIGH" or "LOW"
    bracket_count: int


@dataclass(frozen=True)
class ArbitrageEvaluation:
    """Result of evaluating one direction on one validated `(snapshot_ts, event_ticker)`."""

    snapshot_ts: str
    event_ticker: str
    series_ticker: str
    station_icao: str
    target_date: str
    direction: str  # "BUY_ALL_YES" or "SELL_ALL_YES"
    bracket_count: int
    executable: bool
    skip_reason: str
    sum_leg_prices: Decimal | None  # sum(yes_ask) for BUY_ALL_YES; sum(yes_bid) for SELL_ALL_YES
    gross_edge_per_contract: Decimal | None
    max_contracts_tob: int  # floor(min_leg_top_of_book_size)
    chosen_contracts: int
    total_gross_profit: Decimal
    total_fees: Decimal
    total_net_profit: Decimal
    net_profit_per_contract: Decimal
    gross_capital_outlay: Decimal
    worst_case_1leg_miss_loss: Decimal
    immediate_unwind_cost_n_minus_1: Decimal
    survives_1c_single_leg_slippage: bool
    survives_1c_all_legs_slippage: bool
    ob_all_legs_present: bool
    ob_matches_list_markets_top: bool
    ob_confirms_profitable: bool | None
    min_leg_size_fp: float | None


# ---------------------------------------------------------------------------
# Strict read-only SQLite access
# ---------------------------------------------------------------------------
def open_readonly_sqlite(db_path: Path | str) -> sqlite3.Connection:
    """Open an existing SQLite database strictly in read-only URI `mode=ro`."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"SQLite database does not exist: {path}")
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def is_temperature_series(series_ticker: str) -> bool:
    s = (series_ticker or "").strip().upper()
    return s.startswith(_TEMP_SERIES_PREFIXES)


def parse_event_target_date(event_ticker: str) -> str | None:
    """Parse `YYMMMDD` suffix from a Kalshi event ticker into `YYYY-MM-DD`, else `None`."""
    m = _EVENT_DATE_RE.search((event_ticker or "").strip().upper())
    if not m:
        return None
    yy, mon_s, dd = m.groups()
    month = _MONTH_MAP.get(mon_s)
    if month is None:
        return None
    try:
        return date(2000 + int(yy), month, int(dd)).isoformat()
    except ValueError:
        return None


def parse_utc_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    cleaned = str(ts).strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _to_dec(val: float | int | str | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


# ---------------------------------------------------------------------------
# Fail-closed partition & metadata validation
# ---------------------------------------------------------------------------
def _infer_unit_step_and_metric(
    series_ticker: str,
    legs_meta: Sequence[MarketMetadata],
) -> tuple[float | None, str | None, str | None]:
    """Infer and validate `(unit_step, metric_kind, error_reason)` strictly from metadata."""
    st = (series_ticker or "").strip().upper()
    if st.startswith("KXHIGH"):
        expected_metric = "HIGH"
    elif st.startswith("KXLOW"):
        expected_metric = "LOW"
    else:
        return None, None, "non_temperature_series"

    detected_steps: set[float] = set()
    for m in legs_meta:
        rules = (m.rules_primary or "").strip().lower()
        if not rules:
            return None, None, "missing_rules_primary"
        if expected_metric == "HIGH" and "maximum" not in rules:
            return None, None, "rules_metric_mismatch"
        if expected_metric == "LOW" and "minimum" not in rules:
            return None, None, "rules_metric_mismatch"

        is_f = ("fahrenheit" in rules) or ("°f" in rules)
        is_c = ("celsius" in rules) or ("°c" in rules)
        if is_f and not is_c:
            detected_steps.add(1.0)
        elif is_c and not is_f:
            detected_steps.add(0.1)
        else:
            return None, None, "rules_unit_mismatch"

    if len(detected_steps) != 1:
        return None, None, "rules_unit_inconsistent_across_legs"

    return next(iter(detected_steps)), expected_metric, None


def _to_scaled_int(val: float, scale: int = 10) -> int | None:
    if val is None or not math.isfinite(val):
        return None
    scaled = val * scale
    nearest = round(scaled)
    if abs(scaled - nearest) > 1e-6:
        return None
    return int(nearest)


def validate_temperature_partition(
    *,
    event_ticker: str,
    series_ticker: str,
    snapshot_legs: Sequence[SnapshotLeg],
    all_event_markets: Sequence[MarketMetadata],
    station_by_series: dict[str, set[str]],
    series_fees: dict[str, tuple[str | None, float | None]],
) -> PartitionValidationResult:
    """Validate same station/event/target/time and full gapless non-overlapping bracket partition.

    Strictly fail-closed: any missing metadata, partial bracket snapshot, gap, overlap,
    ambiguous station mapping, missing fee schedule, or closed market fails validation.
    """
    def _fail(reason: str, *, station: str | None = None, target: str | None = None,
              step: float | None = None, metric: str | None = None) -> PartitionValidationResult:
        return PartitionValidationResult(
            valid=False,
            reason=reason,
            event_ticker=event_ticker,
            series_ticker=series_ticker,
            station_icao=station,
            target_date=target,
            unit_step=step,
            metric_kind=metric,
            bracket_count=len(snapshot_legs),
        )

    if not event_ticker or not series_ticker:
        return _fail("missing_event_or_series")
    if not is_temperature_series(series_ticker):
        return _fail("non_temperature_series")
    if not snapshot_legs:
        return _fail("empty_snapshot_legs")

    # 1. Verify same snapshot_ts, event_ticker, series_ticker, active status, and valid close_time
    ts_set = {leg.snapshot_ts for leg in snapshot_legs}
    if len(ts_set) != 1:
        return _fail("mismatched_snapshot_ts")
    snap_dt = parse_utc_iso(next(iter(ts_set)))
    if snap_dt is None:
        return _fail("invalid_snapshot_ts")

    if any(leg.event_ticker != event_ticker for leg in snapshot_legs):
        return _fail("mismatched_event_ticker")
    if any(leg.series_ticker != series_ticker for leg in snapshot_legs):
        return _fail("mismatched_series_ticker")

    # Unique market tickers in snapshot
    snap_tickers = [leg.market_ticker for leg in snapshot_legs]
    if len(set(snap_tickers)) != len(snap_tickers):
        return _fail("duplicate_market_ticker_in_snapshot")
    if any(not tk.startswith(f"{event_ticker}-") for tk in snap_tickers):
        return _fail("ticker_event_prefix_mismatch")

    # 2. Target date from event ticker
    target_date = parse_event_target_date(event_ticker)
    if target_date is None:
        return _fail("unparseable_target_date")

    # 3. Station mapping (must exist and be unambiguous single ICAO station)
    stations = station_by_series.get(series_ticker)
    if not stations:
        return _fail("missing_station_mapping", target=target_date)
    if len(stations) != 1:
        return _fail("ambiguous_station_mapping", target=target_date)
    station_icao = next(iter(stations))

    # 4. Series fee metadata must exist and be valid
    fee_info = series_fees.get(series_ticker)
    if fee_info is None:
        return _fail("missing_series_fee_metadata", station=station_icao, target=target_date)
    fee_type, fee_mult = fee_info
    if not fee_type or fee_mult is None or not math.isfinite(fee_mult) or fee_mult < 0.0:
        return _fail("invalid_series_fee_metadata", station=station_icao, target=target_date)

    # 5. All legs must be active/open and strictly before close_time
    for leg in snapshot_legs:
        st_val = (leg.status or "").strip().lower()
        if st_val not in ("active", "open"):
            return _fail("non_active_market_status", station=station_icao, target=target_date)
        c_dt = parse_utc_iso(leg.close_time)
        if c_dt is None:
            return _fail("missing_close_time", station=station_icao, target=target_date)
        if snap_dt >= c_dt:
            return _fail("snapshot_at_or_after_close_time", station=station_icao, target=target_date)

    # 6. Exact completeness against `markets` metadata table
    if not all_event_markets:
        return _fail("missing_markets_metadata", station=station_icao, target=target_date)
    meta_by_ticker = {m.ticker: m for m in all_event_markets}
    if len(meta_by_ticker) < 2:
        return _fail("insufficient_brackets", station=station_icao, target=target_date)
    if set(snap_tickers) != set(meta_by_ticker.keys()):
        return _fail("incomplete_event_snapshot_brackets", station=station_icao, target=target_date)
    if any(m.series_ticker != series_ticker or m.event_ticker != event_ticker for m in all_event_markets):
        return _fail("markets_metadata_mismatch", station=station_icao, target=target_date)

    # 7. Infer & verify resolution step and metric from rules_primary
    step, metric, err = _infer_unit_step_and_metric(series_ticker, all_event_markets)
    if err is not None or step is None or metric is None:
        return _fail(err or "invalid_rules", station=station_icao, target=target_date)
    step10 = 10 if step == 1.0 else 1

    # 8. Build exact closed discrete intervals [lo, hi] on 10x scaled integer grid
    #    and verify gapless, non-overlapping coverage of (-inf, +inf).
    intervals: list[tuple[int | None, int | None, str]] = []  # None represents -inf (lo) or +inf (hi)
    for m in all_event_markets:
        stype = (m.strike_type or "").strip().lower()
        if stype == "less":
            if m.cap_strike is None or m.floor_strike is not None:
                return _fail("invalid_less_strike_bounds", station=station_icao, target=target_date, step=step, metric=metric)
            c10 = _to_scaled_int(m.cap_strike)
            if c10 is None or (c10 % step10 != 0):
                return _fail("unaligned_strike_bound", station=station_icao, target=target_date, step=step, metric=metric)
            intervals.append((None, c10 - step10, m.ticker))
        elif stype == "less_or_equal":
            if m.cap_strike is None or m.floor_strike is not None:
                return _fail("invalid_le_strike_bounds", station=station_icao, target=target_date, step=step, metric=metric)
            c10 = _to_scaled_int(m.cap_strike)
            if c10 is None or (c10 % step10 != 0):
                return _fail("unaligned_strike_bound", station=station_icao, target=target_date, step=step, metric=metric)
            intervals.append((None, c10, m.ticker))
        elif stype == "between":
            if m.floor_strike is None or m.cap_strike is None:
                return _fail("invalid_between_strike_bounds", station=station_icao, target=target_date, step=step, metric=metric)
            f10 = _to_scaled_int(m.floor_strike)
            c10 = _to_scaled_int(m.cap_strike)
            if f10 is None or c10 is None or (f10 % step10 != 0) or (c10 % step10 != 0):
                return _fail("unaligned_strike_bound", station=station_icao, target=target_date, step=step, metric=metric)
            if f10 > c10:
                return _fail("inverted_between_bounds", station=station_icao, target=target_date, step=step, metric=metric)
            intervals.append((f10, c10, m.ticker))
        elif stype == "greater":
            if m.floor_strike is None or m.cap_strike is not None:
                return _fail("invalid_greater_strike_bounds", station=station_icao, target=target_date, step=step, metric=metric)
            f10 = _to_scaled_int(m.floor_strike)
            if f10 is None or (f10 % step10 != 0):
                return _fail("unaligned_strike_bound", station=station_icao, target=target_date, step=step, metric=metric)
            intervals.append((f10 + step10, None, m.ticker))
        elif stype == "greater_or_equal":
            if m.floor_strike is None or m.cap_strike is not None:
                return _fail("invalid_ge_strike_bounds", station=station_icao, target=target_date, step=step, metric=metric)
            f10 = _to_scaled_int(m.floor_strike)
            if f10 is None or (f10 % step10 != 0):
                return _fail("unaligned_strike_bound", station=station_icao, target=target_date, step=step, metric=metric)
            intervals.append((f10, None, m.ticker))
        else:
            return _fail("unsupported_strike_type", station=station_icao, target=target_date, step=step, metric=metric)

    lower_tails = [iv for iv in intervals if iv[0] is None]
    upper_tails = [iv for iv in intervals if iv[1] is None]
    if len(lower_tails) != 1:
        return _fail("missing_or_duplicate_lower_tail", station=station_icao, target=target_date, step=step, metric=metric)
    if len(upper_tails) != 1:
        return _fail("missing_or_duplicate_upper_tail", station=station_icao, target=target_date, step=step, metric=metric)

    def _sort_key(iv: tuple[int | None, int | None, str]) -> tuple[int, int, int, int]:
        lo, hi, _ = iv
        return (
            0 if lo is None else 1,
            0 if lo is None else lo,
            1 if hi is None else 0,
            0 if hi is None else hi,
        )

    ordered = sorted(intervals, key=_sort_key)
    if ordered[0][0] is not None or ordered[0][1] is None:
        return _fail("invalid_lower_tail_interval", station=station_icao, target=target_date, step=step, metric=metric)
    if ordered[-1][1] is not None or ordered[-1][0] is None:
        return _fail("invalid_upper_tail_interval", station=station_icao, target=target_date, step=step, metric=metric)

    for idx in range(len(ordered) - 1):
        prev_hi = ordered[idx][1]
        next_lo = ordered[idx + 1][0]
        if prev_hi is None or next_lo is None:
            return _fail("unexpected_unbounded_interior_interval", station=station_icao, target=target_date, step=step, metric=metric)
        expected_next_lo = prev_hi + step10
        if next_lo > expected_next_lo:
            return _fail("partition_gap", station=station_icao, target=target_date, step=step, metric=metric)
        if next_lo < expected_next_lo:
            return _fail("partition_overlap", station=station_icao, target=target_date, step=step, metric=metric)

    return PartitionValidationResult(
        valid=True,
        reason="ok",
        event_ticker=event_ticker,
        series_ticker=series_ticker,
        station_icao=station_icao,
        target_date=target_date,
        unit_step=step,
        metric_kind=metric,
        bracket_count=len(snapshot_legs),
    )


# ---------------------------------------------------------------------------
# Exact both-direction full-set taker arbitrage evaluation (zero lookahead)
# ---------------------------------------------------------------------------
def _compute_total_leg_fees(
    contracts: int,
    leg_yes_prices: Sequence[Decimal],
    fee_multiplier: Decimal,
) -> Decimal:
    """Exact sum of per-leg Kalshi taker fees, each rounded UP independently to $0.01."""
    total = ZERO
    for px in leg_yes_prices:
        total += compute_taker_fee(contracts, px, fee_multiplier=fee_multiplier)
    return total


def _best_profitable_quantity(
    *,
    max_q: int,
    gross_edge_pc: Decimal,
    leg_yes_prices: Sequence[Decimal],
    fee_multiplier: Decimal,
) -> tuple[int, Decimal, Decimal]:
    """Find the integer contract count `q in [1, max_q]` maximizing exact net profit after per-leg fees.

    Returns `(best_q, best_net_profit, best_fees)`. If no quantity has `net_profit > 0`, returns `(0, 0, 0)`.
    """
    if max_q < 1 or gross_edge_pc <= ZERO:
        return 0, ZERO, ZERO

    # Check exact candidate set: full scan for small max_q, or top 50 values + powers/endpoints for huge max_q.
    # Because per-leg ceiling rounding adds at most $0.01 per leg, checking [max(1, max_q - 50) .. max_q]
    # plus [1 .. min(max_q, 25)] guarantees finding the true exact optimum quickly even for max_q > 10000.
    candidates: set[int] = set(range(1, min(max_q, 25) + 1))
    candidates.update(range(max(1, max_q - 50), max_q + 1))

    best_q = 0
    best_net = ZERO
    best_fees = ZERO
    for q in sorted(candidates):
        fees = _compute_total_leg_fees(q, leg_yes_prices, fee_multiplier)
        net = gross_edge_pc * Decimal(q) - fees
        if net > best_net or (net == best_net and net > ZERO and q < best_q):
            best_q = q
            best_net = net
            best_fees = fees
    return best_q, best_net, best_fees


def evaluate_full_set_arbitrage(
    *,
    validation: PartitionValidationResult,
    legs: Sequence[SnapshotLeg],
    direction: str,
    fee_multiplier: float,
) -> ArbitrageEvaluation:
    """Evaluate one direction (`BUY_ALL_YES` or `SELL_ALL_YES`) on a validated partition snapshot."""
    if not validation.valid or validation.station_icao is None or validation.target_date is None:
        raise ValueError(f"Cannot evaluate arbitrage on invalid partition: {validation}")
    if direction not in ("BUY_ALL_YES", "SELL_ALL_YES"):
        raise ValueError(f"Unsupported direction: {direction!r}")

    snap_ts = legs[0].snapshot_ts
    n = len(legs)
    fee_mult_dec = _to_dec(fee_multiplier)

    def _skip(
        reason: str,
        *,
        sum_px: Decimal | None = None,
        gross_pc: Decimal | None = None,
        max_q: int = 0,
        min_sz: float | None = None,
    ) -> ArbitrageEvaluation:
        return ArbitrageEvaluation(
            snapshot_ts=snap_ts,
            event_ticker=validation.event_ticker,
            series_ticker=validation.series_ticker,
            station_icao=validation.station_icao or "",
            target_date=validation.target_date or "",
            direction=direction,
            bracket_count=n,
            executable=False,
            skip_reason=reason,
            sum_leg_prices=sum_px,
            gross_edge_per_contract=gross_pc,
            max_contracts_tob=max_q,
            chosen_contracts=0,
            total_gross_profit=ZERO,
            total_fees=ZERO,
            total_net_profit=ZERO,
            net_profit_per_contract=ZERO,
            gross_capital_outlay=ZERO,
            worst_case_1leg_miss_loss=ZERO,
            immediate_unwind_cost_n_minus_1=ZERO,
            survives_1c_single_leg_slippage=False,
            survives_1c_all_legs_slippage=False,
            ob_all_legs_present=False,
            ob_matches_list_markets_top=False,
            ob_confirms_profitable=None,
            min_leg_size_fp=min_sz,
        )

    # Validate quotes & sizes across ALL N legs (strictly fail-closed)
    leg_prices: list[Decimal] = []
    leg_opposite_prices: list[Decimal | None] = []
    leg_sizes: list[float] = []

    for leg in legs:
        # Check non-crossed if both sides are present
        if (
            leg.yes_bid is not None
            and leg.yes_ask is not None
            and math.isfinite(leg.yes_bid)
            and math.isfinite(leg.yes_ask)
            and leg.yes_bid > leg.yes_ask + 1e-9
        ):
            return _skip("crossed_quote")

        if direction == "BUY_ALL_YES":
            px = leg.yes_ask
            sz = leg.yes_ask_size
            opp = leg.yes_bid
        else:
            px = leg.yes_bid
            sz = leg.yes_bid_size
            opp = leg.yes_ask

        if px is None or not math.isfinite(px):
            return _skip("missing_top_of_book_price")
        if sz is None or not math.isfinite(sz):
            return _skip("missing_top_of_book_size")
        if direction == "BUY_ALL_YES" and not (0.0 < px <= 1.0):
            return _skip("non_tradable_ask_price")
        if direction == "SELL_ALL_YES" and not (0.0 < px < 1.0):
            return _skip("non_tradable_bid_price")
        if sz <= 0.0:
            return _skip("zero_top_of_book_size", min_sz=0.0)

        leg_prices.append(_to_dec(px))
        leg_opposite_prices.append(_to_dec(opp) if (opp is not None and math.isfinite(opp)) else None)
        leg_sizes.append(float(sz))

    min_sz = min(leg_sizes)
    max_q = int(math.floor(min_sz + 1e-12))
    sum_px = sum(leg_prices, ZERO)
    gross_edge_pc = (ONE - sum_px) if direction == "BUY_ALL_YES" else (sum_px - ONE)

    if max_q < 1:
        return _skip(
            "sub_one_contract_fractional_size",
            sum_px=sum_px,
            gross_pc=gross_edge_pc,
            max_q=0,
            min_sz=min_sz,
        )

    if gross_edge_pc <= ZERO:
        return _skip(
            "no_gross_arbitrage",
            sum_px=sum_px,
            gross_pc=gross_edge_pc,
            max_q=max_q,
            min_sz=min_sz,
        )

    best_q, best_net, best_fees = _best_profitable_quantity(
        max_q=max_q,
        gross_edge_pc=gross_edge_pc,
        leg_yes_prices=leg_prices,
        fee_multiplier=fee_mult_dec,
    )
    if best_q < 1 or best_net <= ZERO:
        return _skip(
            "eliminated_by_per_leg_rounded_fees",
            sum_px=sum_px,
            gross_pc=gross_edge_pc,
            max_q=max_q,
            min_sz=min_sz,
        )

    q_dec = Decimal(best_q)
    total_gross = gross_edge_pc * q_dec
    net_pc = best_net / q_dec

    if direction == "BUY_ALL_YES":
        gross_capital = sum_px * q_dec + best_fees
        # Worst-case 1-leg miss: N-1 legs fill and the missed leg settles YES (payout = $0).
        # Worst missing leg is the smallest-priced leg (leaving max cost paid on the other N-1 legs).
        min_leg_px = min(leg_prices)
        filled_n_minus_1_cost = (sum_px - min_leg_px) * q_dec
        filled_n_minus_1_fees = best_fees - compute_taker_fee(best_q, min_leg_px, fee_multiplier=fee_mult_dec)
        worst_1leg_miss = filled_n_minus_1_cost + filled_n_minus_1_fees

        # Immediate unwind cost of N-1 filled legs back to their bids (crossing spread + exit fees).
        # Pick the bottleneck leg (minimum size) as the most likely missed leg.
        bottleneck_idx = leg_sizes.index(min_sz)
        unwind_cost = ZERO
        for i, px in enumerate(leg_prices):
            if i == bottleneck_idx:
                continue
            opp = leg_opposite_prices[i]
            exit_px = opp if (opp is not None and ZERO <= opp <= px) else ZERO
            exit_fee = compute_taker_fee(best_q, exit_px, fee_multiplier=fee_mult_dec) if exit_px > ZERO else ZERO
            entry_fee = compute_taker_fee(best_q, px, fee_multiplier=fee_mult_dec)
            unwind_cost += (px - exit_px) * q_dec + entry_fee + exit_fee
    else:
        # SELL_ALL_YES = BUY_ALL_NO at (1 - yes_bid_i) on each leg.
        no_prices = [ONE - p for p in leg_prices]
        gross_capital = sum(no_prices, ZERO) * q_dec + best_fees
        # Worst-case 1-leg miss: N-1 NO legs fill; if the missed leg settles NO (usually high prob)
        # AND one of the filled legs settles YES, payout is (N-2)*q while cost was sum_{j!=k}(1-bid_j)*q.
        # Worst missing leg is the highest yes_bid (smallest NO cost saved).
        max_yes_bid = max(leg_prices)
        filled_no_cost = sum(no_prices, ZERO) - (ONE - max_yes_bid)
        filled_fees = best_fees - compute_taker_fee(best_q, max_yes_bid, fee_multiplier=fee_mult_dec)
        worst_1leg_miss = max(ZERO, (filled_no_cost - Decimal(n - 2)) * q_dec + filled_fees)

        bottleneck_idx = leg_sizes.index(min_sz)
        unwind_cost = ZERO
        for i, px in enumerate(leg_prices):
            if i == bottleneck_idx:
                continue
            opp = leg_opposite_prices[i]
            # Unwinding a short YES (long NO) means buying YES back at yes_ask (or 1.00 if no ask).
            exit_yes_px = opp if (opp is not None and px <= opp <= ONE) else ONE
            exit_fee = compute_taker_fee(best_q, exit_yes_px, fee_multiplier=fee_mult_dec) if exit_yes_px < ONE else ZERO
            entry_fee = compute_taker_fee(best_q, px, fee_multiplier=fee_mult_dec)
            unwind_cost += (exit_yes_px - px) * q_dec + entry_fee + exit_fee

    # Deterministic slippage stress tests at t (zero future data)
    slip_1c = Decimal("0.01")
    if direction == "BUY_ALL_YES":
        one_leg_prices = list(leg_prices)
        one_leg_prices[bottleneck_idx] = min(ONE, one_leg_prices[bottleneck_idx] + slip_1c)
        all_leg_prices = [min(ONE, p + slip_1c) for p in leg_prices]
        edge_1c_one = ONE - sum(one_leg_prices, ZERO)
        edge_1c_all = ONE - sum(all_leg_prices, ZERO)
    else:
        one_leg_prices = list(leg_prices)
        one_leg_prices[bottleneck_idx] = max(ZERO, one_leg_prices[bottleneck_idx] - slip_1c)
        all_leg_prices = [max(ZERO, p - slip_1c) for p in leg_prices]
        edge_1c_one = sum(one_leg_prices, ZERO) - ONE
        edge_1c_all = sum(all_leg_prices, ZERO) - ONE

    surv_1c_one = (
        edge_1c_one > ZERO
        and (edge_1c_one * q_dec - _compute_total_leg_fees(best_q, one_leg_prices, fee_mult_dec)) > ZERO
    )
    surv_1c_all = (
        edge_1c_all > ZERO
        and (edge_1c_all * q_dec - _compute_total_leg_fees(best_q, all_leg_prices, fee_mult_dec)) > ZERO
    )

    # Orderbook cross-check (`ob_best_*` fetched sequentially after `list_markets`)
    ob_prices: list[Decimal] = []
    ob_sizes: list[float] = []
    ob_all_present = True
    ob_matches = True
    for leg, list_px, list_sz in zip(legs, leg_prices, leg_sizes):
        ob_px = leg.ob_best_yes_ask if direction == "BUY_ALL_YES" else leg.ob_best_yes_bid
        ob_sz = leg.ob_best_yes_ask_size if direction == "BUY_ALL_YES" else leg.ob_best_yes_bid_size
        if ob_px is None or ob_sz is None or not math.isfinite(ob_px) or not math.isfinite(ob_sz):
            ob_all_present = False
            ob_matches = False
            break
        if abs(ob_px - float(list_px)) > 1e-6 or abs(ob_sz - list_sz) > 1e-6:
            ob_matches = False
        ob_prices.append(_to_dec(ob_px))
        ob_sizes.append(float(ob_sz))

    ob_confirms: bool | None = None
    if ob_all_present:
        ob_max_q = int(math.floor(min(ob_sizes) + 1e-12))
        ob_gross = (ONE - sum(ob_prices, ZERO)) if direction == "BUY_ALL_YES" else (sum(ob_prices, ZERO) - ONE)
        ob_q, ob_net, _ = _best_profitable_quantity(
            max_q=ob_max_q,
            gross_edge_pc=ob_gross,
            leg_yes_prices=ob_prices,
            fee_multiplier=fee_mult_dec,
        )
        ob_confirms = ob_q >= 1 and ob_net > ZERO

    return ArbitrageEvaluation(
        snapshot_ts=snap_ts,
        event_ticker=validation.event_ticker,
        series_ticker=validation.series_ticker,
        station_icao=validation.station_icao,
        target_date=validation.target_date,
        direction=direction,
        bracket_count=n,
        executable=True,
        skip_reason="ok",
        sum_leg_prices=sum_px,
        gross_edge_per_contract=gross_edge_pc,
        max_contracts_tob=max_q,
        chosen_contracts=best_q,
        total_gross_profit=total_gross,
        total_fees=best_fees,
        total_net_profit=best_net,
        net_profit_per_contract=net_pc,
        gross_capital_outlay=gross_capital,
        worst_case_1leg_miss_loss=worst_1leg_miss,
        immediate_unwind_cost_n_minus_1=unwind_cost,
        survives_1c_single_leg_slippage=surv_1c_one,
        survives_1c_all_legs_slippage=surv_1c_all,
        ob_all_legs_present=ob_all_present,
        ob_matches_list_markets_top=ob_matches,
        ob_confirms_profitable=ob_confirms,
        min_leg_size_fp=min_sz,
    )


# ---------------------------------------------------------------------------
# End-to-end read-only study runner (no future info in decisions, no stale stacking)
# ---------------------------------------------------------------------------
def _load_study_inputs_readonly(
    conn: sqlite3.Connection,
) -> tuple[
    dict[str, set[str]],
    dict[str, tuple[str | None, float | None]],
    dict[str, list[MarketMetadata]],
    dict[tuple[str, str], list[SnapshotLeg]],
]:
    """Load strictly non-outcome metadata and `market_snapshots` (never reads `result` or `settlements`)."""
    station_by_series: dict[str, set[str]] = defaultdict(set)
    for r in conn.execute("SELECT series_ticker, icao_station FROM station_mappings").fetchall():
        st = str(r["series_ticker"] or "").strip()
        icao = str(r["icao_station"] or "").strip().upper()
        if st and icao:
            station_by_series[st].add(icao)

    series_fees: dict[str, tuple[str | None, float | None]] = {}
    for r in conn.execute("SELECT ticker, fee_type, fee_multiplier FROM series").fetchall():
        st = str(r["ticker"] or "").strip()
        if st:
            fm = float(r["fee_multiplier"]) if r["fee_multiplier"] is not None else None
            ft = str(r["fee_type"]).strip() if r["fee_type"] is not None else None
            series_fees[st] = (ft, fm)

    markets_by_event: dict[str, list[MarketMetadata]] = defaultdict(list)
    for r in conn.execute(
        """
        SELECT ticker, series_ticker, event_ticker, strike_type, floor_strike, cap_strike,
               rules_primary, yes_sub_title
        FROM markets
        WHERE series_ticker LIKE 'KXHIGH%' OR series_ticker LIKE 'KXLOW%'
        """
    ).fetchall():
        m = MarketMetadata(
            ticker=str(r["ticker"]),
            series_ticker=str(r["series_ticker"] or ""),
            event_ticker=str(r["event_ticker"] or ""),
            strike_type=str(r["strike_type"]) if r["strike_type"] is not None else None,
            floor_strike=float(r["floor_strike"]) if r["floor_strike"] is not None else None,
            cap_strike=float(r["cap_strike"]) if r["cap_strike"] is not None else None,
            rules_primary=str(r["rules_primary"]) if r["rules_primary"] is not None else None,
            yes_sub_title=str(r["yes_sub_title"]) if r["yes_sub_title"] is not None else None,
        )
        markets_by_event[m.event_ticker].append(m)

    snaps_by_key: dict[tuple[str, str], list[SnapshotLeg]] = defaultdict(list)
    for r in conn.execute(
        """
        SELECT snapshot_ts, market_ticker, series_ticker, event_ticker, status,
               yes_bid_dollars, yes_bid_size_fp, yes_ask_dollars, yes_ask_size_fp,
               close_time, ob_best_yes_bid, ob_best_yes_bid_size,
               ob_best_yes_ask, ob_best_yes_ask_size
        FROM market_snapshots
        WHERE series_ticker LIKE 'KXHIGH%' OR series_ticker LIKE 'KXLOW%'
        ORDER BY snapshot_ts ASC, event_ticker ASC, market_ticker ASC
        """
    ).fetchall():
        leg = SnapshotLeg(
            snapshot_ts=str(r["snapshot_ts"]),
            market_ticker=str(r["market_ticker"]),
            series_ticker=str(r["series_ticker"] or ""),
            event_ticker=str(r["event_ticker"] or ""),
            status=str(r["status"]) if r["status"] is not None else None,
            yes_bid=float(r["yes_bid_dollars"]) if r["yes_bid_dollars"] is not None else None,
            yes_bid_size=float(r["yes_bid_size_fp"]) if r["yes_bid_size_fp"] is not None else None,
            yes_ask=float(r["yes_ask_dollars"]) if r["yes_ask_dollars"] is not None else None,
            yes_ask_size=float(r["yes_ask_size_fp"]) if r["yes_ask_size_fp"] is not None else None,
            close_time=str(r["close_time"]) if r["close_time"] is not None else None,
            ob_best_yes_bid=float(r["ob_best_yes_bid"]) if r["ob_best_yes_bid"] is not None else None,
            ob_best_yes_bid_size=float(r["ob_best_yes_bid_size"]) if r["ob_best_yes_bid_size"] is not None else None,
            ob_best_yes_ask=float(r["ob_best_yes_ask"]) if r["ob_best_yes_ask"] is not None else None,
            ob_best_yes_ask_size=float(r["ob_best_yes_ask_size"]) if r["ob_best_yes_ask_size"] is not None else None,
        )
        snaps_by_key[(leg.snapshot_ts, leg.event_ticker)].append(leg)

    return station_by_series, series_fees, markets_by_event, snaps_by_key


def _eval_to_dict(ev: ArbitrageEvaluation, *, next_snap_info: dict[str, Any] | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "snapshot_ts": ev.snapshot_ts,
        "event_ticker": ev.event_ticker,
        "series_ticker": ev.series_ticker,
        "station_icao": ev.station_icao,
        "target_date": ev.target_date,
        "direction": ev.direction,
        "bracket_count": ev.bracket_count,
        "sum_leg_prices": float(ev.sum_leg_prices) if ev.sum_leg_prices is not None else None,
        "gross_edge_per_contract": float(ev.gross_edge_per_contract) if ev.gross_edge_per_contract is not None else None,
        "max_contracts_tob": ev.max_contracts_tob,
        "chosen_contracts": ev.chosen_contracts,
        "total_gross_profit_dollars": float(ev.total_gross_profit),
        "total_fees_dollars": float(ev.total_fees),
        "total_net_profit_dollars": float(ev.total_net_profit),
        "net_profit_per_contract_dollars": round(float(ev.net_profit_per_contract), 6),
        "gross_capital_outlay_dollars": float(ev.gross_capital_outlay),
        "worst_case_1leg_miss_loss_dollars": float(ev.worst_case_1leg_miss_loss),
        "immediate_unwind_cost_n_minus_1_dollars": float(ev.immediate_unwind_cost_n_minus_1),
        "survives_1c_single_leg_slippage": ev.survives_1c_single_leg_slippage,
        "survives_1c_all_legs_slippage": ev.survives_1c_all_legs_slippage,
        "ob_all_legs_present": ev.ob_all_legs_present,
        "ob_matches_list_markets_top": ev.ob_matches_list_markets_top,
        "ob_confirms_profitable": ev.ob_confirms_profitable,
    }
    if next_snap_info is not None:
        d["next_snapshot_latency_check"] = next_snap_info
    return d


def run_partition_study(
    db_path: Path | str,
    *,
    target_daily_dollars: Decimal = TARGET_DAILY_CAPACITY_DOLLARS,
) -> dict[str, Any]:
    """Run the full offline temperature bracket full-set taker arbitrage capacity study."""
    conn = open_readonly_sqlite(db_path)
    try:
        station_by_series, series_fees, markets_by_event, snaps_by_key = _load_study_inputs_readonly(conn)
    finally:
        conn.close()

    # Chronological evaluation: strictly causal, ZERO future info in decisions.
    sorted_keys = sorted(snaps_by_key.keys())
    all_utc_days: set[str] = set()
    all_timestamps: list[str] = []

    validation_failures: Counter[str] = Counter()
    valid_event_snapshots = 0

    direction_skip_reasons: dict[str, Counter[str]] = {
        "BUY_ALL_YES": Counter(),
        "SELL_ALL_YES": Counter(),
    }
    gross_arb_before_fees_count: dict[str, int] = {"BUY_ALL_YES": 0, "SELL_ALL_YES": 0}
    raw_profitable_evals: list[ArbitrageEvaluation] = []

    # Track per-(event_ticker, direction) chronological history for:
    # 1. Strict ONE-SHOT deduplication (first chronological profitable snapshot per event-direction)
    # 2. Distinct non-contiguous episodes (secondary diagnostic)
    # 3. Post-decision next-snapshot latency survival check
    eval_history_by_ed: dict[tuple[str, str], list[ArbitrageEvaluation]] = defaultdict(list)
    one_shot_by_ed: dict[tuple[str, str], ArbitrageEvaluation] = {}
    episodes_by_ed: dict[tuple[str, str], list[ArbitrageEvaluation]] = defaultdict(list)
    in_episode_by_ed: dict[tuple[str, str], bool] = defaultdict(bool)

    for snap_ts, event_ticker in sorted_keys:
        legs = snaps_by_key[(snap_ts, event_ticker)]
        all_utc_days.add(snap_ts[:10])
        all_timestamps.append(snap_ts)
        series_ticker = legs[0].series_ticker

        val = validate_temperature_partition(
            event_ticker=event_ticker,
            series_ticker=series_ticker,
            snapshot_legs=legs,
            all_event_markets=markets_by_event.get(event_ticker, []),
            station_by_series=station_by_series,
            series_fees=series_fees,
        )
        if not val.valid:
            validation_failures[val.reason] += 1
            continue

        valid_event_snapshots += 1
        fee_mult = series_fees[series_ticker][1]
        assert fee_mult is not None

        for direction in ("BUY_ALL_YES", "SELL_ALL_YES"):
            ev = evaluate_full_set_arbitrage(
                validation=val,
                legs=legs,
                direction=direction,
                fee_multiplier=fee_mult,
            )
            ed_key = (event_ticker, direction)
            eval_history_by_ed[ed_key].append(ev)

            if ev.gross_edge_per_contract is not None and ev.gross_edge_per_contract > ZERO:
                gross_arb_before_fees_count[direction] += 1

            if ev.executable:
                raw_profitable_evals.append(ev)
                if ed_key not in one_shot_by_ed:
                    # Strict conservative one-shot: first chronological profitable snapshot only!
                    one_shot_by_ed[ed_key] = ev
                if not in_episode_by_ed[ed_key]:
                    episodes_by_ed[ed_key].append(ev)
                    in_episode_by_ed[ed_key] = True
            else:
                direction_skip_reasons[direction][ev.skip_reason] += 1
                in_episode_by_ed[ed_key] = False

    # Post-decision latency survival check for each one-shot opportunity (strictly diagnostic)
    one_shot_list = sorted(one_shot_by_ed.values(), key=lambda e: (e.snapshot_ts, e.event_ticker, e.direction))
    one_shot_records: list[dict[str, Any]] = []
    latency_survived_next_snap = 0
    latency_next_snap_checked = 0
    latency_next_snap_net_profit = ZERO

    for ev in one_shot_list:
        hist = eval_history_by_ed[(ev.event_ticker, ev.direction)]
        idx = next(i for i, item in enumerate(hist) if item.snapshot_ts == ev.snapshot_ts)
        next_info: dict[str, Any]
        if idx + 1 < len(hist):
            nxt = hist[idx + 1]
            t0 = parse_utc_iso(ev.snapshot_ts)
            t1 = parse_utc_iso(nxt.snapshot_ts)
            dt_sec = round((t1 - t0).total_seconds(), 1) if (t0 and t1) else None
            latency_next_snap_checked += 1
            if nxt.executable:
                latency_survived_next_snap += 1
                latency_next_snap_net_profit += nxt.total_net_profit
            next_info = {
                "has_next_snapshot": True,
                "next_snapshot_ts": nxt.snapshot_ts,
                "elapsed_seconds": dt_sec,
                "still_profitable": nxt.executable,
                "next_skip_reason": nxt.skip_reason,
                "next_net_profit_dollars": float(nxt.total_net_profit),
                "next_contracts": nxt.chosen_contracts,
            }
        else:
            next_info = {
                "has_next_snapshot": False,
                "next_snapshot_ts": None,
                "elapsed_seconds": None,
                "still_profitable": None,
                "next_skip_reason": "no_subsequent_snapshot",
                "next_net_profit_dollars": 0.0,
                "next_contracts": 0,
            }
        one_shot_records.append(_eval_to_dict(ev, next_snap_info=next_info))

    # Observed calendar day span (including zero-opportunity days!)
    sorted_days = sorted(all_utc_days)
    n_observed_utc_days = len(sorted_days)
    if all_timestamps:
        t_min = parse_utc_iso(min(all_timestamps))
        t_max = parse_utc_iso(max(all_timestamps))
        elapsed_span_days = max((t_max - t_min).total_seconds() / 86400.0, 1e-9) if (t_min and t_max) else 0.0
    else:
        elapsed_span_days = 0.0

    # Daily breakdown across ALL observed UTC days (zero-opportunity days explicitly included!)
    daily_one_shot: dict[str, dict[str, Any]] = {
        d: {
            "utc_day": d,
            "one_shot_opportunities": 0,
            "buy_all_yes_count": 0,
            "sell_all_yes_count": 0,
            "contracts": 0,
            "gross_profit_dollars": ZERO,
            "fees_dollars": ZERO,
            "net_profit_dollars": ZERO,
            "gross_capital_outlay_dollars": ZERO,
        }
        for d in sorted_days
    }
    for ev in one_shot_list:
        d = ev.snapshot_ts[:10]
        rec = daily_one_shot[d]
        rec["one_shot_opportunities"] += 1
        if ev.direction == "BUY_ALL_YES":
            rec["buy_all_yes_count"] += 1
        else:
            rec["sell_all_yes_count"] += 1
        rec["contracts"] += ev.chosen_contracts
        rec["gross_profit_dollars"] += ev.total_gross_profit
        rec["fees_dollars"] += ev.total_fees
        rec["net_profit_dollars"] += ev.total_net_profit
        rec["gross_capital_outlay_dollars"] += ev.gross_capital_outlay

    total_oneshot_net = sum((e.total_net_profit for e in one_shot_list), ZERO)
    total_oneshot_gross = sum((e.total_gross_profit for e in one_shot_list), ZERO)
    total_oneshot_fees = sum((e.total_fees for e in one_shot_list), ZERO)
    total_oneshot_capital = sum((e.gross_capital_outlay for e in one_shot_list), ZERO)
    total_oneshot_contracts = sum(e.chosen_contracts for e in one_shot_list)

    all_episodes = [ep for eps in episodes_by_ed.values() for ep in eps]
    total_episodes_net = sum((e.total_net_profit for e in all_episodes), ZERO)
    total_episodes_capital = sum((e.gross_capital_outlay for e in all_episodes), ZERO)

    # Conservative daily rates (dividing by ALL observed UTC calendar days, including 0-arb days)
    denom_days = Decimal(n_observed_utc_days) if n_observed_utc_days > 0 else Decimal(1)
    oneshot_net_per_day = (total_oneshot_net / denom_days) if n_observed_utc_days > 0 else ZERO
    oneshot_capital_per_day = (total_oneshot_capital / denom_days) if n_observed_utc_days > 0 else ZERO
    oneshot_net_per_elapsed_day = (
        float(total_oneshot_net) / elapsed_span_days if elapsed_span_days > 0 else 0.0
    )
    oneshot_capital_per_elapsed_day = (
        float(total_oneshot_capital) / elapsed_span_days if elapsed_span_days > 0 else 0.0
    )

    by_direction_summary: dict[str, dict[str, Any]] = {}
    for direction in ("BUY_ALL_YES", "SELL_ALL_YES"):
        dir_oneshots = [e for e in one_shot_list if e.direction == direction]
        dir_raw = [e for e in raw_profitable_evals if e.direction == direction]
        dir_eps = [e for e in all_episodes if e.direction == direction]
        by_direction_summary[direction] = {
            "gross_arb_snapshots_before_fees": gross_arb_before_fees_count[direction],
            "raw_net_profitable_snapshots_un_deduped": len(dir_raw),
            "distinct_episodes_count": len(dir_eps),
            "one_shot_opportunities": len(dir_oneshots),
            "one_shot_contracts": sum(e.chosen_contracts for e in dir_oneshots),
            "one_shot_gross_profit_dollars": float(sum((e.total_gross_profit for e in dir_oneshots), ZERO)),
            "one_shot_fees_dollars": float(sum((e.total_fees for e in dir_oneshots), ZERO)),
            "one_shot_net_profit_dollars": float(sum((e.total_net_profit for e in dir_oneshots), ZERO)),
            "one_shot_gross_capital_outlay_dollars": float(sum((e.gross_capital_outlay for e in dir_oneshots), ZERO)),
            "skip_reasons": dict(sorted(direction_skip_reasons[direction].items())),
        }

    # Slippage & leg-risk aggregates on one-shot opportunities
    surv_1c_one_cnt = sum(1 for e in one_shot_list if e.survives_1c_single_leg_slippage)
    surv_1c_all_cnt = sum(1 for e in one_shot_list if e.survives_1c_all_legs_slippage)
    ob_checked_cnt = sum(1 for e in one_shot_list if e.ob_all_legs_present)
    ob_confirmed_cnt = sum(1 for e in one_shot_list if e.ob_confirms_profitable is True)
    ob_exact_match_cnt = sum(1 for e in one_shot_list if e.ob_matches_list_markets_top)
    max_1leg_miss_loss = max((e.worst_case_1leg_miss_loss for e in one_shot_list), default=ZERO)
    sum_1leg_miss_loss = sum((e.worst_case_1leg_miss_loss for e in one_shot_list), ZERO)
    sum_unwind_cost = sum((e.immediate_unwind_cost_n_minus_1 for e in one_shot_list), ZERO)

    target_f = float(target_daily_dollars)
    daily_net_f = float(oneshot_net_per_day)
    daily_cap_f = float(oneshot_capital_per_day)

    limitations = [
        (
            "Non-atomic multi-leg execution & leg risk: Kalshi weather brackets trade as "
            "independent 6-leg binary markets with no atomic full-set combo/basket FOK order. "
            "Submitting 6 separate IOC taker orders exposes the trader to partial fills and "
            "adverse selection: missing even 1 leg leaves an unhedged directional position "
            f"(aggregate worst-case 1-leg-miss exposure across one-shot opportunities: "
            f"${float(sum_1leg_miss_loss):.2f}; immediate N-1 unwind cost: ${float(sum_unwind_cost):.2f})."
        ),
        (
            "Snapshot timing & polling cadence: `market_snapshots` is collected via periodic "
            "REST polling (minute-rounded `snapshot_ts`, median gap ~15 min, gaps up to ~14h). "
            "Within a single `snapshot_ts`, `yes_bid/yes_ask` come from a series-level "
            "`GET /markets` call while `ob_best_*` come from 6 sequential `GET /orderbook` calls, "
            "so quotes are NOT microsecond-synchronized across legs and transient sub-second "
            "arbitrages between polls are unobservable."
        ),
        (
            "Top-of-book depth & competition: Capacity is bounded strictly by displayed integer "
            "top-of-book size (`floor(min_i size_i)`); sub-1 fractional dust (`0 < size < 1`) "
            "yields 0 whole contracts. Resting top-of-book liquidity is also contested by faster "
            "low-latency participants, so real capture rate is strictly <= 100% of displayed TOB."
        ),
        (
            "Short sample window & uneven polling coverage: Data spans only "
            f"{n_observed_utc_days} UTC calendar day(s) ({elapsed_span_days:.2f} elapsed days), "
            "including partial first/last days (e.g., 2–5 snapshots on boundary days). "
            "Per-day capacity rates reflect collected snapshots, not continuous 24/7 WebSocket tape."
        ),
        (
            "Fee rounding & gross capital outlay: Exact Kalshi per-leg taker fees round UP to "
            "$0.01 per leg (at least $0.06/set on 6 legs whenever all legs are non-zero), which "
            "wipes out small-size 1–5c gross dislocations. Un-netted `SELL_ALL_YES` (`BUY_ALL_NO`) "
            "gross leg outlay assumes upfront funding of all N NO legs before any exchange event "
            "margin netting."
        ),
    ]

    daily_rows_out = []
    for d in sorted_days:
        rec = daily_one_shot[d]
        daily_rows_out.append(
            {
                "utc_day": d,
                "one_shot_opportunities": rec["one_shot_opportunities"],
                "buy_all_yes_count": rec["buy_all_yes_count"],
                "sell_all_yes_count": rec["sell_all_yes_count"],
                "contracts": rec["contracts"],
                "gross_profit_dollars": float(rec["gross_profit_dollars"]),
                "fees_dollars": float(rec["fees_dollars"]),
                "net_profit_dollars": float(rec["net_profit_dollars"]),
                "gross_capital_outlay_dollars": float(rec["gross_capital_outlay_dollars"]),
            }
        )

    return {
        "db_path": str(Path(db_path).resolve()),
        "target_daily_capacity_dollars": target_f,
        "snapshot_window": {
            "min_snapshot_ts": min(all_timestamps) if all_timestamps else None,
            "max_snapshot_ts": max(all_timestamps) if all_timestamps else None,
            "observed_utc_days": n_observed_utc_days,
            "elapsed_span_days": round(elapsed_span_days, 4),
            "total_event_snapshots_seen": len(sorted_keys),
            "valid_partition_event_snapshots": valid_event_snapshots,
            "validation_failures": dict(sorted(validation_failures.items())),
        },
        "by_direction": by_direction_summary,
        "overall": {
            "raw_net_profitable_snapshots_un_deduped": len(raw_profitable_evals),
            "distinct_episodes_count": len(all_episodes),
            "distinct_episodes_net_profit_dollars": float(total_episodes_net),
            "distinct_episodes_capital_outlay_dollars": float(total_episodes_capital),
            "one_shot_opportunity_count": len(one_shot_list),
            "one_shot_total_contracts": total_oneshot_contracts,
            "one_shot_total_gross_profit_dollars": float(total_oneshot_gross),
            "one_shot_total_fees_dollars": float(total_oneshot_fees),
            "one_shot_total_net_profit_dollars": float(total_oneshot_net),
            "one_shot_total_gross_capital_outlay_dollars": float(total_oneshot_capital),
            "conservative_daily_net_profit_dollars": round(daily_net_f, 4),
            "conservative_daily_capital_outlay_dollars": round(daily_cap_f, 4),
            "elapsed_daily_net_profit_dollars": round(oneshot_net_per_elapsed_day, 4),
            "elapsed_daily_capital_outlay_dollars": round(oneshot_capital_per_elapsed_day, 4),
            "pct_of_target_daily_net_profit": round((daily_net_f / target_f) * 100.0, 4) if target_f > 0 else 0.0,
            "pct_of_target_daily_capital": round((daily_cap_f / target_f) * 100.0, 4) if target_f > 0 else 0.0,
            "meets_target_daily_net_profit": daily_net_f >= target_f,
            "meets_target_daily_capital": daily_cap_f >= target_f,
        },
        "risk_and_latency": {
            "one_shot_survives_1c_single_leg_slippage": surv_1c_one_cnt,
            "one_shot_survives_1c_all_legs_slippage": surv_1c_all_cnt,
            "next_snapshot_checked": latency_next_snap_checked,
            "next_snapshot_still_profitable": latency_survived_next_snap,
            "next_snapshot_surviving_net_profit_dollars": float(latency_next_snap_net_profit),
            "ob_cross_checked": ob_checked_cnt,
            "ob_exact_top_match": ob_exact_match_cnt,
            "ob_confirms_profitable": ob_confirmed_cnt,
            "max_worst_case_1leg_miss_loss_dollars": float(max_1leg_miss_loss),
            "sum_worst_case_1leg_miss_loss_dollars": float(sum_1leg_miss_loss),
            "sum_immediate_unwind_cost_dollars": float(sum_unwind_cost),
        },
        "daily_one_shot_breakdown": daily_rows_out,
        "one_shot_opportunities": one_shot_records,
        "limitations": limitations,
    }


def format_partition_study_report(result: dict[str, Any]) -> str:
    """Format a compact, auditable plain-text/Markdown report of the partition study."""
    win = result["snapshot_window"]
    ov = result["overall"]
    rl = result["risk_and_latency"]
    target = result["target_daily_capacity_dollars"]

    lines: list[str] = [
        "# Temperature Bracket Full-Set Taker Arbitrage Capacity Study",
        f"- Database (read-only `mode=ro`): `{result['db_path']}`",
        (
            f"- Window: `{win['min_snapshot_ts']}` to `{win['max_snapshot_ts']}` "
            f"(`{win['observed_utc_days']}` observed UTC days / `{win['elapsed_span_days']:.2f}` elapsed days)"
        ),
        (
            f"- Event-snapshots evaluated: `{win['total_event_snapshots_seen']}` seen, "
            f"`{win['valid_partition_event_snapshots']}` passed strict partition validation, "
            f"validation failures: `{win['validation_failures']}`"
        ),
        "",
        "## Headline Capacity vs $1,500/day Target (Strict One-Shot, No Stale Stacking)",
        f"- Raw un-deduplicated net-profitable snapshots (includes stale repeats): `{ov['raw_net_profitable_snapshots_un_deduped']}`",
        f"- Distinct non-contiguous episodes: `{ov['distinct_episodes_count']}` (net `${ov['distinct_episodes_net_profit_dollars']:.2f}`, capital `${ov['distinct_episodes_capital_outlay_dollars']:.2f}`)",
        f"- **Conservative one-shot opportunities** (first chronological hit per event-direction): **`{ov['one_shot_opportunity_count']}`** (`{ov['one_shot_total_contracts']}` total contracts)",
        f"- One-shot totals: gross `${ov['one_shot_total_gross_profit_dollars']:.2f}` | per-leg rounded fees `${ov['one_shot_total_fees_dollars']:.2f}` | **net profit `${ov['one_shot_total_net_profit_dollars']:.2f}`** | gross capital `${ov['one_shot_total_gross_capital_outlay_dollars']:.2f}`",
        f"- **Conservative daily net profit** (all `{win['observed_utc_days']}` UTC days): **`${ov['conservative_daily_net_profit_dollars']:.2f}/day`** (`{ov['pct_of_target_daily_net_profit']:.2f}%` of `${target:.0f}/day` target; elapsed-day basis `${ov['elapsed_daily_net_profit_dollars']:.2f}/day`)",
        f"- **Conservative daily deployable capital** (all `{win['observed_utc_days']}` UTC days): **`${ov['conservative_daily_capital_outlay_dollars']:.2f}/day`** (`{ov['pct_of_target_daily_capital']:.2f}%` of `${target:.0f}/day` target; elapsed-day basis `${ov['elapsed_daily_capital_outlay_dollars']:.2f}/day`)",
        "",
        "## Direction Breakdown",
        "| Direction | Gross Arb Snaps (Pre-Fee) | Raw Net Snaps | Distinct Episodes | One-Shot Opps | One-Shot Contracts | One-Shot Fees | One-Shot Net PnL | One-Shot Capital |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dname in ("BUY_ALL_YES", "SELL_ALL_YES"):
        ds = result["by_direction"][dname]
        lines.append(
            f"| `{dname}` | {ds['gross_arb_snapshots_before_fees']} | "
            f"{ds['raw_net_profitable_snapshots_un_deduped']} | {ds['distinct_episodes_count']} | "
            f"{ds['one_shot_opportunities']} | {ds['one_shot_contracts']} | "
            f"${ds['one_shot_fees_dollars']:.2f} | ${ds['one_shot_net_profit_dollars']:.2f} | "
            f"${ds['one_shot_gross_capital_outlay_dollars']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Latency, Slippage & Leg-Risk Diagnostics (One-Shot Opportunities)",
            f"- Survives +1c adverse slippage on bottleneck leg: `{rl['one_shot_survives_1c_single_leg_slippage']}/{ov['one_shot_opportunity_count']}`",
            f"- Survives +1c adverse slippage on ALL legs: `{rl['one_shot_survives_1c_all_legs_slippage']}/{ov['one_shot_opportunity_count']}`",
            f"- Next-snapshot persistence check: `{rl['next_snapshot_still_profitable']}/{rl['next_snapshot_checked']}` still profitable at next poll (surviving net `${rl['next_snapshot_surviving_net_profit_dollars']:.2f}`)",
            f"- Within-pass `orderbook` cross-check: `{rl['ob_confirms_profitable']}/{rl['ob_cross_checked']}` confirmed profitable (`{rl['ob_exact_top_match']}/{rl['ob_cross_checked']}` exact price+size match with `list_markets`)",
            f"- Worst-case 1-leg-miss unhedged loss: max `${rl['max_worst_case_1leg_miss_loss_dollars']:.2f}`, sum `${rl['sum_worst_case_1leg_miss_loss_dollars']:.2f}` | sum immediate N-1 unwind cost `${rl['sum_immediate_unwind_cost_dollars']:.2f}`",
            "",
            "## Daily One-Shot Breakdown (Including Zero-Opportunity Days)",
            "| UTC Day | Opps | BUY_ALL_YES | SELL_ALL_YES | Contracts | Fees | Net PnL | Gross Capital |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["daily_one_shot_breakdown"]:
        lines.append(
            f"| `{row['utc_day']}` | {row['one_shot_opportunities']} | "
            f"{row['buy_all_yes_count']} | {row['sell_all_yes_count']} | "
            f"{row['contracts']} | ${row['fees_dollars']:.2f} | "
            f"${row['net_profit_dollars']:.2f} | ${row['gross_capital_outlay_dollars']:.2f} |"
        )

    lines.append("\n## Limitations")
    for idx, lim in enumerate(result["limitations"], start=1):
        lines.append(f"{idx}. {lim}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline temperature bracket full-set taker arbitrage capacity study on read-only SQLite."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("./data/kalshi_weather.sqlite"),
        help="Path to SQLite database (opened strictly read-only URI mode=ro).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full JSON output instead of Markdown report.",
    )
    args = parser.parse_args(argv)
    result = run_partition_study(args.db)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_partition_study_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
