"""$50k+ Portfolio Scaling Engine: multi-level passive ladders, liquidity-capped sizing,
cross-asset regional risk budgeting, and post-fill markout auto-throttling.

Designed to work cleanly alongside `strategy.py`, `safety.py`, and `demo_trader.py` without
weakening any hard safety invariants or counteracting production-readiness logic.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

from kalshi_weather import order_receipts
from kalshi_weather.fees import compute_fee, net_ev_per_contract
from kalshi_weather.strategy import TradeProposal, get_station_region


def _round_cent(x: float) -> float:
    return round(float(x) + 1e-12, 2)


@dataclass(frozen=True)
class ScalingProfile:
    """Bankroll-proportional allocation & ladder parameters for scaling up to $50k+."""

    # Multi-level passive ladder quoting (captures both queue-priority retail flow & sweeps)
    ladder_levels: int = 2  # 1..3 passive rungs
    l1_weight: float = 0.40  # fraction of market budget at L1 (price-improved 1c inside)
    l2_weight: float = 0.40  # fraction of market budget at L2 (join top-of-book; higher ROI)
    l3_weight: float = 0.20  # fraction of market budget at L3 (+1c deeper cushion on wide spreads)
    l3_min_spread: float = 0.06

    # Liquidity-proportional clip caps (prevents adverse fill-size skew on thin books!)
    max_clip_contracts_per_level: int = 150
    rain_max_clip_contracts_per_level: int = 500  # KXRAIN is ~750k contracts/day (deep liquid pool)
    min_clip_contracts: int = 1
    liquidity_clip_multiplier: float = 2.0  # cap L1 clip at mult * displayed_top_size (floor 25ct)
    rain_liquidity_clip_multiplier: float = 4.0
    min_displayed_clip_floor: int = 25

    # Bankroll-proportional portfolio risk budgets (scales smoothly from $1k -> $50k -> $250k)
    max_market_pct: float = 0.06  # 6% of equity max per single market (e.g. $3,000 on $50k)
    max_region_pct: float = 0.28  # 28% of equity max per synoptic weather region ($14k on $50k)
    max_total_pct: float = 0.88  # 88% max concurrent deployed equity ($44k on $50k)
    dsm_bond_region_multiplier: float = 2.0  # DSM-confirmed lock-ins carry ~0 forecast correlation
    min_market_cap_dollars: float = 15.0  # floor for small demo accounts

    @classmethod
    def for_bankroll(cls, bankroll_dollars: float, *, ladder_levels: int = 3) -> ScalingProfile:
        """Return a bankroll-calibrated scaling profile (tighter caps for small accounts, deeper for $50k+)."""
        eq = max(100.0, float(bankroll_dollars))
        if eq >= 50000.0:
            return cls(
                ladder_levels=max(1, min(3, ladder_levels)),
                max_clip_contracts_per_level=200,
                rain_max_clip_contracts_per_level=600,
                max_market_pct=0.08,
                max_region_pct=0.30,
                max_total_pct=0.90,
            )
        if eq >= 10000.0:
            return cls(
                ladder_levels=max(1, min(3, ladder_levels)),
                max_clip_contracts_per_level=150,
                rain_max_clip_contracts_per_level=350,
                max_market_pct=0.06,
                max_region_pct=0.28,
                max_total_pct=0.88,
            )
        return cls(
            ladder_levels=max(1, min(3, ladder_levels)),
            max_clip_contracts_per_level=100,
            rain_max_clip_contracts_per_level=150,
            max_market_pct=0.12,
            max_region_pct=0.35,
            max_total_pct=0.90,
        )

    # Verified expansion channels
    enable_rain_maker: bool = True
    enable_favorite_buy: bool = True
    enable_dsm_bonds: bool = True
    enable_intraday_tp_recycle: bool = True

    # Markout auto-throttling thresholds
    markout_min_samples: int = 12
    markout_warn_cents: float = -0.010  # -1.0c/ct rolling markout -> 0.5x size + 1c wider margin
    markout_severe_cents: float = -0.025  # -2.5c/ct rolling markout -> 0.25x size + 2c wider margin
    markout_disable_cents: float = -0.050  # -5.0c/ct rolling markout -> 0.0x (segment auto-disabled)


@dataclass(frozen=True)
class LadderOrderSpec:
    """Single passive post-only rung within a multi-level maker ladder."""

    market_ticker: str
    series_ticker: str
    event_ticker: str
    station_icao: str
    region: str
    segment: str  # e.g. "TEMP_LONGSHOT_SELL", "KXRAIN_SELL", "TEMP_FAVORITE_BUY", "DSM_BOND"
    level_index: int  # 1 = top improvement, 2 = join top-of-book, 3 = deeper cushion
    side: str  # "bid" or "ask"
    limit_price: float  # YES price in dollars
    contracts: int
    net_ev_per_contract: float
    max_loss_dollars: float
    post_only: bool = True


@dataclass(frozen=True)
class SegmentThrottle:
    """Dynamic scaling throttle emitted by `MarkoutMonitor` for one strategy segment."""

    segment: str
    sample_count: int
    mean_markout_dollars: float
    size_multiplier: float  # 1.0 = full speed, 0.5 = caution, 0.25 = defensive
    extra_margin_dollars: float  # added to minimum required net EV
    status: str  # "HEALTHY", "THROTTLED", "DEFENSIVE"


@dataclass
class FillMarkoutRecord:
    """Recorded fill used to measure post-fill 1m/5m/30m markout & settlement edge realization."""

    market_ticker: str
    segment: str
    side: str  # "bid" or "ask"
    fill_price: float
    contracts: float
    fill_ts: str
    model_prob: float | None
    station_icao: str = ""
    fill_id: str = ""
    markout_1m: float | None = None
    markout_5m: float | None = None
    markout_30m: float | None = None
    settlement_pnl_pc: float | None = None
    fee_dollars: float | None = None  # Total for this fill. Stored marks remain gross.
    fill_book_markout: float | None = None  # Immediate replay risk signal only.
    markout_5m_started_at: str | None = None
    markout_5m_observed_at: str | None = None

    def execution_time(self) -> datetime:
        ts = datetime.fromisoformat(self.fill_ts.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            raise ValueError("Fill time lacks a timezone")
        return ts.astimezone(timezone.utc)



def classify_strategy_segment(
    *,
    series_ticker: str,
    side: str,
    limit_price: float,
    obs_is_dsm_confirmed: bool = False,
    obs_physically_locked: bool = False,
    is_taker: bool = False,
) -> str:
    """Map a proposed trade into its canonical telemetry & markout segment."""
    st = (series_ticker or "").upper()
    if obs_is_dsm_confirmed and obs_physically_locked:
        base = "DSM_BOND"
    elif st == "KXRAIN":
        base = "KXRAIN_SELL" if side == "ask" else "KXRAIN_BUY"
    elif side == "bid":
        base = "TEMP_FAVORITE_BUY" if limit_price >= 0.65 else "TEMP_MID_BUY"
    else:
        base = "TEMP_LONGSHOT_SELL" if limit_price <= 0.30 else "TEMP_MID_SELL"
    return f"TAKER_{base}" if is_taker else base


def alpha_feedback_groups(segment: str, price: float) -> tuple[str, ...]:
    """Retain both legacy risk gates and pool the 55–96 cent alpha favorite range."""
    if segment in ('TEMP_FAVORITE_BUY', 'TEMP_MID_BUY') and 0.55 <= price <= 0.96:
        return segment, 'ALPHA_FAVORITE_BUY'
    return (segment,)


class MarkoutMonitor:
    """Tracks rolling post-fill markout and settlement PnL per segment to auto-protect edge at scale."""

    def __init__(self, profile: ScalingProfile | None = None) -> None:
        self.profile = profile or ScalingProfile()
        self._records: list[FillMarkoutRecord] = []
        self._by_fill: dict[str, FillMarkoutRecord] = {}
        self._by_market: dict[str, list[FillMarkoutRecord]] = defaultdict(list)

    @property
    def records(self) -> list[FillMarkoutRecord]:
        return list(self._records)

    def record_fill(
        self,
        *,
        market_ticker: str,
        segment: str,
        side: str,
        fill_price: float,
        contracts: float,
        model_prob: float | None,
        fill_ts: str | None = None,
        station_icao: str = "",
        fill_id: str = "",
        fee_dollars: float | None = None,
    ) -> FillMarkoutRecord:
        if (not math.isfinite(contracts) or contracts <= 0 or not 0 <= fill_price <= 1
                or (model_prob is not None and not 0 <= model_prob <= 1)
                or side not in ("ask", "bid") or not market_ticker
                or (fee_dollars is not None and (not math.isfinite(fee_dollars) or fee_dollars < 0))):
            raise ValueError("Invalid fill economics")
        if fill_id and (existing := self._by_fill.get(fill_id)) is not None:
            if (existing.market_ticker, existing.side, existing.contracts, existing.fill_price,
                    existing.segment) != (market_ticker, side, contracts, fill_price, segment):
                raise ValueError("Conflicting execution for the same fill ID")
            if fill_ts is not None:
                observed = datetime.fromisoformat(fill_ts.replace("Z", "+00:00"))
                if observed.tzinfo is None or observed != existing.execution_time():
                    raise ValueError("Conflicting execution time for the same fill ID")
            if fee_dollars is not None:
                if existing.fee_dollars not in (None, fee_dollars):
                    raise ValueError("Conflicting fee for the same fill ID")
                existing.fee_dollars = fee_dollars
            return existing
        ts = fill_ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rec = FillMarkoutRecord(
            market_ticker=market_ticker,
            segment=segment,
            side=side,
            fill_price=float(fill_price),
            contracts=float(contracts),
            fill_ts=ts,
            model_prob=None if model_prob is None else float(model_prob),
            station_icao=str(station_icao or "").upper(),
            fill_id=str(fill_id or ""),
            fee_dollars=fee_dollars,
        )
        rec.execution_time()
        self._records.append(rec)
        self._by_market[market_ticker].append(rec)
        if rec.fill_id:
            self._by_fill[rec.fill_id] = rec
        return rec

    def update_markouts_from_live_mids(
        self,
        mids_by_ticker: dict[str, float],
        *,
        now: datetime | None = None,
        started_at: datetime | None = None,
    ) -> int:
        """Take the first available mid at 1–3, 5–10 or 30–45 minutes, leaving missed windows empty."""
        ref = now or datetime.now(timezone.utc)
        start = started_at or ref
        if start.tzinfo is None or ref.tzinfo is None or start > ref:
            return 0
        updated = 0
        for rec in self._records:
            mid = mids_by_ticker.get(rec.market_ticker)
            if mid is None or not 0 < mid < 1 or rec.settlement_pnl_pc is not None:
                continue
            executed = rec.execution_time()
            first = (start - executed).total_seconds()
            age_s = (ref - executed).total_seconds()
            signed = (mid - rec.fill_price) if rec.side == "bid" else (rec.fill_price - mid)
            if 60 <= first <= age_s <= 180 and rec.markout_1m is None:
                rec.markout_1m = round(signed, 5)
                updated += 1
            if 300 <= first <= age_s <= 600 and rec.markout_5m is None:
                rec.markout_5m = round(signed, 5)
                rec.markout_5m_started_at = start.isoformat()
                rec.markout_5m_observed_at = ref.isoformat()
                updated += 1
            if 1800 <= first <= age_s <= 2700 and rec.markout_30m is None:
                rec.markout_30m = round(signed, 5)
                updated += 1
        return updated

    def update_mid_markout(
        self,
        *,
        market_ticker: str,
        new_mid: float,
        horizon: str = "5m",
    ) -> int:
        """Update signed markout (`+` = market moved in our favor, `-` = toxic adverse move)."""
        updated = 0
        for rec in self._by_market.get(market_ticker, ()):
            signed = (new_mid - rec.fill_price) if rec.side == "bid" else (rec.fill_price - new_mid)
            if horizon == "1m" and rec.markout_1m is None:
                rec.markout_1m = round(signed, 5)
                updated += 1
            elif horizon == "5m" and rec.markout_5m is None:
                rec.markout_5m = round(signed, 5)
                updated += 1
            elif horizon == "30m" and rec.markout_30m is None:
                rec.markout_30m = round(signed, 5)
                updated += 1
        return updated

    def record_settlement(self, *, market_ticker: str, outcome_yes: int) -> int:
        """Record realized settlement PnL/contract (`outcome_yes` in {0, 1}) for all fills on ticker."""
        if type(outcome_yes) is not int or outcome_yes not in (0, 1):
            raise ValueError("Expected a binary settlement outcome")
        y = float(outcome_yes)
        pending = []
        for rec in self._by_market.get(market_ticker, ()):
            pnl_pc = (y - rec.fill_price) if rec.side == "bid" else (rec.fill_price - y)
            mark = round(pnl_pc, 5)
            if rec.settlement_pnl_pc is not None and rec.settlement_pnl_pc != mark:
                raise ValueError("Conflicting settlement requires reconciliation")
            pending.append((rec, mark))
        for rec, mark in pending:
            rec.settlement_pnl_pc = mark
        return len(pending)

    def entry_throttle(self, segment, *, price, alpha, sizing_only=False, **kwargs):
        groups = alpha_feedback_groups(segment, price) if alpha else (segment,)
        if 'ALPHA_FAVORITE_BUY' in groups and segment != 'TEMP_FAVORITE_BUY':
            # Historical favorite losses also apply to the lower-priced proposals.
            groups += ('TEMP_FAVORITE_BUY',)
        return min((self.get_segment_throttle(group, sizing_only=alpha and sizing_only, **kwargs)
                    for group in groups),
                   key=lambda throttle: (throttle.size_multiplier, -throttle.extra_margin_dollars))

    def get_segment_throttle(
        self,
        segment: str,
        *,
        window: int = 50,
        exclude_fill_ids: set[str] | frozenset[str] | None = None,
        include_fill_ids: set[str] | None = None,
        loss_bounds: dict[tuple[str, int], float] | None = None,
        now: datetime | None = None,
        cooldown_probe_hours: float | None = None,
        sizing_only: bool = False,
    ) -> SegmentThrottle:
        """Return size multiplier & extra margin based on rolling markout / realized PnL."""
        if type(window) is not int or window <= 0:
            raise ValueError("Invalid feedback window")
        observed = []
        for r in self._records:
            if r.segment != segment and not (
                segment == 'ALPHA_FAVORITE_BUY'
                and segment in alpha_feedback_groups(r.segment, r.fill_price)
            ):
                continue
            if exclude_fill_ids and r.fill_id and r.fill_id in exclude_fill_ids:
                continue
            if include_fill_ids is not None and r.fill_id not in include_fill_ids:
                continue
            v = r.settlement_pnl_pc
            for minutes, mid in ((30, r.markout_30m), (5, r.markout_5m), (1, r.markout_1m)):
                if v is not None:
                    break
                bound = loss_bounds.get((r.fill_id, minutes)) if loss_bounds else None
                v = mid if mid is not None else bound
            if v is None:
                v = r.fill_book_markout
            if v is not None:
                if not math.isfinite(v):
                    raise ValueError("Non-finite fill mark")
                observed.append((r, v - (r.fee_dollars or 0) / r.contracts))
        # Reconciliation can deliver old fills after new ones. Blank observations
        # cannot displace an existing loss from the rolling sample.
        observed.sort(key=lambda pair: (pair[0].execution_time(), pair[0].fill_id))
        recent = observed[-window:]
        n = len(recent)
        # Preserve the equal-fill downside check and also stop on size-weighted losses.
        mean_v = min(statistics.fmean(v for _, v in recent),
                     math.fsum(r.contracts*v for r, v in recent) /
                     math.fsum(r.contracts for r, _ in recent)) if recent else 0.0
        if n < self.profile.markout_min_samples:
            return SegmentThrottle(
                segment=segment,
                sample_count=n,
                mean_markout_dollars=round(mean_v, 5),
                size_multiplier=1.0,
                extra_margin_dollars=0.0,
                status="HEALTHY",
            )

        if mean_v <= self.profile.markout_disable_cents:
            # Optional deadlock-breaking probe recovery: after `cooldown_probe_hours` with no new
            # fills (or if the newest >=3 consecutive fills were all non-negative), allow guarded
            # reduced-size DEFENSIVE probing with +2c margin so fixed models can earn recovery.
            if cooldown_probe_hours is not None and cooldown_probe_hours > 0 and recent:
                ref_now = now or datetime.now(timezone.utc)
                last_fill_age_h = (ref_now - recent[-1][0].execution_time()).total_seconds() / 3600.0
                recent_tail = recent[-5:]
                recent_tail_eq = statistics.fmean(v for _, v in recent_tail)
                recent_tail_wt = (
                    math.fsum(r.contracts * v for r, v in recent_tail)
                    / math.fsum(r.contracts for r, _ in recent_tail)
                )
                recent_tail_ok = len(recent_tail) >= 3 and min(recent_tail_eq, recent_tail_wt) >= 0.0
                if last_fill_age_h >= float(cooldown_probe_hours) or recent_tail_ok:
                    return SegmentThrottle(
                        segment=segment,
                        sample_count=n,
                        mean_markout_dollars=round(mean_v, 5),
                        size_multiplier=0.50 if recent_tail_ok else 0.40,
                        extra_margin_dollars=0.01 if recent_tail_ok else 0.02,
                        status="THROTTLED" if recent_tail_ok else "DEFENSIVE",
                    )
            # In sizing-only mode use the existing severe-loss tier below.
            if not sizing_only:
                return SegmentThrottle(
                    segment=segment,
                    sample_count=n,
                    mean_markout_dollars=round(mean_v, 5),
                    size_multiplier=0.0,
                    extra_margin_dollars=0.05,
                    status="DISABLED",
                )
        if mean_v <= self.profile.markout_severe_cents:
            return SegmentThrottle(
                segment=segment,
                sample_count=n,
                mean_markout_dollars=round(mean_v, 5),
                size_multiplier=0.25,
                extra_margin_dollars=0.02,
                status="DEFENSIVE",
            )
        if mean_v <= self.profile.markout_warn_cents:
            return SegmentThrottle(
                segment=segment,
                sample_count=n,
                mean_markout_dollars=round(mean_v, 5),
                size_multiplier=0.50,
                extra_margin_dollars=0.01,
                status="THROTTLED",
            )
        return SegmentThrottle(
            segment=segment,
            sample_count=n,
            mean_markout_dollars=round(mean_v, 5),
            size_multiplier=1.0,
            extra_margin_dollars=0.0,
            status="HEALTHY",
        )

    def _summarize_group(self, recs: list[FillMarkoutRecord]) -> dict[str, Any]:
        m1 = [r.markout_1m for r in recs if r.markout_1m is not None]
        m5 = [r.markout_5m for r in recs if r.markout_5m is not None]
        m30 = [r.markout_30m for r in recs if r.markout_30m is not None]
        settled = [r.settlement_pnl_pc for r in recs if r.settlement_pnl_pc is not None]
        final = [r for r in recs if r.settlement_pnl_pc is not None]
        qty = math.fsum(r.contracts for r in final)
        gross = math.fsum(r.settlement_pnl_pc * r.contracts for r in final)
        missing = sum(r.fee_dollars is None for r in final)
        fees = math.fsum(r.fee_dollars or 0 for r in final)
        net = gross - fees if qty and not missing else None
        return {
            "fills": len(recs),
            "marks_1m": len(m1), "marks_5m": len(m5), "marks_30m": len(m30),
            "settled_fills": len(final),
            "settled_markets": len({r.market_ticker for r in final}),
            "settled_contracts": round(qty, 6),
            "settled_missing_fees": missing,
            "settled_net_dollars": round(net, 6) if net is not None else None,
            "contract_weighted_settled_gross_pc": round(gross / qty, 6) if qty else None,
            "contract_weighted_settled_net_pc": round(net / qty, 6) if net is not None else None,
            "total_contracts": round(sum(r.contracts for r in recs), 2),
            "mean_markout_1m": round(statistics.fmean(m1), 5) if m1 else None,
            "mean_markout_5m": round(statistics.fmean(m5), 5) if m5 else None,
            "mean_markout_30m": round(statistics.fmean(m30), 5) if m30 else None,
            "mean_settled_pnl_pc": round(statistics.fmean(settled), 5) if settled else None,
        }

    def summary_by_segment(self) -> dict[str, dict[str, Any]]:
        """Return compact markout & realized PnL diagnostics grouped by strategy segment."""
        segs = sorted({r.segment for r in self._records})
        out: dict[str, dict[str, Any]] = {}
        for seg in segs:
            recs = [r for r in self._records if r.segment == seg]
            th = self.get_segment_throttle(seg)
            stats = self._summarize_group(recs)
            stats["throttle_status"] = th.status
            stats["size_multiplier"] = th.size_multiplier
            out[seg] = stats
        return out

    def summary_breakdown(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Return live 1m/5m/30m/settlement markout breakdown by segment, side, and station."""
        by_side: dict[str, list[FillMarkoutRecord]] = defaultdict(list)
        by_station: dict[str, list[FillMarkoutRecord]] = defaultdict(list)
        for r in self._records:
            by_side[r.side].append(r)
            by_station[r.station_icao or "UNKNOWN"].append(r)
        return {
            "by_segment": self.summary_by_segment(),
            "by_side": {k: self._summarize_group(v) for k, v in sorted(by_side.items())},
            "by_station": {k: self._summarize_group(v) for k, v in sorted(by_station.items())},
        }


@dataclass
class PortfolioScaleAllocator:
    """Bankroll-proportional cross-asset exposure & liquidity-aware clip allocator.

    Unifies `KXHIGH`, `KXLOWT`, and `KXRAIN` under shared synoptic regional risk caps
    while giving DSM-confirmed physical lock-in bonds separate non-correlated headroom.
    """

    equity_dollars: float
    profile: ScalingProfile = field(default_factory=ScalingProfile)
    hard_max_open_exposure: float | None = None
    hard_max_single_market_exposure: float | None = None
    hard_max_contracts_per_order: int = 500
    market_exposure: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    region_exposure: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    total_exposure: float = 0.0

    def market_cap_dollars(self) -> float:
        cap = max(self.profile.min_market_cap_dollars, self.equity_dollars * self.profile.max_market_pct)
        if self.hard_max_single_market_exposure and self.hard_max_single_market_exposure > 0.0:
            cap = min(cap, self.hard_max_single_market_exposure)
        return round(cap, 2)

    def region_cap_dollars(self, *, is_dsm_bond: bool = False) -> float:
        base = max(self.profile.min_market_cap_dollars * 2.0, self.equity_dollars * self.profile.max_region_pct)
        if is_dsm_bond:
            base *= self.profile.dsm_bond_region_multiplier
        return round(base, 2)

    def total_cap_dollars(self) -> float:
        cap = max(self.profile.min_market_cap_dollars * 3.0, self.equity_dollars * self.profile.max_total_pct)
        if self.hard_max_open_exposure and self.hard_max_open_exposure > 0.0:
            cap = min(cap, self.hard_max_open_exposure)
        return round(cap, 2)

    def remaining_budget_dollars(
        self,
        *,
        market_ticker: str,
        station_icao: str,
        is_dsm_bond: bool = False,
    ) -> float:
        reg = get_station_region(station_icao)
        rem_mkt = self.market_cap_dollars() - self.market_exposure.get(market_ticker, 0.0)
        rem_reg = self.region_cap_dollars(is_dsm_bond=is_dsm_bond) - self.region_exposure.get(reg, 0.0)
        rem_tot = self.total_cap_dollars() - self.total_exposure
        return max(0.0, min(rem_mkt, rem_reg, rem_tot))

    def reserve(self, *, market_ticker: str, station_icao: str, dollars: float) -> None:
        d = max(0.0, float(dollars))
        reg = get_station_region(station_icao)
        self.market_exposure[market_ticker] = self.market_exposure.get(market_ticker, 0.0) + d
        self.region_exposure[reg] = self.region_exposure.get(reg, 0.0) + d
        self.total_exposure += d

    def release(self, *, market_ticker: str, station_icao: str, dollars: float) -> None:
        d = max(0.0, float(dollars))
        reg = get_station_region(station_icao)
        self.market_exposure[market_ticker] = max(0.0, self.market_exposure.get(market_ticker, 0.0) - d)
        self.region_exposure[reg] = max(0.0, self.region_exposure.get(reg, 0.0) - d)
        self.total_exposure = max(0.0, self.total_exposure - d)

    def liquidity_clip_cap(
        self,
        *,
        displayed_top_size: float | None,
        recent_sweep_volume: float | None = None,
        level_index: int = 1,
        series_ticker: str = "",
    ) -> int:
        """Compute anti-adverse-selection clip cap for one passive rung.

        On thin temperature books, caps L1 tightly so a single toxic sweep cannot fill 10x more
        contracts on a loser than normal retail fills on winners. On deep liquid `KXRAIN` books
        (~750k contracts/day), scales clip caps proportionally to displayed depth.
        """
        is_rain = (series_ticker or "").upper() == "KXRAIN"
        level_mult = 1.0 if level_index == 1 else (1.5 if level_index == 2 else 2.0)
        base_limit = (
            self.profile.rain_max_clip_contracts_per_level
            if is_rain
            else self.profile.max_clip_contracts_per_level
        )
        liq_mult = (
            self.profile.rain_liquidity_clip_multiplier
            if is_rain
            else self.profile.liquidity_clip_multiplier
        )
        base_cap = int(round(base_limit * level_mult))

        liq_refs: list[float] = []
        if displayed_top_size is not None and displayed_top_size > 0:
            liq_refs.append(float(displayed_top_size) * liq_mult * level_mult)
        if recent_sweep_volume is not None and recent_sweep_volume > 0:
            liq_refs.append(float(recent_sweep_volume) * 0.50 * level_mult)

        if liq_refs:
            liq_cap = int(math.floor(max(max(liq_refs), float(self.profile.min_displayed_clip_floor))))
            cap = min(base_cap, liq_cap)
        else:
            cap = base_cap

        return max(self.profile.min_clip_contracts, min(cap, self.hard_max_contracts_per_order))


def build_passive_ladder(
    *,
    proposal: TradeProposal,
    yes_bid: float | None,
    yes_ask: float | None,
    yes_bid_size: float | None = None,
    yes_ask_size: float | None = None,
    fee_type: str = "quadratic",
    fee_multiplier: float = 1.0,
    min_net_ev: float = 0.02,
    allocator: PortfolioScaleAllocator,
    profile: ScalingProfile | None = None,
    markout_monitor: MarkoutMonitor | None = None,
    obs_is_dsm_confirmed: bool = False,
    obs_physically_locked: bool = False,
    max_price_cap: float | None = None,
    min_price_floor: float | None = None,
) -> list[LadderOrderSpec]:
    """Expand a qualified maker `TradeProposal` into a 1–3 level liquidity-capped passive ladder.

    - L1: `proposal.limit_price` (typically 1c price-improved inside spread when spread >= 2c).
    - L2: join top-of-book (`yes_ask` for SELL YES / `yes_bid` for BUY YES) — catches sweeps at
      better price & higher ROI (+18.7% vs +16.8% on L1 in zero-lookahead replay).
    - L3: +1c deeper cushion (`yes_ask + 0.01` / `yes_bid - 0.01`) when spread >= `l3_min_spread`.

    Strictly guarantees:
    - Every rung is strictly passive (`post_only=True`, never crosses the opposing top-of-book).
    - Every rung satisfies `net_ev_per_contract >= min_net_ev + throttle.extra_margin_dollars`.
    - Total ladder collateral strictly fits within remaining market, region, and global budgets.
    """
    if proposal.action != "PLACE_MAKER" or proposal.side not in ("bid", "ask") or proposal.limit_price is None:
        return []

    prof = profile or allocator.profile
    side = proposal.side
    segment = classify_strategy_segment(
        series_ticker=proposal.series_ticker,
        side=side,
        limit_price=proposal.limit_price,
        obs_is_dsm_confirmed=obs_is_dsm_confirmed,
        obs_physically_locked=obs_physically_locked,
    )
    throttle = markout_monitor.get_segment_throttle(segment) if markout_monitor else None
    size_mult = throttle.size_multiplier if throttle else 1.0
    req_ev = min_net_ev + (throttle.extra_margin_dollars if throttle else 0.0)

    is_dsm_bond = segment == "DSM_BOND"
    total_budget = allocator.remaining_budget_dollars(
        market_ticker=proposal.market_ticker,
        station_icao=proposal.station_icao,
        is_dsm_bond=is_dsm_bond,
    ) * size_mult
    if total_budget < 0.50:
        return []

    bid = yes_bid if (yes_bid is not None and 0.0 <= yes_bid <= 1.0) else 0.0
    ask = yes_ask if (yes_ask is not None and 0.0 <= yes_ask <= 1.0) else 1.0
    spread = max(0.0, ask - bid)

    # Candidate rung prices & relative budget weights
    rung_specs: list[tuple[int, float, float]] = []
    l1_px = _round_cent(proposal.limit_price)
    rung_specs.append((1, l1_px, prof.l1_weight))

    n_levels = max(1, min(3, int(prof.ladder_levels)))
    if n_levels >= 2:
        l2_px = _round_cent(ask if side == "ask" else bid)
        # If L1 already joined top-of-book (e.g. 1c spread), step L2 1c deeper for sweep capture
        if abs(l2_px - l1_px) < 0.005:
            l2_px = _round_cent(l1_px + 0.01 if side == "ask" else l1_px - 0.01)
        rung_specs.append((2, l2_px, prof.l2_weight))

    if n_levels >= 3 and spread >= prof.l3_min_spread:
        prev_px = rung_specs[-1][1]
        l3_px = _round_cent(prev_px + 0.01 if side == "ask" else prev_px - 0.01)
        rung_specs.append((3, l3_px, prof.l3_weight))

    # Normalize weights across active rungs
    w_sum = sum(w for _, _, w in rung_specs)
    if w_sum <= 0.0:
        return []

    top_size = yes_ask_size if side == "ask" else yes_bid_size
    out: list[LadderOrderSpec] = []
    remaining_budget = total_budget
    seen_prices: set[float] = set()

    for lvl_idx, px, w in rung_specs:
        if px in seen_prices or not (0.02 <= px <= 0.98):
            continue
        # Strictly post_only passive invariants
        if side == "ask" and px <= bid + 1e-9:
            continue
        if side == "bid" and px >= ask - 1e-9:
            continue
        if max_price_cap is not None and side == "ask" and px > max_price_cap + 1e-9:
            continue
        if min_price_floor is not None and side == "bid" and px < min_price_floor - 1e-9:
            continue

        ev_pc = net_ev_per_contract(
            model_prob_yes=proposal.model_prob,
            yes_price=px,
            side=side,
            contracts=1,
            is_maker=True,
            fee_type=fee_type,
            fee_multiplier=fee_multiplier,
        )
        if ev_pc < req_ev - 1e-9:
            continue

        cost_pc = px if side == "bid" else round(1.0 - px, 4)
        if cost_pc <= 0.01:
            continue

        rung_budget = min(remaining_budget, total_budget * (w / w_sum))
        # Kelly fraction on this rung (binary Kelly = ev / (1 - cost) = ev / payout_gain)
        win_prob = proposal.model_prob if side == "bid" else (1.0 - proposal.model_prob)
        full_kelly = max(0.0, (win_prob - cost_pc) / max(1.0 - cost_pc, 0.02))
        kelly_dollars = allocator.equity_dollars * 0.25 * full_kelly * size_mult
        eff_dollars = min(rung_budget, kelly_dollars)
        raw_qty = int(math.floor(eff_dollars / cost_pc))

        clip_cap = allocator.liquidity_clip_cap(
            displayed_top_size=top_size,
            level_index=lvl_idx,
            series_ticker=proposal.series_ticker,
        )
        qty = min(raw_qty, clip_cap, allocator.hard_max_contracts_per_order)
        if qty <= 0:
            continue

        fee = float(
            compute_fee(
                qty,
                px,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
        )
        max_loss = round(qty * cost_pc + fee, 4)
        if max_loss > remaining_budget + 1e-9:
            qty = int(math.floor(max(0.0, remaining_budget - fee) / cost_pc))
            if qty <= 0:
                continue
            max_loss = round(qty * cost_pc + fee, 4)

        seen_prices.add(px)
        remaining_budget = max(0.0, remaining_budget - max_loss)
        out.append(
            LadderOrderSpec(
                market_ticker=proposal.market_ticker,
                series_ticker=proposal.series_ticker,
                event_ticker=proposal.event_ticker,
                station_icao=proposal.station_icao,
                region=proposal.region,
                segment=segment,
                level_index=lvl_idx,
                side=side,
                limit_price=px,
                contracts=qty,
                net_ev_per_contract=round(ev_pc, 5),
                max_loss_dollars=max_loss,
                post_only=True,
            )
        )

    return out


def _ladder_side(order: dict[str, Any]) -> str:
    side = order.get("book_side") or order.get("side")
    action = order.get("action")
    if side in ("yes", "no") and action in ("buy", "sell"):
        side = "bid" if (side == "yes") == (action == "buy") else "ask"
    if side not in ("bid", "ask"):
        raise order_receipts.UncertainOrder("Ambiguous order direction")
    return side


def _partial_order(order: dict[str, Any]) -> bool:
    if "fill_count_fp" in order or "fill_count" in order:
        if order_receipts.quantity(order, "fill_count"):
            return True
    if "initial_count_fp" in order or "initial_count" in order:
        return (order_receipts.quantity(order, "initial_count")
                != order_receipts.quantity(order, "remaining_count"))
    # A remaining amount alone does not rule out an earlier partial fill.
    return "fill_count_fp" not in order and "fill_count" not in order


def _validate_ladder(desired_rungs, resting_orders):
    tickers = {r.market_ticker for r in desired_rungs}
    seen = set()
    for order in resting_orders:
        ticker = order.get("ticker") or order.get("market_ticker")
        oid = order_receipts.identity(order, ticker=ticker)
        tickers.add(ticker)
        if (oid in seen or not ticker or order.get("status", "resting") != "resting"
                or not order_receipts.quantity(order, "remaining_count")):
            raise order_receipts.UncertainOrder("Invalid or duplicate resting order")
        _ladder_side(order)
        seen.add(oid)
    if len(tickers) > 1 or (tickers and not all(tickers)):
        raise order_receipts.UncertainOrder("Cannot reconcile different markets in one ladder")


def reconcile_ladder_orders(
    *,
    desired_rungs: Sequence[LadderOrderSpec],
    resting_orders: Sequence[dict[str, Any]],
    price_tolerance: float = 0.005,
) -> tuple[list[dict[str, Any]], list[LadderOrderSpec]]:
    """Diff desired passive ladder rungs against currently resting exchange orders.

    Preserves queue priority on existing resting orders whose `(side, price)` already match a
    desired rung within `price_tolerance`, returning `(orders_to_cancel, rungs_to_submit)`.
    """
    _validate_ladder(desired_rungs, resting_orders)
    matched_resting_ids: set[str] = set()
    rungs_to_submit: list[LadderOrderSpec] = []

    for rung in desired_rungs:
        found_id: str | None = None
        for ro in resting_orders:
            oid = str(ro.get("order_id") or "")
            if not oid or oid in matched_resting_ids:
                continue
            r_side = _ladder_side(ro)
            if r_side != rung.side or order_receipts.quantity(ro, "remaining_count") > rung.contracts:
                continue
            r_px = ro.get("yes_price_dollars")
            if r_px is None:
                r_px = ro.get("price")
            if r_px is None and ro.get("yes_price") is not None:
                r_px = float(ro["yes_price"]) / 100.0
            if r_px is None:
                continue
            if abs(float(r_px) - rung.limit_price) <= price_tolerance:
                found_id = oid
                break
        if found_id is not None:
            matched_resting_ids.add(found_id)
        else:
            rungs_to_submit.append(rung)

    orders_to_cancel = [
        ro
        for ro in resting_orders
        if str(ro.get("order_id") or "") not in matched_resting_ids
    ]
    return orders_to_cancel, rungs_to_submit


@dataclass(frozen=True)
class LadderAmendment:
    """In-place amend instruction pairing a mismatched resting order with a desired rung."""

    order_id: str
    client_order_id: str | None
    rung: LadderOrderSpec


def plan_queue_preserving_ladder_actions(
    *,
    desired_rungs: Sequence[LadderOrderSpec],
    resting_orders: Sequence[dict[str, Any]],
    price_tolerance: float = 0.005,
    max_amend_price_diff: float = 0.05,
) -> tuple[list[dict[str, Any]], list[LadderAmendment], list[LadderOrderSpec]]:
    """Plan FIFO-queue-preserving actions: keep matching orders, amend small price shifts, batch-cancel rest.

    Returns `(orders_to_cancel, orders_to_amend, rungs_to_submit)`.
    """
    to_cancel, to_submit = reconcile_ladder_orders(
        desired_rungs=desired_rungs,
        resting_orders=resting_orders,
        price_tolerance=price_tolerance,
    )
    # V2 count includes prior fills. Never replenish a partially filled quote
    # from the old snapshot. Cancel obsolete remainders and wait for refreshed risk.
    if any(_partial_order(ro) for ro in resting_orders):
        return to_cancel, [], []
    amends: list[LadderAmendment] = []
    remaining_cancel = list(to_cancel)
    remaining_submit: list[LadderOrderSpec] = []

    for rung in to_submit:
        paired_idx: int | None = None
        best_diff = max_amend_price_diff + 1e-9
        for idx, ro in enumerate(remaining_cancel):
            oid = str(ro.get("order_id") or "")
            if not oid:
                continue
            r_side = _ladder_side(ro)
            if r_side != rung.side or order_receipts.quantity(ro, "remaining_count") > rung.contracts:
                continue
            r_px = ro.get("yes_price_dollars")
            if r_px is None:
                r_px = ro.get("price")
            if r_px is None and ro.get("yes_price") is not None:
                r_px = float(ro["yes_price"]) / 100.0
            if r_px is None:
                continue
            # An amendment has no post-only guarantee. Never move toward
            # the spread or resize. New quotes use a separate post-only create.
            if (order_receipts.quantity(ro, "remaining_count") != rung.contracts
                    or (r_side == "ask" and rung.limit_price <= float(r_px))
                    or (r_side == "bid" and rung.limit_price >= float(r_px))):
                continue
            diff = abs(float(r_px) - rung.limit_price)
            if diff <= best_diff:
                best_diff = diff
                paired_idx = idx
        if paired_idx is not None:
            ro = remaining_cancel.pop(paired_idx)
            amends.append(
                LadderAmendment(
                    order_id=str(ro["order_id"]),
                    client_order_id=ro.get("client_order_id"),
                    rung=rung,
                )
            )
        else:
            remaining_submit.append(rung)

    return remaining_cancel, amends, remaining_submit
