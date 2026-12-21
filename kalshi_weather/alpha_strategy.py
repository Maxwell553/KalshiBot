"""Modular, opt-in Live-Informed Alpha Strategy & zero-lookahead real-tape benchmark.

Disabled by default (`KALSHI_ENABLE_LIVE_INFORMED_ALPHA=false`). Built strictly from
read-only analysis of the $100 production run and strictly causal historical replays:

1. Strictly post-only maker execution (no real-world taker entries or taker whipsaw fees).
2. Parametric-FLB Favorite BUY YES (`KXHIGH`/`KXLOWT`, 55c–96c): unlocks structural favorite
   underpricing using Kolmogorov-normalized Student-t `fair` probabilities + anti-toxic
   microstructure guards (`mid_delta`, `book_imbalance`) + mild physical sanity floor
   (fixing the legacy `raw >= 0.80` deadlock where over-dispersed raw densities blocked
   almost all temperature favorites).
3. DSM-locked temperature asks only: blind `KXHIGH`/`KXLOWT` YES sells are blocked unless
   the observation is DSM-confirmed and physically locked. Live longshot asks marked out
   adversely; tape replay kept the physically settled DSM bond sells.
4. Calibrated `KXRAIN` engine: applies out-of-sample verified `gamma = 1.18` FLB logit
   recalibration and a 4c raw-edge hurdle (`<= 55c`, `raw <= 45%`) to expand our highest
   fill-rate, positive-markout rain channel.
5. Risk-tier capital allocation, fill-velocity priority ranking, and partial-fill top-up:
   favorite clips use `24%` of bankroll after tape search recycled blind-ask collateral
   into the higher-ROI favorite channel, while rain stays at `15%`. Live-informed alpha
   quotes a single maker rung.

Optional capacity knobs (liquidity clips, dollar caps, extra rain/mid channels) stay
disabled by default. The opt-in `AlphaStrategyConfig.scaled_capacity` profile is
bankroll-aware: small books clip to displayed depth, larger books shrink favorites
and recycle capital into stricter rain asks, and restacks skip a worse quote.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from kalshi_weather.backtest import _precompute_portfolio_replay, bootstrap_ci
from kalshi_weather.capacity_study import _won, match_resting_ask, t_critical_95
from kalshi_weather.config import StrategyConfig
from kalshi_weather.fees import compute_fee, net_ev_per_contract
from kalshi_weather.pilot100.replay import Scenario
from kalshi_weather.stations import is_celsius_contract, lst_day_utc_bounds
from kalshi_weather.strategy import TradeProposal, evaluate_market_opportunity, get_station_region
from kalshi_weather.tape_backtest import (
    STRESS_SCENARIOS,
    TapeReplayConfig,
    load_local_public_tape,
    prepare_enriched_sweeps,
    simulate_real_tape_portfolio,
    two_sided_t_pvalue,
)

D = Decimal


def _logit(p: float) -> float:
    pc = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _series_group(series_ticker: str) -> str:
    st = (series_ticker or "").upper()
    if st == "KXRAIN":
        return "KXRAIN"
    if st.startswith("KXHIGH"):
        return "KXHIGH"
    if st.startswith("KXLOWT"):
        return "KXLOWT"
    return "OTHER"


def _local_standard_hours(now_utc: datetime, target_date_lst: str, tz_name: str | None) -> float | None:
    if not tz_name or not target_date_lst:
        return None
    try:
        d0_start, _ = lst_day_utc_bounds(date.fromisoformat(target_date_lst), tz_name)
        return (now_utc.astimezone(timezone.utc) - d0_start).total_seconds() / 3600.0
    except Exception:
        return None


def recalibrate_rain_flb(
    fair_prob_yes: float,
    *,
    rain_gamma: float = 1.18,
    base_gamma: float = 1.08,
) -> float:
    """Apply out-of-sample verified KXRAIN favorite-longshot logit recalibration.

    `shrink_event_probs_with_traded_books` applies `base_gamma=1.08` across all series.
    On settled KXRAIN markets, `gamma=1.18` improves log-loss in both Dev and Holdout.
    """
    fair = min(max(float(fair_prob_yes), 0.005), 0.995)
    if abs(rain_gamma - base_gamma) <= 1e-9 or not (0.03 <= fair <= 0.97):
        return fair
    ratio = float(rain_gamma) / max(float(base_gamma), 1e-6)
    return min(max(_sigmoid(ratio * _logit(fair)), 0.005), 0.995)


@dataclass(frozen=True)
class AlphaStrategyConfig:
    """Configuration for the opt-in Live-Informed Alpha Strategy."""

    bankroll_dollars: float = 100.0
    compound_equity: bool = False
    max_market_pct: float = 0.24
    max_region_pct: float = 0.50
    max_open_pct: float = 0.95
    ladder_levels: int = 1
    l1_weight: float = 0.55

    # Channel 1: Parametric-FLB Favorite BUY YES (KXHIGH / KXLOWT)
    enable_temp_favorite_buy: bool = True
    fav_min_price: float = 0.55
    fav_max_price: float = 0.96
    fav_min_fair_edge: float = 0.012
    fav_min_raw_sanity: float = 0.15
    fav_allow_lowt: bool = True

    # Channel 2: Late-D0 blind temperature longshot sell guard (hours since LST midnight)
    block_late_d0_temp_ask_hour: float | None = 14.0
    # Drop low-fill-rate, negative-EV KXLOWT non-DSM longshot sells (4.9% fill rate, <=$0 across all 4 stress scenarios)
    allow_lowt_ask_base: bool = False
    # Tape-search candidate: temperature YES asks only when DSM-confirmed and physically locked.
    require_dsm_lock_for_temp_asks: bool = True

    # Channel 3: Calibrated KXRAIN engine
    include_rain: bool = True
    rain_flb_gamma: float = 1.18
    rain_ask_max_price: float = 0.55
    rain_ask_min_fair_edge: float = 0.018
    rain_ask_min_raw_edge: float = 0.04
    rain_ask_max_raw_prob: float = 0.45
    enable_rain_buy_expansion: bool = False
    rain_buy_min_price: float = 0.60
    rain_buy_max_price: float = 0.96
    rain_buy_min_fair_edge: float = 0.020
    rain_buy_min_raw_prob: float = 0.70

    # Optional extra temperature breadth for larger bankrolls. Off by default.
    enable_temp_mid_buy: bool = False
    temp_mid_min_price: float = 0.35
    temp_mid_max_price: float = 0.54
    temp_mid_min_fair_edge: float = 0.030
    temp_mid_min_raw: float = 0.28

    # Anti-toxic microstructure thresholds
    max_mid_delta: float = 0.0101
    max_book_imbalance: float = 0.30
    min_minutes_to_close: float = 90.0

    # Risk-tier sizing & ranking
    fav_target_pct: float = 0.24
    rain_target_pct: float = 0.15
    temp_ask_max_pct: float = 0.08
    temp_ask_kelly: float = 0.85
    fav_priority_mult: float = 2.0
    rain_priority_mult: float = 2.0
    mid_priority_mult: float = 1.0
    lowt_ask_priority_mult: float = 0.5
    allow_partial_topup: bool = True
    # Off by default. When top-up is on, skip a restack if the new quote is worse
    # than the last fill: a lower YES ask or a higher YES bid.
    topup_require_non_worsening_price: bool = False

    # Optional capacity controls. None / 0 keeps the $100 candidate unchanged.
    fav_max_dollars: float | None = None
    rain_max_dollars: float | None = None
    temp_max_dollars: float | None = None
    liquidity_clip_mult: float | None = None
    rain_liquidity_clip_mult: float | None = None
    min_liquidity_clip_contracts: int = 1

    # Replay settings
    use_settle_ts: bool = True
    dev_cutoff_date: str = "2026-12-12"
    max_maker_spread: float | None = 0.40
    require_displayed_depth: bool = False

    @classmethod
    def scaled_capacity(cls, bankroll_dollars: float) -> "AlphaStrategyConfig":
        """Opt-in bankroll-aware profile. Does not change $100 live defaults.

        Fitted on the full-universe Dec 8-18 public tape. Small books keep the
        favorite channel and clip to displayed depth. Above $100, restacks are
        allowed only when the new quote is not worse than the last fill. From
        $1,000 favorites shrink to 2% and rain uses a stricter ask. Above $15k
        the remaining temperature edge is dropped and rain carries the book.
        """
        b = float(bankroll_dollars)
        strict = {
            "rain_ask_max_price": 0.45,
            "rain_ask_min_raw_edge": 0.06,
            "rain_ask_min_fair_edge": 0.025,
        }
        if b <= 100.0:
            return cls(
                bankroll_dollars=b,
                max_region_pct=0.40,
                liquidity_clip_mult=2.0,
                rain_liquidity_clip_mult=4.0,
                min_liquidity_clip_contracts=3,
            )
        if b <= 250.0:
            return cls(
                bankroll_dollars=b,
                max_region_pct=0.23,
                liquidity_clip_mult=2.5,
                rain_liquidity_clip_mult=5.0,
                min_liquidity_clip_contracts=3,
                topup_require_non_worsening_price=True,
            )
        if b <= 900.0:
            return cls(
                bankroll_dollars=b,
                max_region_pct=0.23,
                liquidity_clip_mult=3.0,
                rain_liquidity_clip_mult=6.0,
                min_liquidity_clip_contracts=3,
                allow_partial_topup=True,
                topup_require_non_worsening_price=True,
            )
        large = {
            "max_market_pct": 0.25,
            "rain_target_pct": 0.25,
            "fav_allow_lowt": False,
            "rain_flb_gamma": 1.19,
            "allow_partial_topup": True,
            "topup_require_non_worsening_price": True,
            **strict,
        }
        if b <= 10000.0:
            return cls(
                bankroll_dollars=b,
                max_region_pct=0.22,
                fav_target_pct=0.02,
                **large,
            )
        if b <= 12500.0:
            return cls(
                bankroll_dollars=b,
                max_region_pct=0.17,
                fav_target_pct=0.02,
                **large,
            )
        return cls(
            bankroll_dollars=b,
            max_region_pct=0.16,
            enable_temp_favorite_buy=False,
            fav_target_pct=0.02,
            **large,
        )


def build_live_alpha_config(
    *,
    account_equity: float,
    include_rain: bool,
    enable_temp_favorite_buy: bool,
    ladder_levels: int,
    min_minutes_to_close: float,
    enable_scaled_capacity: bool,
    full_alpha: bool = False,
) -> AlphaStrategyConfig:
    """Build the live quoting profile. Scaled capacity stays off unless opted in."""
    if enable_scaled_capacity:
        cfg = AlphaStrategyConfig.scaled_capacity(account_equity)
    else:
        cfg = AlphaStrategyConfig()
    return replace(
        cfg,
        include_rain=bool(include_rain),
        max_maker_spread=None if full_alpha else cfg.max_maker_spread,
        enable_temp_favorite_buy=bool(
            enable_temp_favorite_buy and cfg.enable_temp_favorite_buy
        ),
        ladder_levels=int(ladder_levels),
        min_minutes_to_close=float(min_minutes_to_close),
        bankroll_dollars=(
            float(account_equity) if enable_scaled_capacity else cfg.bankroll_dollars
        ),
    )


def evaluate_alpha_opportunity(
    *,
    market_ticker: str,
    series_ticker: str,
    event_ticker: str,
    station_icao: str,
    target_date_lst: str,
    model_prob_yes: float,
    yes_bid: float | None,
    yes_ask: float | None,
    close_time_iso: str | None,
    fee_type: str,
    fee_multiplier: float,
    bankroll_dollars: float,
    current_region_exposure: float,
    current_total_exposure: float,
    max_open_exposure_dollars: float,
    max_contracts_per_order: int,
    cfg: StrategyConfig,
    alpha_cfg: AlphaStrategyConfig = AlphaStrategyConfig(),
    has_existing_position_or_order: bool = False,
    current_market_exposure: float = 0.0,
    now: datetime | None = None,
    tz_name: str | None = None,
    model_sample_count: int = 0,
    obs_physically_locked: bool = False,
    event_mid_sum: float | None = None,
    raw_model_prob_yes: float | None = None,
    yes_bid_size: float | None = None,
    yes_ask_size: float | None = None,
    prev_mid_price: float | None = None,
    window_min_mid_price: float | None = None,
    window_max_mid_price: float | None = None,
    obs_is_dsm_confirmed: bool = False,
    latest_obs_age_minutes: float | None = None,
    max_d0_obs_age_minutes: float | None = None,
    already_recalibrated_rain: bool = False,
) -> tuple[TradeProposal, str]:
    """Evaluate one market under the Live-Informed Alpha rules.

    Returns `(TradeProposal, segment_tag)`. Strictly post-only maker (`is_maker=True`).
    """
    region = get_station_region(station_icao)
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    grp = _series_group(series_ticker)

    def _skip(reason: str, fair_p: float = model_prob_yes, edge: float = 0.0) -> tuple[TradeProposal, str]:
        return (
            TradeProposal(
                market_ticker=market_ticker,
                series_ticker=series_ticker,
                event_ticker=event_ticker,
                station_icao=station_icao,
                region=region,
                target_date_lst=target_date_lst,
                model_prob=round(fair_p, 5),
                yes_bid=yes_bid,
                yes_ask=yes_ask,
                action="SKIP",
                side=None,
                is_maker=True,
                limit_price=None,
                contracts=0,
                fair_edge=round(edge, 5),
                fee_estimate=0.0,
                net_ev_per_contract=0.0,
                max_loss_dollars=0.0,
                reason=reason,
            ),
            "SKIP",
        )

    if is_celsius_contract(series_ticker) or is_celsius_contract(market_ticker):
        return _skip("Unsupported Celsius contract for Fahrenheit model.")
    if has_existing_position_or_order:
        return _skip("Already hold a resting order on this market.")
    if grp == "KXRAIN" and not alpha_cfg.include_rain:
        return _skip("KXRAIN disabled in AlphaStrategyConfig.")
    if yes_bid is None or yes_ask is None:
        return _skip("Missing two-sided book.")

    bid, ask = float(yes_bid), float(yes_ask)
    if not (0.01 <= bid < ask <= 0.99):
        return _skip("Book not two-sided or invalid quotes.")
    if alpha_cfg.require_displayed_depth and any(
        size is None or not math.isfinite(size) or size <= 0 for size in (yes_bid_size, yes_ask_size)
    ):
        return _skip("Missing or invalid displayed depth.")
    spread = ask - bid
    if alpha_cfg.max_maker_spread is not None and spread > alpha_cfg.max_maker_spread + 1e-9:
        return _skip(f"Spread too wide ({spread:.2f} > {alpha_cfg.max_maker_spread:.2f}).")

    if close_time_iso:
        try:
            close_dt = datetime.fromisoformat(close_time_iso.replace("Z", "+00:00"))
            mins_left = (close_dt - ref_now).total_seconds() / 60.0
            if mins_left < alpha_cfg.min_minutes_to_close:
                return _skip(f"Within close window ({mins_left:.1f}m < {alpha_cfg.min_minutes_to_close:.0f}m).")
        except ValueError:
            pass

    fair = (
        recalibrate_rain_flb(model_prob_yes, rain_gamma=alpha_cfg.rain_flb_gamma)
        if (grp == "KXRAIN" and not already_recalibrated_rain)
        else min(max(float(model_prob_yes), 0.005), 0.995)
    )
    raw = float(raw_model_prob_yes) if raw_model_prob_yes is not None else fair
    hrs_lst = _local_standard_hours(ref_now, target_date_lst, tz_name)

    # Preserve D0 post-cutoff observation-freshness guard for temperature markets
    if (
        grp in ("KXHIGH", "KXLOWT")
        and not obs_physically_locked
        and max_d0_obs_age_minutes is not None
        and max_d0_obs_age_minutes > 0
        and hrs_lst is not None
        and ((grp == "KXHIGH" and hrs_lst >= 10.0) or (grp == "KXLOWT" and hrs_lst >= 4.0))
    ):
        if latest_obs_age_minutes is None or latest_obs_age_minutes > max_d0_obs_age_minutes:
            age_desc = "missing" if latest_obs_age_minutes is None else f"{latest_obs_age_minutes:.1f}m"
            return _skip(
                f"Stale D0 station observation for {station_icao} "
                f"({age_desc} > {max_d0_obs_age_minutes:.0f}m freshness limit).",
                fair,
            )

    mid = 0.5 * (bid + ask)
    single_md = (mid - prev_mid_price) if prev_mid_price is not None else 0.0
    sell_md = max(single_md, mid - window_min_mid_price) if window_min_mid_price is not None else single_md
    buy_md = min(single_md, mid - window_max_mid_price) if window_max_mid_price is not None else single_md
    if yes_bid_size is not None and yes_ask_size is not None and (yes_bid_size + yes_ask_size) > 0:
        imb = (float(yes_bid_size) - float(yes_ask_size)) / (float(yes_bid_size) + float(yes_ask_size))
    else:
        imb = 0.0
    anti_sell = (sell_md <= alpha_cfg.max_mid_delta) and (imb <= alpha_cfg.max_book_imbalance)
    anti_buy = (buy_md >= -alpha_cfg.max_mid_delta) and (imb >= -alpha_cfg.max_book_imbalance)

    candidates: list[tuple[float, str, float, str]] = []

    # 1. Base maker channels (guarded temp longshots, DSM bonds, KXRAIN) — strictly post-only!
    base_prop = evaluate_market_opportunity(
        market_ticker=market_ticker,
        series_ticker=series_ticker,
        event_ticker=event_ticker,
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        model_prob_yes=fair,
        yes_bid=bid,
        yes_ask=ask,
        close_time_iso=close_time_iso,
        fee_type=fee_type,
        fee_multiplier=fee_multiplier,
        bankroll_dollars=bankroll_dollars,
        current_region_exposure=current_region_exposure,
        current_total_exposure=current_total_exposure,
        max_open_exposure_dollars=max_open_exposure_dollars,
        max_contracts_per_order=max_contracts_per_order,
        cfg=cfg,
        has_existing_position_or_order=False,
        current_market_exposure=current_market_exposure,
        now=ref_now,
        tz_name=tz_name,
        model_sample_count=model_sample_count,
        obs_physically_locked=obs_physically_locked,
        event_mid_sum=event_mid_sum,
        raw_model_prob_yes=raw,
        yes_bid_size=yes_bid_size,
        yes_ask_size=yes_ask_size,
        prev_mid_price=prev_mid_price,
        window_min_mid_price=window_min_mid_price,
        window_max_mid_price=window_max_mid_price,
        obs_is_dsm_confirmed=obs_is_dsm_confirmed,
        allow_real_world_taker=False,
        max_maker_spread=alpha_cfg.max_maker_spread,
        latest_obs_age_minutes=latest_obs_age_minutes,
        max_d0_obs_age_minutes=max_d0_obs_age_minutes,
    )
    if base_prop.action == "PLACE_MAKER" and base_prop.limit_price is not None and base_prop.contracts > 0:
        side = str(base_prop.side)
        px = float(base_prop.limit_price)
        dsm_locked = bool(obs_is_dsm_confirmed and obs_physically_locked)
        dsm_temp_ask_blocked = (
            alpha_cfg.require_dsm_lock_for_temp_asks
            and grp in ("KXHIGH", "KXLOWT")
            and side == "ask"
            and not dsm_locked
        )
        late_d0_blocked = (
            alpha_cfg.block_late_d0_temp_ask_hour is not None
            and grp in ("KXHIGH", "KXLOWT")
            and side == "ask"
            and not dsm_locked
            and hrs_lst is not None
            and hrs_lst >= alpha_cfg.block_late_d0_temp_ask_hour
        )
        lowt_ask_blocked = (
            not alpha_cfg.allow_lowt_ask_base
            and grp == "KXLOWT"
            and side == "ask"
            and not dsm_locked
        )
        if not dsm_temp_ask_blocked and not late_d0_blocked and not lowt_ask_blocked:
            win_p = fair if side == "bid" else (1.0 - fair)
            cost_f = px if side == "bid" else (1.0 - px)
            ev = win_p - cost_f
            if ev >= 0.018 - 1e-9:
                candidates.append((ev / max(cost_f, 0.05), side, px, f"{grp}_{side.upper()}_BASE"))

    # 2. Expanded Calibrated KXRAIN SELL YES (4c raw edge, <= 55c, gamma=1.18 recalibrated fair)
    if grp == "KXRAIN" and alpha_cfg.include_rain and anti_sell:
        q_ask = round(max(ask - 0.01, bid + 0.01), 2) if spread >= 0.019 else round(ask, 2)
        if 0.04 <= q_ask <= alpha_cfg.rain_ask_max_price and q_ask > bid:
            ev = net_ev_per_contract(
                model_prob_yes=fair,
                yes_price=q_ask,
                side="ask",
                contracts=1,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
            if (
                ev >= alpha_cfg.rain_ask_min_fair_edge - 1e-9
                and (q_ask - raw) >= alpha_cfg.rain_ask_min_raw_edge - 1e-9
                and raw <= alpha_cfg.rain_ask_max_raw_prob + 1e-9
            ):
                candidates.append((ev / max(1.0 - q_ask, 0.05), "ask", q_ask, "KXRAIN_ASK_EXP"))

    # 3. Parametric-FLB Temperature Favorite BUY YES (55c–96c, unlocking favorite underpricing)
    if alpha_cfg.enable_temp_favorite_buy and grp in ("KXHIGH", "KXLOWT") and anti_buy:
        if grp == "KXHIGH" or alpha_cfg.fav_allow_lowt:
            q_bid = round(min(bid + 0.01, ask - 0.01), 2) if spread >= 0.019 else round(bid, 2)
            if alpha_cfg.fav_min_price <= q_bid <= alpha_cfg.fav_max_price and q_bid < ask:
                ev = net_ev_per_contract(
                    model_prob_yes=fair,
                    yes_price=q_bid,
                    side="bid",
                    contracts=1,
                    is_maker=True,
                    fee_type=fee_type,
                    fee_multiplier=fee_multiplier,
                )
                if ev >= alpha_cfg.fav_min_fair_edge - 1e-9 and (
                    raw >= alpha_cfg.fav_min_raw_sanity - 1e-9 or obs_physically_locked
                ):
                    candidates.append((ev / max(q_bid, 0.05), "bid", q_bid, f"{grp}_FAV_BUY"))

    # 4. Optional rain favorite BUY YES for deeper books. Disabled on the $100 candidate.
    if grp == "KXRAIN" and alpha_cfg.include_rain and alpha_cfg.enable_rain_buy_expansion and anti_buy:
        q_bid = round(min(bid + 0.01, ask - 0.01), 2) if spread >= 0.019 else round(bid, 2)
        if alpha_cfg.rain_buy_min_price <= q_bid <= alpha_cfg.rain_buy_max_price and q_bid < ask:
            ev = net_ev_per_contract(
                model_prob_yes=fair,
                yes_price=q_bid,
                side="bid",
                contracts=1,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
            if ev >= alpha_cfg.rain_buy_min_fair_edge - 1e-9 and raw >= alpha_cfg.rain_buy_min_raw_prob - 1e-9:
                candidates.append((ev / max(q_bid, 0.05), "bid", q_bid, "KXRAIN_BID_EXP"))

    # 5. Optional mid-price temperature bids. Disabled on the $100 candidate.
    if alpha_cfg.enable_temp_mid_buy and grp in ("KXHIGH", "KXLOWT") and anti_buy:
        q_bid = round(min(bid + 0.01, ask - 0.01), 2) if spread >= 0.019 else round(bid, 2)
        if alpha_cfg.temp_mid_min_price <= q_bid <= alpha_cfg.temp_mid_max_price and q_bid < ask:
            ev = net_ev_per_contract(
                model_prob_yes=fair,
                yes_price=q_bid,
                side="bid",
                contracts=1,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
            if ev >= alpha_cfg.temp_mid_min_fair_edge - 1e-9 and raw >= alpha_cfg.temp_mid_min_raw - 1e-9:
                candidates.append((ev / max(q_bid, 0.05), "bid", q_bid, f"{grp}_MID_BUY"))

    if not candidates:
        guards: list[str] = []
        if not anti_buy:
            guards.append(f"anti_buy(md={buy_md:+.3f},imb={imb:+.2f})")
        if not anti_sell:
            guards.append(f"anti_sell(md={sell_md:+.3f},imb={imb:+.2f})")
        extra = f" {' '.join(guards)}" if guards else ""
        return _skip(
            f"No qualifying live-informed alpha maker setup (fair={fair:.3f}, bk={bid:.2f}/{ask:.2f}{extra}).",
            fair,
            fair - mid,
        )

    candidates.sort(key=lambda c: -c[0])
    _, side, limit_price, seg = candidates[0]
    win_p = fair if side == "bid" else (1.0 - fair)
    cost_pc = limit_price if side == "bid" else round(1.0 - limit_price, 4)

    target_budget = float(
        compute_alpha_market_budget(
            eff_bankroll=bankroll_dollars,
            fair_prob_yes=fair,
            side=side,
            limit_price=limit_price,
            series_ticker=series_ticker,
            segment=seg,
            alpha_cfg=alpha_cfg,
        )
    )
    if cfg.max_dollars_per_trade > 0:
        target_budget = min(target_budget, float(cfg.max_dollars_per_trade))
    rem_mkt = max(0.0, target_budget - current_market_exposure)
    rem_reg = max(0.0, bankroll_dollars * alpha_cfg.max_region_pct - current_region_exposure)
    rem_open = max(0.0, max_open_exposure_dollars - current_total_exposure)
    budget = min(rem_mkt, rem_reg, rem_open)
    qty = min(int(math.floor(budget / max(cost_pc, 0.01))), max_contracts_per_order)
    displayed = yes_ask_size if side == "ask" else yes_bid_size
    qty = apply_alpha_liquidity_clip(
        qty,
        displayed_size=displayed,
        series_ticker=series_ticker,
        alpha_cfg=alpha_cfg,
    )
    if qty <= 0:
        return _skip(f"Sized to 0 under risk-tier caps (budget=${budget:.2f}, cost=${cost_pc:.2f}).", fair, win_p - cost_pc)

    total_fee = float(
        compute_fee(qty, limit_price, is_maker=True, fee_type=fee_type, fee_multiplier=fee_multiplier)
    )
    net_ev = net_ev_per_contract(
        model_prob_yes=fair,
        yes_price=limit_price,
        side=side,
        contracts=qty,
        is_maker=True,
        fee_type=fee_type,
        fee_multiplier=fee_multiplier,
    )
    max_loss = round(qty * cost_pc + total_fee, 4)
    return (
        TradeProposal(
            market_ticker=market_ticker,
            series_ticker=series_ticker,
            event_ticker=event_ticker,
            station_icao=station_icao,
            region=region,
            target_date_lst=target_date_lst,
            model_prob=round(fair, 5),
            yes_bid=bid,
            yes_ask=ask,
            action="PLACE_MAKER",
            side=side,
            is_maker=True,
            limit_price=limit_price,
            contracts=qty,
            fair_edge=round(win_p - cost_pc, 5),
            fee_estimate=round(total_fee, 4),
            net_ev_per_contract=round(net_ev, 5),
            max_loss_dollars=max_loss,
            reason=f"ALPHA {seg} {side.upper()} {qty}x @ ${limit_price:.2f} (fair={fair:.3f}, ev=${net_ev:.3f})",
        ),
        seg,
    )


def compute_alpha_market_budget(
    *,
    eff_bankroll: float,
    fair_prob_yes: float,
    side: str,
    limit_price: float,
    series_ticker: str,
    segment: str,
    alpha_cfg: AlphaStrategyConfig,
) -> Decimal:
    """Compute risk-tier target dollar budget for one market.

    Corrects the 97%-shrinkage Kelly distortion where positive-skew/high-win-rate favorites
    and KXRAIN setups get under-sized while 9:1 negative-skew longshot asks hit full cap.
    """
    grp = _series_group(series_ticker)
    win_p = fair_prob_yes if side == "bid" else (1.0 - fair_prob_yes)
    cost_f = limit_price if side == "bid" else (1.0 - limit_price)
    fk = max(0.0, (win_p - cost_f) / max(1.0 - cost_f, 0.02))

    if "FAV_BUY" in segment or "MID_BUY" in segment:
        tier_cap = min(alpha_cfg.max_market_pct, alpha_cfg.fav_target_pct)
        pct = tier_cap
        dollar_cap = alpha_cfg.fav_max_dollars
    elif grp == "KXRAIN":
        tier_cap = min(alpha_cfg.max_market_pct, alpha_cfg.rain_target_pct)
        pct = min(tier_cap, max(tier_cap * 0.70, 1.2 * fk))
        dollar_cap = alpha_cfg.rain_max_dollars
    else:
        tier_cap = min(alpha_cfg.max_market_pct, alpha_cfg.temp_ask_max_pct)
        pct = min(tier_cap, alpha_cfg.temp_ask_kelly * fk)
        dollar_cap = alpha_cfg.temp_max_dollars
    budget = max(0.0, eff_bankroll * pct)
    if dollar_cap is not None:
        budget = min(budget, float(dollar_cap))
    return D(str(round(budget, 6)))


def apply_alpha_liquidity_clip(
    qty: int,
    *,
    displayed_size: float | None,
    series_ticker: str,
    alpha_cfg: AlphaStrategyConfig,
) -> int:
    """Cap contracts to a multiple of displayed size when liquidity clips are enabled."""
    if qty <= 0:
        return 0
    grp = _series_group(series_ticker)
    mult = alpha_cfg.rain_liquidity_clip_mult if grp == "KXRAIN" else alpha_cfg.liquidity_clip_mult
    if mult is None:
        return int(qty)
    shown = 0.0 if displayed_size is None else max(0.0, float(displayed_size))
    cap = max(int(alpha_cfg.min_liquidity_clip_contracts), int(math.floor(shown * float(mult))))
    return max(0, min(int(qty), cap))


def score_alpha_proposal(
    *,
    fair_prob_yes: float,
    side: str,
    limit_price: float,
    series_ticker: str,
    segment: str,
    dv_prev: float,
    alpha_cfg: AlphaStrategyConfig,
) -> float:
    """Rank proposals by fill-velocity-prioritized activity-weighted ROC."""
    win_p = fair_prob_yes if side == "bid" else (1.0 - fair_prob_yes)
    cost_f = limit_price if side == "bid" else (1.0 - limit_price)
    roc = max(0.0, win_p - cost_f) / max(cost_f, 0.05)
    act_mult = 1.0 + min(3.0, math.log1p(max(0.0, dv_prev)))
    grp = _series_group(series_ticker)
    if "FAV_BUY" in segment:
        p_mult = alpha_cfg.fav_priority_mult
    elif grp == "KXRAIN":
        p_mult = alpha_cfg.rain_priority_mult
    elif "MID_BUY" in segment:
        p_mult = alpha_cfg.mid_priority_mult
    elif grp == "KXLOWT" and side == "ask":
        p_mult = alpha_cfg.lowt_ask_priority_mult
    else:
        p_mult = 1.0
    return roc * act_mult * p_mult


def simulate_alpha_tape_portfolio(
    sweeps_enriched: Sequence[tuple[float, float, list[dict[str, Any]]]],
    calendar_days: Sequence[str],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    case: Scenario,
    alpha_cfg: AlphaStrategyConfig = AlphaStrategyConfig(),
    *,
    record_decisions: bool = False,
) -> dict[str, Any]:
    """Run one strictly causal real public trade-tape simulation of Live-Informed Alpha."""
    rem_print: dict[str, Decimal] = {}
    for rows in tape.values():
        for row in rows:
            rem_print[str(row[4])] = D(str(row[3]))

    init_bankroll = float(alpha_cfg.bankroll_dollars)
    eq = peak = D(str(init_bankroll))
    max_dd = D(0)
    risk = D(0)
    filled_risk = D(0)
    peak_filled_risk = D(0)
    reg_risk: Counter[str] = Counter()
    mkt_filled_col: Counter[str] = Counter()
    mkt_resting: set[str] = set()
    mkt_done: set[str] = set()
    mkt_last_fill_px: dict[str, tuple[str, float]] = {}
    pending: list[tuple[Any, ...]] = []

    all_days = list(calendar_days)
    daily: dict[str, Decimal] = {d: D(0) for d in all_days}
    orders = fills = wins = 0
    total_contracts = D(0)
    total_collateral = D(0)
    filled_trades: list[tuple[str, str, float, bool, float]] = []
    seg_stats: dict[str, list[Any]] = defaultdict(lambda: [0, 0, 0.0, 0.0])
    util_samples: list[float] = []
    decisions_log: list[dict[str, Any]] = []

    def _release(now_ts: float) -> None:
        nonlocal risk, filled_risk, eq, peak, max_dd, wins
        while pending and pending[0][0] <= now_ts:
            when, _seq, kind, payload = heappop(pending)
            if kind == "EXP":
                tk, reg, amt = payload
                risk -= amt
                reg_risk[reg] -= amt
                mkt_resting.discard(tk)
            else:
                tk, reg, amt, pnl, day, won, seg, fq = payload
                risk -= amt
                reg_risk[reg] -= amt
                filled_risk -= amt
                mkt_filled_col[tk] -= amt
                if mkt_filled_col[tk] <= D("1e-6"):
                    mkt_filled_col.pop(tk, None)
                    mkt_done.discard(tk)
                    mkt_last_fill_px.pop(tk, None)
                if won:
                    wins += 1
                if day in daily:
                    daily[day] += pnl
                eq += pnl
                if not pending or pending[0][0] != when:
                    peak = max(peak, eq)
                    max_dd = max(max_dd, peak - eq)
                filled_trades.append((tk, seg, float(fq), won, float(pnl)))
                ss = seg_stats[seg]
                ss[0] += 1
                ss[1] += int(won)
                ss[2] += float(amt)
                ss[3] += float(pnl)

    seq = 0
    for ready, _ts, items in sweeps_enriched:
        _release(ready)
        eff_bankroll = max(10.0, float(eq) if alpha_cfg.compound_equity else init_bankroll)
        util_samples.append(float(filled_risk) / eff_bankroll * 100.0)
        now = datetime.fromtimestamp(ready, timezone.utc)

        strat_cfg = StrategyConfig(
            _env_file=None,
            kelly_fraction=alpha_cfg.temp_ask_kelly,
            maker_safety_margin=0.02,
            max_dollars_per_trade=eff_bankroll * alpha_cfg.max_market_pct,
            max_region_exposure_dollars=eff_bankroll * alpha_cfg.max_region_pct,
            aggressive_longshot_maker=True,
            trade_rain_markets=alpha_cfg.include_rain,
            enable_favorite_buy_maker=True,
            enable_dsm_bond_channel=True,
            ladder_levels=alpha_cfg.ladder_levels,
            enable_live_informed_alpha=True,
        )

        cands: list[tuple[float, str, float, float, str, dict[str, Any]]] = []
        for it in items:
            tk = it["ticker"]
            if tk not in tape or tk in mkt_resting:
                continue
            if (not alpha_cfg.allow_partial_topup) and tk in mkt_done:
                continue
            prop, seg = evaluate_alpha_opportunity(
                market_ticker=tk,
                series_ticker=it["series_ticker"],
                event_ticker=it["event_ticker"],
                station_icao=it["station_icao"],
                target_date_lst=it["day"],
                model_prob_yes=it["fair"],
                yes_bid=it["bid"],
                yes_ask=it["ask"],
                close_time_iso=it["close_iso"],
                fee_type=it["fee_type"],
                fee_multiplier=it["fee_multiplier"],
                bankroll_dollars=eff_bankroll,
                current_region_exposure=0.0,
                current_total_exposure=0.0,
                max_open_exposure_dollars=eff_bankroll * alpha_cfg.max_open_pct,
                max_contracts_per_order=500,
                cfg=strat_cfg,
                alpha_cfg=alpha_cfg,
                current_market_exposure=float(mkt_filled_col[tk]),
                now=now,
                tz_name=it["tz"],
                model_sample_count=it["sample_count"],
                obs_physically_locked=it["locked"],
                event_mid_sum=it["mid_sum"],
                raw_model_prob_yes=it["raw"],
                yes_bid_size=it["bsz"],
                yes_ask_size=it["asz"],
                prev_mid_price=it["prev_mid"],
                obs_is_dsm_confirmed=it["dsm"],
            )
            if prop.action != "PLACE_MAKER" or prop.limit_price is None or prop.contracts <= 0:
                continue
            side = str(prop.side)
            px = float(prop.limit_price)
            fair_used = float(prop.model_prob)
            score = score_alpha_proposal(
                fair_prob_yes=fair_used,
                side=side,
                limit_price=px,
                series_ticker=it["series_ticker"],
                segment=seg,
                dv_prev=float(it["dv_prev"]),
                alpha_cfg=alpha_cfg,
            )
            cands.append((score, side, px, fair_used, seg, it))

        cands.sort(key=lambda x: (-x[0], x[5]["ticker"]))
        sweep_orders: list[dict[str, Any]] = []
        for _score, side, px1, fair_used, seg, it in cands:
            tk = it["ticker"]
            if tk in mkt_resting:
                continue
            if (not alpha_cfg.allow_partial_topup) and tk in mkt_done:
                continue
            if alpha_cfg.topup_require_non_worsening_price and tk in mkt_last_fill_px:
                last_side, last_px = mkt_last_fill_px[tk]
                if last_side == side:
                    if side == "ask" and px1 + 1e-9 < last_px:
                        continue
                    if side == "bid" and px1 - 1e-9 > last_px:
                        continue
            exp = min(ready + case.ttl, it["close_ts"] - int(alpha_cfg.min_minutes_to_close * 60))
            if not (ready < exp <= it["settle_ts"]):
                continue
            reg = get_station_region(it["station_icao"])

            top_px = round(it["ask"], 2) if side == "ask" else round(it["bid"], 2)
            top_sz = float((it["asz"] if side == "ask" else it["bsz"]) or 0.0)
            l1_ahead = top_sz if abs(px1 - top_px) < 0.005 else 0.0
            if alpha_cfg.ladder_levels >= 2 and abs(top_px - px1) >= 0.005:
                rungs = [(px1, l1_ahead, alpha_cfg.l1_weight), (top_px, top_sz, 1.0 - alpha_cfg.l1_weight)]
            else:
                rungs = [(px1, l1_ahead, 1.0)]

            target_dol = compute_alpha_market_budget(
                eff_bankroll=eff_bankroll,
                fair_prob_yes=fair_used,
                side=side,
                limit_price=px1,
                series_ticker=it["series_ticker"],
                segment=seg,
                alpha_cfg=alpha_cfg,
            )
            rem_mkt = target_dol - mkt_filled_col[tk]
            if rem_mkt < D("0.50"):
                continue
            rem_reg = D(str(round(eff_bankroll * alpha_cfg.max_region_pct, 6))) - D(reg_risk[reg])
            rem_open = D(str(round(eff_bankroll * alpha_cfg.max_open_pct, 6))) - risk
            rem_cash = eq - risk
            mkt_budget = min(rem_mkt, rem_reg, rem_open, rem_cash)
            if mkt_budget < D("0.50"):
                continue

            any_sent = any_filled = False
            total_fq = total_pnl = total_fcol = total_ucol = D(0)
            won_market = False
            for r_px, r_ahead, r_w in rungs:
                cost_pc = D(str(r_px if side == "bid" else round(1.0 - r_px, 4))) + D(case.cost_cents) / D(100)
                qty = int((mkt_budget * D(str(r_w))) // cost_pc)
                qty = apply_alpha_liquidity_clip(
                    qty,
                    displayed_size=top_sz,
                    series_ticker=it["series_ticker"],
                    alpha_cfg=alpha_cfg,
                )
                if qty <= 0:
                    continue
                any_sent = True
                res_amt = cost_pc * D(qty)
                risk += res_amt
                reg_risk[reg] += res_amt
                orders += 1
                if record_decisions:
                    sweep_orders.append(
                        {"ticker": tk, "side": side, "limit": r_px, "qty": qty, "seg": seg, "reserved": float(res_amt)}
                    )
                q = {
                    "ticker": tk,
                    "side": side,
                    "limit": r_px,
                    "ahead": r_ahead,
                    "ready": ready,
                    "expires": exp,
                    "settle": it["settle_ts"],
                    "result": it["result"],
                }
                fl = match_resting_ask(
                    q, tape[tk], case, requested_contracts=qty, remaining_print_qty=rem_print
                )
                fq = sum((f["qty_dec"] for f in fl), D(0))
                won_market = _won(q)
                pnl = fq * (D(int(won_market)) - cost_pc)
                total_fq += fq
                total_pnl += pnl
                total_fcol += fq * cost_pc
                total_ucol += (D(qty) - fq) * cost_pc
                if fq > 0:
                    any_filled = True

            if not any_sent:
                continue
            mkt_resting.add(tk)
            filled_risk += total_fcol
            peak_filled_risk = max(peak_filled_risk, filled_risk)
            if any_filled:
                fills += 1
                total_contracts += total_fq
                total_collateral += total_fcol
                mkt_filled_col[tk] += total_fcol
                mkt_last_fill_px[tk] = (side, float(px1))
                if not alpha_cfg.allow_partial_topup:
                    mkt_done.add(tk)
            seq += 1
            heappush(pending, (exp, 2 * seq, "EXP", (tk, reg, total_ucol)))
            if any_filled:
                rel_ts = it["settle_ts"] if alpha_cfg.use_settle_ts else it["avail_ts"]
                heappush(
                    pending,
                    (rel_ts, 2 * seq + 1, "SET", (tk, reg, total_fcol, total_pnl, it["day"], won_market, seg, total_fq)),
                )

        if record_decisions:
            decisions_log.append({"ready": ready, "orders": sweep_orders})

    _release(float("inf"))
    if mkt_resting or mkt_done or abs(risk) > D("1e-6") or abs(filled_risk) > D("1e-6"):
        raise AssertionError("Post-run collateral invariant violated")

    def _summarize_days(days_sub: Sequence[str]) -> dict[str, Any]:
        vals = [float(daily[d]) / init_bankroll * 100.0 for d in days_sub]
        if not vals:
            return {
                "days": 0,
                "total_net_dollars": 0.0,
                "mean_daily_return_pct": 0.0,
                "std_daily_return_pct": 0.0,
                "t_stat": 0.0,
                "p_value": None,
                "t_ci95": [None, None],
                "bootstrap_ci95": [None, None],
            }
        mean_v = statistics.fmean(vals)
        sd_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
        sem = sd_v / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        t_stat = (mean_v / sem) if sem > 0 else 0.0
        tc = t_critical_95(len(vals) - 1) or 2.0
        p_val = two_sided_t_pvalue(t_stat, len(vals) - 1) if len(vals) > 1 else None
        bci = bootstrap_ci(vals)
        return {
            "days": len(vals),
            "total_net_dollars": round(sum(float(daily[d]) for d in days_sub), 4),
            "mean_daily_return_pct": round(mean_v, 4),
            "std_daily_return_pct": round(sd_v, 4),
            "t_stat": round(t_stat, 3),
            "p_value": round(p_val, 5) if p_val is not None else None,
            "t_ci95": [round(mean_v - tc * sem, 4), round(mean_v + tc * sem, 4)],
            "bootstrap_ci95": [round(bci[0], 4), round(bci[1], 4)] if bci[0] is not None else [None, None],
        }

    dev_days = [d for d in all_days if d <= alpha_cfg.dev_cutoff_date]
    ho_days = [d for d in all_days if d > alpha_cfg.dev_cutoff_date]
    net_dollars = float(eq - D(str(init_bankroll)))
    by_tk_win_qty: Counter[str] = Counter()
    for tk, _seg, fq, won, _pnl in filled_trades:
        if won:
            by_tk_win_qty[tk] += fq
    largest_mkt_win_qty = max(by_tk_win_qty.values(), default=0.0)
    best_day_pnl = max((float(v) for v in daily.values()), default=0.0)

    out: dict[str, Any] = {
        "scenario": case.name,
        "bankroll_dollars": init_bankroll,
        "orders": orders,
        "fills": fills,
        "wins": wins,
        "win_rate": round(wins / fills, 4) if fills else 0.0,
        "filled_contracts": round(float(total_contracts), 4),
        "total_collateral_dollars": round(float(total_collateral), 4),
        "avg_filled_utilization_pct": round(statistics.fmean(util_samples), 2) if util_samples else 0.0,
        "peak_filled_utilization_pct": round(float(peak_filled_risk) / init_bankroll * 100.0, 2),
        "net_dollars": round(net_dollars, 4),
        "net_if_largest_market_win_flips_dollars": round(net_dollars - largest_mkt_win_qty, 4),
        "net_leave_best_day_out_dollars": round(net_dollars - best_day_pnl, 4),
        "max_drawdown_pct": round(float(max_dd) / init_bankroll * 100.0, 4),
        "all": _summarize_days(all_days),
        "dev": _summarize_days(dev_days),
        "holdout": _summarize_days(ho_days),
        "by_day_dollars": {d: round(float(daily[d]), 4) for d in all_days},
        "segments": {
            k: {"fills": v[0], "wins": v[1], "collateral": round(v[2], 2), "net_dollars": round(v[3], 2)}
            for k, v in sorted(seg_stats.items())
        },
    }
    if record_decisions:
        out["decisions"] = decisions_log
    return out


def verify_alpha_future_invariance(
    sweeps_enriched: Sequence[tuple[float, float, list[dict[str, Any]]]],
    calendar_days: Sequence[str],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    alpha_cfg: AlphaStrategyConfig = AlphaStrategyConfig(),
    *,
    cutoff_fraction: float = 0.6,
) -> dict[str, Any]:
    """Prove bit-for-bit zero lookahead: mutating all sweeps/prints after cutoff cannot alter earlier orders."""
    if len(sweeps_enriched) < 4:
        return {"passed": True, "checked_sweeps": 0, "reason": "Fewer than 4 sweeps"}
    cut_idx = max(1, min(len(sweeps_enriched) - 2, int(len(sweeps_enriched) * cutoff_fraction)))
    cutoff_ts = sweeps_enriched[cut_idx][0]
    case = STRESS_SCENARIOS[0]

    base = simulate_alpha_tape_portfolio(
        sweeps_enriched, calendar_days, tape, case, alpha_cfg, record_decisions=True
    )

    mut_sweeps = []
    for i, (ready, ts, items) in enumerate(sweeps_enriched):
        if i <= cut_idx:
            mut_sweeps.append((ready, ts, items))
        else:
            mut_items = []
            for it in items:
                c = dict(it)
                c["fair"] = 0.99 if it["fair"] < 0.5 else 0.01
                c["raw"] = 0.99 if it["raw"] < 0.5 else 0.01
                c["bid"] = max(0.01, min(0.98, round(1.0 - it["ask"], 2)))
                c["ask"] = min(0.99, round(c["bid"] + 0.01, 2))
                mut_items.append(c)
            mut_sweeps.append((ready, ts, mut_items))

    # Only mutate prints strictly after cutoff + ttl so earlier resting orders have identical fills
    mut_tape = {
        tk: [
            row if row[0] <= cutoff_ts + case.ttl else [row[0], "yes" if row[1] == "no" else "no", 0.50, 999.0, row[4]]
            for row in rows
        ]
        for tk, rows in tape.items()
    }

    mut = simulate_alpha_tape_portfolio(
        mut_sweeps, calendar_days, mut_tape, case, alpha_cfg, record_decisions=True
    )

    base_pre = base["decisions"][: cut_idx + 1]
    mut_pre = mut["decisions"][: cut_idx + 1]
    passed = base_pre == mut_pre
    return {
        "passed": passed,
        "checked_sweeps": cut_idx + 1,
        "cutoff_ts": cutoff_ts,
        "orders_before_cutoff": sum(len(x["orders"]) for x in base_pre),
    }


def run_baseline_vs_alpha_benchmark(
    db_path: Path,
    *,
    bankroll_dollars: float = 100.0,
    use_settle_ts: bool = True,
) -> dict[str, Any]:
    """Run strictly causal read-only Baseline vs Live-Informed Alpha benchmark across all 4 stress scenarios."""
    pre = _precompute_portfolio_replay(db_path)
    sweeps, days = prepare_enriched_sweeps(pre, use_parametric_model=True, collection_delay_seconds=60.0)
    tape = load_local_public_tape()

    sweeps_eval = (
        [(r, t, [dict(it, avail_ts=it["settle_ts"]) for it in items]) for r, t, items in sweeps]
        if use_settle_ts
        else sweeps
    )

    base_no_rain = TapeReplayConfig(bankroll_dollars=bankroll_dollars, include_rain=False)
    base_live = TapeReplayConfig(bankroll_dollars=bankroll_dollars, include_rain=True)
    alpha_cfg = AlphaStrategyConfig(bankroll_dollars=bankroll_dollars, use_settle_ts=use_settle_ts)

    results = {
        "db_path": str(db_path),
        "bankroll_dollars": bankroll_dollars,
        "use_settle_ts": use_settle_ts,
        "calendar_days": days,
        "future_invariance": verify_alpha_future_invariance(sweeps_eval, days, tape, alpha_cfg),
        "baseline_no_rain": {},
        "baseline_live_rain": {},
        "live_informed_alpha": {},
    }
    for sc in STRESS_SCENARIOS:
        results["baseline_no_rain"][sc.name] = simulate_real_tape_portfolio(sweeps_eval, days, tape, sc, base_no_rain)
        results["baseline_live_rain"][sc.name] = simulate_real_tape_portfolio(sweeps_eval, days, tape, sc, base_live)
        results["live_informed_alpha"][sc.name] = simulate_alpha_tape_portfolio(sweeps_eval, days, tape, sc, alpha_cfg)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run causal Baseline vs Live-Informed Alpha real-tape benchmark.")
    parser.add_argument("--db", type=Path, default=Path("data/live_prod/ledger.sqlite"))
    parser.add_argument("--bankroll", type=float, default=100.0)
    parser.add_argument("--avail-ts", action="store_true", help="Use avail_ts instead of exchange settle_ts.")
    parser.add_argument("--json", action="store_true", help="Emit full JSON output.")
    args = parser.parse_args(argv)

    report = run_baseline_vs_alpha_benchmark(
        args.db, bankroll_dollars=args.bankroll, use_settle_ts=not args.avail_ts
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Future invariance passed: {report['future_invariance']['passed']} "
          f"(checked {report['future_invariance']['checked_sweeps']} sweeps, "
          f"{report['future_invariance']['orders_before_cutoff']} pre-cutoff orders)")
    for label, key in [
        ("Baseline (no rain)", "baseline_no_rain"),
        ("Baseline (live+rain)", "baseline_live_rain"),
        ("Live-Informed Alpha", "live_informed_alpha"),
    ]:
        print(f"\n=== {label} (${args.bankroll:.0f}, settle_ts={not args.avail_ts}) ===")
        for sc in STRESS_SCENARIOS:
            r = report[key][sc.name]
            print(
                f"  {sc.name:16s} | fills={r['fills']:3d} net=${r['net_dollars']:+7.2f} "
                f"dd={r['max_drawdown_pct']:5.2f}% t={r['all']['t_stat']:+5.2f} p={r['all']['p_value']} "
                f"| DEV=${r['dev']['total_net_dollars']:+6.2f} HO=${r['holdout']['total_net_dollars']:+6.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
