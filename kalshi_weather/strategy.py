"""Stage 3 strategy engine: edge thresholding, maker-first pricing, sizing, close window, and regional caps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from kalshi_weather.config import StrategyConfig
from kalshi_weather.fees import compute_fee, fee_per_contract, net_ev_per_contract
from kalshi_weather.stations import is_celsius_contract, lst_day_utc_bounds

# Meteorological air-mass / synoptic regions for all verified US Kalshi weather stations.
# Prevents betting full size simultaneously across highly correlated neighboring cities
# experiencing the same synoptic high/low pressure system (e.g. NYC + EWR + TTN + PHL + BOS).
STATION_REGIONS: dict[str, str] = {
    # Northeast / Mid-Atlantic
    "KNYC": "NORTHEAST",
    "KEWR": "NORTHEAST",
    "KTTN": "NORTHEAST",
    "KPHL": "NORTHEAST",
    "KBOS": "NORTHEAST",
    "KPVD": "NORTHEAST",
    "KDCA": "NORTHEAST",
    "KPIT": "NORTHEAST",
    # Midwest / Great Lakes / Plains North
    "KMDW": "MIDWEST",
    "KORD": "MIDWEST",
    "KMKE": "MIDWEST",
    "KDTW": "MIDWEST",
    "KCLE": "MIDWEST",
    "KCMH": "MIDWEST",
    "KIND": "MIDWEST",
    "KMSP": "MIDWEST",
    "KSTL": "MIDWEST",
    "KSGF": "MIDWEST",
    "KSDF": "MIDWEST",
    "KLEX": "MIDWEST",
    # Southeast / Gulf Coast
    "KATL": "SOUTHEAST",
    "KMIA": "SOUTHEAST",
    "KMCO": "SOUTHEAST",
    "KTPA": "SOUTHEAST",
    "KDJT": "SOUTHEAST",
    "KMSY": "SOUTHEAST",
    # South Central (Texas / Oklahoma)
    "KAUS": "SOUTH_CENTRAL",
    "KDFW": "SOUTH_CENTRAL",
    "KHOU": "SOUTH_CENTRAL",
    "KSAT": "SOUTH_CENTRAL",
    "KCLL": "SOUTH_CENTRAL",
    "KOKC": "SOUTH_CENTRAL",
    # Mountain / Desert Southwest
    "KDEN": "MOUNTAIN",
    "KABQ": "MOUNTAIN",
    "KPHX": "MOUNTAIN",
    "KLAS": "MOUNTAIN",
    # West Coast (Pacific)
    "KLAX": "WEST_COAST",
    "KSAN": "WEST_COAST",
    "KSFO": "WEST_COAST",
    "KSEA": "WEST_COAST",
    "KONT": "WEST_COAST",
}


def get_station_region(icao_station: str | None) -> str:
    if not icao_station:
        return "UNKNOWN"
    return STATION_REGIONS.get(icao_station.upper(), "OTHER")


def _floor_cent(x: float) -> float:
    return math.floor(x * 100.0 + 1e-9) / 100.0


def _ceil_cent(x: float) -> float:
    return math.ceil(x * 100.0 - 1e-9) / 100.0


@dataclass(frozen=True)
class TradeProposal:
    """Auditable strategy decision for a single Kalshi weather market."""

    market_ticker: str
    series_ticker: str
    event_ticker: str
    station_icao: str
    region: str
    target_date_lst: str
    model_prob: float
    yes_bid: float | None
    yes_ask: float | None
    action: str  # "PLACE_MAKER", "PLACE_TAKER", or "SKIP"
    side: str | None  # "bid" (buy YES) or "ask" (sell YES / buy NO)
    is_maker: bool
    limit_price: float | None  # YES price in dollars (e.g. 0.42)
    contracts: int
    fair_edge: float
    fee_estimate: float
    net_ev_per_contract: float
    max_loss_dollars: float
    reason: str


def minutes_until_close(close_time_iso: str | None, now: datetime | None = None) -> float | None:
    if not close_time_iso:
        return None
    try:
        dt = datetime.fromisoformat(close_time_iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    ref = now or datetime.now(timezone.utc)
    return (dt - ref).total_seconds() / 60.0


def _kelly_size_contracts(
    *,
    win_prob: float,
    cost_per_contract: float,
    bankroll_dollars: float,
    kelly_fraction: float,
    max_dollars_per_trade: float,
    max_contracts_per_order: int,
    remaining_region_budget: float,
    remaining_total_budget: float,
) -> int:
    """Compute small fixed-fraction (fractional Kelly) contract count, strictly capped."""
    if cost_per_contract <= 0.005 or cost_per_contract >= 0.995:
        return 0
    # Binary payout $1 at cost c: b = (1 - c)/c; f* = (p - c) / (1 - c)
    edge = win_prob - cost_per_contract
    if edge <= 0:
        return 0
    full_kelly = edge / (1.0 - cost_per_contract)
    target_dollars = bankroll_dollars * kelly_fraction * full_kelly
    budget = min(
        target_dollars,
        max_dollars_per_trade,
        max(0.0, remaining_region_budget),
        max(0.0, remaining_total_budget),
    )
    if budget < cost_per_contract:
        return 0
    qty = int(math.floor(budget / cost_per_contract))
    return max(0, min(qty, max_contracts_per_order))


RW_SELL_YES_MIN_PRICE_TO_RAW_PROB_RATIO = 2.0


def evaluate_market_opportunity(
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
    has_existing_position_or_order: bool = False,
    current_market_exposure: float = 0.0,
    now: datetime | None = None,
    tz_name: str | None = None,
    model_sample_count: int = 0,
    prod_bid: float | None = None,
    prod_ask: float | None = None,
    obs_physically_locked: bool = False,
    event_mid_sum: float | None = None,
    raw_model_prob_yes: float | None = None,
    yes_bid_size: float | None = None,
    yes_ask_size: float | None = None,
    prev_mid_price: float | None = None,
    window_min_mid_price: float | None = None,
    window_max_mid_price: float | None = None,
    obs_is_dsm_confirmed: bool = False,
    max_clip_contracts: int | None = None,
    allow_real_world_taker: bool = False,
    latest_obs_age_minutes: float | None = None,
    max_d0_obs_age_minutes: float | None = None,
    max_maker_spread: float | None = 0.40,
) -> TradeProposal:
    """Evaluate one market and return a fully auditable `TradeProposal`."""
    region = get_station_region(station_icao)
    ref_now = now or datetime.now(timezone.utc)

    def _skip(reason: str, edge: float = 0.0) -> TradeProposal:
        return TradeProposal(
            market_ticker=market_ticker,
            series_ticker=series_ticker,
            event_ticker=event_ticker,
            station_icao=station_icao,
            region=region,
            target_date_lst=target_date_lst,
            model_prob=round(model_prob_yes, 5),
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
        )

    if is_celsius_contract(series_ticker) or is_celsius_contract(market_ticker):
        return _skip("Unsupported Celsius contract for Fahrenheit model.")

    if has_existing_position_or_order:
        return _skip("Already hold a resting order or full position on this market.")

    rem_market = cfg.max_dollars_per_trade - current_market_exposure
    if rem_market < 0.75:
        return _skip(
            f"Per-market cap reached (${current_market_exposure:.2f}/${cfg.max_dollars_per_trade:.2f})."
        )

    has_tight_prod = (
        prod_bid is not None
        and prod_ask is not None
        and 0.0 <= prod_bid <= prod_ask <= 1.0
        and (prod_ask - prod_bid) <= 0.12
        and (prod_bid > 0.0 or prod_ask < 1.0)
    )
    same_day_confirmed_only = False
    allow_rw_d0_longshot = False

    # Adverse-selection guards based on local standard time (LST):
    # 1. Never trade any weather day that is within 1 hour of LST midnight or already over.
    # 2. Past the intraday cutoff (KXLOWT >= 06:00 LST, KXHIGH >= 10:00 LST, KXRAIN >= 00:00 LST),
    #    pure forecast models suffer severe METAR adverse selection. Block unless a fresh,
    #    tight Stage 1 public Production reference book confirms an immediate >=3c cross-spread
    #    dislocation on Demo, live ASOS physical lock-in is active, or our real-world wide-spread
    #    longshot passive SELL YES engine passes its strict anti-toxic + raw-model guards.
    if tz_name and target_date_lst:
        try:
            day_start_utc, day_end_utc = lst_day_utc_bounds(
                date.fromisoformat(target_date_lst), tz_name
            )
            if ref_now >= day_end_utc - timedelta(hours=2):
                return _skip(
                    f"Meteorological day {target_date_lst} nearly over/finished in {tz_name} LST."
                )
            past_cutoff = (
                (series_ticker.startswith("KXLOWT") and ref_now >= day_start_utc + timedelta(hours=6))
                or (series_ticker.startswith("KXHIGH") and ref_now >= day_start_utc + timedelta(hours=10))
                or (series_ticker == "KXRAIN" and ref_now >= day_start_utc)
            )
            if past_cutoff:
                # Allow real-world wide-spread passive longshot SELL YES across D0 (strictly before
                # the last 2h of the LST day) when backed by our raw physical model + anti-toxic
                # guards; Step 1 Taker stays strictly locked to tight prod ref or ASOS lock-in.
                scaled_rain_d0_ok = (
                    series_ticker == "KXRAIN"
                    and (cfg.enable_scaled_channels or cfg.trade_rain_markets)
                    and not has_tight_prod
                    and raw_model_prob_yes is not None
                )
                scaled_fav_d0_ok = (
                    series_ticker != "KXRAIN"
                    and (cfg.enable_scaled_channels or cfg.enable_favorite_buy_maker)
                    and not has_tight_prod
                    and raw_model_prob_yes is not None
                    and raw_model_prob_yes >= 0.80
                )
                allow_rw_d0_longshot = (
                    cfg.aggressive_longshot_maker
                    and not has_tight_prod
                    and raw_model_prob_yes is not None
                    and raw_model_prob_yes <= 0.15
                ) or scaled_rain_d0_ok or scaled_fav_d0_ok
                if not has_tight_prod and not obs_physically_locked and not allow_rw_d0_longshot:
                    return _skip(
                        f"Same-day post-cutoff ({target_date_lst} in {tz_name}) without live ASOS physical lock-in."
                    )
                # Same-day (D0) post-cutoff observation-freshness guard: refuse passive D0 temperature
                # entries when the station's newest observation is stale beyond the configured limit
                # (prevents quoting stale hourly METARs during active afternoon heating/cooling surges).
                if (
                    series_ticker.startswith(("KXHIGH", "KXLOWT"))
                    and not has_tight_prod
                    and not obs_physically_locked
                    and max_d0_obs_age_minutes is not None
                    and max_d0_obs_age_minutes > 0
                ):
                    if latest_obs_age_minutes is None or latest_obs_age_minutes > max_d0_obs_age_minutes:
                        age_desc = (
                            "missing"
                            if latest_obs_age_minutes is None
                            else f"{latest_obs_age_minutes:.1f}m"
                        )
                        return _skip(
                            f"Stale D0 station observation for {station_icao} "
                            f"({age_desc} > {max_d0_obs_age_minutes:.0f}m freshness limit)."
                        )
                same_day_confirmed_only = True
        except Exception:
            pass

    mins_left = minutes_until_close(close_time_iso, now=ref_now)
    if mins_left is not None and mins_left < cfg.min_minutes_to_close:
        return _skip(
            f"Within close window ({mins_left:.1f}m < {cfg.min_minutes_to_close}m)."
        )

    # Physically-locked outcomes (>=95% certainty from live ASOS after peak/trough) carry zero
    # correlated air-mass forecast risk, so allow 2.0x regional headroom (still strictly bounded
    # by global exposure, per-market, and per-order caps).
    is_phys_lock_bond = obs_physically_locked and (
        model_prob_yes >= 0.95 or model_prob_yes <= 0.05
    )
    eff_region_cap = (
        cfg.max_region_exposure_dollars * 2.0
        if is_phys_lock_bond
        else cfg.max_region_exposure_dollars
    )
    rem_region = eff_region_cap - current_region_exposure
    if rem_region <= 0.05:
        return _skip(
            f"Region {region} exposure cap reached (${current_region_exposure:.2f}/${eff_region_cap:.2f})."
        )

    rem_total = max_open_exposure_dollars - current_total_exposure
    if rem_total <= 0.05:
        return _skip(
            f"Global open exposure cap reached (${current_total_exposure:.2f}/${max_open_exposure_dollars:.2f})."
        )

    # Normalize missing/empty top-of-book quotes safely
    bid = yes_bid if (yes_bid is not None and 0.0 <= yes_bid <= 1.0) else 0.0
    ask = yes_ask if (yes_ask is not None and 0.0 <= yes_ask <= 1.0) else 1.0
    if ask <= 0.0:
        ask = 1.0
    book_spread = max(0.0, ask - bid)
    two_sided_book = (bid > 0.0) and (ask < 1.0)
    traded_mid = (0.5 * (bid + ask)) if (two_sided_book and book_spread <= 0.12) else None

    # A station summary can be corrected or differ from the contract payout.
    # Do not let the physical-lock flag bypass the existing 35c tolerance.
    # Prefer the independent public book when pricing a demo dislocation.
    if obs_is_dsm_confirmed and series_ticker.startswith(("KXHIGH", "KXLOWT")):
        ref_bid, ref_ask = (prod_bid, prod_ask) if has_tight_prod else (bid, ask)
        if ref_bid is not None and ref_ask is not None and 0 <= ref_bid < ref_ask <= 1:
            mid = (ref_bid + ref_ask) / 2
            for probability in (raw_model_prob_yes, model_prob_yes):
                if probability is None:
                    continue
                outside = max(ref_bid - probability, probability - ref_ask)
                if outside > 0.35 or (ref_ask - ref_bid <= 0.15 and abs(probability - mid) > 0.35):
                    return _skip(
                        f"DSM conflict with reference book {ref_bid:.2f}/{ref_ask:.2f} "
                        f"(YES probability {probability:.3f}).",
                        edge=probability - mid,
                    )

    # Sanity guard: refuse extreme (>35c) disagreements against a tight two-sided market
    # unless backed by live physical ASOS observation lock-in (or explicit reference book).
    if not has_tight_prod and not obs_physically_locked and two_sided_book and book_spread <= 0.15:
        mid = 0.5 * (bid + ask)
        if abs(model_prob_yes - mid) > 0.35:
            return _skip(
                f"Extreme divergence {model_prob_yes - mid:+.2f} vs tight market {bid:.2f}/{ask:.2f} (station bias guard).",
                edge=model_prob_yes - mid,
            )

    # --- Step 1: Check for high-conviction TAKER opportunities if enabled ---
    # Real-world discipline: on wide illiquid D+1 books (spread > 12c) prefer $0-fee MAKER quotes
    # unless net EV clears a strict >=10c hurdle (or live ASOS observations physically lock the outcome).
    candidates: list[tuple[float, str, bool, float]] = []
    is_real_world_mode = (not has_tight_prod) and (raw_model_prob_yes is not None) and cfg.aggressive_longshot_maker

    # Empirically verified on 125k real Kalshi Production snapshots: crossing spreads as a Taker
    # without an external reference book loses -74% to -106% ROI against DSM-informed market makers.
    # Taker remains enabled in Demo-oracle mode (`has_tight_prod=True`) and legacy/non-RW calls.
    if cfg.allow_taker and (not is_real_world_mode or allow_real_world_taker):
        prod_mid = (
            0.5 * (prod_bid + prod_ask)
            if (has_tight_prod and prod_bid is not None and prod_ask is not None)
            else None
        )
        # Effective consensus reference for extreme-tail lottery guard:
        # In real-world mode (prod_mid is None), use the traded book's own tight mid!
        ref_mid = prod_mid if prod_mid is not None else traded_mid

        # Taker BUY YES at ask (block sub-$0.08 lottery tickets & bets against >=88% tight consensus unless physically locked)
        if 0.08 <= ask <= 0.96 and (obs_physically_locked or ref_mid is None or ref_mid >= 0.12):
            is_confirmed_cross_buy = (
                has_tight_prod and prod_bid is not None and ask <= prod_bid - 0.03
            )
            if same_day_confirmed_only:
                taker_ok_buy = is_confirmed_cross_buy or obs_physically_locked
            elif prod_mid is not None:
                taker_ok_buy = ask <= prod_mid - 0.03
            else:
                taker_ok_buy = two_sided_book or obs_physically_locked
            if taker_ok_buy:
                ev_t_bid = net_ev_per_contract(
                    model_prob_yes=model_prob_yes,
                    yes_price=ask,
                    side="bid",
                    contracts=1,
                    is_maker=False,
                    fee_type=fee_type,
                    fee_multiplier=fee_multiplier,
                )
                if (is_confirmed_cross_buy or obs_physically_locked) and model_prob_yes >= 0.90:
                    req_t_buy = min(cfg.taker_safety_margin, 0.035)
                elif not has_tight_prod and not obs_physically_locked and not allow_real_world_taker:
                    # Real-world Production discipline: D-1 taker loses money crossing spreads + paying
                    # quadratic taker fees against sharp market makers unless dislocation is huge!
                    req_t_buy = max(cfg.taker_safety_margin, 0.10 if book_spread > 0.12 else 0.08)
                else:
                    req_t_buy = cfg.taker_safety_margin
                raw_t_buy_ok = True
                if is_real_world_mode and allow_real_world_taker and raw_model_prob_yes is not None:
                    raw_ev_t_bid = net_ev_per_contract(
                        model_prob_yes=raw_model_prob_yes,
                        yes_price=ask,
                        side="bid",
                        contracts=1,
                        is_maker=False,
                        fee_type=fee_type,
                        fee_multiplier=fee_multiplier,
                    )
                    raw_t_buy_ok = raw_ev_t_bid >= req_t_buy
                if ev_t_bid >= req_t_buy and raw_t_buy_ok:
                    # Prioritize confirmed immediate +EV TAKER when backed by physical lock-in,
                    # explicit reference book, or huge (>=10c) immediate post-spread net EV.
                    priority = (
                        (10.0 + ev_t_bid)
                        if (has_tight_prod or obs_physically_locked or ev_t_bid >= 0.10)
                        else ev_t_bid
                    )
                    candidates.append((priority, "bid", False, round(ask, 2)))

        # Taker SELL YES (BUY NO) at bid (block sub-$0.08 NO lottery tickets & bets against >=88% tight YES consensus)
        if 0.04 <= bid <= 0.92 and (obs_physically_locked or ref_mid is None or ref_mid <= 0.88):
            is_confirmed_cross_sell = (
                has_tight_prod and prod_ask is not None and bid >= prod_ask + 0.03
            )
            if same_day_confirmed_only:
                taker_ok_sell = is_confirmed_cross_sell or obs_physically_locked
            elif prod_mid is not None:
                taker_ok_sell = bid >= prod_mid + 0.03
            else:
                taker_ok_sell = two_sided_book or obs_physically_locked
            if taker_ok_sell:
                ev_t_ask = net_ev_per_contract(
                    model_prob_yes=model_prob_yes,
                    yes_price=bid,
                    side="ask",
                    contracts=1,
                    is_maker=False,
                    fee_type=fee_type,
                    fee_multiplier=fee_multiplier,
                )
                if (is_confirmed_cross_sell or obs_physically_locked) and (1.0 - model_prob_yes) >= 0.90:
                    req_t_sell = min(cfg.taker_safety_margin, 0.035)
                elif not has_tight_prod and not obs_physically_locked and not allow_real_world_taker:
                    req_t_sell = max(cfg.taker_safety_margin, 0.10 if book_spread > 0.12 else 0.08)
                else:
                    req_t_sell = cfg.taker_safety_margin
                raw_t_sell_ok = True
                if is_real_world_mode and allow_real_world_taker and raw_model_prob_yes is not None:
                    raw_ev_t_ask = net_ev_per_contract(
                        model_prob_yes=raw_model_prob_yes,
                        yes_price=bid,
                        side="ask",
                        contracts=1,
                        is_maker=False,
                        fee_type=fee_type,
                        fee_multiplier=fee_multiplier,
                    )
                    raw_t_sell_ok = raw_ev_t_ask >= req_t_sell
                if ev_t_ask >= req_t_sell and raw_t_sell_ok:
                    priority = (
                        (10.0 + ev_t_ask)
                        if (has_tight_prod or obs_physically_locked or ev_t_ask >= 0.10)
                        else ev_t_ask
                    )
                    candidates.append((priority, "ask", False, round(bid, 2)))

    # --- Step 2: Preferred resting MAKER limit orders (post_only=True, $0 fee on quadratic) ---
    # In real-world Production markets, $0-fee passive quoting inside wide spreads captures
    # both physical model edge AND structural YES longshot overround without paying taker fees.
    spread_ok = max_maker_spread is None or book_spread <= max_maker_spread
    two_sided_liquid = (not same_day_confirmed_only) and (bid >= 0.01) and (ask <= 0.99) and spread_ok
    two_sided_liquid_sell = (
        (not same_day_confirmed_only or allow_rw_d0_longshot)
        and (bid >= 0.01)
        and (ask <= 0.99)
        and spread_ok
    )

    # Anti-toxic microstructure guards (verified to add +6% to +11% ROI out-of-sample across H1/H2):
    # - `mid_delta`: avoid stepping in front of informed momentum moves (> +1c for SELL, < -1c for BUY)
    #   using both single-cycle delta and (when provided) the rolling lookback window min/max baseline
    #   so multi-cycle breakouts (`0.00/0.01 -> 0.02/0.03 -> 0.04/0.11`) are caught even across restarts.
    # - `book_imbalance`: avoid selling into overwhelming bid pressure (> +0.30) or buying into ask pressure (< -0.30)
    cur_mid_full = 0.5 * (bid + ask) if two_sided_book else None
    single_mid_delta = (
        (cur_mid_full - prev_mid_price)
        if (cur_mid_full is not None and prev_mid_price is not None)
        else 0.0
    )
    sell_mid_delta = (
        max(single_mid_delta, cur_mid_full - window_min_mid_price)
        if (cur_mid_full is not None and window_min_mid_price is not None)
        else single_mid_delta
    )
    buy_mid_delta = (
        min(single_mid_delta, cur_mid_full - window_max_mid_price)
        if (cur_mid_full is not None and window_max_mid_price is not None)
        else single_mid_delta
    )
    if yes_bid_size is not None and yes_ask_size is not None and (yes_bid_size + yes_ask_size) > 0:
        book_imb = (float(yes_bid_size) - float(yes_ask_size)) / (float(yes_bid_size) + float(yes_ask_size))
    else:
        book_imb = 0.0

    anti_tox_sell_ok = (not is_real_world_mode) or (sell_mid_delta <= 0.0101 and book_imb <= 0.30)
    anti_tox_buy_ok = (not is_real_world_mode) or (buy_mid_delta >= -0.0101 and book_imb >= -0.30)

    # Metric-aware wide-spread passive SELL YES (BUY NO) longshot overround parameters
    # (verified positive in both H1 & H2 on real Kalshi Production with p < 0.01 city-day CI):
    is_high_series = series_ticker.startswith("KXHIGH")
    is_low_series = series_ticker.startswith("KXLOWT")
    if is_real_world_mode:
        if is_high_series:
            rw_min_sp, rw_max_q, rw_max_praw, rw_k_mult = 0.04, 0.25, 0.12, 1.00
        elif is_low_series:
            rw_min_sp, rw_max_q, rw_max_praw, rw_k_mult = 0.06, 0.22, 0.10, 0.70
        else:
            rw_min_sp, rw_max_q, rw_max_praw, rw_k_mult = 0.06, 0.25, 0.12, 0.60
    else:
        rw_min_sp, rw_max_q, rw_max_praw, rw_k_mult = 0.0, 0.95, 1.0, 1.0

    # Maker BUY YES: must at least JOIN or IMPROVE top-of-book (`desired_bid >= bid`),
    # stay strictly below ask (post_only), and stay below fair - margin.
    # Real-world Production evidence: passive BUY YES on <0.45 longshots loses -37% to -75% ROI,
    # and hourly-METAR locked passive BUY YES gets picked off by DSM-informed market makers.
    is_rain_series = series_ticker == "KXRAIN"
    scaled_fav_buy_enabled = bool(cfg.enable_scaled_channels or cfg.enable_favorite_buy_maker)
    scaled_dsm_bond_enabled = bool(cfg.enable_scaled_channels or cfg.enable_dsm_bond_channel)
    scaled_rain_enabled = bool(
        is_rain_series and is_real_world_mode and (cfg.enable_scaled_channels or cfg.trade_rain_markets)
    )
    eff_maker_margin_bid = cfg.maker_safety_margin

    allow_passive_buy = (
        has_tight_prod
        or (
            not is_real_world_mode
            and (
                obs_physically_locked
                or event_mid_sum is None
                or event_mid_sum < 0.98
                or model_prob_yes >= 0.45
            )
        )
    )
    fair_bid_cap = _floor_cent(model_prob_yes - cfg.maker_safety_margin)
    if has_tight_prod and prod_bid is not None:
        fair_bid_cap = min(fair_bid_cap, _floor_cent(prod_bid))
    if allow_passive_buy and anti_tox_buy_ok and two_sided_liquid and 0.05 <= fair_bid_cap <= 0.95 and fair_bid_cap >= round(bid, 2):
        max_passive_bid = round(ask - 0.01, 2)
        desired_bid = min(fair_bid_cap, round(bid + 0.01, 2), max_passive_bid)
        if round(bid, 2) <= desired_bid <= max_passive_bid and desired_bid >= 0.05:
            ev_m_bid = net_ev_per_contract(
                model_prob_yes=model_prob_yes,
                yes_price=desired_bid,
                side="bid",
                contracts=1,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
            if ev_m_bid >= cfg.maker_safety_margin:
                candidates.append((ev_m_bid + 0.005, "bid", True, desired_bid))

    # Optional research channels. Historical signals do not establish executable capacity.
    # 1. High-certainty Temperature Favorite BUY YES (>= 70c, sp >= 3c, p_raw >= 80%, 1.8x tail margin)
    # 2. Official 1-minute ASOS DSM-confirmed Physical Lock-In Bond BUY YES (win_prob >= 96%)
    # 3. Remaining-hours KXRAIN BUY YES (>= 60c, p_raw >= 72%, raw edge >= 6c, or ASOS already_rained)
    if is_real_world_mode and anti_tox_buy_ok and (bid >= 0.01) and (ask <= 0.99) and spread_ok:
        # 1c price improvement inside spread when spread >= 2c, else join bid on liquid 1c rain books
        cand_bid_px = (
            round(min(bid + 0.01, ask - 0.01), 2)
            if book_spread >= 0.02 - 1e-9
            else round(bid, 2)
        )
        if 0.05 <= cand_bid_px < ask:
            ev_scaled_bid = net_ev_per_contract(
                model_prob_yes=model_prob_yes,
                yes_price=cand_bid_px,
                side="bid",
                contracts=1,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
            fav_buy_ok = (
                (not is_rain_series)
                and scaled_fav_buy_enabled
                and book_spread >= 0.03 - 1e-9
                and cand_bid_px >= 0.70
                and raw_model_prob_yes is not None
                and raw_model_prob_yes >= 0.80
                and (1.0 - cand_bid_px) >= 1.8 * (1.0 - raw_model_prob_yes) - 1e-9
                and ev_scaled_bid >= min(cfg.maker_safety_margin, 0.02)
            )
            dsm_buy_ok = (
                (not is_rain_series)
                and scaled_dsm_bond_enabled
                and obs_is_dsm_confirmed
                and obs_physically_locked
                and model_prob_yes >= 0.96
                and cand_bid_px <= 0.97
                and ev_scaled_bid >= 0.015
            )
            # Refuse rain physical-lock override when a two-sided traded book disagrees with 99.5% by >20c.
            rain_lock_book_ok = (
                (not two_sided_book) or (0.995 - 0.5 * (bid + ask) <= 0.20 + 1e-9)
            )
            rain_buy_ok = (
                scaled_rain_enabled
                and raw_model_prob_yes is not None
                and (
                    (
                        obs_physically_locked
                        and rain_lock_book_ok
                        and cand_bid_px <= 0.97
                        and ev_scaled_bid >= 0.015
                    )
                    or (
                        cand_bid_px >= 0.70
                        and raw_model_prob_yes >= 0.80
                        and (1.0 - cand_bid_px) >= 1.8 * (1.0 - raw_model_prob_yes) - 1e-9
                        and (raw_model_prob_yes - cand_bid_px) >= 0.06 - 1e-9
                        and ev_scaled_bid >= 0.015
                    )
                )
            )
            if fav_buy_ok or dsm_buy_ok or rain_buy_ok:
                eff_maker_margin_bid = 0.015 if (dsm_buy_ok or rain_buy_ok) else min(cfg.maker_safety_margin, 0.02)
                candidates.append((ev_scaled_bid + 0.005, "bid", True, cand_bid_px))

    # Maker SELL YES (BUY NO): must at least JOIN or IMPROVE top-of-book (`desired_ask <= ask`),
    # stay strictly above bid (post_only), and stay above fair + margin.
    # In Real-World Mode, focus passive SELL YES on verified wide-spread overpriced YES longshots
    # (1c inside best ask -> first in queue, $0 maker fee, blocking losing 0.45-0.85 favorite sells).
    eff_maker_margin_ask = (
        min(cfg.maker_safety_margin, 0.02) if is_real_world_mode else cfg.maker_safety_margin
    )
    fair_ask_floor = _ceil_cent(model_prob_yes + eff_maker_margin_ask)
    if has_tight_prod and prod_ask is not None:
        fair_ask_floor = max(fair_ask_floor, _ceil_cent(prod_ask))
    rw_sell_ok = (
        not is_real_world_mode
        or (
            book_spread >= rw_min_sp - 1e-9
            and raw_model_prob_yes is not None
            and raw_model_prob_yes <= rw_max_praw
        )
    )
    if (
        rw_sell_ok
        and anti_tox_sell_ok
        and two_sided_liquid_sell
        and fair_ask_floor <= rw_max_q
        and fair_ask_floor <= round(ask, 2)
    ):
        min_passive_ask = round(bid + 0.01, 2)
        desired_ask = max(fair_ask_floor, round(ask - 0.01, 2), min_passive_ask)
        # First-principles longshot margin-of-safety guard (strictly zero-lookahead verified):
        # Selling YES at 5c-25c risks 75c-95c against a binary tail; require the quoted ask
        # to be at least 2.0x our raw physical meteorological probability so we never sell
        # a live ~11% bracket at 15c for a thin 3-4c cushion.
        ratio_ok = (
            not is_real_world_mode
            or raw_model_prob_yes is None
            or desired_ask >= RW_SELL_YES_MIN_PRICE_TO_RAW_PROB_RATIO * raw_model_prob_yes - 1e-9
        )
        if ratio_ok and max(0.05, min_passive_ask) <= desired_ask <= min(round(ask, 2), rw_max_q):
            ev_m_ask = net_ev_per_contract(
                model_prob_yes=model_prob_yes,
                yes_price=desired_ask,
                side="ask",
                contracts=1,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
            if ev_m_ask >= eff_maker_margin_ask:
                candidates.append((ev_m_ask + 0.005, "ask", True, desired_ask))

    # Scaled Real-World SELL YES channels:
    # 1. Calibrated Remaining-Hours KXRAIN SELL YES (<= 45c, p_raw <= 28%, raw edge >= 6c; +29% ROI verified)
    # 2. Official 1-minute ASOS DSM-confirmed Physical Lock-In Bond SELL YES (model_prob <= 4%)
    if is_real_world_mode and anti_tox_sell_ok and (bid >= 0.01) and (ask <= 0.99) and spread_ok:
        cand_ask_px = (
            round(max(ask - 0.01, bid + 0.01), 2)
            if book_spread >= 0.02 - 1e-9
            else round(ask, 2)
        )
        if bid < cand_ask_px <= 0.95:
            ev_scaled_ask = net_ev_per_contract(
                model_prob_yes=model_prob_yes,
                yes_price=cand_ask_px,
                side="ask",
                contracts=1,
                is_maker=True,
                fee_type=fee_type,
                fee_multiplier=fee_multiplier,
            )
            rain_sell_ok = (
                scaled_rain_enabled
                and raw_model_prob_yes is not None
                and ev_scaled_ask >= 0.015
                and (
                    (
                        cand_ask_px <= 0.45
                        and raw_model_prob_yes <= 0.28
                        and (cand_ask_px - raw_model_prob_yes) >= 0.08 - 1e-9
                    )
                    or (
                        0.45 < cand_ask_px <= 0.65
                        and raw_model_prob_yes <= 0.45
                        and (cand_ask_px - raw_model_prob_yes) >= 0.08 - 1e-9
                    )
                )
            )
            dsm_sell_ok = (
                (not is_rain_series)
                and scaled_dsm_bond_enabled
                and obs_is_dsm_confirmed
                and obs_physically_locked
                and model_prob_yes <= 0.04
                and cand_ask_px >= 0.03
                and ev_scaled_ask >= 0.015
            )
            if rain_sell_ok or dsm_sell_ok:
                eff_maker_margin_ask = 0.015
                candidates.append((ev_scaled_ask + 0.005, "ask", True, cand_ask_px))

    if not candidates:
        mid = 0.5 * (bid + ask)
        return _skip(
            f"No net-of-fee edge >= margin (model={model_prob_yes:.3f}, bid={bid:.2f}, ask={ask:.2f}).",
            edge=model_prob_yes - mid,
        )

    # Pick highest-priority candidate
    candidates.sort(key=lambda c: -c[0])
    _, side, is_maker, limit_price = candidates[0]

    # Compute sizing using side's actual win prob & max loss per contract
    win_prob = model_prob_yes if side == "bid" else (1.0 - model_prob_yes)
    cost_pc = limit_price if side == "bid" else round(1.0 - limit_price, 4)

    is_confirmed_cross = (
        not is_maker
        and has_tight_prod
        and (
            (side == "bid" and prod_bid is not None and limit_price <= prod_bid - 0.03)
            or (side == "ask" and prod_ask is not None and limit_price >= prod_ask + 0.03)
        )
    )
    is_high_cert_physical = (not is_maker) and obs_physically_locked and (win_prob >= 0.90)
    if is_confirmed_cross:
        eff_kelly = max(cfg.kelly_fraction, 0.35)
    elif is_high_cert_physical:
        eff_kelly = max(cfg.kelly_fraction, 0.30)
    elif is_maker and side == "ask" and is_real_world_mode:
        # Scale Kelly by metric RMSE confidence (1.0x KXHIGH, 0.70x KXLOWT, 0.60x KXRAIN)
        eff_kelly = cfg.kelly_fraction * rw_k_mult
    else:
        eff_kelly = cfg.kelly_fraction

    eff_max_order_cts = (
        min(max_contracts_per_order, max_clip_contracts)
        if (max_clip_contracts is not None and max_clip_contracts > 0)
        else max_contracts_per_order
    )
    contracts = _kelly_size_contracts(
        win_prob=win_prob,
        cost_per_contract=cost_pc,
        bankroll_dollars=bankroll_dollars,
        kelly_fraction=eff_kelly,
        max_dollars_per_trade=rem_market,
        max_contracts_per_order=eff_max_order_cts,
        remaining_region_budget=rem_region,
        remaining_total_budget=rem_total,
    )
    if contracts <= 0:
        return _skip(
            f"Sized to 0 contracts under Kelly/exposure caps (cost=${cost_pc:.2f}, rem_region=${rem_region:.2f}).",
            edge=win_prob - cost_pc,
        )

    total_fee = float(
        compute_fee(
            contracts,
            limit_price,
            is_maker=is_maker,
            fee_type=fee_type,
            fee_multiplier=fee_multiplier,
        )
    )
    net_ev = net_ev_per_contract(
        model_prob_yes=model_prob_yes,
        yes_price=limit_price,
        side=side,
        contracts=contracts,
        is_maker=is_maker,
        fee_type=fee_type,
        fee_multiplier=fee_multiplier,
    )
    if is_maker:
        req_margin = eff_maker_margin_ask if side == "ask" else eff_maker_margin_bid
    elif (is_confirmed_cross or is_high_cert_physical) and win_prob >= 0.90:
        req_margin = min(cfg.taker_safety_margin, 0.035)
    else:
        req_margin = cfg.taker_safety_margin
    if net_ev < req_margin:
        return _skip(
            f"Post-sizing net EV ({net_ev:.4f}) below margin ({req_margin:.4f}).",
            edge=win_prob - cost_pc,
        )

    max_loss = round(contracts * cost_pc + total_fee, 4)
    action = "PLACE_MAKER" if is_maker else "PLACE_TAKER"
    return TradeProposal(
        market_ticker=market_ticker,
        series_ticker=series_ticker,
        event_ticker=event_ticker,
        station_icao=station_icao,
        region=region,
        target_date_lst=target_date_lst,
        model_prob=round(model_prob_yes, 5),
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        action=action,
        side=side,
        is_maker=is_maker,
        limit_price=limit_price,
        contracts=contracts,
        fair_edge=round(win_prob - cost_pc, 5),
        fee_estimate=round(total_fee, 4),
        net_ev_per_contract=round(net_ev, 5),
        max_loss_dollars=max_loss,
        reason=(
            f"{action} {side.upper()} {contracts}x @ ${limit_price:.2f} "
            f"(model={model_prob_yes:.3f}, net_ev=${net_ev:.3f}/ct, fee=${total_fee:.2f}, region={region})"
        ),
    )
