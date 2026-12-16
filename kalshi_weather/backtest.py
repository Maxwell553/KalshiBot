"""Stage 2 out-of-sample evaluation & backtest on collected, settled Kalshi weather data.

Core principles:
- Evaluate strictly on collected, settled markets (`market_snapshots` joined with `settlements`
  and forecasts issued BEFORE `snapshot_ts` — zero lookahead).
- Compare model probability vs. market-implied probability using Log Loss, Brier Score,
  and reliability/calibration bins, with bootstrap 95% confidence intervals.
- Simulate net-of-fee PnL separately for:
  1. Taker fills (crossing ask/bid, paying exact Kalshi quadratic taker fee, size capped by book).
  2. Maker fills (resting passive limit order, $0 maker fee on quadratic weather series,
     filled ONLY when a later snapshot's opposing quote crosses our price OR reported across
     explicit fill-rate sensitivity assumptions 25% / 50% / 100% when only 1 snapshot exists).
- Never overclaim an edge: explicitly state sample size, statistical uncertainty, whether
  evidence supports an edge yet, and how many independent city-days are required.
"""

from __future__ import annotations

import math
import random
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from kalshi_weather.config import StrategyConfig
from kalshi_weather.fees import compute_fee, net_ev_per_contract
from kalshi_weather.model import (
    BracketSpec,
    CalibrationParams,
    build_temp_distribution,
    is_temp_physically_locked,
    load_empirical_calibrations,
    load_intraday_dsm_confirmed_flags,
    load_intraday_observed_extremes_detailed,
    load_latest_ensemble_members,
    load_latest_mos_guidance,
    load_latest_nws_point_forecast,
    load_remaining_day_nowcast_extreme,
    load_remaining_day_rain_guidance,
    load_rolling_model_station_biases,
    load_station_bias_adjustments,
    price_rain_probability,
    price_temperature_brackets,
    settled_before_date_lst,
    shrink_event_probs_with_traded_books,
    shrink_prob_with_traded_book,
)
from kalshi_weather.scaling import (
    MarkoutMonitor,
    PortfolioScaleAllocator,
    ScalingProfile,
    build_passive_ladder,
    classify_strategy_segment,
)
from kalshi_weather.stations import lst_day_utc_bounds
from kalshi_weather.strategy import evaluate_market_opportunity, get_station_region


@dataclass(frozen=True)
class EvaluatedBracket:
    """One settled market-bracket evaluated from an earlier live snapshot + forecast."""

    event_ticker: str
    series_ticker: str
    market_ticker: str
    station_icao: str
    target_date_lst: str
    snapshot_ts: str
    model_prob: float
    market_mid_prob: float
    yes_bid: float | None
    yes_ask: float | None
    yes_bid_size: float | None
    yes_ask_size: float | None
    outcome_yes: int  # 1 if settled YES, 0 if settled NO
    fee_type: str
    fee_multiplier: float
    # Observed subsequent min ask / max bid after snapshot_ts for realistic maker fill testing
    subsequent_min_ask: float | None
    subsequent_max_bid: float | None
    has_subsequent_snapshots: bool
    # Short-TTL (2h) subsequent path: (yes_bid, yes_ask, last_price, volume_fp) for honest trade-print
    # + opposing-quote-cross + live cancel/reprice fill simulation (prevents toxic-sweep-only bias)
    short_ttl_min_ask: float | None = None
    short_ttl_max_bid: float | None = None
    entry_volume_fp: float | None = None
    short_ttl_path: tuple[tuple[float | None, float | None, float | None, float | None], ...] = ()
    has_highres_nwp: bool = False
    obs_physically_locked: bool = False


def log_loss(probs: list[float], outcomes: list[int], eps: float = 1e-6) -> float:
    if not probs:
        return math.nan
    total = 0.0
    for p, y in zip(probs, outcomes):
        pc = min(max(p, eps), 1.0 - eps)
        total -= y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
    return total / len(probs)


def brier_score(probs: list[float], outcomes: list[int]) -> float:
    if not probs:
        return math.nan
    return sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / len(probs)


def bootstrap_ci(
    values: list[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Cluster-level bootstrap 95% confidence interval for the mean of `values`."""
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(statistics.fmean(sample))
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return round(means[lo_idx], 5), round(means[hi_idx], 5)


def calibration_bins(
    probs: list[float],
    outcomes: list[int],
    *,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute reliability / calibration buckets comparing predicted prob vs realized rate."""
    buckets: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for p, y in zip(probs, outcomes):
        idx = min(int(p * n_bins), n_bins - 1)
        buckets[idx].append((p, y))

    rows: list[dict[str, Any]] = []
    for idx in range(n_bins):
        items = buckets.get(idx, [])
        if not items:
            continue
        rows.append(
            {
                "bin": f"{idx / n_bins:.1f}-{(idx + 1) / n_bins:.1f}",
                "count": len(items),
                "mean_predicted": round(statistics.fmean(x[0] for x in items), 4),
                "empirical_rate": round(statistics.fmean(x[1] for x in items), 4),
            }
        )
    return rows


def estimate_required_city_days(
    *,
    target_mean_edge_dollars: float = 0.03,
    per_city_day_pnl_std_dollars: float = 0.35,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Approximate number of independent city-days needed for 80% power at alpha=0.05."""
    # Two-sided z-test: n = ((z_{1-a/2} + z_{power}) * sigma / mu)^2
    z_alpha = 1.96 if abs(alpha - 0.05) < 1e-6 else 1.96
    z_power = 0.84 if abs(power - 0.80) < 1e-6 else 0.84
    if target_mean_edge_dollars <= 0:
        return 1000
    n = ((z_alpha + z_power) * per_city_day_pnl_std_dollars / target_mean_edge_dollars) ** 2
    return int(math.ceil(n))


def _load_settled_evaluation_set(
    conn: sqlite3.Connection,
    *,
    calibration: CalibrationParams | None = None,
) -> list[EvaluatedBracket]:
    """Build out-of-sample evaluation rows strictly from collected snapshots + settlements."""
    # Find events that have BOTH at least one market_snapshot AND settled outcomes
    event_rows = conn.execute(
        """
        SELECT DISTINCT s.event_ticker, s.series_ticker, s.target_date,
                        s.station_icao, sr.fee_type, sr.fee_multiplier
        FROM settlements s
        JOIN market_snapshots ms ON ms.market_ticker = s.market_ticker
        LEFT JOIN series sr ON sr.ticker = s.series_ticker
        WHERE s.result IN ('yes', 'no')
          AND s.target_date IS NOT NULL
          AND s.station_icao IS NOT NULL
        ORDER BY s.target_date, s.event_ticker
        """
    ).fetchall()

    cal_by_metric = (
        {"high": calibration, "low": calibration}
        if calibration is not None
        else {"high": CalibrationParams(), "low": CalibrationParams()}
    )
    station_bias_cache: dict[str, dict[tuple[str, str], float]] = {}
    rolling_model_bias_cache: dict[str, dict[tuple[str, str], dict[str, float]]] = {}

    evaluated: list[EvaluatedBracket] = []
    for er in event_rows:
        event_ticker = er["event_ticker"]
        series_ticker = er["series_ticker"]
        target_date = er["target_date"]
        station_icao = er["station_icao"]
        fee_type = er["fee_type"] or "quadratic"
        fee_multiplier = float(er["fee_multiplier"] or 1.0)

        # Pick snapshots strictly for this (event_ticker, station_icao) — critical for KXRAIN
        # where 38 different cities share one event_ticker!
        snaps = conn.execute(
            """
            SELECT ms.*, s.result, s.strike_type, s.floor_strike, s.cap_strike,
                   (SELECT sm.timezone FROM station_mappings sm
                    WHERE sm.icao_station = s.station_icao LIMIT 1) AS timezone
            FROM market_snapshots ms
            JOIN settlements s ON s.market_ticker = ms.market_ticker
            WHERE s.event_ticker = ?
              AND s.station_icao = ?
              AND s.result IN ('yes', 'no')
              AND (s.settlement_ts IS NULL OR ms.snapshot_ts < s.settlement_ts)
            ORDER BY ms.snapshot_ts ASC
            """,
            (event_ticker, station_icao),
        ).fetchall()
        if not snaps:
            continue

        # Group snapshots by market_ticker to get entry snapshot + subsequent path
        by_ticker: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for r in snaps:
            by_ticker[r["market_ticker"]].append(r)

        entry_ts = min(rows[0]["snapshot_ts"] for rows in by_ticker.values())
        tz_name = snaps[0]["timezone"] or "America/New_York"

        # Load forecast runs issued strictly <= entry_ts
        ens = load_latest_ensemble_members(
            conn,
            station_icao=station_icao,
            target_date_lst=target_date,
            as_of_utc=entry_ts,
        )

        is_high = series_ticker.startswith("KXHIGH")
        is_low = series_ticker.startswith("KXLOWT")
        is_rain = series_ticker == "KXRAIN"
        has_highres_nwp = False
        is_phys_locked = False

        if is_high or is_low:
            metric = "high" if is_high else "low"
            members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
            if not members:
                continue
            bias_cutoff = settled_before_date_lst(entry_ts, target_date)
            if bias_cutoff not in station_bias_cache:
                station_bias_cache[bias_cutoff] = load_station_bias_adjustments(
                    conn,
                    calibrations=cal_by_metric,
                    before_date_lst=bias_cutoff,
                )
            if bias_cutoff not in rolling_model_bias_cache:
                rolling_model_bias_cache[bias_cutoff] = load_rolling_model_station_biases(
                    conn,
                    before_date_lst=bias_cutoff,
                )
            st_bias = station_bias_cache[bias_cutoff].get((station_icao, metric), 0.0)
            model_st_biases = rolling_model_bias_cache[bias_cutoff].get((station_icao, metric))
            nws_temp, _ = load_latest_nws_point_forecast(
                conn,
                station_icao=station_icao,
                target_date_lst=target_date,
                metric=metric,
                as_of_utc=entry_ts,
                tz_name=tz_name,
            )
            mos_g = load_latest_mos_guidance(
                conn,
                station_icao=station_icao,
                target_date_lst=target_date,
                metric=metric,
                as_of_utc=entry_ts,
                tz_name=tz_name,
            )
            obs_max, obs_min, _, obs_exact = load_intraday_observed_extremes_detailed(
                conn,
                station_icao=station_icao,
                target_date_lst=target_date,
                tz_name=tz_name,
                as_of_utc=entry_ts,
            )
            rem_ext, hrs_to_end = load_remaining_day_nowcast_extreme(
                conn,
                station_icao=station_icao,
                target_date_lst=target_date,
                metric=metric,
                as_of_utc=entry_ts,
                tz_name=tz_name,
            )
            obs_constraint = obs_max if is_high else obs_min
            hr_pts = ens.get("highres_max_f" if is_high else "highres_min_f") or {}
            has_highres_nwp = bool(hr_pts) or (mos_g.nbs_temp_f is not None)
            dist = build_temp_distribution(
                station_icao=station_icao,
                target_date_lst=target_date,
                metric=metric,
                raw_members_f=members,
                calibration=calibration,
                nws_point_f=nws_temp,
                highres_points_f=hr_pts,
                mos_guidance=mos_g,
                model_station_biases=model_st_biases,
                station_bias_f=st_bias,
                observed_constraint_f=obs_constraint,
                obs_is_exact_asos=obs_exact,
                remaining_extreme_f=rem_ext,
                hours_to_day_end=hrs_to_end,
            )
            obs_covers_start = True
            if is_low and obs_constraint is not None:
                try:
                    d_start, _ = lst_day_utc_bounds(date.fromisoformat(target_date), tz_name)
                    fo_row = conn.execute(
                        """
                        SELECT MIN(obs_time_utc) FROM nws_observations
                        WHERE station_icao = ? AND obs_time_utc >= ? AND obs_time_utc <= ?
                        """,
                        (station_icao, d_start.strftime("%Y-%m-%dT%H:%M:%SZ"), entry_ts),
                    ).fetchone()
                    if fo_row and fo_row[0]:
                        fo_dt = datetime.fromisoformat(str(fo_row[0]).replace("Z", "+00:00")).astimezone(timezone.utc)
                        obs_covers_start = (fo_dt - d_start).total_seconds() <= 7500
                    else:
                        obs_covers_start = False
                except Exception:
                    obs_covers_start = False
            is_phys_locked = is_temp_physically_locked(
                metric=metric,
                obs_constraint_f=obs_constraint,
                obs_is_exact=obs_exact,
                remaining_extreme_f=rem_ext,
                remaining_sigma_f=dist.remaining_sigma_f,
                hours_to_day_end=hrs_to_end,
                obs_covers_day_start=obs_covers_start,
            )
            specs = [
                BracketSpec(
                    ticker=tk,
                    strike_type=rows[0]["strike_type"],
                    floor_strike=rows[0]["floor_strike"],
                    cap_strike=rows[0]["cap_strike"],
                )
                for tk, rows in by_ticker.items()
                if rows[0]["strike_type"]
            ]
            probs = price_temperature_brackets(dist, specs)
        elif is_rain:
            if not ens["precip_in"]:
                continue
            _, nws_pop = load_latest_nws_point_forecast(
                conn,
                station_icao=station_icao,
                target_date_lst=target_date,
                metric="high",
                as_of_utc=entry_ts,
                tz_name=tz_name,
            )
            mos_g = load_latest_mos_guidance(
                conn,
                station_icao=station_icao,
                target_date_lst=target_date,
                metric="high",
                as_of_utc=entry_ts,
                tz_name=tz_name,
            )
            _, _, rained, _ = load_intraday_observed_extremes_detailed(
                conn,
                station_icao=station_icao,
                target_date_lst=target_date,
                tz_name=tz_name,
                as_of_utc=entry_ts,
            )
            has_highres_nwp = mos_g.nbs_daily_pop is not None
            is_phys_locked = bool(rained)
            p_rain = price_rain_probability(
                member_precips_in=ens["precip_in"],
                calibration=calibration,
                nws_pop_pct=nws_pop,
                nbs_pop=mos_g.nbs_daily_pop,
                gfs_pop=mos_g.gfs_daily_pop,
                already_rained=rained,
            )
            probs = {tk: p_rain for tk in by_ticker.keys()}
        else:
            continue

        try:
            entry_dt = datetime.fromisoformat(str(entry_ts).replace("Z", "+00:00")).astimezone(timezone.utc)
            short_ttl_cutoff = (entry_dt + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            short_ttl_cutoff = ""

        for tk, rows in by_ticker.items():
            if tk not in probs:
                continue
            first = rows[0]
            yb = first["yes_bid_dollars"]
            ya = first["yes_ask_dollars"]
            if yb is None and ya is None:
                continue
            if yb is not None and ya is not None:
                mid = 0.5 * (float(yb) + float(ya))
            else:
                mid = float(ya if ya is not None else yb)

            subsequent = rows[1:]
            sub_asks = [float(r["yes_ask_dollars"]) for r in subsequent if r["yes_ask_dollars"] is not None]
            sub_bids = [float(r["yes_bid_dollars"]) for r in subsequent if r["yes_bid_dollars"] is not None]
            ttl_asks = [
                float(r["yes_ask_dollars"])
                for r in subsequent
                if short_ttl_cutoff and str(r["snapshot_ts"]) <= short_ttl_cutoff and r["yes_ask_dollars"] is not None
            ]
            ttl_bids = [
                float(r["yes_bid_dollars"])
                for r in subsequent
                if short_ttl_cutoff and str(r["snapshot_ts"]) <= short_ttl_cutoff and r["yes_bid_dollars"] is not None
            ]
            ttl_path = tuple(
                (
                    float(r["yes_bid_dollars"]) if r["yes_bid_dollars"] is not None else None,
                    float(r["yes_ask_dollars"]) if r["yes_ask_dollars"] is not None else None,
                    float(r["last_price_dollars"]) if r["last_price_dollars"] is not None else None,
                    float(r["volume_fp"]) if r["volume_fp"] is not None else None,
                )
                for r in subsequent
                if short_ttl_cutoff and str(r["snapshot_ts"]) <= short_ttl_cutoff
            )

            evaluated.append(
                EvaluatedBracket(
                    event_ticker=event_ticker,
                    series_ticker=series_ticker,
                    market_ticker=tk,
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    snapshot_ts=first["snapshot_ts"],
                    model_prob=probs[tk],
                    market_mid_prob=min(max(mid, 0.005), 0.995),
                    yes_bid=float(yb) if yb is not None else None,
                    yes_ask=float(ya) if ya is not None else None,
                    yes_bid_size=float(first["yes_bid_size_fp"]) if first["yes_bid_size_fp"] is not None else None,
                    yes_ask_size=float(first["yes_ask_size_fp"]) if first["yes_ask_size_fp"] is not None else None,
                    outcome_yes=1 if first["result"] == "yes" else 0,
                    fee_type=fee_type,
                    fee_multiplier=fee_multiplier,
                    subsequent_min_ask=min(sub_asks) if sub_asks else None,
                    subsequent_max_bid=max(sub_bids) if sub_bids else None,
                    has_subsequent_snapshots=bool(subsequent),
                    short_ttl_min_ask=min(ttl_asks) if ttl_asks else None,
                    short_ttl_max_bid=max(ttl_bids) if ttl_bids else None,
                    entry_volume_fp=float(first["volume_fp"]) if first["volume_fp"] is not None else None,
                    short_ttl_path=ttl_path,
                    has_highres_nwp=has_highres_nwp,
                    obs_physically_locked=is_phys_locked,
                )
            )

    return evaluated


def run_stage2_backtest(
    db_path: Path | str,
    *,
    safety_margin: float = 0.03,
    contracts_per_trade: int = 5,
    calibration: CalibrationParams | None = None,
) -> dict[str, Any]:
    """Run Stage 2 backtest & calibration evaluation strictly on collected settled data."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        items = _load_settled_evaluation_set(conn, calibration=calibration)
    finally:
        conn.close()

    unique_city_days = sorted({(x.station_icao, x.target_date_lst) for x in items})
    n_city_days = len(unique_city_days)
    required_city_days = estimate_required_city_days()

    if not items:
        return {
            "sample_size": {
                "evaluated_brackets": 0,
                "unique_city_days": 0,
                "recommended_min_city_days": required_city_days,
            },
            "edge_verdict": "NOT YET",
            "verdict_explanation": (
                "Zero settled markets have both pre-settlement market snapshots and prior "
                f"forecast runs stored yet. Collect at least ~{required_city_days} independent "
                "city-days (roughly 2-3 weeks across 24 cities, accounting for regional weather "
                "correlation) before claiming a statistically significant edge."
            ),
            "calibration": None,
            "taker_simulation": None,
            "maker_simulation": None,
        }

    model_probs = [x.model_prob for x in items]
    mkt_probs = [x.market_mid_prob for x in items]
    outcomes = [x.outcome_yes for x in items]
    # Real-world Kolmogorov event-normalized log-odds shrunk posterior (strictly using the
    # traded event's own bid/ask books — zero external peeking!)
    by_evt_idx: dict[str, list[int]] = defaultdict(list)
    for i, x in enumerate(items):
        by_evt_idx[x.event_ticker].append(i)
    shrunk_probs = [x.model_prob for x in items]
    evt_mid_sums: dict[str, float] = {}
    for et, idxs in by_evt_idx.items():
        is_temp_evt = not et.startswith("KXRAIN")
        entries = [
            (
                items[i].market_ticker,
                items[i].model_prob,
                items[i].yes_bid,
                items[i].yes_ask,
                items[i].has_highres_nwp,
                items[i].obs_physically_locked,
            )
            for i in idxs
        ]
        e_probs, e_mid_sum = shrink_event_probs_with_traded_books(
            entries, is_partition=is_temp_evt
        )
        evt_mid_sums[et] = e_mid_sum
        for i in idxs:
            shrunk_probs[i] = e_probs[items[i].market_ticker]

    ll_model = log_loss(model_probs, outcomes)
    ll_shrunk = log_loss(shrunk_probs, outcomes)
    ll_mkt = log_loss(mkt_probs, outcomes)
    brier_model = brier_score(model_probs, outcomes)
    brier_shrunk = brier_score(shrunk_probs, outcomes)
    brier_mkt = brier_score(mkt_probs, outcomes)

    # Cluster bootstrap on city-day mean log-loss difference (model - market; negative = model better)
    ll_diff_by_cd: dict[tuple[str, str], list[float]] = defaultdict(list)
    shrunk_ll_diff_by_cd: dict[tuple[str, str], list[float]] = defaultdict(list)
    for x, ps in zip(items, shrunk_probs):
        pm = min(max(x.model_prob, 1e-6), 1 - 1e-6)
        pk = min(max(x.market_mid_prob, 1e-6), 1 - 1e-6)
        ps_c = min(max(ps, 1e-6), 1 - 1e-6)
        l_m = -(x.outcome_yes * math.log(pm) + (1 - x.outcome_yes) * math.log(1 - pm))
        l_s = -(x.outcome_yes * math.log(ps_c) + (1 - x.outcome_yes) * math.log(1 - ps_c))
        l_k = -(x.outcome_yes * math.log(pk) + (1 - x.outcome_yes) * math.log(1 - pk))
        ll_diff_by_cd[(x.station_icao, x.target_date_lst)].append(l_m - l_k)
        shrunk_ll_diff_by_cd[(x.station_icao, x.target_date_lst)].append(l_s - l_k)
    cd_ll_diffs = [statistics.fmean(v) for v in ll_diff_by_cd.values()]
    ll_diff_ci = bootstrap_ci(cd_ll_diffs)
    shrunk_ll_diff_ci = bootstrap_ci([statistics.fmean(v) for v in shrunk_ll_diff_by_cd.values()])

    # --- 1. Taker Simulation (cross ask/bid, pay exact taker fee, cap by available size) ---
    taker_trades = 0
    taker_pnl_total = 0.0
    taker_fees_total = 0.0
    taker_pnl_by_cd: dict[tuple[str, str], float] = defaultdict(float)

    for x in items:
        # Consider BUY YES at yes_ask
        if x.yes_ask is not None and 0.01 <= x.yes_ask <= 0.99:
            avail = int(x.yes_ask_size) if x.yes_ask_size is not None else contracts_per_trade
            qty = min(contracts_per_trade, avail)
            if qty > 0:
                ev = net_ev_per_contract(
                    model_prob_yes=x.model_prob,
                    yes_price=x.yes_ask,
                    side="bid",
                    contracts=qty,
                    is_maker=False,
                    fee_type=x.fee_type,
                    fee_multiplier=x.fee_multiplier,
                )
                if ev >= safety_margin:
                    fee = float(
                        compute_fee(
                            qty,
                            x.yes_ask,
                            is_maker=False,
                            fee_type=x.fee_type,
                            fee_multiplier=x.fee_multiplier,
                        )
                    )
                    gross = qty * (x.outcome_yes - x.yes_ask)
                    net = gross - fee
                    taker_trades += 1
                    taker_pnl_total += net
                    taker_fees_total += fee
                    taker_pnl_by_cd[(x.station_icao, x.target_date_lst)] += net
                    continue

        # Consider SELL YES (BUY NO) at yes_bid
        if x.yes_bid is not None and 0.01 <= x.yes_bid <= 0.99:
            avail = int(x.yes_bid_size) if x.yes_bid_size is not None else contracts_per_trade
            qty = min(contracts_per_trade, avail)
            if qty > 0:
                ev = net_ev_per_contract(
                    model_prob_yes=x.model_prob,
                    yes_price=x.yes_bid,
                    side="ask",
                    contracts=qty,
                    is_maker=False,
                    fee_type=x.fee_type,
                    fee_multiplier=x.fee_multiplier,
                )
                if ev >= safety_margin:
                    fee = float(
                        compute_fee(
                            qty,
                            x.yes_bid,
                            is_maker=False,
                            fee_type=x.fee_type,
                            fee_multiplier=x.fee_multiplier,
                        )
                    )
                    gross = qty * (x.yes_bid - x.outcome_yes)
                    net = gross - fee
                    taker_trades += 1
                    taker_pnl_total += net
                    taker_fees_total += fee
                    taker_pnl_by_cd[(x.station_icao, x.target_date_lst)] += net

    # --- 2. Maker Simulation (passive resting order; $0 maker fee on quadratic series) ---
    # Conservative fill rule: if subsequent snapshots exist, fill ONLY if opposing quote touched
    # or crossed our resting price. Also report explicit sensitivity across 25% / 50% / 100% fills.
    maker_signals = 0
    maker_confirmed_fills = 0
    maker_confirmed_pnl = 0.0
    maker_all_signal_pnl = 0.0
    maker_fees_confirmed = 0.0

    for x in items:
        if x.yes_bid is None or x.yes_ask is None:
            continue
        # Passive BUY YES: improve bid by 1c if spread >= 2c, else join bid
        bid_px = round(x.yes_bid + 0.01, 2) if (x.yes_ask - x.yes_bid) >= 0.02 else round(x.yes_bid, 2)
        if 0.01 <= bid_px < x.yes_ask:
            ev_b = net_ev_per_contract(
                model_prob_yes=x.model_prob,
                yes_price=bid_px,
                side="bid",
                contracts=contracts_per_trade,
                is_maker=True,
                fee_type=x.fee_type,
                fee_multiplier=x.fee_multiplier,
            )
            if ev_b >= safety_margin:
                fee = float(
                    compute_fee(
                        contracts_per_trade,
                        bid_px,
                        is_maker=True,
                        fee_type=x.fee_type,
                        fee_multiplier=x.fee_multiplier,
                    )
                )
                net = contracts_per_trade * (x.outcome_yes - bid_px) - fee
                maker_signals += 1
                maker_all_signal_pnl += net
                if x.has_subsequent_snapshots and x.subsequent_min_ask is not None and x.subsequent_min_ask <= bid_px:
                    maker_confirmed_fills += 1
                    maker_confirmed_pnl += net
                    maker_fees_confirmed += fee
                continue

        # Passive SELL YES: improve ask by 1c if spread >= 2c, else join ask
        ask_px = round(x.yes_ask - 0.01, 2) if (x.yes_ask - x.yes_bid) >= 0.02 else round(x.yes_ask, 2)
        if x.yes_bid < ask_px <= 0.99:
            ev_a = net_ev_per_contract(
                model_prob_yes=x.model_prob,
                yes_price=ask_px,
                side="ask",
                contracts=contracts_per_trade,
                is_maker=True,
                fee_type=x.fee_type,
                fee_multiplier=x.fee_multiplier,
            )
            if ev_a >= safety_margin:
                fee = float(
                    compute_fee(
                        contracts_per_trade,
                        ask_px,
                        is_maker=True,
                        fee_type=x.fee_type,
                        fee_multiplier=x.fee_multiplier,
                    )
                )
                net = contracts_per_trade * (ask_px - x.outcome_yes) - fee
                maker_signals += 1
                maker_all_signal_pnl += net
                if x.has_subsequent_snapshots and x.subsequent_max_bid is not None and x.subsequent_max_bid >= ask_px:
                    maker_confirmed_fills += 1
                    maker_confirmed_pnl += net
                    maker_fees_confirmed += fee

    # --- 3. Real-World Short-TTL Wide-Spread Maker Simulation (matches live cancel/reprice bot!) ---
    # Uses ONLY the traded book's own bid/ask (`shrink_prob_with_traded_book`), posts passively 1c
    # inside wide spreads (>= 6c, strict price priority, $0 maker fee), fills on EITHER real Kalshi
    # trade prints (`volume_fp` increase at `last_price` <= bid_px / >= ask_px) OR opposing quote
    # crosses within 2h TTL, and cancels immediately if book mid moves > 2c against an unfilled quote.
    rw_maker_signals = 0
    rw_maker_fills = 0
    rw_maker_trade_print_fills = 0
    rw_maker_quote_cross_fills = 0
    rw_maker_pnl = 0.0
    rw_maker_pnl_by_cd: dict[tuple[str, str], float] = defaultdict(float)
    rw_min_spread = 0.04
    rw_min_ev = min(safety_margin, 0.025)

    for x, p_post in zip(items, shrunk_probs):
        if x.yes_bid is None or x.yes_ask is None:
            continue
        if (x.yes_ask - x.yes_bid) < rw_min_spread:
            continue
        bid_px = round(min(x.yes_bid + 0.01, x.yes_ask - 0.01), 2)
        ask_px = round(max(x.yes_ask - 0.01, x.yes_bid + 0.01), 2)
        # Match strategy.py overround discipline: passively SELL YES (BUY NO) to harvest
        # physical alpha + structural YES overround; passively BUY YES only on favorites (>=0.45)
        # or under-round events (<0.98) to avoid <40c longshot adverse selection.
        allow_buy = (p_post >= 0.45) or (evt_mid_sums.get(x.event_ticker, 1.0) < 0.98)
        ev_b = (
            net_ev_per_contract(
                model_prob_yes=p_post,
                yes_price=bid_px,
                side="bid",
                contracts=contracts_per_trade,
                is_maker=True,
                fee_type=x.fee_type,
                fee_multiplier=x.fee_multiplier,
            )
            if (allow_buy and 0.05 <= bid_px <= 0.95)
            else -1.0
        )
        ev_a = (
            net_ev_per_contract(
                model_prob_yes=p_post,
                yes_price=ask_px,
                side="ask",
                contracts=contracts_per_trade,
                is_maker=True,
                fee_type=x.fee_type,
                fee_multiplier=x.fee_multiplier,
            )
            if 0.05 <= ask_px <= 0.95
            else -1.0
        )
        if ev_b < rw_min_ev and ev_a < rw_min_ev:
            continue
        side = "bid" if ev_b >= ev_a else "ask"
        px = bid_px if side == "bid" else ask_px
        rw_maker_signals += 1

        prev_vol = x.entry_volume_fp
        fill_kind: str | None = None
        for yb, ya, lp, vol in x.short_ttl_path:
            if vol is not None and prev_vol is not None and vol > prev_vol + 0.5 and lp is not None:
                if side == "bid" and lp <= px:
                    fill_kind = "trade_print"
                    break
                if side == "ask" and lp >= px:
                    fill_kind = "trade_print"
                    break
            if side == "bid" and ya is not None and ya <= px:
                fill_kind = "quote_cross"
                break
            if side == "ask" and yb is not None and yb >= px:
                fill_kind = "quote_cross"
                break
            # Live cancel/reprice guard: cancel unfilled quote if book mid shifts > 2c adversely
            if yb is not None and ya is not None:
                new_mid = 0.5 * (yb + ya)
                if side == "bid" and new_mid < px - 0.02:
                    break
                if side == "ask" and new_mid > px + 0.02:
                    break
            if vol is not None:
                prev_vol = vol

        if fill_kind is not None:
            fee = float(
                compute_fee(
                    contracts_per_trade,
                    px,
                    is_maker=True,
                    fee_type=x.fee_type,
                    fee_multiplier=x.fee_multiplier,
                )
            )
            gross = (
                contracts_per_trade * (x.outcome_yes - px)
                if side == "bid"
                else contracts_per_trade * (px - x.outcome_yes)
            )
            net = gross - fee
            rw_maker_fills += 1
            if fill_kind == "trade_print":
                rw_maker_trade_print_fills += 1
            else:
                rw_maker_quote_cross_fills += 1
            rw_maker_pnl += net
            rw_maker_pnl_by_cd[(x.station_icao, x.target_date_lst)] += net

    # Verdict logic: strictly honest about sample size & CI
    ci_lo, ci_hi = ll_diff_ci
    s_ci_lo, s_ci_hi = shrunk_ll_diff_ci
    if n_city_days < 50:
        verdict = "NOT YET"
        explanation = (
            f"Only {n_city_days} settled city-day(s) ({len(items)} brackets) have aligned "
            f"pre-settlement snapshots + forecasts. Need at least ~{required_city_days} independent "
            "city-days to distinguish a ~3¢ edge from weather variance at 80% power."
        )
    elif ci_hi is not None and ci_hi < 0 and taker_pnl_total > 0:
        verdict = "TENTATIVE YES"
        explanation = (
            f"Standalone model log loss ({ll_model:.4f}) beats market ({ll_mkt:.4f}) with 95% CI "
            f"[{ci_lo:.4f}, {ci_hi:.4f}] and positive net taker PnL (${taker_pnl_total:.2f})."
        )
    elif s_ci_hi is not None and s_ci_hi < 0 and rw_maker_fills >= 20 and rw_maker_pnl > 0:
        verdict = "TENTATIVE YES (MAKER)"
        explanation = (
            f"Real-world traded-book shrunk posterior beats market log loss ({ll_shrunk:.4f} vs {ll_mkt:.4f}, "
            f"95% CI [{s_ci_lo:.4f}, {s_ci_hi:.4f}]) with positive short-TTL maker PnL "
            f"(${rw_maker_pnl:+.2f} across {rw_maker_fills} confirmed fills). Standalone physical model "
            f"log loss is {ll_model:.4f} (diff {ll_model - ll_mkt:+.4f})."
        )
    else:
        verdict = "NO (OR INCONCLUSIVE)"
        explanation = (
            f"Across {n_city_days} city-days, standalone model log loss ({ll_model:.4f}) vs market ({ll_mkt:.4f}) "
            f"has 95% diff CI [{ci_lo}, {ci_hi}], shrunk posterior log loss is {ll_shrunk:.4f} "
            f"(CI [{s_ci_lo}, {s_ci_hi}]), taker PnL ${taker_pnl_total:+.2f}, short-TTL maker PnL ${rw_maker_pnl:+.2f}."
        )

    portfolio_backtests: dict[str, Any] = {}
    if len(items) > 0:
        precomputed = _precompute_portfolio_replay(db_path)
        for label, bankroll_usd, vol_cap in (
            ("demo_scale_134_conservative_50pct_vol", 134.0, 0.50),
            ("demo_scale_134_first_in_queue_100pct_vol", 134.0, 1.00),
            ("scaled_1000_conservative_50pct_vol", 1000.0, 0.50),
            ("scaled_1000_first_in_queue_100pct_vol", 1000.0, 1.00),
        ):
            portfolio_backtests[label] = run_portfolio_backtest(
                db_path,
                initial_bankroll=bankroll_usd,
                volume_capture_frac=vol_cap,
                precomputed=precomputed,
            )

    return {
        "sample_size": {
            "evaluated_brackets": len(items),
            "unique_city_days": n_city_days,
            "recommended_min_city_days": required_city_days,
        },
        "edge_verdict": verdict,
        "verdict_explanation": explanation,
        "calibration": {
            "model_log_loss": round(ll_model, 5),
            "shrunk_posterior_log_loss": round(ll_shrunk, 5),
            "market_log_loss": round(ll_mkt, 5),
            "log_loss_diff_model_minus_market": round(ll_model - ll_mkt, 5),
            "shrunk_log_loss_diff_minus_market": round(ll_shrunk - ll_mkt, 5),
            "log_loss_diff_95pct_ci": list(ll_diff_ci),
            "shrunk_log_loss_diff_95pct_ci": list(shrunk_ll_diff_ci),
            "model_brier": round(brier_model, 5),
            "shrunk_posterior_brier": round(brier_shrunk, 5),
            "market_brier": round(brier_mkt, 5),
            "model_reliability_bins": calibration_bins(model_probs, outcomes),
            "market_reliability_bins": calibration_bins(mkt_probs, outcomes),
        },
        "taker_simulation": {
            "fill_assumption": (
                f"Crosses top-of-book ask/bid up to min({contracts_per_trade}, displayed_size); "
                "pays exact Kalshi quadratic taker fee."
            ),
            "safety_margin_dollars": safety_margin,
            "trades": taker_trades,
            "total_fees_dollars": round(taker_fees_total, 2),
            "net_pnl_dollars": round(taker_pnl_total, 2),
            "city_day_pnl_95pct_ci": list(bootstrap_ci(list(taker_pnl_by_cd.values()))),
        },
        "maker_simulation": {
            "fill_assumption": (
                "Rests passive limit order (1c inside spread if spread >= 2c, else at best quote); "
                "$0 maker fee on quadratic weather series. Confirmed fills require a subsequent "
                "snapshot opposing quote to cross our limit price (no adverse-selection guarantee)."
            ),
            "safety_margin_dollars": safety_margin,
            "signals": maker_signals,
            "confirmed_fills_from_price_path": maker_confirmed_fills,
            "confirmed_net_pnl_dollars": round(maker_confirmed_pnl, 2),
            "confirmed_fees_dollars": round(maker_fees_confirmed, 2),
            "fill_rate_sensitivity_net_pnl": {
                "25pct_fill": round(maker_all_signal_pnl * 0.25, 2),
                "50pct_fill": round(maker_all_signal_pnl * 0.50, 2),
                "100pct_fill_upper_bound": round(maker_all_signal_pnl, 2),
            },
        },
        "real_world_short_ttl_maker_simulation": {
            "fill_assumption": (
                f"Real-world traded-book shrunk posterior; posts passive 1c inside wide spreads (>= {rw_min_spread:.2f}); "
                "$0 maker fee; fills on real Kalshi trade prints (volume increase at limit price) or opposing quote cross "
                "within 2h TTL with live cancel/reprice guard."
            ),
            "min_spread_dollars": rw_min_spread,
            "safety_margin_dollars": rw_min_ev,
            "signals": rw_maker_signals,
            "confirmed_fills_within_2h": rw_maker_fills,
            "trade_print_fills": rw_maker_trade_print_fills,
            "quote_cross_fills": rw_maker_quote_cross_fills,
            "confirmed_net_pnl_dollars": round(rw_maker_pnl, 2),
            "pnl_per_contract_dollars": round(rw_maker_pnl / max(rw_maker_fills * contracts_per_trade, 1), 4),
            "city_day_pnl_95pct_ci": list(bootstrap_ci(list(rw_maker_pnl_by_cd.values()))),
        },
        "chronological_portfolio_backtests": portfolio_backtests,
    }


def _empty_portfolio_summary(initial_bankroll: float, volume_capture_frac: float) -> dict[str, Any]:
    return {
        "initial_bankroll_dollars": round(initial_bankroll, 2),
        "final_equity_dollars": round(initial_bankroll, 2),
        "net_pnl_dollars": 0.0,
        "total_return_pct": 0.0,
        "volume_capture_frac": volume_capture_frac,
        "all_days_daily_return_pct": 0.0,
        "live_cadence_daily_return_pct": 0.0,
        "live_cadence_days": 0,
        "max_drawdown_pct": 0.0,
        "filled_markets": 0,
        "winning_markets": 0,
        "win_rate_pct": 0.0,
        "total_fees_dollars": 0.0,
        "winning_days": 0,
        "active_days": 0,
        "city_day_pnl_95pct_ci": [None, None],
        "daily_breakdown": [],
    }


def _precompute_portfolio_replay(db_path: Path) -> dict[str, Any]:
    """Precompute strictly zero-lookahead event probabilities across all settled snapshots.

    Uses the exact production `load_latest_*`, `build_temp_distribution`, `price_temperature_brackets`,
    `price_rain_probability`, and `shrink_event_probs_with_traded_books` functions. Caching per
    `(event_ticker, 30-min bucket)` evaluates at the EARLIEST snapshot timestamp in each bucket,
    mathematically guaranteeing `fetched_at <= bucket_first_ts <= current_snapshot_ts` (zero lookahead).
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        cal_cache: dict[str, dict[str, CalibrationParams]] = {}
        station_bias_cache: dict[str, dict[tuple[str, str], float]] = {}
        rolling_bias_cache: dict[str, dict[tuple[str, str], dict[str, float]]] = {}

        settled_rows = conn.execute(
            """
            SELECT s.market_ticker, s.series_ticker, s.event_ticker, s.station_icao,
                   s.target_date AS target_date_lst, s.strike_type, s.floor_strike, s.cap_strike,
                   COALESCE(sr.fee_type, 'quadratic') AS fee_type,
                   COALESCE(sr.fee_multiplier, 1.0) AS fee_multiplier,
                   s.result, s.settlement_ts,
                   (SELECT sm.timezone FROM station_mappings sm
                    WHERE sm.icao_station = s.station_icao LIMIT 1) AS timezone
            FROM settlements s
            LEFT JOIN series sr ON sr.ticker = s.series_ticker
            WHERE s.result IN ('yes', 'no')
              AND s.target_date IS NOT NULL
              AND s.station_icao IS NOT NULL
            """
        ).fetchall()
        mkt_meta: dict[str, dict[str, Any]] = {str(r["market_ticker"]): dict(r) for r in settled_rows}
        if not mkt_meta:
            return {"mkt_meta": {}, "sweeps_by_ts": {}, "next_snap_map": {}, "sweeps_per_day": {}, "raw_cache": {}}

        snap_rows = conn.execute(
            """
            SELECT ms.market_ticker, ms.snapshot_ts, ms.yes_bid_dollars, ms.yes_ask_dollars,
                   ms.yes_bid_size_fp, ms.yes_ask_size_fp, ms.volume_fp, ms.close_time
            FROM market_snapshots ms
            JOIN settlements s ON s.market_ticker = ms.market_ticker
            WHERE s.result IN ('yes', 'no')
              AND s.target_date IS NOT NULL
              AND s.station_icao IS NOT NULL
              AND (s.settlement_ts IS NULL OR ms.snapshot_ts < s.settlement_ts)
              AND ms.yes_bid_dollars IS NOT NULL
              AND ms.yes_ask_dollars IS NOT NULL
            ORDER BY ms.snapshot_ts ASC, ms.market_ticker ASC
            """
        ).fetchall()

        snaps_by_ticker: dict[str, list[tuple[str, float, float, float | None, float | None, float | None]]] = defaultdict(list)
        sweeps_by_ts: dict[str, list[tuple[str, float, float, float | None, float | None, float | None]]] = defaultdict(list)
        sweeps_per_day: dict[str, set[str]] = defaultdict(set)

        for r in snap_rows:
            tk = str(r["market_ticker"])
            if tk not in mkt_meta:
                continue
            if r["close_time"] and not mkt_meta[tk].get("close_time"):
                mkt_meta[tk]["close_time"] = str(r["close_time"])
            item = (
                str(r["snapshot_ts"]),
                float(r["yes_bid_dollars"]),
                float(r["yes_ask_dollars"]),
                float(r["yes_bid_size_fp"]) if r["yes_bid_size_fp"] is not None else None,
                float(r["yes_ask_size_fp"]) if r["yes_ask_size_fp"] is not None else None,
                float(r["volume_fp"]) if r["volume_fp"] is not None else None,
            )
            snaps_by_ticker[tk].append(item)
            sweeps_by_ts[item[0]].append((tk, item[1], item[2], item[3], item[4], item[5]))
            sweeps_per_day[item[0][:10]].add(item[0][:13])

        next_snap_map: dict[tuple[str, str], tuple[str, float, float, float | None]] = {}
        for tk, arr in snaps_by_ticker.items():
            for i in range(len(arr) - 1):
                ts_cur = arr[i][0]
                ts_nxt, nb, na, _, _, nv = arr[i + 1]
                next_snap_map[(tk, ts_cur)] = (ts_nxt, nb, na, nv)

        # Group brackets per (event_ticker, station_icao) — critical for KXRAIN where 38 cities share one event_ticker
        event_tickers_map: dict[tuple[str, str], list[str]] = defaultdict(list)
        for tk, meta in mkt_meta.items():
            event_tickers_map[(str(meta["event_ticker"]), str(meta["station_icao"]))].append(tk)

        # Cache raw model probabilities per ((event_ticker, station_icao), 30-min bucket) at earliest ts in bucket
        raw_cache: dict[tuple[tuple[str, str], str], tuple[dict[str, float], bool, bool, int]] = {}
        dsm_cache: dict[tuple[tuple[str, str], str], bool] = {}
        for ts_iso in sorted(sweeps_by_ts.keys()):
            minute_half = "00" if ts_iso[14:16] < "30" else "30"
            bucket = f"{ts_iso[:14]}{minute_half}"
            seen_evts: set[tuple[str, str]] = set()
            for row in sweeps_by_ts[ts_iso]:
                m0 = mkt_meta[row[0]]
                ekey = (str(m0["event_ticker"]), str(m0["station_icao"]))
                if ekey in seen_evts:
                    continue
                seen_evts.add(ekey)
                ck = (ekey, bucket)
                if ck in raw_cache:
                    continue

                st = str(m0["series_ticker"])
                icao = str(m0["station_icao"])
                tdate = str(m0["target_date_lst"])
                tz_name = str(m0.get("timezone") or "America/New_York")
                is_high = st.startswith("KXHIGH")
                is_low = st.startswith("KXLOWT")
                is_rain = st == "KXRAIN"

                ens = load_latest_ensemble_members(
                    conn,
                    station_icao=icao,
                    target_date_lst=tdate,
                    as_of_utc=ts_iso,
                )
                if is_high or is_low:
                    metric = "high" if is_high else "low"
                    members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
                    if not members:
                        raw_cache[ck] = ({}, False, False, 0)
                        continue
                    bias_cutoff = settled_before_date_lst(ts_iso, tdate)
                    if bias_cutoff not in cal_cache:
                        cal_cache[bias_cutoff] = load_empirical_calibrations(
                            conn,
                            before_date_lst=bias_cutoff,
                        )
                    cal_by_metric = cal_cache[bias_cutoff]
                    if bias_cutoff not in station_bias_cache:
                        station_bias_cache[bias_cutoff] = load_station_bias_adjustments(
                            conn,
                            calibrations=cal_by_metric,
                            before_date_lst=bias_cutoff,
                        )
                    if bias_cutoff not in rolling_bias_cache:
                        rolling_bias_cache[bias_cutoff] = load_rolling_model_station_biases(
                            conn,
                            before_date_lst=bias_cutoff,
                        )
                    st_bias = station_bias_cache[bias_cutoff].get((icao, metric), 0.0)
                    model_st_biases = rolling_bias_cache[bias_cutoff].get((icao, metric))
                    nws_temp, _ = load_latest_nws_point_forecast(
                        conn,
                        station_icao=icao,
                        target_date_lst=tdate,
                        metric=metric,
                        as_of_utc=ts_iso,
                        tz_name=tz_name,
                    )
                    mos_g = load_latest_mos_guidance(
                        conn,
                        station_icao=icao,
                        target_date_lst=tdate,
                        metric=metric,
                        as_of_utc=ts_iso,
                        tz_name=tz_name,
                    )
                    obs_max, obs_min, _, obs_exact = load_intraday_observed_extremes_detailed(
                        conn,
                        station_icao=icao,
                        target_date_lst=tdate,
                        tz_name=tz_name,
                        as_of_utc=ts_iso,
                    )
                    obs_dsm_max, obs_dsm_min = load_intraday_dsm_confirmed_flags(
                        conn,
                        station_icao=icao,
                        target_date_lst=tdate,
                        tz_name=tz_name,
                        as_of_utc=ts_iso,
                        obs_max_f=obs_max,
                        obs_min_f=obs_min,
                    )
                    obs_is_dsm = bool(obs_dsm_max if is_high else obs_dsm_min)
                    rem_ext, hrs_to_end = load_remaining_day_nowcast_extreme(
                        conn,
                        station_icao=icao,
                        target_date_lst=tdate,
                        metric=metric,
                        as_of_utc=ts_iso,
                        tz_name=tz_name,
                    )
                    obs_constraint = obs_max if is_high else obs_min
                    hr_pts = ens.get("highres_max_f" if is_high else "highres_min_f") or {}
                    has_hr = bool(hr_pts) or (mos_g.nbs_temp_f is not None)
                    cal = cal_by_metric.get(metric) or CalibrationParams()
                    dist = build_temp_distribution(
                        station_icao=icao,
                        target_date_lst=tdate,
                        metric=metric,
                        raw_members_f=members,
                        calibration=cal,
                        nws_point_f=nws_temp,
                        highres_points_f=hr_pts,
                        mos_guidance=mos_g,
                        model_station_biases=model_st_biases,
                        station_bias_f=st_bias,
                        observed_constraint_f=obs_constraint,
                        obs_is_exact_asos=obs_exact,
                        obs_is_dsm_confirmed=obs_is_dsm,
                        remaining_extreme_f=rem_ext,
                        hours_to_day_end=hrs_to_end,
                    )
                    obs_covers_start = True
                    if is_low and obs_constraint is not None:
                        try:
                            d_start, _ = lst_day_utc_bounds(date.fromisoformat(tdate), tz_name)
                            fo_row = conn.execute(
                                """
                                SELECT MIN(obs_time_utc) FROM nws_observations
                                WHERE station_icao = ? AND obs_time_utc >= ? AND obs_time_utc <= ?
                                """,
                                (icao, d_start.strftime("%Y-%m-%dT%H:%M:%SZ"), ts_iso),
                            ).fetchone()
                            if fo_row and fo_row[0]:
                                fo_dt = datetime.fromisoformat(str(fo_row[0]).replace("Z", "+00:00")).astimezone(timezone.utc)
                                obs_covers_start = (fo_dt - d_start).total_seconds() <= 7500
                            else:
                                obs_covers_start = False
                        except Exception:
                            obs_covers_start = False
                    phys_locked = is_temp_physically_locked(
                        metric=metric,
                        obs_constraint_f=obs_constraint,
                        obs_is_exact=obs_exact,
                        remaining_extreme_f=rem_ext,
                        remaining_sigma_f=dist.remaining_sigma_f,
                        hours_to_day_end=hrs_to_end,
                        obs_covers_day_start=obs_covers_start,
                    )
                    specs = [
                        BracketSpec(
                            ticker=tk,
                            strike_type=mkt_meta[tk]["strike_type"],
                            floor_strike=mkt_meta[tk]["floor_strike"],
                            cap_strike=mkt_meta[tk]["cap_strike"],
                        )
                        for tk in event_tickers_map[ekey]
                        if mkt_meta[tk]["strike_type"]
                    ]
                    probs = price_temperature_brackets(dist, specs)
                    raw_cache[ck] = (probs, has_hr, phys_locked, len(members))
                    dsm_cache[ck] = obs_is_dsm
                elif is_rain:
                    if not ens["precip_in"]:
                        raw_cache[ck] = ({}, False, False, 0)
                        dsm_cache[ck] = False
                        continue
                    rain_g = load_remaining_day_rain_guidance(
                        conn,
                        station_icao=icao,
                        target_date_lst=tdate,
                        as_of_utc=ts_iso,
                        tz_name=tz_name,
                    )
                    p_by_m = ens.get("precip_by_model") or {}
                    ifs_p = p_by_m.get("ecmwf_ifs025")
                    aifs_p = p_by_m.get("ecmwf_aifs025")
                    has_hr = (
                        rain_g.nbs_rem_pop is not None
                        or rain_g.nws_rem_pop_pct is not None
                        or bool(ifs_p)
                    )
                    phys_locked = bool(rain_g.already_rained)
                    cal = CalibrationParams()
                    p_rain = price_rain_probability(
                        member_precips_in=ens["precip_in"],
                        calibration=cal,
                        nws_pop_pct=rain_g.nws_rem_pop_pct,
                        nbs_pop=rain_g.nbs_rem_pop,
                        gfs_pop=rain_g.gfs_rem_pop,
                        already_rained=rain_g.already_rained,
                        ecmwf_ifs_precips_in=ifs_p,
                        ecmwf_aifs_precips_in=aifs_p,
                        is_same_day=rain_g.is_same_day,
                        hours_to_day_end=rain_g.hours_to_day_end,
                        use_logit_blend=True,
                    )
                    probs = {tk: p_rain for tk in event_tickers_map[ekey]}
                    raw_cache[ck] = (probs, has_hr, phys_locked, len(ens["precip_in"]))
                    dsm_cache[ck] = bool(rain_g.already_rained)
                else:
                    raw_cache[ck] = ({}, False, False, 0)
                    dsm_cache[ck] = False
    finally:
        conn.close()

    return {
        "mkt_meta": mkt_meta,
        "sweeps_by_ts": sweeps_by_ts,
        "next_snap_map": next_snap_map,
        "sweeps_per_day": sweeps_per_day,
        "raw_cache": raw_cache,
        "dsm_cache": dsm_cache,
    }


def run_portfolio_backtest(
    db_path: Path,
    *,
    initial_bankroll: float = 1000.0,
    kelly_fraction: float = 0.75,
    max_market_pct: float = 0.22,
    max_region_pct: float = 0.48,
    max_total_pct: float = 0.95,
    volume_capture_frac: float = 0.50,
    max_ttl_hours: float = 2.0,
    maker_safety_margin: float = 0.02,
    max_contracts_per_order: int = 500,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a strictly zero-lookahead chronological multi-sweep Production portfolio backtest.

    Executes the exact production `evaluate_market_opportunity` strategy across all settled
    Production `market_snapshots`, enforcing:
    - Zero lookahead (`fetched_at <= snapshot_ts` for NWS, NWP ensembles, MOS, and ASOS obs)
    - Exact Kalshi fee schedule ($0 maker / quadratic taker)
    - Strict cash locking from fill time until `settlement_ts`
    - Realistic multi-sweep partial-fill accumulation capped per sweep by actual observed
      Production `volume_fp` delta (`volume_capture_frac * dv`) within `max_ttl_hours`
    """
    data = precomputed if precomputed is not None else _precompute_portfolio_replay(db_path)
    mkt_meta: dict[str, dict[str, Any]] = data["mkt_meta"]
    sweeps_by_ts: dict[str, list[tuple[str, float, float, float | None, float | None, float | None]]] = data["sweeps_by_ts"]
    next_snap_map: dict[tuple[str, str], tuple[str, float, float, float | None]] = data["next_snap_map"]
    sweeps_per_day: dict[str, set[str]] = data["sweeps_per_day"]
    raw_cache: dict[tuple[str, str], tuple[dict[str, float], bool, bool, int]] = data["raw_cache"]

    if not mkt_meta or not sweeps_by_ts:
        return _empty_portfolio_summary(initial_bankroll, volume_capture_frac)

    # Portfolio state
    cash = float(initial_bankroll)
    peak_equity = float(initial_bankroll)
    max_dd = 0.0
    total_fees = 0.0

    open_positions: list[dict[str, Any]] = []
    open_exp_by_ticker: dict[str, float] = defaultdict(float)
    open_exp_by_region: dict[str, float] = defaultdict(float)
    prev_mid_by_ticker: dict[str, float] = {}

    pnl_by_market: dict[str, float] = defaultdict(float)
    pnl_by_day: dict[str, float] = defaultdict(float)
    deployed_by_day: dict[str, float] = defaultdict(float)
    fills_by_day: dict[str, int] = defaultdict(int)
    pnl_by_city_day: dict[tuple[str, str], float] = defaultdict(float)
    settled_trade_dates: set[str] = set()

    def _settle_up_to(now_iso: str) -> None:
        nonlocal cash, peak_equity, max_dd
        remaining: list[dict[str, Any]] = []
        for pos in open_positions:
            if pos["settlement_ts"] <= now_iso:
                payout = pos["contracts"] * (1.0 if pos["won"] else 0.0)
                cash += payout
                net = payout - pos["total_cost"]
                open_exp_by_ticker[pos["ticker"]] = max(0.0, open_exp_by_ticker[pos["ticker"]] - pos["total_cost"])
                open_exp_by_region[pos["region"]] = max(0.0, open_exp_by_region[pos["region"]] - pos["total_cost"])
                pnl_by_market[pos["ticker"]] += net
                pnl_by_day[pos["target_date_lst"]] += net
                pnl_by_city_day[(pos["station_icao"], pos["target_date_lst"])] += net
                settled_trade_dates.add(pos["target_date_lst"])
            else:
                remaining.append(pos)
        open_positions[:] = remaining
        cur_eq = cash + sum(p["total_cost"] for p in open_positions)
        if cur_eq > peak_equity:
            peak_equity = cur_eq
        dd = (peak_equity - cur_eq) / peak_equity if peak_equity > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    for ts_iso in sorted(sweeps_by_ts.keys()):
        _settle_up_to(ts_iso)
        ref_dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
        minute_half = "00" if ts_iso[14:16] < "30" else "30"
        bucket = f"{ts_iso[:14]}{minute_half}"
        sweep_rows = sweeps_by_ts[ts_iso]

        by_event: dict[tuple[str, str], list[tuple[str, float, float, float | None, float | None, float | None]]] = defaultdict(list)
        for row in sweep_rows:
            m_row = mkt_meta[row[0]]
            by_event[(str(m_row["event_ticker"]), str(m_row["station_icao"]))].append(row)

        cur_equity = cash + sum(p["total_cost"] for p in open_positions)
        if cur_equity <= 1.0:
            break

        cfg = StrategyConfig(
            _env_file=None,
            kelly_fraction=kelly_fraction,
            maker_safety_margin=maker_safety_margin,
            max_dollars_per_trade=max(1.0, cur_equity * max_market_pct),
            max_region_exposure_dollars=max(1.0, cur_equity * max_region_pct),
            aggressive_longshot_maker=True,
        )
        max_total_exp = max(1.0, cur_equity * max_total_pct)

        candidates: list[tuple[float, Any, dict[str, Any], tuple[str, float, float, float | None, float | None, float | None]]] = []
        for ekey, evt_rows in by_event.items():
            evt = ekey[0]
            raw_probs, has_hr, phys_locked, sample_count = raw_cache.get((ekey, bucket), ({}, False, False, 0))
            if not raw_probs:
                for tk, bid, ask, *_ in evt_rows:
                    prev_mid_by_ticker[tk] = 0.5 * (bid + ask)
                continue

            is_temp_evt = not evt.startswith("KXRAIN")
            entries = [
                (tk, raw_probs[tk], bid, ask, has_hr, phys_locked)
                for tk, bid, ask, *_ in evt_rows
                if tk in raw_probs
            ]
            if not entries:
                continue
            shrunk_probs, e_mid_sum = shrink_event_probs_with_traded_books(
                entries, is_partition=is_temp_evt
            )

            for row in evt_rows:
                tk, bid, ask, bsz, asz, vol = row
                meta = mkt_meta[tk]
                icao = str(meta["station_icao"])
                reg = get_station_region(icao)
                tz_name = str(meta.get("timezone") or "America/New_York")
                p_raw = raw_probs.get(tk)
                p_fair = shrunk_probs.get(tk)
                prev_mid = prev_mid_by_ticker.get(tk)
                prev_mid_by_ticker[tk] = 0.5 * (bid + ask)

                if p_raw is None or p_fair is None:
                    continue

                tot_exp = sum(p["total_cost"] for p in open_positions)
                prop = evaluate_market_opportunity(
                    market_ticker=tk,
                    series_ticker=str(meta["series_ticker"]),
                    event_ticker=evt,
                    station_icao=icao,
                    target_date_lst=str(meta["target_date_lst"]),
                    model_prob_yes=p_fair,
                    yes_bid=bid,
                    yes_ask=ask,
                    close_time_iso=meta.get("close_time"),
                    fee_type=str(meta["fee_type"]),
                    fee_multiplier=float(meta["fee_multiplier"]),
                    bankroll_dollars=cur_equity,
                    current_region_exposure=open_exp_by_region[reg],
                    current_total_exposure=tot_exp,
                    max_open_exposure_dollars=max_total_exp,
                    max_contracts_per_order=max_contracts_per_order,
                    cfg=cfg,
                    has_existing_position_or_order=False,
                    current_market_exposure=open_exp_by_ticker[tk],
                    now=ref_dt,
                    tz_name=tz_name,
                    model_sample_count=sample_count,
                    obs_physically_locked=phys_locked,
                    event_mid_sum=e_mid_sum,
                    raw_model_prob_yes=p_raw,
                    yes_bid_size=bsz,
                    yes_ask_size=asz,
                    prev_mid_price=prev_mid,
                )
                if prop.action != "SKIP" and prop.limit_price is not None and prop.contracts > 0:
                    cost_pc = prop.limit_price if prop.side == "bid" else max(1.0 - prop.limit_price, 0.05)
                    roc = prop.net_ev_per_contract / cost_pc
                    candidates.append((roc, prop, meta, row))

        candidates.sort(key=lambda x: -x[0])
        for _, prop, meta, row in candidates:
            tk, bid, ask, bsz, asz, vol = row
            px = float(prop.limit_price)
            side = str(prop.side)
            cost_pc = px if side == "bid" else (1.0 - px)
            reg = prop.region

            if prop.is_maker:
                nxt = next_snap_map.get((tk, ts_iso))
                if nxt is None:
                    continue
                ts_nxt, nb, na, nv = nxt
                dt_h = (
                    datetime.fromisoformat(ts_nxt.replace("Z", "+00:00")).astimezone(timezone.utc) - ref_dt
                ).total_seconds() / 3600.0
                if dt_h <= 0.0 or dt_h > max_ttl_hours:
                    continue
                dv = (nv - vol) if (nv is not None and vol is not None and nv > vol) else 0.0
                crossed = (na <= px) if side == "bid" else (nb >= px)
                printed_at_px = (dv > 0.0) and (nb - 1e-9 <= px <= na + 1e-9)
                if not (crossed or printed_at_px):
                    continue
                max_liq = int(math.floor(max(dv, 1.0 if crossed else 0.0) * volume_capture_frac))
                if max_liq <= 0:
                    continue
                fill_qty = min(prop.contracts, max_liq)
            else:
                disp_sz = asz if side == "bid" else bsz
                max_liq = int(math.floor(disp_sz)) if disp_sz is not None else 0
                if max_liq <= 0:
                    continue
                fill_qty = min(prop.contracts, max_liq)

            tot_exp = sum(p["total_cost"] for p in open_positions)
            rem_mkt = max(0.0, cfg.max_dollars_per_trade - open_exp_by_ticker[tk])
            rem_reg = max(0.0, cfg.max_region_exposure_dollars - open_exp_by_region[reg])
            rem_tot = max(0.0, max_total_exp - tot_exp)
            avail_cash = min(cash, rem_mkt, rem_reg, rem_tot)
            max_afford = int(math.floor(avail_cash / max(cost_pc, 0.01)))
            fill_qty = min(fill_qty, max_afford)
            if fill_qty <= 0:
                continue

            fee = float(
                compute_fee(
                    fill_qty,
                    px,
                    is_maker=prop.is_maker,
                    fee_type=str(meta["fee_type"]),
                    fee_multiplier=float(meta["fee_multiplier"]),
                )
            )
            total_cost = fill_qty * cost_pc + fee
            if total_cost > cash + 1e-9:
                fill_qty -= 1
                if fill_qty <= 0:
                    continue
                fee = float(
                    compute_fee(
                        fill_qty,
                        px,
                        is_maker=prop.is_maker,
                        fee_type=str(meta["fee_type"]),
                        fee_multiplier=float(meta["fee_multiplier"]),
                    )
                )
                total_cost = fill_qty * cost_pc + fee
                if total_cost > cash + 1e-9:
                    continue

            cash -= total_cost
            total_fees += fee
            open_exp_by_ticker[tk] += total_cost
            open_exp_by_region[reg] += total_cost
            deployed_by_day[str(meta["target_date_lst"])] += total_cost
            fills_by_day[str(meta["target_date_lst"])] += 1

            outcome_yes = 1 if meta["result"] == "yes" else 0
            won = (outcome_yes == 1) if side == "bid" else (outcome_yes == 0)
            settle_ts = str(meta["settlement_ts"] or meta["close_time"] or "9999-12-31T00:00:00Z")
            open_positions.append(
                {
                    "ticker": tk,
                    "station_icao": str(meta["station_icao"]),
                    "region": reg,
                    "target_date_lst": str(meta["target_date_lst"]),
                    "contracts": fill_qty,
                    "total_cost": total_cost,
                    "won": won,
                    "settlement_ts": settle_ts,
                }
            )

    _settle_up_to("9999-12-31T23:59:59Z")

    final_equity = cash
    net_pnl = final_equity - initial_bankroll
    total_ret_pct = (net_pnl / initial_bankroll) * 100.0 if initial_bankroll > 0 else 0.0

    sorted_days = sorted(settled_trade_dates)
    running_eq = float(initial_bankroll)
    daily_breakdown: list[dict[str, Any]] = []
    live_day_factors: list[float] = []
    winning_days = 0

    for d in sorted_days:
        dpnl = pnl_by_day[d]
        d_ret = (dpnl / running_eq) if running_eq > 0 else 0.0
        start_eq = running_eq
        running_eq += dpnl
        n_sweeps = len(sweeps_per_day.get(d, set()))
        if dpnl > 0:
            winning_days += 1
        if n_sweeps >= 12 and start_eq > 0:
            live_day_factors.append(running_eq / start_eq)
        daily_breakdown.append(
            {
                "target_date_lst": d,
                "sweeps_collected": n_sweeps,
                "fills": fills_by_day[d],
                "capital_deployed_dollars": round(deployed_by_day[d], 2),
                "net_pnl_dollars": round(dpnl, 2),
                "daily_return_pct": round(d_ret * 100.0, 2),
                "end_equity_dollars": round(running_eq, 2),
            }
        )

    n_active_days = len(sorted_days)
    all_days_geom = (
        ((final_equity / initial_bankroll) ** (1.0 / n_active_days) - 1.0) * 100.0
        if (n_active_days > 0 and final_equity > 0 and initial_bankroll > 0)
        else 0.0
    )
    if live_day_factors:
        prod = 1.0
        for f in live_day_factors:
            prod *= max(f, 1e-6)
        live_days_geom = ((prod ** (1.0 / len(live_day_factors))) - 1.0) * 100.0
    else:
        live_days_geom = all_days_geom

    filled_markets = len(pnl_by_market)
    winning_markets = sum(1 for v in pnl_by_market.values() if v > 0)
    win_rate = (winning_markets / filled_markets * 100.0) if filled_markets > 0 else 0.0

    return {
        "initial_bankroll_dollars": round(initial_bankroll, 2),
        "final_equity_dollars": round(final_equity, 2),
        "net_pnl_dollars": round(net_pnl, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "volume_capture_frac": volume_capture_frac,
        "all_days_daily_return_pct": round(all_days_geom, 2),
        "live_cadence_daily_return_pct": round(live_days_geom, 2),
        "live_cadence_days": len(live_day_factors),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "filled_markets": filled_markets,
        "winning_markets": winning_markets,
        "win_rate_pct": round(win_rate, 1),
        "total_fees_dollars": round(total_fees, 2),
        "winning_days": winning_days,
        "active_days": n_active_days,
        "city_day_pnl_95pct_ci": list(bootstrap_ci(list(pnl_by_city_day.values()))),
        "daily_breakdown": daily_breakdown,
    }


def run_scaled_portfolio_backtest(
    db_path: Path,
    *,
    initial_bankroll: float = 50000.0,
    profile: ScalingProfile | None = None,
    volume_capture_frac: float = 0.50,
    max_ttl_hours: float = 2.0,
    ladder_levels: int = 2,
    enable_rain: bool = True,
    enable_favorite_buy: bool = True,
    enable_dsm_bonds: bool = True,
    enable_markout_throttle: bool = True,
    precomputed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a zero-lookahead chronological $50k+ scaled portfolio backtest.

    Combines every verified +EV scaling lever on settled Production snapshots:
    1. Remaining-hours calibrated `KXRAIN` maker channel (750k contracts/day pool)
    2. Multi-level passive ladders (`L1` price-improved + `L2` top-of-book join + optional `L3`)
       with strict non-double-counted observed volume allocation (`dv * volume_capture_frac`)
    3. Liquidity-proportional per-rung clip caps (`PortfolioScaleAllocator`) to eliminate
       adverse fill-size skew
    4. High-certainty Temperature Favorite `BUY YES >= 70¢` + DSM physical lock-in bond channels
    5. Live post-fill markout monitoring (`MarkoutMonitor`) with automatic segment throttling
    """
    data = precomputed if precomputed is not None else _precompute_portfolio_replay(db_path)
    mkt_meta: dict[str, dict[str, Any]] = data["mkt_meta"]
    sweeps_by_ts: dict[str, list[tuple[str, float, float, float | None, float | None, float | None]]] = data["sweeps_by_ts"]
    next_snap_map: dict[tuple[str, str], tuple[str, float, float, float | None]] = data["next_snap_map"]
    sweeps_per_day: dict[str, set[str]] = data["sweeps_per_day"]
    raw_cache: dict[tuple[str, str], tuple[dict[str, float], bool, bool, int]] = data["raw_cache"]
    dsm_cache: dict[tuple[str, str], bool] = data.get("dsm_cache", {})

    if not mkt_meta or not sweeps_by_ts:
        base = _empty_portfolio_summary(initial_bankroll, volume_capture_frac)
        base.update(
            {
                "ladder_levels": ladder_levels,
                "total_deployed_dollars": 0.0,
                "avg_daily_deployed_dollars": 0.0,
                "max_daily_deployed_dollars": 0.0,
                "roi_on_deployed_pct": 0.0,
                "by_segment": {},
                "markout_summary": {},
            }
        )
        return base

    if profile is not None:
        prof = profile
    else:
        base_prof = ScalingProfile.for_bankroll(initial_bankroll, ladder_levels=ladder_levels)
        prof = ScalingProfile(
            ladder_levels=base_prof.ladder_levels,
            max_clip_contracts_per_level=base_prof.max_clip_contracts_per_level,
            rain_max_clip_contracts_per_level=base_prof.rain_max_clip_contracts_per_level,
            max_market_pct=base_prof.max_market_pct,
            max_region_pct=base_prof.max_region_pct,
            max_total_pct=base_prof.max_total_pct,
            enable_rain_maker=enable_rain,
            enable_favorite_buy=enable_favorite_buy,
            enable_dsm_bonds=enable_dsm_bonds,
        )
    allocator = PortfolioScaleAllocator(
        equity_dollars=float(initial_bankroll),
        profile=prof,
        hard_max_contracts_per_order=max(500, prof.rain_max_clip_contracts_per_level * 2),
    )
    markout_mon = MarkoutMonitor(profile=prof)

    cash = float(initial_bankroll)
    peak_equity = float(initial_bankroll)
    max_dd = 0.0
    total_fees = 0.0

    open_positions: list[dict[str, Any]] = []
    prev_mid_by_ticker: dict[str, float] = {}

    pnl_by_market: dict[str, float] = defaultdict(float)
    pnl_by_day: dict[str, float] = defaultdict(float)
    deployed_by_day: dict[str, float] = defaultdict(float)
    fills_by_day: dict[str, int] = defaultdict(int)
    pnl_by_city_day: dict[tuple[str, str], float] = defaultdict(float)
    settled_trade_dates: set[str] = set()

    seg_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"fills": 0, "contracts": 0, "deployed": 0.0, "pnl": 0.0, "wins": 0, "markets": set()}
    )

    def _settle_up_to(now_iso: str) -> None:
        nonlocal cash, peak_equity, max_dd
        remaining: list[dict[str, Any]] = []
        settled_tickers: dict[str, int] = {}
        for pos in open_positions:
            if pos["settlement_ts"] <= now_iso:
                payout = pos["contracts"] * (1.0 if pos["won"] else 0.0)
                cash += payout
                net = payout - pos["total_cost"]
                allocator.release(
                    market_ticker=pos["ticker"],
                    station_icao=pos["station_icao"],
                    dollars=pos["total_cost"],
                )
                pnl_by_market[pos["ticker"]] += net
                pnl_by_day[pos["target_date_lst"]] += net
                pnl_by_city_day[(pos["station_icao"], pos["target_date_lst"])] += net
                settled_trade_dates.add(pos["target_date_lst"])
                ss = seg_stats[pos["segment"]]
                ss["pnl"] += net
                if pos["won"]:
                    ss["wins"] += 1
                settled_tickers[pos["ticker"]] = pos["outcome_yes"]
            else:
                remaining.append(pos)
        open_positions[:] = remaining
        for tk_s, y_s in settled_tickers.items():
            markout_mon.record_settlement(market_ticker=tk_s, outcome_yes=y_s)
        cur_eq = cash + sum(p["total_cost"] for p in open_positions)
        allocator.equity_dollars = cur_eq
        if cur_eq > peak_equity:
            peak_equity = cur_eq
        dd = (peak_equity - cur_eq) / peak_equity if peak_equity > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    for ts_iso in sorted(sweeps_by_ts.keys()):
        _settle_up_to(ts_iso)
        ref_dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
        minute_half = "00" if ts_iso[14:16] < "30" else "30"
        bucket = f"{ts_iso[:14]}{minute_half}"
        sweep_rows = sweeps_by_ts[ts_iso]

        by_event: dict[tuple[str, str], list[tuple[str, float, float, float | None, float | None, float | None]]] = defaultdict(list)
        for row in sweep_rows:
            m_row = mkt_meta[row[0]]
            by_event[(str(m_row["event_ticker"]), str(m_row["station_icao"]))].append(row)

        cur_equity = cash + sum(p["total_cost"] for p in open_positions)
        allocator.equity_dollars = cur_equity
        if cur_equity <= 1.0:
            break

        max_mkt_cap = allocator.market_cap_dollars()
        max_reg_cap = allocator.region_cap_dollars()
        max_tot_cap = allocator.total_cap_dollars()

        cfg = StrategyConfig(
            _env_file=None,
            kelly_fraction=0.75,
            maker_safety_margin=0.02,
            max_dollars_per_trade=max_mkt_cap,
            max_region_exposure_dollars=max_reg_cap,
            aggressive_longshot_maker=True,
            trade_rain_markets=enable_rain,
            enable_scaled_channels=True,
            enable_favorite_buy_maker=enable_favorite_buy,
            enable_dsm_bond_channel=enable_dsm_bonds,
            ladder_levels=ladder_levels,
            max_clip_contracts_per_level=prof.max_clip_contracts_per_level,
        )

        # (roc, prop, meta, row, p_fair, p_raw, obs_is_dsm, phys_locked)
        candidates: list[tuple[float, Any, dict[str, Any], tuple[str, float, float, float | None, float | None, float | None], float, float, bool, bool]] = []

        for ekey, evt_rows in by_event.items():
            evt = ekey[0]
            raw_probs, has_hr, phys_locked, sample_count = raw_cache.get((ekey, bucket), ({}, False, False, 0))
            obs_is_dsm = bool(dsm_cache.get((ekey, bucket), False))
            if not raw_probs:
                for tk, bid, ask, *_ in evt_rows:
                    prev_mid_by_ticker[tk] = 0.5 * (bid + ask)
                continue

            is_temp_evt = not evt.startswith("KXRAIN")
            entries = [
                (tk, raw_probs[tk], bid, ask, has_hr, phys_locked)
                for tk, bid, ask, *_ in evt_rows
                if tk in raw_probs
            ]
            if not entries:
                continue
            shrunk_probs, e_mid_sum = shrink_event_probs_with_traded_books(
                entries, is_partition=is_temp_evt
            )

            for row in evt_rows:
                tk, bid, ask, bsz, asz, vol = row
                meta = mkt_meta[tk]
                icao = str(meta["station_icao"])
                reg = get_station_region(icao)
                tz_name = str(meta.get("timezone") or "America/New_York")
                p_raw = raw_probs.get(tk)
                p_fair = shrunk_probs.get(tk)
                prev_mid = prev_mid_by_ticker.get(tk)
                prev_mid_by_ticker[tk] = 0.5 * (bid + ask)

                if p_raw is None or p_fair is None:
                    continue

                prop = evaluate_market_opportunity(
                    market_ticker=tk,
                    series_ticker=str(meta["series_ticker"]),
                    event_ticker=evt,
                    station_icao=icao,
                    target_date_lst=str(meta["target_date_lst"]),
                    model_prob_yes=p_fair,
                    yes_bid=bid,
                    yes_ask=ask,
                    close_time_iso=meta.get("close_time"),
                    fee_type=str(meta["fee_type"]),
                    fee_multiplier=float(meta["fee_multiplier"]),
                    bankroll_dollars=cur_equity,
                    current_region_exposure=allocator.region_exposure.get(reg, 0.0),
                    current_total_exposure=allocator.total_exposure,
                    max_open_exposure_dollars=max_tot_cap,
                    max_contracts_per_order=prof.max_clip_contracts_per_level * max(1, ladder_levels),
                    cfg=cfg,
                    has_existing_position_or_order=False,
                    current_market_exposure=allocator.market_exposure.get(tk, 0.0),
                    now=ref_dt,
                    tz_name=tz_name,
                    model_sample_count=sample_count,
                    obs_physically_locked=phys_locked,
                    event_mid_sum=e_mid_sum,
                    raw_model_prob_yes=p_raw,
                    yes_bid_size=bsz,
                    yes_ask_size=asz,
                    prev_mid_price=prev_mid,
                    obs_is_dsm_confirmed=obs_is_dsm,
                )
                if prop.action != "SKIP" and prop.limit_price is not None and prop.contracts > 0:
                    cost_pc = prop.limit_price if prop.side == "bid" else max(1.0 - prop.limit_price, 0.05)
                    roc = prop.net_ev_per_contract / cost_pc
                    candidates.append((roc, prop, meta, row, p_fair, p_raw, obs_is_dsm, phys_locked))

        candidates.sort(key=lambda x: -x[0])
        for _, prop, meta, row, p_fair, p_raw, obs_is_dsm, phys_locked in candidates:
            tk, bid, ask, bsz, asz, vol = row
            side = str(prop.side)
            reg = prop.region
            series_tk = str(meta["series_ticker"])
            icao = str(meta["station_icao"])
            is_dsm_bond = bool(obs_is_dsm and phys_locked and series_tk != "KXRAIN")
            seg = classify_strategy_segment(
                series_ticker=series_tk,
                side=side,
                limit_price=float(prop.limit_price),
                obs_is_dsm_confirmed=obs_is_dsm,
                obs_physically_locked=phys_locked,
            )

            nxt = next_snap_map.get((tk, ts_iso))
            if prop.is_maker:
                if nxt is None:
                    continue
                ts_nxt, nb, na, nv = nxt
                dt_h = (
                    datetime.fromisoformat(ts_nxt.replace("Z", "+00:00")).astimezone(timezone.utc) - ref_dt
                ).total_seconds() / 3600.0
                if dt_h <= 0.0 or dt_h > max_ttl_hours:
                    continue
                dv = (nv - vol) if (nv is not None and vol is not None and nv > vol) else 0.0
                nxt_mid = 0.5 * (nb + na)
            else:
                nb, na, dv = bid, ask, 0.0
                nxt_mid = 0.5 * (bid + ask)

            if prop.is_maker:
                rungs = build_passive_ladder(
                    proposal=prop,
                    yes_bid=bid,
                    yes_ask=ask,
                    yes_bid_size=bsz,
                    yes_ask_size=asz,
                    fee_type=str(meta["fee_type"]),
                    fee_multiplier=float(meta["fee_multiplier"]),
                    min_net_ev=0.015 if (series_tk == "KXRAIN" or is_dsm_bond) else 0.02,
                    allocator=allocator,
                    profile=prof,
                    markout_monitor=markout_mon if enable_markout_throttle else None,
                    obs_is_dsm_confirmed=obs_is_dsm,
                    obs_physically_locked=phys_locked,
                    max_price_cap=(0.65 if series_tk == "KXRAIN" else (0.30 if side == "ask" and not is_dsm_bond else None)),
                )
            else:
                rungs = []

            # Split observed volume strictly across filled rungs so no two rungs double-count dv
            rem_vol_pool = int(math.floor(max(dv, 0.0) * volume_capture_frac)) if prop.is_maker else 0
            outcome_yes = 1 if meta["result"] == "yes" else 0
            settle_ts = str(meta["settlement_ts"] or meta["close_time"] or "9999-12-31T00:00:00Z")

            if prop.is_maker and rungs:
                for rung in rungs:
                    px = float(rung.limit_price)
                    cost_pc = px if side == "bid" else (1.0 - px)
                    crossed = (na <= px) if side == "bid" else (nb >= px)
                    printed_at_px = (dv > 0.0) and (nb - 1e-9 <= px <= na + 1e-9)
                    if not (crossed or printed_at_px):
                        continue
                    lvl_pool = rem_vol_pool if rem_vol_pool > 0 else (1 if (crossed and rung.level_index == 1) else 0)
                    if lvl_pool <= 0:
                        continue
                    fill_qty = min(rung.contracts, lvl_pool)

                    rem_budget = allocator.remaining_budget_dollars(
                        market_ticker=tk,
                        station_icao=icao,
                        is_dsm_bond=is_dsm_bond,
                    )
                    avail_cash = min(cash, rem_budget)
                    max_afford = int(math.floor(avail_cash / max(cost_pc, 0.01)))
                    fill_qty = min(fill_qty, max_afford)
                    if fill_qty <= 0:
                        continue

                    fee = float(
                        compute_fee(
                            fill_qty,
                            px,
                            is_maker=True,
                            fee_type=str(meta["fee_type"]),
                            fee_multiplier=float(meta["fee_multiplier"]),
                        )
                    )
                    total_cost = fill_qty * cost_pc + fee
                    if total_cost > cash + 1e-9:
                        fill_qty -= 1
                        if fill_qty <= 0:
                            continue
                        fee = float(
                            compute_fee(
                                fill_qty,
                                px,
                                is_maker=True,
                                fee_type=str(meta["fee_type"]),
                                fee_multiplier=float(meta["fee_multiplier"]),
                            )
                        )
                        total_cost = fill_qty * cost_pc + fee
                        if total_cost > cash + 1e-9:
                            continue

                    rem_vol_pool = max(0, rem_vol_pool - fill_qty)
                    cash -= total_cost
                    total_fees += fee
                    allocator.reserve(market_ticker=tk, station_icao=icao, dollars=total_cost)
                    deployed_by_day[str(meta["target_date_lst"])] += total_cost
                    fills_by_day[str(meta["target_date_lst"])] += 1

                    markout_mon.record_fill(
                        market_ticker=tk,
                        segment=seg,
                        side=side,
                        fill_price=px,
                        contracts=float(fill_qty),
                        model_prob=p_fair,
                        fill_ts=ts_iso,
                    )
                    markout_mon.update_mid_markout(market_ticker=tk, new_mid=nxt_mid, horizon="5m")

                    ss = seg_stats[seg]
                    ss["fills"] += 1
                    ss["contracts"] += fill_qty
                    ss["deployed"] += total_cost
                    ss["markets"].add(tk)

                    won = (outcome_yes == 1) if side == "bid" else (outcome_yes == 0)
                    open_positions.append(
                        {
                            "ticker": tk,
                            "station_icao": icao,
                            "region": reg,
                            "target_date_lst": str(meta["target_date_lst"]),
                            "contracts": fill_qty,
                            "total_cost": total_cost,
                            "won": won,
                            "settlement_ts": settle_ts,
                            "segment": seg,
                            "outcome_yes": outcome_yes,
                        }
                    )

    _settle_up_to("9999-12-31T23:59:59Z")

    final_equity = cash
    net_pnl = final_equity - initial_bankroll
    total_ret_pct = (net_pnl / initial_bankroll) * 100.0 if initial_bankroll > 0 else 0.0
    total_deployed = sum(deployed_by_day.values())
    roi_on_dep = (net_pnl / total_deployed) * 100.0 if total_deployed > 0 else 0.0

    sorted_days = sorted(settled_trade_dates)
    running_eq = float(initial_bankroll)
    daily_breakdown: list[dict[str, Any]] = []
    live_day_factors: list[float] = []
    winning_days = 0

    for d in sorted_days:
        dpnl = pnl_by_day[d]
        d_ret = (dpnl / running_eq) if running_eq > 0 else 0.0
        start_eq = running_eq
        running_eq += dpnl
        n_sweeps = len(sweeps_per_day.get(d, set()))
        if dpnl > 0:
            winning_days += 1
        if n_sweeps >= 12 and start_eq > 0:
            live_day_factors.append(running_eq / start_eq)
        daily_breakdown.append(
            {
                "target_date_lst": d,
                "sweeps_collected": n_sweeps,
                "fills": fills_by_day[d],
                "capital_deployed_dollars": round(deployed_by_day[d], 2),
                "net_pnl_dollars": round(dpnl, 2),
                "daily_return_pct": round(d_ret * 100.0, 2),
                "end_equity_dollars": round(running_eq, 2),
            }
        )

    n_active_days = len(sorted_days)
    all_days_geom = (
        ((final_equity / initial_bankroll) ** (1.0 / n_active_days) - 1.0) * 100.0
        if (n_active_days > 0 and final_equity > 0 and initial_bankroll > 0)
        else 0.0
    )
    if live_day_factors:
        prod = 1.0
        for f in live_day_factors:
            prod *= max(f, 1e-6)
        live_days_geom = ((prod ** (1.0 / len(live_day_factors))) - 1.0) * 100.0
    else:
        live_days_geom = all_days_geom

    filled_markets = len(pnl_by_market)
    winning_markets = sum(1 for v in pnl_by_market.values() if v > 0)
    win_rate = (winning_markets / filled_markets * 100.0) if filled_markets > 0 else 0.0
    avg_daily_dep = (total_deployed / n_active_days) if n_active_days > 0 else 0.0
    max_daily_dep = max(deployed_by_day.values()) if deployed_by_day else 0.0

    by_segment_out: dict[str, dict[str, Any]] = {}
    for seg_name, ss in sorted(seg_stats.items()):
        dep = ss["deployed"]
        by_segment_out[seg_name] = {
            "markets": len(ss["markets"]),
            "fills": ss["fills"],
            "contracts": ss["contracts"],
            "deployed_dollars": round(dep, 2),
            "net_pnl_dollars": round(ss["pnl"], 2),
            "roi_pct": round((ss["pnl"] / dep) * 100.0, 2) if dep > 0 else 0.0,
            "fill_win_rate_pct": round((ss["wins"] / ss["fills"]) * 100.0, 1) if ss["fills"] > 0 else 0.0,
        }

    return {
        "initial_bankroll_dollars": round(initial_bankroll, 2),
        "final_equity_dollars": round(final_equity, 2),
        "net_pnl_dollars": round(net_pnl, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "total_deployed_dollars": round(total_deployed, 2),
        "avg_daily_deployed_dollars": round(avg_daily_dep, 2),
        "max_daily_deployed_dollars": round(max_daily_dep, 2),
        "roi_on_deployed_pct": round(roi_on_dep, 2),
        "volume_capture_frac": volume_capture_frac,
        "ladder_levels": ladder_levels,
        "all_days_daily_return_pct": round(all_days_geom, 2),
        "live_cadence_daily_return_pct": round(live_days_geom, 2),
        "live_cadence_days": len(live_day_factors),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "filled_markets": filled_markets,
        "winning_markets": winning_markets,
        "win_rate_pct": round(win_rate, 1),
        "total_fees_dollars": round(total_fees, 2),
        "winning_days": winning_days,
        "active_days": n_active_days,
        "city_day_pnl_95pct_ci": list(bootstrap_ci(list(pnl_by_city_day.values()))),
        "by_segment": by_segment_out,
        "markout_summary": markout_mon.summary_by_segment(),
        "daily_breakdown": daily_breakdown,
    }


def format_scaled_backtest_markdown(
    scaled: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> str:
    """Render $50k+ scaled portfolio backtest report as concise Markdown."""
    lines = [
        "# Scaled $50k+ Portfolio Backtest Report (Zero-Lookahead Production Replay)",
        "",
        f"- **Bankroll:** `${scaled['initial_bankroll_dollars']:,.2f}` -> `${scaled['final_equity_dollars']:,.2f}` (**`${scaled['net_pnl_dollars']:+,.2f}`**, `{scaled['total_return_pct']:+.2f}%`)",
        f"- **Capital Deployed:** `${scaled['total_deployed_dollars']:,.2f}` total (`${scaled['avg_daily_deployed_dollars']:,.2f}`/day avg, `${scaled['max_daily_deployed_dollars']:,.2f}`/day peak)",
        f"- **ROI on Deployed Capital:** **{scaled['roi_on_deployed_pct']:+.2f}%** | **Max Drawdown:** `{scaled['max_drawdown_pct']:.2f}%`",
        f"- **Markets:** `{scaled['winning_markets']}/{scaled['filled_markets']}` won (`{scaled['win_rate_pct']:.1f}%`) | **Active Days:** `{scaled['winning_days']}/{scaled['active_days']}` profitable | **Fees:** `${scaled['total_fees_dollars']:.2f}`",
        f"- **City-Day PnL 95% Bootstrap CI:** `{scaled['city_day_pnl_95pct_ci']}` | **Ladder Levels:** `{scaled['ladder_levels']}` | **Volume Capture:** `{scaled['volume_capture_frac']:.0%}`",
    ]
    if baseline is not None:
        base_dep = sum(d["capital_deployed_dollars"] for d in baseline.get("daily_breakdown", []))
        mult_dep = (scaled["total_deployed_dollars"] / base_dep) if base_dep > 0 else 0.0
        mult_pnl = (
            (scaled["net_pnl_dollars"] / baseline["net_pnl_dollars"])
            if baseline.get("net_pnl_dollars", 0) > 0
            else 0.0
        )
        lines.extend(
            [
                "",
                "## Capacity & PnL Lift vs Baseline Production Strategy (Same Bankroll)",
                f"- Baseline deployed `${base_dep:,.2f}` -> Net PnL `${baseline['net_pnl_dollars']:+,.2f}` (`{baseline['win_rate_pct']:.1f}%` win rate)",
                f"- Scaled deployed `${scaled['total_deployed_dollars']:,.2f}` (**`{mult_dep:.2f}x` capacity**) -> Net PnL `${scaled['net_pnl_dollars']:+,.2f}` (**`{mult_pnl:.2f}x` dollar profit**)",
            ]
        )
    by_seg = scaled.get("by_segment") or {}
    if by_seg:
        lines.extend(["", "## Performance by Strategy Segment"])
        for seg, st in by_seg.items():
            lines.append(
                f"- `{seg}`: {st['markets']} mkts, {st['fills']} fills ({st['contracts']} ct), "
                f"deployed `${st['deployed_dollars']:,.2f}`, PnL **`${st['net_pnl_dollars']:+,.2f}`** "
                f"(`{st['roi_pct']:+.2f}%` ROI, `{st['fill_win_rate_pct']:.1f}%` fill win rate)"
            )
    return "\n".join(lines) + "\n"


def format_backtest_markdown(result: dict[str, Any]) -> str:
    """Render Stage 2 backtest & calibration report as concise Markdown."""
    s = result["sample_size"]
    lines = [
        "# Stage 2 Model Evaluation & Backtest Report",
        "",
        f"**Edge Verdict:** `{result['edge_verdict']}`",
        f"> {result['verdict_explanation']}",
        "",
        "## Sample Size",
        f"- Evaluated settled brackets (with pre-settlement snapshot + prior forecast): **{s['evaluated_brackets']}**",
        f"- Unique city-days: **{s['unique_city_days']}**",
        f"- Recommended minimum independent city-days (80% power for 3¢ edge): **{s['recommended_min_city_days']}**",
    ]
    cal = result.get("calibration")
    if cal:
        lines.extend(
            [
                "",
                "## Calibration & Scoring Rules (Out-of-Sample)",
                f"- Standalone Physical Model Log Loss: **{cal['model_log_loss']:.5f}** vs Market Log Loss: **{cal['market_log_loss']:.5f}** (diff: **{cal['log_loss_diff_model_minus_market']:+.5f}**, 95% CI: `{cal['log_loss_diff_95pct_ci']}`)",
                f"- Real-World Traded-Book Shrunk Posterior Log Loss: **{cal.get('shrunk_posterior_log_loss', cal['model_log_loss']):.5f}** (diff vs Market: **{cal.get('shrunk_log_loss_diff_minus_market', 0.0):+.5f}**, 95% CI: `{cal.get('shrunk_log_loss_diff_95pct_ci')}`)",
                f"- Brier Score — Standalone: **{cal['model_brier']:.5f}** | Shrunk Posterior: **{cal.get('shrunk_posterior_brier', cal['model_brier']):.5f}** | Market: **{cal['market_brier']:.5f}**",
            ]
        )
    tsim = result.get("taker_simulation")
    if tsim:
        lines.extend(
            [
                "",
                "## Simulated PnL — Taker Fills (Net of Exact Kalshi Fees)",
                f"- Assumption: {tsim['fill_assumption']}",
                f"- Trades: **{tsim['trades']}** | Fees: **${tsim['total_fees_dollars']:.2f}** | Net PnL: **${tsim['net_pnl_dollars']:+.2f}** (95% CI: `{tsim['city_day_pnl_95pct_ci']}`)",
            ]
        )
    rwm = result.get("real_world_short_ttl_maker_simulation")
    if rwm:
        lines.extend(
            [
                "",
                "## Simulated PnL — Real-World Short-TTL Wide-Spread Maker ($0 Maker Fee)",
                f"- Assumption: {rwm['fill_assumption']}",
                f"- Signals: **{rwm['signals']}** | Confirmed Fills (<=2h TTL): **{rwm['confirmed_fills_within_2h']}** | Net PnL: **${rwm['confirmed_net_pnl_dollars']:+.2f}** (**${rwm['pnl_per_contract_dollars']:+.4f}/ct**, 95% CI: `{rwm['city_day_pnl_95pct_ci']}`)",
            ]
        )
    msim = result.get("maker_simulation")
    if msim:
        sens = msim["fill_rate_sensitivity_net_pnl"]
        lines.extend(
            [
                "",
                "## Simulated PnL — Unbounded-TTL Maker Fills (Sensitivity Reference)",
                f"- Assumption: {msim['fill_assumption']}",
                f"- Signals: **{msim['signals']}** | Price-Path Confirmed Fills: **{msim['confirmed_fills_from_price_path']}** | Confirmed Net PnL: **${msim['confirmed_net_pnl_dollars']:+.2f}**",
                f"- Fill-Rate Sensitivity (unconditional signals): 25% fill = **${sens['25pct_fill']:+.2f}**, 50% fill = **${sens['50pct_fill']:+.2f}**, 100% upper bound = **${sens['100pct_fill_upper_bound']:+.2f}**",
            ]
        )
    pbt = result.get("chronological_portfolio_backtests")
    if pbt:
        lines.extend(
            [
                "",
                "## Chronological Full-Portfolio Backtests (Real Kalshi Production, Exact Fees, Cash-Locked)",
            ]
        )
        for key, title in (
            ("demo_scale_134_conservative_50pct_vol", "$134 Bankroll — Conservative (50% of real Production trade volume)"),
            ("demo_scale_134_first_in_queue_100pct_vol", "$134 Bankroll — First-in-Queue (100% of real Production trade volume)"),
            ("scaled_1000_conservative_50pct_vol", "$1,000 Bankroll — Conservative (50% of real Production trade volume)"),
            ("scaled_1000_first_in_queue_100pct_vol", "$1,000 Bankroll — First-in-Queue (100% of real Production trade volume)"),
        ):
            b = pbt.get(key)
            if not b:
                continue
            lines.extend(
                [
                    f"### {title}",
                    (
                        f"- Equity: **${b['initial_bankroll_dollars']:,.2f} -> ${b['final_equity_dollars']:,.2f}** "
                        f"(**${b['net_pnl_dollars']:+,.2f}** / **{b['total_return_pct']:+.2f}%** | "
                        f"Fees: **${b['total_fees_dollars']:.2f}**)"
                    ),
                    (
                        f"- Daily Compounded Return: **{b['all_days_daily_return_pct']:+.2f}%/day** (all {b['active_days']} active days) | "
                        f"**{b['live_cadence_daily_return_pct']:+.2f}%/day** (full-cadence live days, n={b.get('live_cadence_days', 0)})"
                    ),
                    (
                        f"- Risk & Consistency: Max Drawdown **{b['max_drawdown_pct']:.2f}%** | "
                        f"Win Rate **{b['win_rate_pct']:.1f}%** ({b['winning_markets']}/{b['filled_markets']} markets) | "
                        f"Winning Days **{b['winning_days']}/{b['active_days']}** | "
                        f"City-Day PnL 95% CI: `{b['city_day_pnl_95pct_ci']}`"
                    ),
                ]
            )
            daily = b.get("daily_breakdown") or []
            if daily:
                day_str = ", ".join(
                    f"{d['target_date_lst'][5:]}: {d['daily_return_pct']:+.2f}% (${d['net_pnl_dollars']:+.2f})"
                    for d in daily
                )
                lines.append(f"- Daily Returns: {day_str}")
    return "\n".join(lines)
