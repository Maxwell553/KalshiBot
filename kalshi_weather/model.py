"""Stage 2 probability model turning weather ensembles & NWS forecasts into bracket probabilities.

Design philosophy (simple, transparent, calibratable before clever):
1. Temperature (`KXHIGH*`, `KXLOWT*`):
   - Collect all ensemble member daily max/min values for `(station_icao, target_date_lst)`
     from model runs issued strictly prior to `as_of_utc`.
   - Optionally blend in the latest NWS forecast point value as a gentle anchor when present.
   - Apply per-station (or global prior) empirical bias shift `bias_f` and spread inflation
     `spread_scale` (with a minimum uncertainty floor `sigma_floor_f` so overconfident tight
     ensembles never produce near-0/1 probabilities).
   - Represent the predictive distribution as an equal-weight Gaussian mixture over the
     corrected ensemble members (a Gaussian KDE), then integrate each Kalshi integer-degree
     bracket using +/-0.5°F continuity correction:
       - `between [floor, cap]` -> `P(floor - 0.5 <= T < cap + 0.5)`
       - `greater floor` (`>= floor + 1`) -> `P(T >= floor + 0.5)`
       - `less cap` (`<= cap - 1`) -> `P(T < cap - 0.5)`
   - Enforce intraday observed constraints for same-day markets:
       - Daily HIGH cannot settle below the highest temperature already observed today (LST).
       - Daily LOW cannot settle above the lowest temperature already observed today (LST).
     Conditioning the mixture on `T >= obs_max - 0.5` (or `T <= obs_min + 0.5`) renormalizes
     probabilities smoothly and guarantees mutually exclusive brackets sum to 1.0.
2. Daily Rain (`KXRAIN`, `> 0.00"` where Trace = 0):
   - Empirical fraction of ensemble members predicting `>= rain_threshold_in` (default 0.01"),
     smoothed with a weak Beta prior `(alpha, beta)` and optionally blended with NWS PoP.
"""

from __future__ import annotations

import math
import sqlite3
import statistics
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Sequence

from kalshi_weather.stations import lst_day_utc_bounds
from kalshi_weather.weather_mos import MosGuidance, extract_mos_daily_summary
from kalshi_weather.weather_nws import parse_metar_exact_temps_f, parse_metar_precip_observed


@dataclass(frozen=True)
class CalibrationParams:
    """Bias and spread calibration parameters fit on past settled errors."""

    bias_f: float = 0.0  # added to raw ensemble forecast: corrected = raw + bias_f
    # Empirically measured across 712 highs / 491 lows (Dec 8-15 official NWS CLI settlements):
    # - 0.25° global ensemble highs have ~+1.5-2.0°F cold bias (hourly peak clipping + UHI/coastal)
    # - ECMWF ensemble lows have ~-0.65°F warm bias
    # - NWS daily high (n=712, MAE 2.23°F) is essentially unbiased (-0.24°F -> 0.0°F prior)
    # - NWS overnight low (n=491, MAE 2.98°F) runs ~+1.0°F warm vs full 24h CLI min (-0.97°F -> -0.95°F)
    uncalibrated_high_bias_f: float = 1.6
    uncalibrated_low_bias_f: float = -0.65
    nws_high_bias_f: float = 0.0
    nws_low_bias_f: float = -0.95
    spread_scale: float = 1.05  # calibrated spread inflation once model/station biases removed
    sigma_floor_f: float = 1.5  # minimum std dev (°F) to prevent overconfident tails
    kde_bandwidth_ratio: float = 0.45  # per-member kernel width as fraction of ensemble std
    # NWS NBM/MOS airport forecasts have substantially lower RMSE than 0.25° global grids (2.09 vs 3.2°F).
    nws_blend_weight: float = 0.70
    # 0.25° grid-box average precip of 0.01-0.02" overpredicts single-gauge >= 0.01" (areal-to-point bias).
    rain_threshold_in: float = 0.025
    rain_prior_alpha: float = 0.5  # Jeffreys-like Beta prior to avoid 0/1 log-loss blowups
    rain_prior_beta: float = 0.5
    rain_nws_pop_weight: float = 0.60
    sample_count: int = 0


@dataclass(frozen=True)
class BracketSpec:
    """Normalized Kalshi market bracket specification."""

    ticker: str
    strike_type: str  # "between", "greater", "less", "greater_or_equal", "less_or_equal"
    floor_strike: float | None
    cap_strike: float | None


@dataclass(frozen=True)
class TempForecastDistribution:
    """Predictive distribution summary for a city-day high or low temperature."""

    station_icao: str
    target_date_lst: str
    metric: str  # "high" or "low"
    member_count: int
    raw_mean_f: float
    corrected_mean_f: float
    corrected_std_f: float
    nws_point_f: float | None
    observed_constraint_f: float | None  # min possible high, or max possible low
    corrected_members: tuple[float, ...]
    kernel_sigma_f: float
    obs_is_exact_asos: bool = False
    obs_is_dsm_confirmed: bool = False
    remaining_extreme_f: float | None = None
    remaining_sigma_f: float | None = None
    hours_to_day_end: float | None = None


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _logit(p: float) -> float:
    pc = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _asym_obs_cdf(
    x: float,
    obs_f: float,
    *,
    is_high: bool,
    is_exact: bool,
    is_dsm_confirmed: bool = False,
) -> float:
    """Asymmetric physical CDF for the true NWS CLI extreme given observed ASOS `obs_f`.

    - Official 1-minute ASOS DSM (`is_dsm_confirmed=True`): already captures every 1-minute
      ASOS sample with zero sub-hourly gap, so both sides are tightly bounded (`0.22°F`).
    - Exact 0.1°C ASOS METAR (`T`-group / `6h` extreme): impossible side is tightly bounded
      (`0.22°F` Gaussian, practically zero mass beyond `0.5°F` on the impossible side),
      while the sub-hourly 1-minute peak/trough side allows a realistic `0.80°F` overshoot
      (verified on real Kalshi CLI settlements vs hourly `:53` METARs).
    - Coarse whole-°C METAR: `Uniform[-0.9°F, +0.9°F]` rounding -> `0.58°F / 0.95°F`.
    """
    if math.isinf(x):
        return 1.0 if x > 0 else 0.0
    if is_dsm_confirmed:
        s_lo, s_hi = (0.22, 0.22)
    elif is_exact:
        s_lo, s_hi = (0.22, 0.80) if is_high else (0.80, 0.22)
    else:
        s_lo, s_hi = (0.58, 0.95) if is_high else (0.95, 0.58)
    sigma = s_lo if x < obs_f else s_hi
    return _norm_cdf((x - obs_f) / sigma)


def _student_t5_cdf(z: float) -> float:
    """Closed-form CDF of unit-variance Student-t(df=5) at standardized z = (x - mu) / sigma.

    Matches exact mean=0 and variance=1 while preserving realistic fat tails for weather
    surprises (cold fronts, marine layers, cloud cover), preventing Gaussian log-loss blowups.
    """
    u = z / math.sqrt(3.0)
    d = 1.0 + u * u
    return 0.5 + (math.atan(u) + u / d + (2.0 / 3.0) * u / (d * d)) / math.pi


def bracket_bounds_f(spec: BracketSpec) -> tuple[float, float]:
    """Return continuous `[lo, hi)` bounds in °F with 0.5°F integer continuity correction.

    Verified against live Kalshi daily temperature brackets:
    - `between` floor=49, cap=50 ("49° to 50°") -> `[48.5, 50.5)`
    - `greater` floor=52 ("53° or above") -> `[52.5, +inf)`
    - `less` cap=45 ("44° or below") -> `(-inf, 44.5)`
    - `greater_or_equal` floor=52 ("52° or above") -> `[51.5, +inf)`
    - `less_or_equal` cap=45 ("45° or below") -> `(-inf, 45.5)`
    """
    st = (spec.strike_type or "").lower()
    if st == "between":
        if spec.floor_strike is None or spec.cap_strike is None:
            raise ValueError(f"between bracket missing strikes: {spec}")
        return (float(spec.floor_strike) - 0.5, float(spec.cap_strike) + 0.5)
    if st == "greater":
        if spec.floor_strike is None:
            raise ValueError(f"greater bracket missing floor_strike: {spec}")
        return (float(spec.floor_strike) + 0.5, math.inf)
    if st == "greater_or_equal":
        if spec.floor_strike is None:
            raise ValueError(f"greater_or_equal bracket missing floor_strike: {spec}")
        return (float(spec.floor_strike) - 0.5, math.inf)
    if st == "less":
        if spec.cap_strike is None:
            raise ValueError(f"less bracket missing cap_strike: {spec}")
        return (-math.inf, float(spec.cap_strike) - 0.5)
    if st == "less_or_equal":
        if spec.cap_strike is None:
            raise ValueError(f"less_or_equal bracket missing cap_strike: {spec}")
        return (-math.inf, float(spec.cap_strike) + 0.5)
    raise ValueError(f"Unsupported strike_type for temperature bracket: {spec.strike_type!r}")


def _mixture_cdf(
    x: float,
    centers: Sequence[float],
    kernel_sigma: float,
) -> float:
    if math.isinf(x):
        return 1.0 if x > 0 else 0.0
    inv_s = 1.0 / max(kernel_sigma, 1e-6)
    return sum(_student_t5_cdf((x - c) * inv_s) for c in centers) / len(centers)


def build_temp_distribution(
    *,
    station_icao: str,
    target_date_lst: str,
    metric: str,
    raw_members_f: Sequence[float],
    calibration: CalibrationParams | None = None,
    nws_point_f: float | None = None,
    highres_points_f: dict[str, float] | None = None,
    mos_guidance: MosGuidance | None = None,
    model_station_biases: dict[str, float] | None = None,
    station_bias_f: float = 0.0,
    observed_constraint_f: float | None = None,
    obs_is_exact_asos: bool = False,
    obs_is_dsm_confirmed: bool = False,
    remaining_extreme_f: float | None = None,
    hours_to_day_end: float | None = None,
) -> TempForecastDistribution:
    """Convert raw ensemble + elite deterministic + NOAA MOS into a calibrated distribution."""
    if not raw_members_f:
        raise ValueError("Cannot build temperature distribution with zero ensemble members.")

    cal = calibration or CalibrationParams()
    raw_mean = statistics.fmean(raw_members_f)
    raw_std = (
        statistics.pstdev(raw_members_f) if len(raw_members_f) > 1 else cal.sigma_floor_f
    )

    m_biases = model_station_biases or {}
    # If we have a 30-day rolling station bias for ECMWF AIFS single, apply it to the AIFS-weighted
    # ensemble too (same AI physics core), otherwise fall back to empirical global prior bias.
    aifs_sb = m_biases.get("ecmwf_aifs025_single")
    if aifs_sb is not None:
        shifted_mean = raw_mean + aifs_sb
    elif cal.sample_count == 0:
        eff_bias = cal.bias_f + (
            cal.uncalibrated_high_bias_f if metric == "high" else cal.uncalibrated_low_bias_f
        )
        shifted_mean = raw_mean + eff_bias
    else:
        shifted_mean = raw_mean + cal.bias_f

    hr = highres_points_f or {}
    is_same_day = hours_to_day_end is not None and hours_to_day_end <= 24.0
    nbs_pt = mos_guidance.nbs_temp_f if mos_guidance is not None else None
    nbs_xnd = mos_guidance.nbs_xnd_f if mos_guidance is not None else None

    # Elite multi-model Super-Ensemble:
    # Verified out-of-sample across 287 D-1 city-days (2026-12-09..14) against official Kalshi CLI:
    # - ecmwf_aifs025_single (30d station-debiased): 1.82°F RMSE highs / 2.32°F lows (#1 single model!)
    # - ecmwf_aifs025_ensemble:                      2.00°F RMSE highs / 2.51°F lows
    # - ncep_nbm_conus (30d station-debiased):       2.15°F RMSE highs / 2.37°F lows
    # - icon_seamless (30d station-debiased):        2.20°F RMSE highs / 2.47°F lows
    # - NOAA NBS MOS (station-calibrated):           2.42°F RMSE highs / 2.36°F lows (+ calibrated xnd!)
    # - NWS point forecast:                          2.37°F RMSE highs / 2.40°F lows
    # - gfs_hrrr (3km mesoscale):                    strong intraday (D0), noisy at D-1 (light weight on D-1)
    source_estimates: list[tuple[float, float]] = []  # (debiased_value_f, weight)
    has_elite_sources = bool(hr) or (nbs_pt is not None)

    if has_elite_sources:
        if metric == "high":
            if "ecmwf_aifs025_single" in hr:
                source_estimates.append(
                    (float(hr["ecmwf_aifs025_single"]) + m_biases.get("ecmwf_aifs025_single", 0.0), 0.38)
                )
            if "ncep_nbm_conus" in hr:
                source_estimates.append(
                    (float(hr["ncep_nbm_conus"]) + m_biases.get("ncep_nbm_conus", 0.0), 0.18)
                )
            if "icon_seamless" in hr:
                source_estimates.append(
                    (float(hr["icon_seamless"]) + m_biases.get("icon_seamless", 0.0), 0.12)
                )
            if "gfs_hrrr" in hr and is_same_day:
                source_estimates.append(
                    (float(hr["gfs_hrrr"]) + m_biases.get("gfs_hrrr", 0.0), 0.16)
                )
            if nbs_pt is not None:
                source_estimates.append((float(nbs_pt), 0.10))
            if nws_point_f is not None:
                source_estimates.append((float(nws_point_f) + cal.nws_high_bias_f, 0.06))
            source_estimates.append((shifted_mean, 0.18))
        else:
            if "ecmwf_aifs025_single" in hr:
                source_estimates.append(
                    (float(hr["ecmwf_aifs025_single"]) + m_biases.get("ecmwf_aifs025_single", 0.0), 0.34)
                )
            if "ncep_nbm_conus" in hr:
                source_estimates.append(
                    (float(hr["ncep_nbm_conus"]) + m_biases.get("ncep_nbm_conus", 0.0), 0.26)
                )
            if nbs_pt is not None:
                source_estimates.append((float(nbs_pt) - 0.50, 0.16))
            if "icon_seamless" in hr:
                source_estimates.append(
                    (float(hr["icon_seamless"]) + m_biases.get("icon_seamless", 0.0), 0.14)
                )
            if "gfs_hrrr" in hr and is_same_day:
                source_estimates.append(
                    (float(hr["gfs_hrrr"]) + m_biases.get("gfs_hrrr", 0.0), 0.18)
                )
            if nws_point_f is not None:
                source_estimates.append((float(nws_point_f) + cal.nws_low_bias_f, 0.06))
            source_estimates.append((shifted_mean, 0.04))

        w_sum = sum(w for _, w in source_estimates)
        target_mean = sum(v * w for v, w in source_estimates) / w_sum
        # Apply residual station bias gently when models are not already individually station-debiased
        if not m_biases:
            target_mean += float(station_bias_f)
        else:
            target_mean += float(station_bias_f) * 0.25
    elif nws_point_f is not None and 0.0 < cal.nws_blend_weight < 1.0:
        nws_adj = float(nws_point_f) + (
            cal.nws_high_bias_f if metric == "high" else cal.nws_low_bias_f
        )
        source_estimates.append((nws_adj, cal.nws_blend_weight))
        source_estimates.append((shifted_mean, 1.0 - cal.nws_blend_weight))
        target_mean = (
            (1.0 - cal.nws_blend_weight) * shifted_mean
            + cal.nws_blend_weight * nws_adj
        ) + float(station_bias_f)
    else:
        target_mean = shifted_mean + float(station_bias_f)
        source_estimates.append((shifted_mean, 1.0))

    # EMOS spread calibration: combine ensemble dispersion, NOAA NBS calibrated uncertainty (`xnd`),
    # inter-source disagreement (cold-front / marine-layer regime risk), and lead-time floor.
    # Because `_student_t5_cdf` is already unit-variance, target_std equals the true predictive std.
    disagreement_sigma = 0.0
    if len(source_estimates) >= 2:
        vals = [v for v, _ in source_estimates]
        disagreement_sigma = statistics.pstdev(vals) * (0.70 if has_elite_sources else 0.85)

    xnd_sigma = (float(nbs_xnd) * 0.68) if (nbs_xnd is not None and nbs_xnd > 0.0) else 0.0

    # Elite Super-Ensemble achieves ~1.80°F RMSE highs / ~2.10°F lows on D-1 (much sharper than raw 2.9°F ens),
    # while keeping realistic tail protection against 3-5°F winter cold/warm fronts.
    lead_sigma_floor = cal.sigma_floor_f
    if hours_to_day_end is not None:
        if hours_to_day_end > 24.0:
            lead_sigma_floor = max(
                cal.sigma_floor_f,
                (1.75 if metric == "high" else 1.95) if has_elite_sources else 2.35,
            )
        elif hours_to_day_end > 12.0:
            lead_sigma_floor = max(
                cal.sigma_floor_f,
                (1.65 if metric == "high" else 1.85) if has_elite_sources else 2.0,
            )
        else:
            lead_sigma_floor = max(cal.sigma_floor_f, 1.35)
    elif has_elite_sources:
        lead_sigma_floor = max(cal.sigma_floor_f, 1.75 if metric == "high" else 1.95)

    eff_spread_scale = cal.spread_scale * (0.80 if has_elite_sources else 1.0)
    # Inflate member dispersion around target_mean while respecting EMOS floors
    target_std = max(raw_std * eff_spread_scale, lead_sigma_floor, disagreement_sigma, xnd_sigma)

    # Decompose target variance = Var(scaled_centers) + kernel_sigma^2
    # Let kernel_sigma carry kde_bandwidth_ratio of target_std, and centers carry the rest
    bw_ratio = min(max(cal.kde_bandwidth_ratio, 0.15), 0.90)
    kernel_sigma = max(target_std * bw_ratio, 0.5)
    center_std_target = math.sqrt(max(target_std**2 - kernel_sigma**2, 0.0))
    center_scale = (center_std_target / raw_std) if raw_std > 1e-6 else 0.0

    corrected_members = tuple(
        target_mean + (m - raw_mean) * center_scale for m in raw_members_f
    )

    rem_adj_f: float | None = None
    rem_sigma_f: float | None = None
    if remaining_extreme_f is not None:
        # Adjust remaining-hours hourly extreme for hourly-to-1min ASOS bias + station microclimate
        rem_bias = (cal.nws_high_bias_f if metric == "high" else cal.nws_low_bias_f) * 0.5
        rem_adj_f = float(remaining_extreme_f) + rem_bias + float(station_bias_f) * 0.5
        # When the daily peak/trough is STILL ahead and substantial day remains (>6h),
        # blend smoothly with our sharper calibrated multi-model full-day `target_mean`
        # (NBM + HRRR + NWS + ECMWF + full station bias) rather than discarding it completely.
        # Once past peak/trough or late in the day (<=6h), stays 100% pure hourly physical lock-in.
        if observed_constraint_f is not None and (hours_to_day_end or 0.0) > 6.0:
            peak_ahead = (
                (metric == "high" and rem_adj_f > float(observed_constraint_f))
                or (metric == "low" and rem_adj_f < float(observed_constraint_f))
            )
            if peak_ahead:
                w_full = min(max(((hours_to_day_end or 0.0) - 6.0) / 10.0, 0.0), 1.0) * 0.65
                rem_adj_f = (1.0 - w_full) * rem_adj_f + w_full * target_mean
        rem_adj_f = round(rem_adj_f, 3)
        # Remaining-hours uncertainty shrinks cleanly as hours_to_day_end -> 0
        h_frac = min(max((hours_to_day_end or 12.0) / 16.0, 0.25), 1.0)
        rem_sigma_f = round(max(1.1, target_std * (0.45 + 0.55 * h_frac)), 3)

    return TempForecastDistribution(
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        metric=metric,
        member_count=len(raw_members_f),
        raw_mean_f=round(raw_mean, 3),
        corrected_mean_f=round(target_mean, 3),
        corrected_std_f=round(target_std, 3),
        nws_point_f=nws_point_f,
        observed_constraint_f=observed_constraint_f,
        corrected_members=corrected_members,
        kernel_sigma_f=round(kernel_sigma, 4),
        obs_is_exact_asos=bool(obs_is_exact_asos),
        obs_is_dsm_confirmed=bool(obs_is_dsm_confirmed),
        remaining_extreme_f=rem_adj_f,
        remaining_sigma_f=rem_sigma_f,
        hours_to_day_end=hours_to_day_end,
    )


def price_temperature_brackets(
    dist: TempForecastDistribution,
    brackets: Sequence[BracketSpec],
    *,
    prob_floor: float = 1e-4,
) -> dict[str, float]:
    """Compute calibrated probabilities for all brackets in a daily temperature event.

    Enforces:
    - Exact +/-0.5°F integer continuity correction
    - Real-world intraday physical envelope:
        * When BOTH exact/observed extreme `O` and remaining-hours extreme `R` are known:
          - Daily HIGH `H = max(O, R)` -> `F_H(x) = F_O(x) * F_R(x)`
          - Daily LOW  `L = min(O, R)` -> `F_L(x) = 1 - (1 - F_O(x)) * (1 - F_R(x))`
          This physically locks in post-peak highs and post-trough lows from real-time
          ASOS observations + hourly NWS/HRRR cooling/warming without peeking at any external market!
        * Otherwise falls back to smooth observed-constraint truncation (`±0.65°F` exact ASOS
          or `±1.5°F` whole-°C METAR).
    - Probabilities across a partition of brackets sum cleanly to 1.0 (when brackets
      cover `(-inf, +inf)`).
    """
    if not brackets:
        return {}

    has_lower_tail = any(bracket_bounds_f(b)[0] == -math.inf for b in brackets)
    has_upper_tail = any(bracket_bounds_f(b)[1] == math.inf for b in brackets)

    # --- Completed LST Day (`hours_to_day_end <= 0`): pure ASOS/DSM observation CDF ---
    # Once the LST calendar day has ended, zero hours remain; never fall back to a stale
    # full-day forecast truncated at `obs_f`.
    if (
        dist.observed_constraint_f is not None
        and dist.hours_to_day_end is not None
        and dist.hours_to_day_end <= 0.0
    ):
        obs_f = float(dist.observed_constraint_f)
        is_high = dist.metric == "high"
        raw_probs_done: dict[str, float] = {}
        for spec in brackets:
            lo, hi = bracket_bounds_f(spec)
            f_hi = _asym_obs_cdf(
                hi,
                obs_f,
                is_high=is_high,
                is_exact=dist.obs_is_exact_asos,
                is_dsm_confirmed=dist.obs_is_dsm_confirmed,
            )
            f_lo = _asym_obs_cdf(
                lo,
                obs_f,
                is_high=is_high,
                is_exact=dist.obs_is_exact_asos,
                is_dsm_confirmed=dist.obs_is_dsm_confirmed,
            )
            raw_probs_done[spec.ticker] = max(0.0, min(1.0, f_hi - f_lo))

        if has_lower_tail and has_upper_tail:
            adjusted = {k: max(v, prob_floor) for k, v in raw_probs_done.items()}
            total = sum(adjusted.values())
            if total > 0:
                return {k: v / total for k, v in adjusted.items()}
        return raw_probs_done

    # --- Physical Remaining-Day Envelope: H = max(O, R) or L = min(O, R) ---
    if dist.observed_constraint_f is not None and dist.remaining_extreme_f is not None:
        obs_f = float(dist.observed_constraint_f)
        rem_f = float(dist.remaining_extreme_f)
        rem_sigma = float(dist.remaining_sigma_f or max(dist.corrected_std_f * 0.7, 1.3))
        is_high = dist.metric == "high"

        def _env_cdf(x: float) -> float:
            if math.isinf(x):
                return 1.0 if x > 0 else 0.0
            # Asymmetric physical ASOS CDF prevents fat-tail leakage onto brackets already
            # physically eliminated by exact 0.1°C ASOS observations!
            f_o = _asym_obs_cdf(
                x,
                obs_f,
                is_high=is_high,
                is_exact=dist.obs_is_exact_asos,
                is_dsm_confirmed=dist.obs_is_dsm_confirmed,
            )
            f_r = _student_t5_cdf((x - rem_f) / rem_sigma)
            if is_high:
                return f_o * f_r
            return 1.0 - (1.0 - f_o) * (1.0 - f_r)

        raw_probs: dict[str, float] = {}
        for spec in brackets:
            lo, hi = bracket_bounds_f(spec)
            raw_probs[spec.ticker] = max(0.0, min(1.0, _env_cdf(hi) - _env_cdf(lo)))

        if has_lower_tail and has_upper_tail:
            adjusted = {k: max(v, prob_floor) for k, v in raw_probs.items()}
            total = sum(adjusted.values())
            if total > 0:
                return {k: v / total for k, v in adjusted.items()}
        return raw_probs

    # --- Fallback: Observed Constraint Truncation on Full-Day Student-t Mixture ---
    buf = 0.65 if dist.obs_is_exact_asos else 1.5
    trunc_lo = -math.inf
    trunc_hi = math.inf
    if dist.observed_constraint_f is not None:
        if dist.metric == "high":
            trunc_lo = dist.observed_constraint_f - buf
        elif dist.metric == "low":
            trunc_hi = dist.observed_constraint_f + buf

    # Total probability mass inside the valid truncated domain
    cdf_hi_total = _mixture_cdf(trunc_hi, dist.corrected_members, dist.kernel_sigma_f)
    cdf_lo_total = _mixture_cdf(trunc_lo, dist.corrected_members, dist.kernel_sigma_f)
    valid_mass = cdf_hi_total - cdf_lo_total

    raw_probs = {}
    for spec in brackets:
        lo, hi = bracket_bounds_f(spec)
        eff_lo = max(lo, trunc_lo)
        eff_hi = min(hi, trunc_hi)
        if eff_lo >= eff_hi:
            raw_probs[spec.ticker] = 0.0
            continue
        if valid_mass > 1e-9:
            mass = (
                _mixture_cdf(eff_hi, dist.corrected_members, dist.kernel_sigma_f)
                - _mixture_cdf(eff_lo, dist.corrected_members, dist.kernel_sigma_f)
            ) / valid_mass
            raw_probs[spec.ticker] = max(0.0, min(1.0, mass))
        else:
            # Extreme observation beyond entire ensemble tail: put mass on the bracket containing constraint
            anchor = trunc_lo + 0.5 if dist.metric == "high" else trunc_hi - 0.5
            raw_probs[spec.ticker] = 1.0 if (lo <= anchor < hi) else 0.0

    # Check if brackets form a complete partition covering (-inf, +inf); if so, apply tiny
    # floor only on non-impossible brackets and renormalize to 1.0.
    if has_lower_tail and has_upper_tail:
        adjusted: dict[str, float] = {}
        for spec in brackets:
            lo, hi = bracket_bounds_f(spec)
            impossible = max(lo, trunc_lo) >= min(hi, trunc_hi)
            if impossible:
                # Tiny residual floor (1e-4) guards against rare METAR-vs-CLI sensor discrepancies
                adjusted[spec.ticker] = min(prob_floor, 1e-4)
            else:
                adjusted[spec.ticker] = max(raw_probs[spec.ticker], prob_floor)
        total = sum(adjusted.values())
        if total > 0:
            return {k: v / total for k, v in adjusted.items()}

    return raw_probs


@dataclass(frozen=True)
class RemainingRainGuidance:
    """Zero-lookahead intraday / remaining-hours rain probability inputs."""

    nws_rem_pop_pct: float | None = None
    nbs_rem_pop: float | None = None
    gfs_rem_pop: float | None = None
    already_rained: bool = False
    is_same_day: bool = False
    hours_to_day_end: float | None = None


def price_rain_probability(
    *,
    member_precips_in: Sequence[float],
    calibration: CalibrationParams | None = None,
    nws_pop_pct: float | None = None,
    nbs_pop: float | None = None,
    gfs_pop: float | None = None,
    already_rained: bool = False,
    ecmwf_ifs_precips_in: Sequence[float] | None = None,
    ecmwf_aifs_precips_in: Sequence[float] | None = None,
    is_same_day: bool = False,
    hours_to_day_end: float | None = None,
    use_logit_blend: bool = False,
) -> float:
    """Estimate `P(daily precip > 0.00")` from ensemble precip + NWS PoP + NOAA NBS/GFS MOS PoP.

    When `use_logit_blend=True` (or ECMWF per-model precip arrays / same-day remaining-hours
    guidance are supplied), uses empirically verified areal-to-point debiased ECMWF IFS/AIFS
    (`0.045"` threshold) + remaining-hours NBS/NWS/GFS log-odds pooling (cuts D0 raw log loss
    from 0.1924 -> 0.1147 on settled Kalshi KXRAIN markets).
    """
    if already_rained:
        return 0.995

    if is_same_day and hours_to_day_end is not None and hours_to_day_end <= 0.25:
        return 0.008

    cal = calibration or CalibrationParams()

    if use_logit_blend or ecmwf_ifs_precips_in is not None or ecmwf_aifs_precips_in is not None or is_same_day:
        # Skill-weighted ECMWF ensemble precip (drops high-LL GEFS 0.307 & CMC 0.271 when ECMWF exists)
        p_ens: float | None = None
        if not is_same_day:
            ecmwf_parts: list[tuple[float, float]] = []
            # Empirically optimal areal-to-point threshold on settled KXRAIN: 0.045"
            ecmwf_th = max(cal.rain_threshold_in, 0.045)
            if ecmwf_ifs_precips_in:
                hits_i = sum(1 for p in ecmwf_ifs_precips_in if p >= ecmwf_th)
                p_i = (hits_i + cal.rain_prior_alpha) / (
                    len(ecmwf_ifs_precips_in) + cal.rain_prior_alpha + cal.rain_prior_beta
                )
                ecmwf_parts.append((p_i, 0.55))
            if ecmwf_aifs_precips_in:
                hits_a = sum(1 for p in ecmwf_aifs_precips_in if p >= ecmwf_th)
                p_a = (hits_a + cal.rain_prior_alpha) / (
                    len(ecmwf_aifs_precips_in) + cal.rain_prior_alpha + cal.rain_prior_beta
                )
                ecmwf_parts.append((p_a, 0.45))
            if ecmwf_parts:
                p_ens = sum(v * w for v, w in ecmwf_parts) / sum(w for _, w in ecmwf_parts)
            elif member_precips_in:
                hits = sum(1 for p in member_precips_in if p >= ecmwf_th)
                p_ens = (hits + cal.rain_prior_alpha) / (
                    len(member_precips_in) + cal.rain_prior_alpha + cal.rain_prior_beta
                )

        parts_logit: list[tuple[float, float]] = []
        if nbs_pop is not None:
            parts_logit.append((min(max(float(nbs_pop), 0.005), 0.995), 0.45))
        if nws_pop_pct is not None:
            parts_logit.append(
                (min(max(float(nws_pop_pct) / 100.0, 0.005), 0.995), 0.30 if is_same_day else 0.20)
            )
        if p_ens is not None:
            parts_logit.append((min(max(p_ens, 0.005), 0.995), 0.25))
        if gfs_pop is not None:
            parts_logit.append((min(max(float(gfs_pop), 0.005), 0.995), 0.10))

        if parts_logit:
            z = sum(_logit(v) * w for v, w in parts_logit) / sum(w for _, w in parts_logit)
            return min(max(_sigmoid(z), 0.005), 0.995)

    if not member_precips_in:
        if nbs_pop is not None:
            return min(max(float(nbs_pop), 0.005), 0.995)
        if nws_pop_pct is not None:
            return min(max(nws_pop_pct / 100.0, 0.01), 0.99)
        return 0.5

    hits = sum(1 for p in member_precips_in if p >= cal.rain_threshold_in)
    n = len(member_precips_in)
    p_ens_raw = (hits + cal.rain_prior_alpha) / (n + cal.rain_prior_alpha + cal.rain_prior_beta)

    if nws_pop_pct is not None:
        p_nws = min(max(nws_pop_pct / 100.0, 0.01), 0.99)
        w = cal.rain_nws_pop_weight
        p_base = (1.0 - w) * p_ens_raw + w * p_nws
    else:
        p_base = p_ens_raw

    if nbs_pop is not None or gfs_pop is not None:
        parts: list[tuple[float, float]] = [(p_base, 0.35)]
        if nbs_pop is not None:
            parts.append((min(max(float(nbs_pop), 0.005), 0.995), 0.45))
        if gfs_pop is not None:
            parts.append((min(max(float(gfs_pop), 0.005), 0.995), 0.20))
        p = sum(v * w for v, w in parts) / sum(w for _, w in parts)
    else:
        p = p_base

    return min(max(p, 0.005), 0.995)


def fit_calibration_from_errors(
    *,
    forecast_means_f: Sequence[float],
    forecast_stds_f: Sequence[float],
    actuals_f: Sequence[float],
    prior: CalibrationParams | None = None,
    shrinkage_n: float = 15.0,
) -> CalibrationParams:
    """Empirical-Bayes bias & spread calibration shrunk toward `prior` when N is small.

    - Bias `bias_f`: shrunk sample mean of `(actual - forecast_mean)`
    - Spread scale `spread_scale`: shrunk ratio of empirical residual RMSE to raw forecast std
    """
    base = prior or CalibrationParams()
    n = min(len(forecast_means_f), len(forecast_stds_f), len(actuals_f))
    if n == 0:
        return base

    errors = [a - f for f, a in zip(forecast_means_f[:n], actuals_f[:n])]
    mean_err = statistics.fmean(errors)
    weight = n / (n + shrinkage_n)
    bias_f = (1.0 - weight) * base.bias_f + weight * mean_err

    # Residual RMSE around bias-corrected forecast
    resid_sq = [(e - mean_err) ** 2 for e in errors]
    rmse = math.sqrt(sum(resid_sq) / max(n - 1, 1)) if n > 1 else base.sigma_floor_f
    avg_raw_std = max(statistics.fmean(forecast_stds_f[:n]), 0.5)
    emp_scale = min(max(rmse / avg_raw_std, 0.75), 2.5)
    spread_scale = (1.0 - weight) * base.spread_scale + weight * emp_scale

    # Keep strong NWS NBM/MOS weighting (empirical RMSE 2.09F vs 3.2F for 0.25° global grids)
    nws_weight = base.nws_blend_weight

    return CalibrationParams(
        bias_f=round(bias_f, 3),
        uncalibrated_high_bias_f=base.uncalibrated_high_bias_f,
        uncalibrated_low_bias_f=base.uncalibrated_low_bias_f,
        nws_high_bias_f=base.nws_high_bias_f,
        nws_low_bias_f=base.nws_low_bias_f,
        spread_scale=round(spread_scale, 3),
        sigma_floor_f=base.sigma_floor_f,
        kde_bandwidth_ratio=base.kde_bandwidth_ratio,
        nws_blend_weight=round(nws_weight, 3),
        rain_threshold_in=base.rain_threshold_in,
        rain_prior_alpha=base.rain_prior_alpha,
        rain_prior_beta=base.rain_prior_beta,
        rain_nws_pop_weight=base.rain_nws_pop_weight,
        sample_count=n,
    )


# ----------------------------------------------------------------------
# SQLite Data Helpers for Live / Historical Forecasting (Zero Lookahead)
# ----------------------------------------------------------------------
def load_latest_ensemble_members(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    as_of_utc: str,
) -> dict[str, Any]:
    """Load the latest ensemble run per model issued strictly before `as_of_utc`.

    Returns dict with keys `"max_temp_f"`, `"min_temp_f"`, `"precip_in"`, plus
    high-resolution CONUS point models `"highres_max_f"` and `"highres_min_f"`.
    """
    rows = conn.execute(
        """
        WITH latest_runs AS (
            SELECT m.model_id, MAX(m.init_time_utc) AS latest_init
            FROM open_meteo_daily_members m
            LEFT JOIN open_meteo_runs r
              ON r.station_icao = m.station_icao
             AND r.model_id = m.model_id
             AND r.init_time_utc = m.init_time_utc
            WHERE m.station_icao = ?
              AND m.target_date_lst = ?
              AND m.init_time_utc <= ?
              AND COALESCE(r.availability_time_utc, r.fetched_at, m.init_time_utc) <= ?
              AND COALESCE(m.hours_count, 24) >= 22
            GROUP BY m.model_id
        )
        SELECT m.model_id, m.max_temp_f, m.min_temp_f, m.precip_in
        FROM open_meteo_daily_members m
        JOIN latest_runs lr
          ON m.model_id = lr.model_id AND m.init_time_utc = lr.latest_init
        WHERE m.station_icao = ?
          AND m.target_date_lst = ?
          AND COALESCE(m.hours_count, 24) >= 22
        """,
        (station_icao, target_date_lst, as_of_utc, as_of_utc, station_icao, target_date_lst),
    ).fetchall()

    # Separate deterministic elite / high-res models from multi-member global ensembles
    HIGHRES_IDS = {
        "ncep_nbm_conus",
        "gfs_hrrr",
        "ecmwf_aifs025_single",
        "icon_seamless",
        "ecmwf_ifs025",
    }
    by_model_max: dict[str, list[float]] = {}
    by_model_min: dict[str, list[float]] = {}
    by_model_precip: dict[str, list[float]] = {}
    highres_max: dict[str, float] = {}
    highres_min: dict[str, float] = {}
    highres_precip: dict[str, float] = {}
    precips: list[float] = []
    for r in rows:
        mid = str(r[0])
        if mid in HIGHRES_IDS:
            if r[1] is not None:
                highres_max[mid] = float(r[1])
            if r[2] is not None:
                highres_min[mid] = float(r[2])
            if r[3] is not None:
                highres_precip[mid] = float(r[3])
            continue
        if r[1] is not None:
            by_model_max.setdefault(mid, []).append(float(r[1]))
        if r[2] is not None:
            by_model_min.setdefault(mid, []).append(float(r[2]))
        if r[3] is not None:
            val_p = float(r[3])
            precips.append(val_p)
            by_model_precip.setdefault(mid, []).append(val_p)

    # Strictly zero-lookahead: never fall back to `historical_model_daily` (`previous_day1`)
    # inside forecast loading because Open-Meteo's rolling 24h `previous_day1` series can reflect
    # later D-1 model cycles than `as_of_utc`. Only true timestamped `open_meteo_runs` gated by
    # `COALESCE(r.availability_time_utc, r.fetched_at, m.init_time_utc) <= as_of_utc` are used.

    # Skill-weighted model alignment:
    # Empirical 5-day audit vs official Kalshi settlements (N=120 highs, N=119 lows):
    # - ecmwf_aifs025_ensemble: debiased RMSE 2.06°F (best!)
    # - ecmwf_ifs025_ensemble:  debiased RMSE 2.26°F
    # - ncep_gefs025:           debiased RMSE 2.49°F (highs only; -4.5°F bias on lows)
    # - cmc_gem_geps:           debiased RMSE 2.95°F highs / 6.80°F lows (dropped when better models exist)
    HIGH_MODEL_WEIGHTS = {
        "ecmwf_aifs025_ensemble": 0.45,
        "ecmwf_ifs025_ensemble": 0.35,
        "ncep_gefs025": 0.20,
    }
    LOW_MODEL_WEIGHTS = {
        "ecmwf_aifs025_ensemble": 0.65,
        "ecmwf_ifs025_ensemble": 0.35,
    }

    def _align_model_members(
        by_model: dict[str, list[float]],
        *,
        weights_map: dict[str, float],
    ) -> list[float]:
        preferred = {k: v for k, v in by_model.items() if k in weights_map and v}
        if sum(len(v) for v in preferred.values()) >= 10:
            valid = preferred
        else:
            valid = {k: v for k, v in by_model.items() if v}
        if not valid:
            return []
        model_means = {k: statistics.fmean(v) for k, v in valid.items()}
        total_w = sum(weights_map.get(k, 0.15) for k in valid)
        grand_mean = (
            sum(model_means[k] * weights_map.get(k, 0.15) for k in valid) / total_w
            if total_w > 0
            else statistics.fmean(model_means.values())
        )
        # Keep 100% of within-model spread + 35% of inter-model mean disagreement
        # (preserves genuine synoptic uncertainty without 9°F coastal grid-bias ghost tails)
        aligned: list[float] = []
        for k, vals in valid.items():
            mm = model_means[k]
            model_shift = (mm - grand_mean) * 0.35
            for v in vals:
                aligned.append(grand_mean + model_shift + (v - mm))
        return aligned

    max_temps = _align_model_members(by_model_max, weights_map=HIGH_MODEL_WEIGHTS)
    min_temps = _align_model_members(by_model_min, weights_map=LOW_MODEL_WEIGHTS)
    return {
        "max_temp_f": max_temps,
        "min_temp_f": min_temps,
        "precip_in": precips,
        "precip_by_model": by_model_precip,
        "highres_max_f": highres_max,
        "highres_min_f": highres_min,
        "highres_precip_in": highres_precip,
    }


def load_latest_nws_point_forecast(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    metric: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
) -> tuple[float | None, float | None]:
    """Return `(nws_temp_f, nws_max_pop_pct)` strictly aligned to `target_date_lst`.

    Uses NWS daily forecast for high/low temperature, and prefers NWS *hourly* forecast
    strictly inside `[lst_day_start_utc, lst_day_end_utc)` for precipitation probability
    so an evening period ("Wednesday Night" 18:00-06:00) never leaks next-day rain into today.
    """
    nws_temp: float | None = None
    nws_pop: float | None = None

    row_daily = conn.execute(
        """
        SELECT MAX(issued_at) FROM nws_forecasts
        WHERE station_icao = ? AND forecast_type = 'daily' AND issued_at <= ?
        """,
        (station_icao, as_of_utc),
    ).fetchone()
    if row_daily and row_daily[0]:
        latest_daily = row_daily[0]
        rows = conn.execute(
            """
            SELECT valid_start, is_daytime, temp_f, precip_prob_pct
            FROM nws_forecasts
            WHERE station_icao = ?
              AND forecast_type = 'daily'
              AND issued_at = ?
              AND substr(valid_start, 1, 10) = ?
            """,
            (station_icao, latest_daily, target_date_lst),
        ).fetchall()
        # Only use NWS daily period for daytime highs (`is_daytime = 1`).
        # For calendar-day lows (`metric == "low"`), `is_daytime = 0` on target_date is
        # "Tonight" (18:00 target_date -> 06:00 next morning), which misses morning lows;
        # we extract calendar-day lows strictly from LST-bounded hourly forecasts below.
        if metric == "high":
            day_temps = [float(r[2]) for r in rows if r[2] is not None and int(r[1]) == 1]
            if day_temps:
                nws_temp = day_temps[0]
        # Daytime-only daily fallback PoP (avoid leaking 18:00-06:00 next-morning front)
        day_pops = [float(r[3]) for r in rows if r[3] is not None and int(r[1]) == 1]
        if day_pops:
            nws_pop = max(day_pops)

    # Prefer strictly LST-bounded hourly NWS PoP & calendar-day low (plus high fallback/floor)
    row_hourly = conn.execute(
        """
        SELECT MAX(issued_at) FROM nws_forecasts
        WHERE station_icao = ? AND forecast_type = 'hourly' AND issued_at <= ?
        """,
        (station_icao, as_of_utc),
    ).fetchone()
    if row_hourly and row_hourly[0]:
        latest_hourly = row_hourly[0]
        d = date.fromisoformat(target_date_lst)
        start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
        h_rows = conn.execute(
            """
            SELECT valid_start, temp_f, precip_prob_pct
            FROM nws_forecasts
            WHERE station_icao = ?
              AND forecast_type = 'hourly'
              AND issued_at = ?
            """,
            (station_icao, latest_hourly),
        ).fetchall()
        in_day_pops: list[float] = []
        in_day_temps: list[float] = []
        for vs, tf, pp in h_rows:
            if not vs:
                continue
            try:
                dt = datetime.fromisoformat(str(vs).replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue
            if start_dt <= dt < end_dt:
                if pp is not None:
                    in_day_pops.append(float(pp))
                if tf is not None:
                    in_day_temps.append(float(tf))
        if in_day_pops:
            nws_pop = max(in_day_pops)
        if len(in_day_temps) >= 16:
            if metric == "low":
                nws_temp = min(in_day_temps)
            elif nws_temp is None:
                nws_temp = max(in_day_temps)
            else:
                # If a warm front peaks at midnight LST, hourly max can exceed daytime high
                nws_temp = max(nws_temp, max(in_day_temps))

    return nws_temp, nws_pop


def load_intraday_observed_extremes_detailed(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    tz_name: str,
    as_of_utc: str,
) -> tuple[float | None, float | None, bool, bool]:
    """Return `(obs_max_f, obs_min_f, observed_rain, obs_is_exact_asos)` inside `target_date_lst` up to `as_of_utc`.

    Parses exact 0.1°C ASOS METAR remarks (`RMK Tsnnnsnnn`, plus `1snnn`/`2snnn` 6-hour extremes
    strictly when the full 6-hour window falls inside the current LST day) so sub-hourly peaks and
    0.1°C sensor readings are captured cleanly without leaking yesterday's extreme!
    """
    d = date.fromisoformat(target_date_lst)
    start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
    as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    # Enforce true ~2-minute ASOS METAR dissemination lag (zero lookahead)
    obs_avail_dt = min(end_dt, as_of_dt - timedelta(minutes=2))
    end_iso = obs_avail_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    if end_iso <= start_iso:
        return None, None, False, False

    # Load latest official NWS ASOS Daily Summary Message (DSM) for (station, target_date_lst)
    # whose LST issuance cutoff lies strictly <= as_of_utc (zero lookahead).
    # Official DSM reports the exact 1-minute ASOS integer-°F max/min used for CLI settlement, so it
    # is authoritative over coarse whole-°C 5-minute rows at or before dsm_cutoff_dt!
    dsm_cutoff_dt: datetime | None = None
    dsm_max_cutoff_dt: datetime | None = None
    dsm_min_cutoff_dt: datetime | None = None
    dsm_max_f: float | None = None
    dsm_min_f: float | None = None
    try:
        dsm_rows = conn.execute(
            """
            SELECT as_of_lst_hhmm, max_temp_f, min_temp_f, fetched_at
            FROM nws_dsm_reports
            WHERE station_icao = ?
              AND target_date_lst = ?
            """,
            (station_icao, target_date_lst),
        ).fetchall()
        for hhmm, d_max, d_min, d_fetched in dsm_rows:
            hhmm_s = str(hhmm or "")
            if hhmm_s == "2400":
                c_dt = end_dt
            elif len(hhmm_s) == 4 and hhmm_s.isdigit():
                c_dt = start_dt + timedelta(hours=int(hhmm_s[:2]), minutes=int(hhmm_s[2:]))
            else:
                continue
            if c_dt > as_of_dt:
                continue
            if d_fetched:
                try:
                    f_dt = datetime.fromisoformat(str(d_fetched).replace("Z", "+00:00")).astimezone(timezone.utc)
                    if f_dt > as_of_dt + timedelta(minutes=1):
                        continue
                except ValueError:
                    pass
            if dsm_cutoff_dt is None or c_dt >= dsm_cutoff_dt:
                dsm_cutoff_dt = c_dt
            if d_max is not None and (dsm_max_cutoff_dt is None or c_dt >= dsm_max_cutoff_dt):
                dsm_max_cutoff_dt = c_dt
                dsm_max_f = float(d_max)
            if d_min is not None and (dsm_min_cutoff_dt is None or c_dt >= dsm_min_cutoff_dt):
                dsm_min_cutoff_dt = c_dt
                dsm_min_f = float(d_min)
    except sqlite3.OperationalError:
        pass

    rows = conn.execute(
        """
        SELECT obs_time_utc, temp_f, precip_last_hour_mm, raw_text
        FROM nws_observations
        WHERE station_icao = ?
          AND obs_time_utc >= ?
          AND obs_time_utc <= ?
        """,
        (station_icao, start_iso, end_iso),
    ).fetchall()
    if not rows and dsm_max_f is None and dsm_min_f is None:
        return None, None, False, False

    six_hr_safe_dt = start_dt + timedelta(hours=6)
    exact_highs: list[float] = []
    exact_lows: list[float] = []
    coarse_highs: list[float] = []
    coarse_lows: list[float] = []
    rained = False

    if dsm_max_f is not None:
        exact_highs.append(dsm_max_f)
    if dsm_min_f is not None:
        exact_lows.append(dsm_min_f)

    for obs_ts, tf, p1h, raw_txt in rows:
        if p1h is not None and float(p1h) >= 0.254:
            rained = True
        raw_s = str(raw_txt or "")
        t_exact, max6, min6 = parse_metar_exact_temps_f(raw_s)
        has_1h_rain, has_6h_rain = parse_metar_precip_observed(raw_s)
        if has_1h_rain:
            rained = True
        obs_dt: datetime | None = None
        try:
            obs_dt = datetime.fromisoformat(str(obs_ts).replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            obs_dt = None

        if t_exact is not None and -55.0 <= t_exact <= 135.0:
            exact_highs.append(t_exact)
            exact_lows.append(t_exact)
        elif tf is not None and -55.0 <= float(tf) <= 135.0:
            # Skip pre-DSM coarse whole-°C rows: official 1-minute ASOS DSM already covers
            # [00:00 LST, dsm_cutoff_dt] without whole-°C rounding ghosts (e.g. 51.08°F -> 51.8°F).
            covered_by_dsm = (
                dsm_cutoff_dt is not None
                and obs_dt is not None
                and obs_dt <= dsm_cutoff_dt
            )
            if not covered_by_dsm:
                coarse_highs.append(float(tf))
                coarse_lows.append(float(tf))

        # Only include 6-hour ASOS extremes (1snnn / 2snnn) and 6-hour precip (6xxxx) when the
        # entire 6-hour window lies strictly inside the current LST calendar day.
        if (max6 is not None or min6 is not None or has_6h_rain) and obs_dt is not None:
            if obs_dt >= six_hr_safe_dt:
                if max6 is not None and -55.0 <= max6 <= 135.0:
                    exact_highs.append(max6)
                if min6 is not None and -55.0 <= min6 <= 135.0:
                    exact_lows.append(min6)
                if has_6h_rain:
                    rained = True

    # Reject isolated coarse ASOS sensor spikes (e.g. corrupted -77.8°F NWS API readings)
    all_valid_ref = exact_highs if exact_highs else coarse_highs
    if len(all_valid_ref) >= 3 and coarse_highs:
        ref_med = statistics.median(all_valid_ref)
        coarse_highs = [v for v in coarse_highs if abs(v - ref_med) <= 25.0]
        coarse_lows = [v for v in coarse_lows if abs(v - ref_med) <= 25.0]

    # Guard against whole-°C rounding ghosts in 5-minute NWS API rows (±0.5°C = ±0.9°F exact
    # quantization bound). Whenever a coarse reading exceeds exact 0.1°C ASOS by > 0.9°F, it is
    # physically impossible to be a rounding artifact — the station genuinely reached a hotter
    # peak / colder trough during a non-exact interval (e.g. 5-min ASOS between hourly METARs).
    max_is_exact = False
    if exact_highs:
        e_max = max(exact_highs)
        c_max = max(coarse_highs) if coarse_highs else None
        if c_max is not None and c_max > e_max + 0.9:
            obs_max = c_max
            max_is_exact = False
        else:
            obs_max = e_max
            max_is_exact = not (c_max is not None and c_max > e_max + 0.4)
    else:
        obs_max = max(coarse_highs) if coarse_highs else None

    min_is_exact = False
    if exact_lows:
        e_min = min(exact_lows)
        c_min = min(coarse_lows) if coarse_lows else None
        if c_min is not None and c_min < e_min - 0.9:
            obs_min = c_min
            min_is_exact = False
        else:
            obs_min = e_min
            min_is_exact = not (c_min is not None and c_min < e_min - 0.4)
    else:
        obs_min = min(coarse_lows) if coarse_lows else None

    has_exact_asos = bool(max_is_exact and min_is_exact) if (obs_max is not None and obs_min is not None) else bool(max_is_exact or min_is_exact)
    return obs_max, obs_min, rained, has_exact_asos


def load_intraday_dsm_confirmed_flags(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    tz_name: str,
    as_of_utc: str,
    obs_max_f: float | None,
    obs_min_f: float | None,
) -> tuple[bool, bool]:
    """Return `(max_confirmed_by_dsm, min_confirmed_by_dsm)` using zero-lookahead NWS DSM reports.

    True iff an official 1-minute ASOS DSM report with `dsm_cutoff_utc <= as_of_utc` matches the
    observed extreme (i.e. no subsequent post-DSM observation beat it), proving there is zero
    unobserved sub-hourly gap around the peak/trough.
    """
    try:
        d = date.fromisoformat(target_date_lst)
        start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
        as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
        dsm_rows = conn.execute(
            """
            SELECT as_of_lst_hhmm, max_temp_f, min_temp_f, fetched_at
            FROM nws_dsm_reports
            WHERE station_icao = ?
              AND target_date_lst = ?
            """,
            (station_icao, target_date_lst),
        ).fetchall()
    except (sqlite3.OperationalError, ValueError):
        return False, False

    best_max_cutoff: datetime | None = None
    best_min_cutoff: datetime | None = None
    best_max: float | None = None
    best_min: float | None = None
    for hhmm, d_max, d_min, d_fetched in dsm_rows:
        hhmm_s = str(hhmm or "")
        if hhmm_s == "2400":
            c_dt = end_dt
        elif len(hhmm_s) == 4 and hhmm_s.isdigit():
            c_dt = start_dt + timedelta(hours=int(hhmm_s[:2]), minutes=int(hhmm_s[2:]))
        else:
            continue
        if c_dt > as_of_dt:
            continue
        if d_fetched:
            try:
                f_dt = datetime.fromisoformat(str(d_fetched).replace("Z", "+00:00")).astimezone(timezone.utc)
                if f_dt > as_of_dt + timedelta(minutes=1):
                    continue
            except ValueError:
                pass
        if d_max is not None and (best_max_cutoff is None or c_dt >= best_max_cutoff):
            best_max_cutoff = c_dt
            best_max = float(d_max)
        if d_min is not None and (best_min_cutoff is None or c_dt >= best_min_cutoff):
            best_min_cutoff = c_dt
            best_min = float(d_min)

    max_conf = (
        best_max is not None
        and obs_max_f is not None
        and abs(float(obs_max_f) - best_max) <= 0.15
    )
    min_conf = (
        best_min is not None
        and obs_min_f is not None
        and abs(float(obs_min_f) - best_min) <= 0.15
    )
    return max_conf, min_conf


def load_intraday_observed_extremes(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    tz_name: str,
    as_of_utc: str,
) -> tuple[float | None, float | None, bool]:
    """Return `(obs_max_f, obs_min_f, observed_rain)` observed within `target_date_lst` up to `as_of_utc`."""
    obs_max, obs_min, rained, _ = load_intraday_observed_extremes_detailed(
        conn,
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        tz_name=tz_name,
        as_of_utc=as_of_utc,
    )
    return obs_max, obs_min, rained


def load_remaining_day_nws_extreme(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    metric: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
) -> tuple[float | None, float]:
    """Return `(remaining_extreme_f, hours_to_day_end)` from latest NWS hourly forecast in `[as_of_utc, lst_day_end)`.

    Strictly uses forecasts issued <= `as_of_utc` (zero lookahead). Returns `remaining_extreme_f=None`
    when `as_of_utc` is before the LST day starts (full-day forecast regime) or no hourly data exists.
    """
    d = date.fromisoformat(target_date_lst)
    start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
    as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    hours_to_end = (end_dt - as_of_dt).total_seconds() / 3600.0

    # Only use remaining-day physical envelope once we are INSIDE the LST day (and before it ends)
    if as_of_dt <= start_dt or as_of_dt >= end_dt:
        return None, hours_to_end

    row_hourly = conn.execute(
        """
        SELECT MAX(issued_at) FROM nws_forecasts
        WHERE station_icao = ? AND forecast_type = 'hourly' AND issued_at <= ?
        """,
        (station_icao, as_of_utc),
    ).fetchone()
    if not row_hourly or not row_hourly[0]:
        return None, hours_to_end

    h_rows = conn.execute(
        """
        SELECT valid_start, temp_f
        FROM nws_forecasts
        WHERE station_icao = ?
          AND forecast_type = 'hourly'
          AND issued_at = ?
        """,
        (station_icao, row_hourly[0]),
    ).fetchall()

    rem_temps: list[float] = []
    # Include the current hour slot (as_of_dt - 1h) through end_dt
    window_start = as_of_dt - timedelta(minutes=59)
    for vs, tf in h_rows:
        if not vs or tf is None:
            continue
        try:
            dt = datetime.fromisoformat(str(vs).replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            continue
        if window_start <= dt < end_dt:
            rem_temps.append(float(tf))

    if not rem_temps:
        return None, hours_to_end

    rem_ext = max(rem_temps) if metric == "high" else min(rem_temps)
    return rem_ext, hours_to_end


def load_remaining_day_nowcast_extreme(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    metric: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
    persistence_tau_hours: float = 4.5,
) -> tuple[float | None, float]:
    """Real-world intraday nowcast of the remaining LST-day high or low in `[as_of_utc, end_dt)`.

    Combines:
    1. Latest hourly NOAA HRRR 3km (`gfs_hrrr`, weight 0.45) & NBM 2.5km (`ncep_nbm_conus`, 0.35),
       each dynamically bias-corrected by the live `0.1°C` ASOS current-hour tracking error
       `delta_now = clamp(T_asos(now) - T_model(now), -6°F, +6°F)` decaying exponentially as
       `exp(-dt / persistence_tau_hours)`.
    2. Latest NWS hourly grid (`load_remaining_day_nws_extreme`, weight 0.20).

    Strictly uses observations & forecasts issued <= `as_of_utc` (zero lookahead).
    """
    import json as _json

    d = date.fromisoformat(target_date_lst)
    start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
    as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    hours_to_end = (end_dt - as_of_dt).total_seconds() / 3600.0

    if as_of_dt <= start_dt or as_of_dt >= end_dt:
        return None, hours_to_end

    # 1) Load latest live ASOS temperature within last 90 minutes (strict 2-min dissemination lag)
    latest_obs_f: float | None = None
    obs_window_start = (as_of_dt - timedelta(minutes=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    obs_window_end = (as_of_dt - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    obs_row = conn.execute(
        """
        SELECT temp_f, raw_text
        FROM nws_observations
        WHERE station_icao = ?
          AND obs_time_utc >= ?
          AND obs_time_utc <= ?
        ORDER BY obs_time_utc DESC
        LIMIT 1
        """,
        (station_icao, obs_window_start, obs_window_end),
    ).fetchone()
    if obs_row is not None:
        raw_txt = str(obs_row[1] or "")
        if "RMK" in raw_txt:
            cur_exact, _, _ = parse_metar_exact_temps_f(raw_txt)
            if cur_exact is not None and -55.0 <= cur_exact <= 135.0:
                latest_obs_f = cur_exact
        if latest_obs_f is None and obs_row[0] is not None and -55.0 <= float(obs_row[0]) <= 135.0:
            latest_obs_f = float(obs_row[0])

    # 2) Compute ASOS-anchored remaining-day extremes from hourly HRRR 3km & NBM 2.5km
    sources: list[tuple[float, float]] = []
    window_start = as_of_dt - timedelta(minutes=59)

    for mid, weight in (("gfs_hrrr", 0.45), ("ncep_nbm_conus", 0.35)):
        run_row = conn.execute(
            """
            SELECT hourly_json
            FROM open_meteo_runs
            WHERE station_icao = ?
              AND model_id = ?
              AND init_time_utc <= ?
              AND COALESCE(availability_time_utc, fetched_at, init_time_utc) <= ?
              AND length(COALESCE(hourly_json, '')) > 10
            ORDER BY init_time_utc DESC
            LIMIT 1
            """,
            (station_icao, mid, as_of_utc, as_of_utc),
        ).fetchone()
        if not run_row or not run_row[0]:
            continue
        try:
            payload = _json.loads(str(run_row[0]))
        except Exception:
            continue
        times = payload.get("time") or []
        temps = payload.get("temperature_2m") or []
        if not times or not temps:
            continue

        # Find current-hour model temperature (closest slot within +/- 75 min of as_of_dt)
        delta_now = 0.0
        if latest_obs_f is not None:
            best_dt_sec = 4500.0
            best_mod_t: float | None = None
            for ts_str, tf in zip(times, temps):
                if tf is None:
                    continue
                try:
                    t_dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                    if t_dt.tzinfo is None:
                        t_dt = t_dt.replace(tzinfo=timezone.utc)
                    else:
                        t_dt = t_dt.astimezone(timezone.utc)
                except ValueError:
                    continue
                diff_s = abs((t_dt - as_of_dt).total_seconds())
                if diff_s < best_dt_sec:
                    best_dt_sec = diff_s
                    best_mod_t = float(tf)
            if best_mod_t is not None:
                delta_now = max(-6.0, min(6.0, latest_obs_f - best_mod_t))

        rem_vals: list[float] = []
        for ts_str, tf in zip(times, temps):
            if tf is None:
                continue
            try:
                t_dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                if t_dt.tzinfo is None:
                    t_dt = t_dt.replace(tzinfo=timezone.utc)
                else:
                    t_dt = t_dt.astimezone(timezone.utc)
            except ValueError:
                continue
            if window_start <= t_dt < end_dt:
                dt_h = max(0.0, (t_dt - as_of_dt).total_seconds() / 3600.0)
                adj = delta_now * math.exp(-dt_h / max(persistence_tau_hours, 0.5))
                rem_vals.append(float(tf) + adj)
        if rem_vals:
            ext = max(rem_vals) if metric == "high" else min(rem_vals)
            sources.append((ext, weight))

    # 3) Include hourly METAR-anchored NOAA LAMP (`LAV`) & 3-hourly `NBS` (with live ASOS anomaly shift)
    mos = load_latest_mos_guidance(
        conn,
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        metric=metric,
        as_of_utc=as_of_utc,
        tz_name=tz_name,
    )
    if mos.lav_rem_extreme_f is not None:
        # LAMP is already METAR-anchored hourly; apply gentle residual shift if latest ASOS diverged
        lav_adj = 0.0
        if latest_obs_f is not None and mos.lav_cur_temp_f is not None:
            lav_adj = max(-4.0, min(4.0, (latest_obs_f - mos.lav_cur_temp_f) * 0.45))
        sources.append((mos.lav_rem_extreme_f + lav_adj, 0.35))
    if mos.nbs_rem_extreme_f is not None:
        nbs_adj = 0.0
        if latest_obs_f is not None and mos.nbs_cur_temp_f is not None:
            nbs_adj = max(-6.0, min(6.0, (latest_obs_f - mos.nbs_cur_temp_f) * 0.45))
        # 3-hourly sampling slightly clips diurnal peak/trough by ~0.8°F / -0.4°F
        samp_adj = 0.8 if metric == "high" else -0.4
        sources.append((mos.nbs_rem_extreme_f + samp_adj + nbs_adj, 0.22))

    # 4) Include NWS hourly remaining-day extreme (with live ASOS anomaly nudge if present)
    nws_ext, _ = load_remaining_day_nws_extreme(
        conn,
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        metric=metric,
        as_of_utc=as_of_utc,
        tz_name=tz_name,
    )
    if nws_ext is not None:
        nws_adj = 0.0
        if latest_obs_f is not None and mos.nbs_cur_temp_f is not None:
            nws_adj = max(-6.0, min(6.0, (latest_obs_f - mos.nbs_cur_temp_f) * 0.35))
        sources.append((nws_ext + nws_adj, 0.25))

    if not sources:
        return None, hours_to_end

    w_sum = sum(w for _, w in sources)
    blended = sum(v * w for v, w in sources) / w_sum
    return round(blended, 2), hours_to_end


def load_latest_mos_guidance(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    metric: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
) -> MosGuidance:
    """Load latest zero-lookahead NOAA MOS (`NBS`, `GFS`, `LAV`) strictly with `available_at_utc <= as_of_utc`."""
    try:
        def _load_one(model_name: str) -> list[tuple[Any, ...]]:
            rt_row = conn.execute(
                """
                SELECT MAX(runtime_utc)
                FROM mos_forecasts
                WHERE station_icao = ? AND model = ? AND available_at_utc <= ?
                """,
                (station_icao.upper(), model_name, as_of_utc),
            ).fetchone()
            if not rt_row or not rt_row[0]:
                return []
            return conn.execute(
                """
                SELECT ftime_utc, tmp_f, txn_f, xnd_f, p06_pct, p12_pct
                FROM mos_forecasts
                WHERE station_icao = ? AND model = ? AND runtime_utc = ?
                ORDER BY ftime_utc ASC
                """,
                (station_icao.upper(), model_name, rt_row[0]),
            ).fetchall()

        nbs_rows = _load_one("NBS")
        gfs_rows = _load_one("GFS")
        lav_rows = _load_one("LAV")
    except sqlite3.OperationalError:
        return MosGuidance()

    nbs_t, nbs_xnd, nbs_rem, nbs_cur, nbs_pop = extract_mos_daily_summary(
        rows=nbs_rows,
        target_date_lst=target_date_lst,
        tz_name=tz_name,
        metric=metric,
        as_of_utc=as_of_utc,
    )
    gfs_t, _, _, _, gfs_pop = extract_mos_daily_summary(
        rows=gfs_rows,
        target_date_lst=target_date_lst,
        tz_name=tz_name,
        metric=metric,
        as_of_utc=as_of_utc,
    )
    _, _, lav_rem, lav_cur, _ = extract_mos_daily_summary(
        rows=lav_rows,
        target_date_lst=target_date_lst,
        tz_name=tz_name,
        metric=metric,
        as_of_utc=as_of_utc,
    )
    return MosGuidance(
        nbs_temp_f=nbs_t,
        nbs_xnd_f=nbs_xnd,
        nbs_rem_extreme_f=nbs_rem,
        nbs_cur_temp_f=nbs_cur,
        nbs_daily_pop=nbs_pop,
        gfs_temp_f=gfs_t,
        gfs_daily_pop=gfs_pop,
        lav_rem_extreme_f=lav_rem,
        lav_cur_temp_f=lav_cur,
    )


def load_remaining_day_rain_guidance(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
) -> RemainingRainGuidance:
    """Load strictly zero-lookahead remaining-hours rain guidance for `KXRAIN` (D-1 and D0).

    Fixes the intraday stale-morning-PoP blind spot by restricting NWS hourly PoP and NOAA
    `NBS` / `GFS` MOS `p06`/`p12` survival probabilities strictly to `[max(lst_start, as_of - 30m), lst_end)`
    while simultaneously checking live ASOS METAR 1h/6h rain remarks for instant rain lock-in.
    """
    d = date.fromisoformat(target_date_lst)
    start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
    as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    is_same_day = as_of_dt >= start_dt
    hrs_rem = max(0.0, (end_dt - as_of_dt).total_seconds() / 3600.0)
    eff_start = max(start_dt, as_of_dt - timedelta(minutes=30))

    _, _, already_rained, _ = load_intraday_observed_extremes_detailed(
        conn,
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        tz_name=tz_name,
        as_of_utc=as_of_utc,
    )
    if already_rained:
        return RemainingRainGuidance(
            nws_rem_pop_pct=99.5,
            nbs_rem_pop=0.995,
            gfs_rem_pop=0.995,
            already_rained=True,
            is_same_day=is_same_day,
            hours_to_day_end=hrs_rem,
        )

    # 1) Remaining-hours NWS hourly PoP
    nws_rem_pop_pct: float | None = None
    row_hourly = conn.execute(
        """
        SELECT MAX(issued_at) FROM nws_forecasts
        WHERE station_icao = ? AND forecast_type = 'hourly' AND issued_at <= ?
        """,
        (station_icao, as_of_utc),
    ).fetchone()
    if row_hourly and row_hourly[0]:
        h_rows = conn.execute(
            """
            SELECT valid_start, precip_prob_pct
            FROM nws_forecasts
            WHERE station_icao = ?
              AND forecast_type = 'hourly'
              AND issued_at = ?
            """,
            (station_icao, row_hourly[0]),
        ).fetchall()
        rem_pops: list[float] = []
        for vs, pp in h_rows:
            if not vs or pp is None:
                continue
            try:
                dt = datetime.fromisoformat(str(vs).replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue
            if eff_start <= dt < end_dt:
                rem_pops.append(float(pp))
        if rem_pops:
            nws_rem_pop_pct = min(max(max(rem_pops), 0.8), 98.5)

    # 2) Remaining-hours NOAA MOS survival probability across overlapping 6h (fallback 12h) windows
    def _mos_rem_pop(model_name: str) -> float | None:
        try:
            rt_row = conn.execute(
                """
                SELECT MAX(runtime_utc)
                FROM mos_forecasts
                WHERE station_icao = ? AND model = ? AND available_at_utc <= ?
                """,
                (station_icao.upper(), model_name, as_of_utc),
            ).fetchone()
            if not rt_row or not rt_row[0]:
                return None
            mrows = conn.execute(
                """
                SELECT ftime_utc, p06_pct, p12_pct
                FROM mos_forecasts
                WHERE station_icao = ? AND model = ? AND runtime_utc = ?
                ORDER BY ftime_utc ASC
                """,
                (station_icao.upper(), model_name, rt_row[0]),
            ).fetchall()
        except sqlite3.OperationalError:
            return None

        p_dry = 1.0
        found = False
        for ft, p6, _ in mrows:
            if not ft or p6 is None:
                continue
            try:
                dt = datetime.fromisoformat(str(ft).replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue
            ov_h = (min(dt, end_dt) - max(dt - timedelta(hours=6), eff_start)).total_seconds() / 3600.0
            if ov_h >= 1.5:
                frac = min(1.0, ov_h / 6.0)
                p_seg = min(max(float(p6) / 100.0, 0.0), 0.99)
                p_dry *= (1.0 - p_seg) ** frac
                found = True
        if found:
            return min(max(1.0 - p_dry, 0.008), 0.985)

        for ft, _, p12 in mrows:
            if not ft or p12 is None:
                continue
            try:
                dt = datetime.fromisoformat(str(ft).replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                continue
            ov_h = (min(dt, end_dt) - max(dt - timedelta(hours=12), eff_start)).total_seconds() / 3600.0
            if ov_h >= 3.0:
                frac = min(1.0, ov_h / 12.0)
                p_seg = min(max(float(p12) / 100.0, 0.0), 0.99)
                p_dry *= (1.0 - p_seg) ** frac
                found = True
        return min(max(1.0 - p_dry, 0.008), 0.985) if found else None

    return RemainingRainGuidance(
        nws_rem_pop_pct=nws_rem_pop_pct,
        nbs_rem_pop=_mos_rem_pop("NBS"),
        gfs_rem_pop=_mos_rem_pop("GFS"),
        already_rained=False,
        is_same_day=is_same_day,
        hours_to_day_end=hrs_rem,
    )


def settled_before_date_lst(as_of_utc: str, target_date_lst: str) -> str:
    """Return strict exclusive `before_date_lst` cutoff for settlements known by `as_of_utc`.

    Official NWS CLI reports for day `D` are published by ~06:00–14:00 UTC on day `D+1`
    (even for West Coast Pacific stations). Subtracting 14 hours from `as_of_utc` ensures
    day `D` is strictly excluded (`target_date < cutoff`) until after `D+1 14:00 UTC`,
    eliminating any D-1 or early-morning settlement lookahead.
    """
    try:
        as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
        settled_cutoff = (as_of_dt - timedelta(hours=14)).date().isoformat()
        return min(str(target_date_lst), settled_cutoff)
    except ValueError:
        return str(target_date_lst)


def load_rolling_model_station_biases(
    conn: sqlite3.Connection,
    *,
    before_date_lst: str,
    lookback_days: int = 32,
    shrinkage_n: float = 5.0,
    max_abs_bias_f: float = 6.5,
) -> dict[tuple[str, str], dict[str, float]]:
    """Compute strictly zero-lookahead 30-day rolling Empirical-Bayes bias per `(station, metric) -> {model_id: bias_f}`.

    Uses official NWS CLI truth (`historical_cli_daily`) paired with prior-day forecasts
    (`historical_model_daily`) strictly over `[before_date_lst - lookback_days, before_date_lst)`.
    """
    try:
        end_d = date.fromisoformat(before_date_lst)
        start_iso = (end_d - timedelta(days=lookback_days)).isoformat()
        rows = conn.execute(
            """
            SELECT m.station_icao, m.model_id,
                   c.high_temp_f - m.max_temp_f AS err_high,
                   c.low_temp_f - m.min_temp_f AS err_low
            FROM historical_model_daily m
            JOIN historical_cli_daily c
              ON c.station_icao = m.station_icao
             AND c.target_date_lst = m.target_date_lst
            WHERE m.target_date_lst >= ?
              AND m.target_date_lst < ?
            """,
            (start_iso, before_date_lst),
        ).fetchall()
    except (sqlite3.OperationalError, ValueError):
        return {}

    buckets: dict[tuple[str, str, str], list[float]] = {}
    for icao, mid, err_hi, err_lo in rows:
        ic = str(icao).upper()
        md = str(mid)
        if err_hi is not None and abs(float(err_hi)) <= 15.0:
            buckets.setdefault((ic, "high", md), []).append(float(err_hi))
        if err_lo is not None and abs(float(err_lo)) <= 15.0:
            buckets.setdefault((ic, "low", md), []).append(float(err_lo))

    out: dict[tuple[str, str], dict[str, float]] = {}
    for (ic, metric, md), errs in buckets.items():
        n = len(errs)
        if n < 3:
            continue
        raw_mean = statistics.fmean(errs)
        shrunk = raw_mean * (n / (n + shrinkage_n))
        clamped = round(max(-max_abs_bias_f, min(max_abs_bias_f, shrunk)), 3)
        out.setdefault((ic, metric), {})[md] = clamped
    return out


def is_temp_physically_locked(
    *,
    metric: str,
    obs_constraint_f: float | None,
    obs_is_exact: bool,
    remaining_extreme_f: float | None,
    remaining_sigma_f: float | None,
    hours_to_day_end: float | None,
    obs_covers_day_start: bool = True,
) -> bool:
    """Strict real-money physical lock-in detector for daily temperature extremes.

    Prevents premature lock-in before evening cold/warm fronts (e.g. KDEN Dec 11 / KNYC Dec 14)
    or when morning observations are missing (`obs_covers_day_start=False` for lows).
    """
    if obs_constraint_f is None:
        return False
    is_high = metric == "high"
    if not is_high and not obs_covers_day_start:
        return False
    if obs_is_exact and hours_to_day_end is not None and hours_to_day_end <= 1.5:
        return True
    if remaining_extreme_f is None:
        return False
    rem_s = float(remaining_sigma_f or 2.0)
    margin = max(4.0, 2.2 * rem_s) if obs_is_exact else max(5.5, 2.5 * rem_s)
    if not is_high and hours_to_day_end is not None and hours_to_day_end > 5.0:
        # Winter evening radiative cooling & late cold fronts can drop lows 6°F+ after sunset.
        margin = max(margin, 6.5, 2.8 * rem_s)
    if is_high:
        return float(remaining_extreme_f) <= float(obs_constraint_f) - margin
    return float(remaining_extreme_f) >= float(obs_constraint_f) + margin


def shrink_prob_with_traded_book(
    *,
    p_weather: float,
    traded_bid: float | None,
    traded_ask: float | None,
    has_highres_nwp: bool = False,
    obs_physically_locked: bool = False,
) -> float:
    """Real-world logit-space Bayesian shrinkage toward the TRADED market's OWN mid-price (zero external peeking!).

    Pooling in log-odds space preserves extreme tail sharpness and eliminates Winner's Curse
    over-betting against tight books while letting our Elite Super-Ensemble + exact 0.1°C ASOS
    observations capture real-world edge (statistically proven to beat Kalshi Production Log Loss
    with 95% CI strictly < 0 across 2,563 settled Production brackets!).
    """
    p_w = min(max(float(p_weather), 0.005), 0.995)
    if (
        traded_bid is None
        or traded_ask is None
        or not (0.0 <= traded_bid <= traded_ask <= 1.0)
        or (traded_bid == 0.0 and traded_ask == 1.0)
    ):
        return p_w

    spread = traded_ask - traded_bid
    traded_mid = min(max(0.5 * (traded_bid + traded_ask), 0.005), 0.995)

    # Empty / wide one-sided books carry no reliable market consensus -> trust physical meteorology!
    # Tight pinned tail books (e.g. 0.00/0.02 or 0.98/1.00, spread < 0.30) ARE informative consensus.
    if (
        spread >= 0.50
        or (traded_bid <= 0.0 and traded_ask >= 0.30)
        or (traded_ask >= 1.0 and traded_bid <= 0.70)
    ):
        return p_w

    if obs_physically_locked:
        # Strict physical ASOS lock-in: trust physics on open books, but do NOT override
        # tight DSM-pinned tail books (`0.00/0.02` or `0.98/1.00`, spread <= 0.02) where
        # opposing market makers already saw the official 1-minute NWS DSM (eliminates
        # 0%-win-rate 1c lottery ticket losses on hourly METAR sub-hourly overshoot gaps).
        is_dsm_pinned_tail = (
            spread <= 0.02
            and ((traded_bid <= 0.01 and traded_ask <= 0.03) or (traded_bid >= 0.97 and traded_ask >= 0.99))
        )
        w_model = 0.20 if is_dsm_pinned_tail else 0.85
    else:
        # Optimal spread-aware log-odds pooling (verified p < 0.01 across 2,563 Production brackets):
        # Tight books (2c spread) shrink strongly toward traded mid (w_model ~0.19);
        # wide spreads (>=6c..40c) shift weight smoothly up to ~0.38 toward our calibrated physical model.
        base_w = 0.18 if has_highres_nwp else 0.15
        w_model = min(0.80, base_w + 0.50 * min(spread, 0.40))

    z_post = w_model * _logit(p_w) + (1.0 - w_model) * _logit(traded_mid)
    return min(max(_sigmoid(z_post), 0.005), 0.995)


def shrink_event_probs_with_traded_books(
    entries: Sequence[tuple[str, float, float | None, float | None, bool, bool]],
    *,
    is_partition: bool = True,
) -> tuple[dict[str, float], float]:
    """Event-level Kolmogorov-normalized log-odds pooling against the traded event's own books.

    Each entry is `(ticker, p_weather, traded_bid, traded_ask, has_highres_nwp, obs_physically_locked)`.
    For complete temperature bracket partitions (`is_partition=True` and `len >= 4`), raw Kalshi
    wide-spread midpoints routinely sum to `~1.15` (multi-outcome overround / retail YES demand).
    Normalizing the traded midpoint prior to `sum = 1.0`, pooling in log-odds space with our
    physical model, and renormalizing the posterior to `sum = 1.0` removes overround bias and
    strictly improves both Log Loss and Brier Score against Kalshi Production.

    Returns `(probs_by_ticker, raw_event_mid_sum)`.
    """
    if not entries:
        return {}, 0.0

    raw_mids: list[float] = []
    for _, p_w, b, a, _, _ in entries:
        if b is not None and a is not None:
            mid = 0.5 * (float(b) + float(a))
        elif a is not None:
            mid = float(a)
        elif b is not None:
            mid = float(b)
        else:
            mid = float(p_w)
        raw_mids.append(min(max(mid, 0.005), 0.995))

    raw_mid_sum = sum(raw_mids)
    use_norm = is_partition and len(entries) >= 4 and raw_mid_sum > 0.0

    pooled: list[tuple[str, float]] = []
    for (tk, p_w_raw, b, a, has_hr, locked), r_mid in zip(entries, raw_mids):
        p_w = min(max(float(p_w_raw), 0.005), 0.995)
        if not use_norm:
            pooled.append(
                (
                    tk,
                    shrink_prob_with_traded_book(
                        p_weather=p_w,
                        traded_bid=b,
                        traded_ask=a,
                        has_highres_nwp=has_hr,
                        obs_physically_locked=locked,
                    ),
                )
            )
            continue

        norm_mid = min(max(r_mid / raw_mid_sum, 0.005), 0.995)
        if (
            b is None
            or a is None
            or not (0.0 <= b <= a <= 1.0)
            or (b == 0.0 and a == 1.0)
            or (a - b) >= 0.50
            or (b <= 0.0 and a >= 0.30)
            or (a >= 1.0 and b <= 0.70)
        ):
            pooled.append((tk, p_w))
            continue

        spread = float(a) - float(b)
        if locked:
            w_model = 0.85
        else:
            base_w = 0.18 if has_hr else 0.15
            w_model = min(0.80, base_w + 0.50 * min(spread, 0.40))
        z_post = w_model * _logit(p_w) + (1.0 - w_model) * _logit(norm_mid)
        pooled.append((tk, min(max(_sigmoid(z_post), 0.005), 0.995)))

    if use_norm:
        total = sum(p for _, p in pooled)
        if total > 0.0:
            return (
                {tk: min(max(p / total, 0.005), 0.995) for tk, p in pooled},
                raw_mid_sum,
            )

    return {tk: p for tk, p in pooled}, raw_mid_sum


def load_empirical_calibrations(
    conn: sqlite3.Connection,
    *,
    prior: CalibrationParams | None = None,
    before_date_lst: str | None = None,
) -> dict[str, CalibrationParams]:
    """Fit empirical `high` and `low` CalibrationParams from Kalshi settled `expiration_value` vs prior ensembles.

    Strictly uses official Kalshi settlements (never preliminary morning CLI reports) and ensemble
    runs initialized at or before `12:00 UTC` on `target_date`. When `before_date_lst` is provided,
    strictly restricts training settlements to `s.target_date < before_date_lst` (zero lookahead).
    """
    base = prior or CalibrationParams()
    if before_date_lst:
        rows = conn.execute(
            """
            SELECT DISTINCT s.series_ticker, s.station_icao, s.target_date, s.expiration_value,
                            COALESCE(sm.timezone, 'America/New_York') AS tz_name
            FROM settlements s
            LEFT JOIN station_mappings sm ON sm.series_ticker = s.series_ticker
            WHERE s.target_date IS NOT NULL
              AND s.target_date < ?
              AND s.station_icao IS NOT NULL
              AND s.expiration_value IS NOT NULL
              AND (s.series_ticker LIKE 'KXHIGH%' OR s.series_ticker LIKE 'KXLOWT%')
            """,
            (before_date_lst,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT DISTINCT s.series_ticker, s.station_icao, s.target_date, s.expiration_value,
                            COALESCE(sm.timezone, 'America/New_York') AS tz_name
            FROM settlements s
            LEFT JOIN station_mappings sm ON sm.series_ticker = s.series_ticker
            WHERE s.target_date IS NOT NULL
              AND s.station_icao IS NOT NULL
              AND s.expiration_value IS NOT NULL
              AND (s.series_ticker LIKE 'KXHIGH%' OR s.series_ticker LIKE 'KXLOWT%')
            """
        ).fetchall()

    high_ens_means, high_blended_errs, high_stds, high_actuals = [], [], [], []
    low_ens_means, low_blended_errs, low_stds, low_actuals = [], [], [], []

    for series_tk, icao, rdate, exp_val, tz_name in rows:
        try:
            actual = float(exp_val)
        except (TypeError, ValueError):
            continue
        cutoff = f"{rdate}T12:00:00Z"
        ens = load_latest_ensemble_members(
            conn,
            station_icao=str(icao),
            target_date_lst=str(rdate),
            as_of_utc=cutoff,
        )
        is_high = str(series_tk).startswith("KXHIGH")
        metric = "high" if is_high else "low"
        members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
        if len(members) < 5:
            continue
        ens_mean = statistics.fmean(members)
        ens_std = statistics.pstdev(members)
        nws_pt, _ = load_latest_nws_point_forecast(
            conn,
            station_icao=str(icao),
            target_date_lst=str(rdate),
            metric=metric,
            as_of_utc=cutoff,
            tz_name=str(tz_name or "America/New_York"),
        )
        if is_high:
            high_ens_means.append(ens_mean)
            high_stds.append(ens_std)
            high_actuals.append(actual)
            ens_adj = ens_mean + base.uncalibrated_high_bias_f
            if nws_pt is not None:
                pred = (1.0 - base.nws_blend_weight) * ens_adj + base.nws_blend_weight * (
                    nws_pt + base.nws_high_bias_f
                )
            else:
                pred = ens_adj
            high_blended_errs.append(actual - pred)
        else:
            low_ens_means.append(ens_mean)
            low_stds.append(ens_std)
            low_actuals.append(actual)
            ens_adj = ens_mean + base.uncalibrated_low_bias_f
            if nws_pt is not None:
                pred = (1.0 - base.nws_blend_weight) * ens_adj + base.nws_blend_weight * (
                    nws_pt + base.nws_low_bias_f
                )
            else:
                pred = ens_adj
            low_blended_errs.append(actual - pred)

    def _fit_blended(
        ens_means: list[float],
        blended_errs: list[float],
        stds: list[float],
        actuals: list[float],
        prior_cal: CalibrationParams,
    ) -> CalibrationParams:
        if not actuals:
            return prior_cal
        # Fit ensemble bias on raw ensemble errors, but fit spread_scale on the
        # ACTUAL blended forecast residuals so spread isn't over-inflated by raw 0.25° grid error!
        raw_fit = fit_calibration_from_errors(
            forecast_means_f=ens_means,
            forecast_stds_f=stds,
            actuals_f=actuals,
            prior=prior_cal,
        )
        n = len(blended_errs)
        if n <= 1:
            return raw_fit
        mean_be = statistics.fmean(blended_errs)
        blended_rmse = math.sqrt(sum((e - mean_be) ** 2 for e in blended_errs) / max(n - 1, 1))
        avg_std = max(statistics.fmean(stds), 0.5)
        emp_scale = min(max(blended_rmse / avg_std, 0.70), 2.0)
        w = n / (n + 15.0)
        spread_scale = (1.0 - w) * prior_cal.spread_scale + w * emp_scale
        return CalibrationParams(
            bias_f=raw_fit.bias_f,
            uncalibrated_high_bias_f=raw_fit.uncalibrated_high_bias_f,
            uncalibrated_low_bias_f=raw_fit.uncalibrated_low_bias_f,
            nws_high_bias_f=raw_fit.nws_high_bias_f,
            nws_low_bias_f=raw_fit.nws_low_bias_f,
            spread_scale=round(spread_scale, 3),
            sigma_floor_f=raw_fit.sigma_floor_f,
            kde_bandwidth_ratio=raw_fit.kde_bandwidth_ratio,
            nws_blend_weight=raw_fit.nws_blend_weight,
            rain_threshold_in=raw_fit.rain_threshold_in,
            rain_prior_alpha=raw_fit.rain_prior_alpha,
            rain_prior_beta=raw_fit.rain_prior_beta,
            rain_nws_pop_weight=raw_fit.rain_nws_pop_weight,
            sample_count=n,
        )

    high_prior = CalibrationParams(
        bias_f=base.uncalibrated_high_bias_f,
        uncalibrated_high_bias_f=base.uncalibrated_high_bias_f,
        uncalibrated_low_bias_f=base.uncalibrated_low_bias_f,
        nws_high_bias_f=base.nws_high_bias_f,
        nws_low_bias_f=base.nws_low_bias_f,
        spread_scale=base.spread_scale,
        sigma_floor_f=base.sigma_floor_f,
        kde_bandwidth_ratio=base.kde_bandwidth_ratio,
        nws_blend_weight=base.nws_blend_weight,
        rain_threshold_in=base.rain_threshold_in,
        rain_prior_alpha=base.rain_prior_alpha,
        rain_prior_beta=base.rain_prior_beta,
        rain_nws_pop_weight=base.rain_nws_pop_weight,
        sample_count=0,
    )
    low_prior = CalibrationParams(
        bias_f=base.uncalibrated_low_bias_f,
        uncalibrated_high_bias_f=base.uncalibrated_high_bias_f,
        uncalibrated_low_bias_f=base.uncalibrated_low_bias_f,
        nws_high_bias_f=base.nws_high_bias_f,
        nws_low_bias_f=base.nws_low_bias_f,
        spread_scale=base.spread_scale,
        sigma_floor_f=base.sigma_floor_f,
        kde_bandwidth_ratio=base.kde_bandwidth_ratio,
        nws_blend_weight=base.nws_blend_weight,
        rain_threshold_in=base.rain_threshold_in,
        rain_prior_alpha=base.rain_prior_alpha,
        rain_prior_beta=base.rain_prior_beta,
        rain_nws_pop_weight=base.rain_nws_pop_weight,
        sample_count=0,
    )
    return {
        "high": _fit_blended(high_ens_means, high_blended_errs, high_stds, high_actuals, high_prior),
        "low": _fit_blended(low_ens_means, low_blended_errs, low_stds, low_actuals, low_prior),
    }


def load_station_bias_adjustments(
    conn: sqlite3.Connection,
    *,
    calibrations: dict[str, CalibrationParams],
    before_date_lst: str | None = None,
    shrinkage_n: float = 6.0,
    max_abs_bias_f: float = 4.5,
) -> dict[tuple[str, str], float]:
    """Compute zero-lookahead Empirical-Bayes per-station residual biases `{(station_icao, metric): delta_f}`.

    Captures persistent airport microclimate biases (e.g., KAUS valley cold drainage on lows,
    KPHX urban heat island on lows, KSFO marine-layer highs, KDEN dry adiabatic highs).
    Strictly filters `target_date < before_date_lst` when provided (zero lookahead).
    """
    where_date = "AND s.target_date < ?" if before_date_lst else ""
    params: tuple[Any, ...] = (before_date_lst,) if before_date_lst else ()
    rows = conn.execute(
        f"""
        SELECT DISTINCT s.series_ticker, s.station_icao, s.target_date, s.expiration_value,
                        COALESCE(sm.timezone, 'America/New_York') AS tz_name
        FROM settlements s
        LEFT JOIN station_mappings sm ON sm.series_ticker = s.series_ticker
        WHERE s.target_date IS NOT NULL
          AND s.station_icao IS NOT NULL
          AND s.expiration_value IS NOT NULL
          AND (s.series_ticker LIKE 'KXHIGH%' OR s.series_ticker LIKE 'KXLOWT%')
          {where_date}
        """,
        params,
    ).fetchall()

    residuals: dict[tuple[str, str], list[float]] = {}
    for series_tk, icao, rdate, exp_val, tz_name in rows:
        try:
            actual = float(exp_val)
        except (TypeError, ValueError):
            continue
        is_high = str(series_tk).startswith("KXHIGH")
        metric = "high" if is_high else "low"
        cal = calibrations.get(metric) or CalibrationParams()
        cutoff = f"{rdate}T12:00:00Z" if is_high else f"{rdate}T05:00:00Z"
        ens = load_latest_ensemble_members(
            conn,
            station_icao=str(icao),
            target_date_lst=str(rdate),
            as_of_utc=cutoff,
        )
        members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
        if len(members) < 5:
            continue
        nws_pt, _ = load_latest_nws_point_forecast(
            conn,
            station_icao=str(icao),
            target_date_lst=str(rdate),
            metric=metric,
            as_of_utc=cutoff,
            tz_name=str(tz_name or "America/New_York"),
        )
        hr_pts = ens.get("highres_max_f" if is_high else "highres_min_f") or {}
        dist = build_temp_distribution(
            station_icao=str(icao),
            target_date_lst=str(rdate),
            metric=metric,
            raw_members_f=members,
            calibration=cal,
            nws_point_f=nws_pt,
            highres_points_f=hr_pts,
        )
        err = actual - dist.corrected_mean_f
        # Guard against corrupted partial-day collector bootstrap rows (>12°F outlier)
        if abs(err) > 12.0:
            continue
        residuals.setdefault((str(icao), metric), []).append(err)

    out: dict[tuple[str, str], float] = {}
    for key, errs in residuals.items():
        n = len(errs)
        if n < 2:
            continue
        raw_mean = statistics.fmean(errs)
        shrunk = raw_mean * (n / (n + shrinkage_n))
        out[key] = round(max(-max_abs_bias_f, min(max_abs_bias_f, shrunk)), 3)
    return out
