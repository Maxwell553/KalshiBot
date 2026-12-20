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

from kalshi_weather.weather_mos import MosGuidance
from kalshi_weather.observation_index import ObservationIndex, decision_time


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
        # Check BOTH `rem_adj_f` and `target_mean` against `observed_constraint_f` so a cold-biased
        # hourly nowcast before afternoon solar peak never falsely concludes the high is locked.
        peak_ahead = False
        if observed_constraint_f is not None and (hours_to_day_end or 0.0) > 6.0:
            peak_ahead = (
                (metric == "high" and max(rem_adj_f, target_mean) > float(observed_constraint_f))
                or (metric == "low" and min(rem_adj_f, target_mean) < float(observed_constraint_f))
            )
            if peak_ahead:
                w_full = min(max(((hours_to_day_end or 0.0) - 6.0) / 10.0, 0.0), 1.0) * 0.65
                rem_adj_f = (1.0 - w_full) * rem_adj_f + w_full * target_mean
        rem_adj_f = round(rem_adj_f, 3)
        # Remaining-hours uncertainty shrinks cleanly as hours_to_day_end -> 0
        h_frac = min(max((hours_to_day_end or 12.0) / 16.0, 0.25), 1.0)
        sigma_floor = 1.4 if (peak_ahead and (hours_to_day_end or 0.0) > 7.5) else 1.1
        rem_sigma_f = round(max(sigma_floor, target_std * (0.45 + 0.55 * h_frac)), 3)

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
    active_rain_today: bool = False
    active_rain_recent: bool = False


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
    active_rain_today: bool = False,
    active_rain_recent: bool = False,
) -> float:
    """Estimate `P(daily precip > 0.00")` from ensemble precip + NWS PoP + NOAA NBS/GFS MOS PoP.

    When `use_logit_blend=True` (or ECMWF per-model precip arrays / same-day remaining-hours
    guidance are supplied), uses empirically verified areal-to-point debiased ECMWF IFS/AIFS
    (`0.045"` threshold) + remaining-hours NBS/NWS/GFS log-odds pooling (cuts D0 raw log loss
    from 0.1924 -> 0.1147 on settled Kalshi KXRAIN markets).
    """
    if already_rained:
        return 0.995

    def _apply_active_rain_floor(prob: float) -> float:
        # Empirical 389-market KXRAIN evidence: dry METAR settles YES 0.5% (1/219), whereas
        # active liquid rain (`-RA`/`RA`/`TSRA`/`DZ`/`RAB`) settles YES 68.2% overall and
        # 14.5% (8/55) even when hourly P0001+ never prints.
        if active_rain_recent:
            return max(prob, 0.35)
        if active_rain_today:
            return max(prob, 0.14)
        return prob

    if is_same_day and hours_to_day_end is not None and hours_to_day_end <= 0.25:
        return _apply_active_rain_floor(0.008)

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
            return _apply_active_rain_floor(min(max(_sigmoid(z), 0.005), 0.995))

        # Near day-end (`<= 1.5h` remaining), NWS hourly and MOS 6h windows can be empty even on
        # a completely dry night. Never fall through to full-day 24h ensemble precip (which reflects
        # rain/snow from 12+ hours earlier and causes false late-night salvage exits).
        if is_same_day and hours_to_day_end is not None and hours_to_day_end <= 1.5:
            dry_tail = min(max(0.015 * float(hours_to_day_end), 0.008), 0.05)
            return _apply_active_rain_floor(dry_tail)

    if not member_precips_in:
        if nbs_pop is not None:
            return _apply_active_rain_floor(min(max(float(nbs_pop), 0.005), 0.995))
        if nws_pop_pct is not None:
            return _apply_active_rain_floor(min(max(nws_pop_pct / 100.0, 0.01), 0.99))
        return _apply_active_rain_floor(0.5)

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

    return _apply_active_rain_floor(min(max(p, 0.005), 0.995))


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
def _training_clock(before_date_lst: str | None, as_of_utc: str | None) -> datetime:
    """A prior weather date alone does not prove when a settlement was known."""
    if before_date_lst is not None:
        date.fromisoformat(before_date_lst)
    if as_of_utc is not None:
        return decision_time(as_of_utc)
    if before_date_lst is not None:
        return decision_time(before_date_lst + "T00:00:00Z")
    return datetime.now(timezone.utc)


def _forecast_reader(conn: sqlite3.Connection, station_icao: str | None = None):
    # Import lazily because the index also uses the pricing types in this module.
    # A private cursor supports tuple-based callers without mutating their connection.
    from kalshi_weather.backtest import _AsOfDataIndex, _PointInTimeAudit

    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return _AsOfDataIndex(cursor, _PointInTimeAudit(), forecast_station=station_icao)


def load_latest_ensemble_members(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    as_of_utc: str,
) -> dict[str, Any]:
    """Use the same publication, receipt and decision clocks as the indexed replay."""
    return _forecast_reader(conn, station_icao).load_ensemble_members(
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        as_of_dt=decision_time(as_of_utc),
    )


def load_latest_nws_point_forecast(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    metric: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
) -> tuple[float | None, float | None]:
    """Use the same publication, receipt and decision clocks as the indexed replay."""
    return _forecast_reader(conn, station_icao).load_nws_point_forecast(
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        metric=metric,
        as_of_dt=decision_time(as_of_utc),
        tz_name=tz_name,
    )


def load_intraday_observed_extremes_detailed(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    tz_name: str,
    as_of_utc: str,
) -> tuple[float | None, float | None, bool, bool]:
    """Return receipt-eligible high, low, rain and measurement precision."""
    return ObservationIndex(conn).load_intraday_observed_extremes_detailed(
        station_icao=station_icao, target_date_lst=target_date_lst, tz_name=tz_name,
        as_of_dt=decision_time(as_of_utc),
    )[:4]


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
    """Confirm only the still-current extremes using already received DSM reports."""
    high, low, _, _, _, high_confirmed, low_confirmed = (
        ObservationIndex(conn).load_intraday_observed_extremes_detailed(
            station_icao=station_icao, target_date_lst=target_date_lst, tz_name=tz_name,
            as_of_dt=decision_time(as_of_utc),
        )
    )
    return (high_confirmed and high == obs_max_f, low_confirmed and low == obs_min_f)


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
    """Use the same publication, receipt and decision clocks as the indexed replay."""
    return _forecast_reader(conn, station_icao).load_remaining_day_nws_extreme(
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        metric=metric,
        as_of_dt=decision_time(as_of_utc),
        tz_name=tz_name,
    )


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
    """Use the same publication, receipt and decision clocks as the indexed replay."""
    return _forecast_reader(conn, station_icao).load_remaining_day_nowcast_extreme(
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        metric=metric,
        as_of_dt=decision_time(as_of_utc),
        tz_name=tz_name,
        persistence_tau_hours=persistence_tau_hours,
    )


def load_latest_mos_guidance(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    metric: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
) -> MosGuidance:
    """Use the same publication, receipt and decision clocks as the indexed replay."""
    return _forecast_reader(conn, station_icao).load_mos_guidance(
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        metric=metric,
        as_of_dt=decision_time(as_of_utc),
        tz_name=tz_name,
    )


def load_remaining_day_rain_guidance(
    conn: sqlite3.Connection,
    *,
    station_icao: str,
    target_date_lst: str,
    as_of_utc: str,
    tz_name: str = "America/New_York",
) -> RemainingRainGuidance:
    """Use the same publication, receipt and decision clocks as the indexed replay."""
    return _forecast_reader(conn, station_icao).load_remaining_day_rain_guidance(
        station_icao=station_icao,
        target_date_lst=target_date_lst,
        as_of_dt=decision_time(as_of_utc),
        tz_name=tz_name,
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
    as_of_utc: str | None = None,
) -> dict[tuple[str, str], dict[str, float]]:
    """Require both the training-date cutoff and receipts by as_of_utc (UTC midnight for a date alone)."""
    return _forecast_reader(conn).load_rolling_model_station_biases(
        _training_clock(before_date_lst, as_of_utc), target_date_lst=before_date_lst,
        lookback_days=lookback_days, shrinkage_n=shrinkage_n, max_abs_bias_f=max_abs_bias_f,
    )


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


def fit_parametric_market_temp_probs(
    bracket_quotes: Sequence[tuple[str, BracketSpec, float | None, float | None]],
) -> dict[str, float] | None:
    """Fit a 2-parameter Student-t(df=5) temperature distribution to an event's orderbooks.

    Weights each bracket inversely by `spread^2` (heavily downweighting empty 0/1 books)
    and penalizes departures outside `[bid, ask]`. Compared to naive `mid / sum(mids)`,
    this removes multi-outcome overround without distorting tight core brackets and
    enforces exact 1D temperature monotonicity and Kolmogorov normalization (`sum = 1.0`).
    """
    if len(bracket_quotes) < 4:
        return None

    specs: list[tuple[str, float, float, float, float, float, float]] = []
    for tk, bspec, bid, ask in bracket_quotes:
        try:
            lo, hi = bracket_bounds_f(bspec)
        except ValueError:
            return None
        b = float(bid) if (bid is not None and 0.0 <= float(bid) <= 1.0) else 0.0
        a = float(ask) if (ask is not None and 0.0 <= float(ask) <= 1.0) else 1.0
        if a < b:
            b, a = a, b
        mid = 0.5 * (b + a)
        sp = max(0.01, a - b)
        # Floor the spread used for weighting so penny quotes cannot dominate the fit.
        w = 0.01 if (b <= 0.0 and a >= 1.0) else 1.0 / (max(sp, 0.06) ** 2)
        specs.append((tk, lo, hi, b, a, mid, w))

    mid_sum = sum(x[5] for x in specs)
    if mid_sum <= 0.0:
        return None

    mu0 = 0.0
    for _, lo, hi, _, _, mid, _ in specs:
        if math.isinf(lo):
            center = hi - 1.5
        elif math.isinf(hi):
            center = lo + 1.5
        else:
            center = 0.5 * (lo + hi)
        mu0 += (mid / mid_sum) * center

    def _loss(mu: float, sig: float) -> float:
        inv_s = 1.0 / max(sig, 0.30)
        tot = 0.0
        for _, lo, hi, b, a, mid, w in specs:
            f_hi = 1.0 if math.isinf(hi) else _student_t5_cdf((hi - mu) * inv_s)
            f_lo = 0.0 if math.isinf(lo) else _student_t5_cdf((lo - mu) * inv_s)
            p = max(0.0, min(1.0, f_hi - f_lo))
            if p < b:
                err = (b - p) * 2.0 + (mid - p) * 0.5
            elif p > a:
                err = (p - a) * 2.0 + (p - mid) * 0.5
            else:
                err = (p - mid) * 0.5
            tot += w * err * err
        return tot

    best_v = math.inf
    best_mu = mu0
    best_sig = 2.0
    for dm in (-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0):
        for sg in (0.6, 1.0, 1.6, 2.4, 3.5):
            v = _loss(mu0 + dm, sg)
            if v < best_v:
                best_v, best_mu, best_sig = v, mu0 + dm, sg

    mu, sig = best_mu, best_sig
    for step_m, step_s in ((0.40, 0.30), (0.12, 0.10), (0.04, 0.03)):
        improved = True
        while improved:
            improved = False
            cur = _loss(mu, sig)
            for dm, ds in ((step_m, 0.0), (-step_m, 0.0), (0.0, step_s), (0.0, -step_s)):
                ns = max(0.35, min(10.0, sig + ds))
                v = _loss(mu + dm, ns)
                if v < cur - 1e-12:
                    mu, sig, cur = mu + dm, ns, v
                    improved = True

    inv_s = 1.0 / max(sig, 0.30)
    probs: list[tuple[str, float]] = []
    for tk, lo, hi, *_ in specs:
        f_hi = 1.0 if math.isinf(hi) else _student_t5_cdf((hi - mu) * inv_s)
        f_lo = 0.0 if math.isinf(lo) else _student_t5_cdf((lo - mu) * inv_s)
        probs.append((tk, min(max(f_hi - f_lo, 0.002), 0.998)))

    total = sum(p for _, p in probs)
    if total <= 0.0:
        return None
    return {tk: p / total for tk, p in probs}


def shrink_event_probs_with_traded_books(
    entries: Sequence[tuple[str, float, float | None, float | None, bool, bool]],
    *,
    is_partition: bool = True,
    bracket_specs: dict[str, BracketSpec] | None = None,
    obs_is_dsm_confirmed: bool = False,
    apply_flb_calibration: bool = True,
    use_parametric_model: bool = False,
) -> tuple[dict[str, float], float]:
    """Event-level Kolmogorov-normalized log-odds pooling against the traded event's own books.

    Each entry is `(ticker, p_weather, traded_bid, traded_ask, has_highres_nwp, obs_physically_locked)`.
    When `use_parametric_model=True` or `bracket_specs` are supplied, fits a 2-parameter
    Student-t(df=5) market-implied temperature distribution weighted by `1 / spread^2` (for
    complete temperature partitions with `len >= 4`) so wide-spread tail books never distort
    tight core brackets, pools with physical meteorology using spread-aware precision weights
    (with a DSM-pinned-tail guard preventing coarse hourly METARs from overriding tight 1–2¢
    settled books), and applies mild favorite-longshot logit calibration (`gamma=1.08`) on
    non-pinned brackets. Legacy callers omitting both flags preserve exact historical behavior.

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
    upgraded = bool(use_parametric_model or bracket_specs is not None)

    if not upgraded:
        pooled_legacy: list[tuple[str, float]] = []
        for (tk, p_w_raw, b, a, has_hr, locked), r_mid in zip(entries, raw_mids):
            p_w = min(max(float(p_w_raw), 0.005), 0.995)
            if not use_norm:
                pooled_legacy.append(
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
                pooled_legacy.append((tk, p_w))
                continue

            spread = float(a) - float(b)
            if locked:
                w_model = 0.85
            else:
                base_w = 0.18 if has_hr else 0.15
                w_model = min(0.80, base_w + 0.50 * min(spread, 0.40))
            z_post = w_model * _logit(p_w) + (1.0 - w_model) * _logit(norm_mid)
            pooled_legacy.append((tk, min(max(_sigmoid(z_post), 0.005), 0.995)))

        if use_norm:
            total = sum(p for _, p in pooled_legacy)
            if total > 0.0:
                return (
                    {tk: min(max(p / total, 0.005), 0.995) for tk, p in pooled_legacy},
                    raw_mid_sum,
                )
        return {tk: p for tk, p in pooled_legacy}, raw_mid_sum

    param_prior: dict[str, float] | None = None
    if use_norm and bracket_specs and all(e[0] in bracket_specs for e in entries):
        param_prior = fit_parametric_market_temp_probs(
            [(e[0], bracket_specs[e[0]], e[2], e[3]) for e in entries]
        )

    pooled: list[tuple[str, float]] = []
    for (tk, p_w_raw, b, a, has_hr, locked), r_mid in zip(entries, raw_mids):
        p_w = min(max(float(p_w_raw), 0.005), 0.995)
        if not use_norm:
            if (
                b is not None
                and a is not None
                and 0.0 <= b <= a <= 1.0
                and not (b == 0.0 and a == 1.0)
                and (a - b) < 0.50
                and not (b <= 0.0 and a >= 0.30)
                and not (a >= 1.0 and b <= 0.70)
            ):
                spread = float(a) - float(b)
                is_dsm_pinned = spread <= 0.02 and (
                    (b <= 0.01 and a <= 0.03) or (b >= 0.97 and a >= 0.99)
                )
                if locked and obs_is_dsm_confirmed and not is_dsm_pinned:
                    w_model = 0.60
                elif spread <= 0.05:
                    w_model = 0.03
                else:
                    w_model = min(0.25, 0.03 + 0.45 * (spread - 0.05))
                pb = _sigmoid(w_model * _logit(p_w) + (1.0 - w_model) * _logit(r_mid))
                if apply_flb_calibration and 0.03 <= pb <= 0.97:
                    pb = _sigmoid(1.08 * _logit(pb))
                pooled.append((tk, min(max(pb, 0.005), 0.995)))
            else:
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
        market_prior = (
            min(max(param_prior[tk], 0.005), 0.995)
            if (param_prior is not None and tk in param_prior)
            else norm_mid
        )
        if (
            param_prior is not None
            and b is not None
            and a is not None
            and 0.0 <= float(b) <= float(a) <= 1.0
            and (float(a) - float(b)) < 0.50
            and (market_prior > float(a) + 0.05 or market_prior < float(b) - 0.05)
        ):
            # Use the normalized midpoint if the fit materially misses a two-sided quote.
            market_prior = norm_mid
        if (
            b is None
            or a is None
            or not (0.0 <= b <= a <= 1.0)
            or (b == 0.0 and a == 1.0)
            or (a - b) >= 0.50
            or (b <= 0.0 and a >= 0.30)
            or (a >= 1.0 and b <= 0.70)
        ):
            if param_prior is not None:
                pb = _sigmoid(0.65 * _logit(p_w) + 0.35 * _logit(market_prior))
                pooled.append((tk, min(max(pb, 0.005), 0.995)))
            else:
                pooled.append((tk, p_w))
            continue

        spread = float(a) - float(b)
        is_dsm_pinned = spread <= 0.02 and (
            (b <= 0.01 and a <= 0.03) or (b >= 0.97 and a >= 0.99)
        )
        if locked and obs_is_dsm_confirmed and not is_dsm_pinned:
            w_model = 0.60
        elif spread <= 0.05:
            w_model = 0.03
        else:
            w_model = min(0.35, 0.03 + 0.65 * (spread - 0.05))
        pb = _sigmoid(w_model * _logit(p_w) + (1.0 - w_model) * _logit(market_prior))
        if apply_flb_calibration and 0.03 <= pb <= 0.97:
            pb = _sigmoid(1.08 * _logit(pb))
        pooled.append((tk, min(max(pb, 0.005), 0.995)))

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
    as_of_utc: str | None = None,
) -> dict[str, CalibrationParams]:
    """Require both the training-date cutoff and receipts by as_of_utc (UTC midnight for a date alone)."""
    return _forecast_reader(conn).load_empirical_calibrations(
        _training_clock(before_date_lst, as_of_utc), prior=prior, target_date_lst=before_date_lst,
    )


def load_station_bias_adjustments(
    conn: sqlite3.Connection,
    *,
    calibrations: dict[str, CalibrationParams],
    before_date_lst: str | None = None,
    shrinkage_n: float = 6.0,
    max_abs_bias_f: float = 4.5,
    as_of_utc: str | None = None,
) -> dict[tuple[str, str], float]:
    """Require both the training-date cutoff and receipts by as_of_utc (UTC midnight for a date alone)."""
    return _forecast_reader(conn).load_station_bias_adjustments(
        calibrations, _training_clock(before_date_lst, as_of_utc), target_date_lst=before_date_lst,
        shrinkage_n=shrinkage_n, max_abs_bias_f=max_abs_bias_f,
    )
