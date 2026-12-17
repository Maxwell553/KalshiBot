"""Joint Event Pricing Coherence & Empirical Forecast-Error Covariance Portfolio Sizing.

Provides:
1. Strict cross-bracket probability coherence (`enforce_event_probability_coherence`):
   - Enforces monotonic CDF across cumulative threshold strikes via Pool Adjacent Violators (PAV).
   - Enforces exact Kolmogorov simplex normalization (`sum == 1.0`) across partition brackets.
2. City-day joint High/Low/Rain coherence (`enforce_city_day_joint_coherence`):
   - Prevents incoherent crossings where expected daily High < Low or `P(High < t) > P(Low < t)`.
   - Applies physical diurnal-spread coupling under wet/overcast regimes.
3. Empirical inter-station forecast-error covariance (`estimate_station_error_covariance`):
   - Zero-lookahead shrunk correlation/covariance matrix across stations capturing synoptic
     weather systems spanning adjacent geographic regions (replacing static `STATION_REGIONS`).
4. Correlated Kelly & CVaR portfolio optimization (`optimize_correlated_kelly_cvar`):
   - Solves correlated Kelly weights with Gaussian-copula / Monte-Carlo 95% CVaR cap.
"""

from __future__ import annotations

import math
import random
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence


def _isotonic_non_increasing(values: list[float]) -> list[float]:
    """Pool Adjacent Violators (PAV) projection onto non-increasing sequence `v_0 >= v_1 >= ...`."""
    # Negate -> run non-decreasing PAV -> negate back
    blocks: list[list[float]] = []  # [sum, count]
    for v in values:
        blocks.append([-float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1]])
    out: list[float] = []
    for s, c in blocks:
        avg = -(s / c)
        out.extend([avg] * int(c))
    return out


def _isotonic_non_decreasing(values: list[float]) -> list[float]:
    """Pool Adjacent Violators (PAV) projection onto non-decreasing sequence `v_0 <= v_1 <= ...`."""
    blocks: list[list[float]] = []
    for v in values:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1]])
    out: list[float] = []
    for s, c in blocks:
        avg = s / c
        out.extend([avg] * int(c))
    return out


@dataclass(frozen=True)
class EventBracketQuote:
    ticker: str
    strike_type: str  # "between", "greater", "less"
    floor_strike: float | None
    cap_strike: float | None
    raw_prob: float


def enforce_event_probability_coherence(
    brackets: Sequence[EventBracketQuote],
    *,
    eps: float = 0.001,
) -> dict[str, float]:
    """Enforce strict Kolmogorov partition sum=1 and monotonic CDF across temperature strikes.

    - Partition brackets (`less` tail + `between` interior + `greater` tail) are projected onto
      the probability simplex (`sum == 1.0`) while preserving relative likelihoods.
    - Cumulative threshold ladders (multiple `greater` or multiple `less` strikes) are projected
      via isotonic PAV so `P(T >= k1) >= P(T >= k2)` for `k1 < k2` and `P(T <= k1) <= P(T <= k2)`.
    """
    if not brackets:
        return {}

    clamped = {
        b.ticker: min(max(float(b.raw_prob), eps), 1.0 - eps)
        for b in brackets
    }

    between_b = [b for b in brackets if b.strike_type == "between"]
    greater_b = sorted(
        [b for b in brackets if b.strike_type == "greater" and b.floor_strike is not None],
        key=lambda x: float(x.floor_strike or 0.0),
    )
    less_b = sorted(
        [b for b in brackets if b.strike_type == "less" and b.cap_strike is not None],
        key=lambda x: float(x.cap_strike or 0.0),
    )

    # Case 1: Standard mutually-exclusive partition (1 less tail + N between + 1 greater tail)
    if between_b and len(greater_b) <= 1 and len(less_b) <= 1:
        tot = sum(clamped[b.ticker] for b in brackets)
        if tot > 0.0:
            norm = {b.ticker: clamped[b.ticker] / tot for b in brackets}
            # Preserve exact sum=1.0 after rounding
            keys = [b.ticker for b in brackets]
            rounded = {k: round(norm[k], 6) for k in keys}
            drift = round(1.0 - sum(rounded.values()), 6)
            top_k = max(keys, key=lambda k: rounded[k])
            rounded[top_k] = round(max(eps, rounded[top_k] + drift), 6)
            return rounded

    # Case 2: Cumulative threshold ladder (multiple greater or less strikes) -> enforce monotonic CDF
    out = dict(clamped)
    if len(greater_b) >= 2:
        # Higher strike => lower or equal P(T >= strike) => non-increasing!
        proj = _isotonic_non_increasing([clamped[b.ticker] for b in greater_b])
        for b, pv in zip(greater_b, proj):
            out[b.ticker] = round(min(max(pv, eps), 1.0 - eps), 6)

    if len(less_b) >= 2:
        # Higher strike => higher or equal P(T <= strike) => non-decreasing!
        proj = _isotonic_non_decreasing([clamped[b.ticker] for b in less_b])
        for b, pv in zip(less_b, proj):
            out[b.ticker] = round(min(max(pv, eps), 1.0 - eps), 6)

    return out


def enforce_city_day_joint_coherence(
    *,
    high_mean_f: float,
    high_sigma_f: float,
    low_mean_f: float,
    low_sigma_f: float,
    rain_prob: float,
    min_diurnal_spread_f: float = 2.0,
) -> dict[str, float]:
    """Enforce physical High/Low/Rain joint coherence within a single city-day.

    1. Guarantees `high_mean_f >= low_mean_f + min_diurnal_spread_f` (pulling them symmetrically
       apart if independent model regressions ever cross).
    2. Couples high rain probability (overcast wet regime) with narrower expected diurnal range
       and slightly lower radiative uncertainty when `rain_prob >= 0.70`.
    """
    h_mu = float(high_mean_f)
    l_mu = float(low_mean_f)
    h_sig = max(0.5, float(high_sigma_f))
    l_sig = max(0.5, float(low_sigma_f))
    p_r = min(max(float(rain_prob), 0.0), 1.0)

    if h_mu < l_mu + min_diurnal_spread_f:
        mid = 0.5 * (h_mu + l_mu)
        h_mu = mid + 0.5 * min_diurnal_spread_f
        l_mu = mid - 0.5 * min_diurnal_spread_f

    # Wet/overcast regime damps extreme solar heating & nocturnal radiative cooling
    diurnal = h_mu - l_mu
    if p_r >= 0.70 and diurnal > 16.0:
        damp = 0.10 * ((p_r - 0.70) / 0.30) * (diurnal - 16.0)
        h_mu -= 0.5 * damp
        l_mu += 0.5 * damp

    return {
        "high_mean_f": round(h_mu, 3),
        "high_sigma_f": round(h_sig, 3),
        "low_mean_f": round(l_mu, 3),
        "low_sigma_f": round(l_sig, 3),
        "rain_prob": round(p_r, 4),
    }


# ----------------------------------------------------------------------
# Empirical Inter-Station Forecast-Error Covariance & Correlated Kelly/CVaR
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class EmpiricalCovarianceModel:
    """Shrunk empirical inter-station forecast-error covariance & correlation matrix."""

    stations: tuple[str, ...]
    std_by_station: dict[str, float]
    corr_matrix: dict[tuple[str, str], float]
    cov_matrix: dict[tuple[str, str], float]
    sample_days_used: int

    def correlation(self, s1: str, s2: str, *, default_cross: float = 0.15) -> float:
        a = s1.strip().upper()
        b = s2.strip().upper()
        if a == b:
            return 1.0
        if (a, b) in self.corr_matrix:
            return self.corr_matrix[(a, b)]
        if (b, a) in self.corr_matrix:
            return self.corr_matrix[(b, a)]
        return default_cross


def estimate_station_error_covariance(
    conn: sqlite3.Connection,
    *,
    before_date_lst: str | None = None,
    metric: str = "high",
    shrinkage_lambda: float = 0.25,
    min_overlap_days: int = 3,
) -> EmpiricalCovarianceModel:
    """Estimate zero-lookahead shrunk inter-station forecast-error covariance from historical CLI vs model errors."""
    obs_col = "high_temp_f" if metric == "high" else "low_temp_f"
    mod_col = "max_temp_f" if metric == "high" else "min_temp_f"

    params: list[Any] = []
    date_filter = ""
    if before_date_lst:
        date_filter = " AND c.target_date_lst < ? "
        params.append(before_date_lst)

    rows = conn.execute(
        f"""
        SELECT c.station_icao, c.target_date_lst,
               c.{obs_col} - AVG(m.{mod_col}) AS err_f
        FROM historical_cli_daily c
        JOIN historical_model_daily m
          ON m.station_icao = c.station_icao
         AND m.target_date_lst = c.target_date_lst
        WHERE c.{obs_col} IS NOT NULL
          AND m.{mod_col} IS NOT NULL
          {date_filter}
        GROUP BY c.station_icao, c.target_date_lst
        """,
        params,
    ).fetchall()

    errs_by_station_day: dict[str, dict[str, float]] = defaultdict(dict)
    all_days: set[str] = set()
    for r in rows:
        st = str(r[0]).upper()
        dt = str(r[1])
        errs_by_station_day[st][dt] = float(r[2])
        all_days.add(dt)

    stations = tuple(sorted(errs_by_station_day.keys()))
    lam = min(max(float(shrinkage_lambda), 0.0), 1.0)
    std_by_st: dict[str, float] = {}
    for st in stations:
        vals = list(errs_by_station_day[st].values())
        std_by_st[st] = round(statistics.stdev(vals), 4) if len(vals) >= 2 else 2.5

    corr_mat: dict[tuple[str, str], float] = {}
    cov_mat: dict[tuple[str, str], float] = {}

    for i, s1 in enumerate(stations):
        corr_mat[(s1, s1)] = 1.0
        cov_mat[(s1, s1)] = round(std_by_st[s1] ** 2, 5)
        d1 = errs_by_station_day[s1]
        for s2 in stations[i + 1 :]:
            d2 = errs_by_station_day[s2]
            common = sorted(set(d1.keys()) & set(d2.keys()))
            if len(common) >= min_overlap_days:
                x = [d1[d] for d in common]
                y = [d2[d] for d in common]
                mx, my = statistics.fmean(x), statistics.fmean(y)
                num = sum((a - mx) * (b - my) for a, b in zip(x, y))
                den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
                den_y = math.sqrt(sum((b - my) ** 2 for b in y))
                raw_r = (num / (den_x * den_y)) if (den_x > 1e-9 and den_y > 1e-9) else 0.0
                # Shrink off-diagonal correlation toward 0 to guarantee PSD & low estimation variance
                shrunk_r = max(-0.90, min(0.90, (1.0 - lam) * raw_r))
            else:
                shrunk_r = 0.0
            r_round = round(shrunk_r, 4)
            c_round = round(shrunk_r * std_by_st[s1] * std_by_st[s2], 5)
            corr_mat[(s1, s2)] = r_round
            corr_mat[(s2, s1)] = r_round
            cov_mat[(s1, s2)] = c_round
            cov_mat[(s2, s1)] = c_round

    return EmpiricalCovarianceModel(
        stations=stations,
        std_by_station=std_by_st,
        corr_matrix=corr_mat,
        cov_matrix=cov_mat,
        sample_days_used=len(all_days),
    )


@dataclass(frozen=True)
class CorrelatedTradeCandidate:
    market_ticker: str
    event_ticker: str
    station_icao: str
    side: str  # "bid" or "ask"
    limit_price: float
    win_prob: float  # probability that OUR side wins (p for bid, 1-p for ask)
    cost_per_contract: float
    max_dollars: float


def _invert_symmetric_psd(matrix: list[list[float]], ridge: float = 1e-4) -> list[list[float]]:
    """Pure-Python Gauss-Jordan matrix inverse with ridge regularization (zero numpy dependency)."""
    n = len(matrix)
    aug = [
        [float(matrix[i][j]) + (ridge if i == j else 0.0) for j in range(n)]
        + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            aug[pivot_row][col] = 1e-6
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        aug[col] = [v / piv for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) > 1e-15:
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _cholesky_psd(matrix: list[list[float]], ridge: float = 1e-6) -> list[list[float]]:
    """Pure-Python Cholesky factor L such that L @ L^T ≈ matrix."""
    n = len(matrix)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = matrix[i][i] + ridge - s
                L[i][j] = math.sqrt(max(val, 1e-9))
            else:
                L[i][j] = (matrix[i][j] - s) / max(L[j][j], 1e-9)
    return L


def optimize_correlated_kelly_cvar(
    candidates: Sequence[CorrelatedTradeCandidate],
    *,
    equity_dollars: float,
    cov_model: EmpiricalCovarianceModel | None = None,
    kelly_fraction: float = 0.25,
    max_portfolio_cvar_pct: float = 0.12,
    cvar_alpha: float = 0.95,
    max_total_exposure_pct: float = 0.88,
    mc_scenarios: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Allocate capital across correlated weather bets via Correlated Kelly + 95% CVaR cap.

    Replaces static regional buckets by penalizing simultaneous exposure across empirically
    correlated synoptic stations (e.g., an East Coast cyclone hitting KNYC + KPHL + KBOS + KDCA).
    """
    n = len(candidates)
    eq = max(1.0, float(equity_dollars))
    if n == 0:
        return {
            "allocations_dollars": {},
            "allocations_contracts": {},
            "total_deployed_dollars": 0.0,
            "expected_pnl_dollars": 0.0,
            "portfolio_cvar_dollars": 0.0,
            "cvar_scaled": False,
        }

    # Per-dollar-invested binary return moments:
    # Return R = (1/c - 1) with prob p, and -1 with prob (1-p)
    # E[R] = p/c - 1, Var[R] = p(1-p) / c^2
    mu: list[float] = []
    stds: list[float] = []
    for cand in candidates:
        c = max(0.02, min(0.98, float(cand.cost_per_contract)))
        p = min(max(float(cand.win_prob), 0.005), 0.995)
        mu.append(max(0.0, (p / c) - 1.0))
        stds.append(math.sqrt(p * (1.0 - p)) / c)

    # Build return correlation matrix R_corr and covariance Sigma_R
    corr_mat = [[0.0] * n for _ in range(n)]
    sigma_r = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ci = candidates[i]
        for j in range(n):
            cj = candidates[j]
            if i == j:
                rho = 1.0
            elif ci.event_ticker == cj.event_ticker:
                # Mutually exclusive brackets on same event: selling both is positively correlated;
                # buying two different brackets is negatively correlated
                rho = 0.65 if (ci.side == cj.side) else -0.65
            else:
                base_r = cov_model.correlation(ci.station_icao, cj.station_icao) if cov_model else 0.15
                sign = 1.0 if (ci.side == cj.side) else -1.0
                rho = max(-0.85, min(0.85, sign * base_r))
            corr_mat[i][j] = rho
            sigma_r[i][j] = rho * stds[i] * stds[j]

    # Correlated Kelly fraction vector: w = kelly_fraction * inv(Sigma_R) @ mu
    inv_s = _invert_symmetric_psd(sigma_r, ridge=1e-3)
    raw_w = [
        max(0.0, float(kelly_fraction) * sum(inv_s[i][j] * mu[j] for j in range(n)))
        for i in range(n)
    ]

    # Enforce per-market caps & global exposure cap
    dollars = [
        min(raw_w[i] * eq, max(0.0, float(candidates[i].max_dollars)))
        for i in range(n)
    ]
    max_total = eq * max_total_exposure_pct
    tot_d = sum(dollars)
    if tot_d > max_total and tot_d > 0.0:
        scale = max_total / tot_d
        dollars = [d * scale for d in dollars]

    # Simulate Gaussian-copula correlated binary portfolio losses to compute 95% CVaR
    L = _cholesky_psd(corr_mat, ridge=1e-5)
    rng = random.Random(seed)

    def _norm_cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    def _estimate_cvar(alloc_dollars: list[float]) -> float:
        if sum(alloc_dollars) <= 1e-9:
            return 0.0
        losses: list[float] = []
        for _ in range(mc_scenarios):
            z = [rng.gauss(0.0, 1.0) for _ in range(n)]
            pnl = 0.0
            for i in range(n):
                if alloc_dollars[i] <= 1e-9:
                    continue
                g = sum(L[i][k] * z[k] for k in range(i + 1))
                u = _norm_cdf(g)
                c = max(0.02, min(0.98, float(candidates[i].cost_per_contract)))
                if u <= candidates[i].win_prob:
                    pnl += alloc_dollars[i] * ((1.0 / c) - 1.0)
                else:
                    pnl -= alloc_dollars[i]
            losses.append(-pnl)
        losses.sort(reverse=True)
        tail_n = max(1, int(math.ceil((1.0 - cvar_alpha) * len(losses))))
        return max(0.0, statistics.fmean(losses[:tail_n]))

    cvar_budget = eq * max_portfolio_cvar_pct
    cvar = _estimate_cvar(dollars)
    cvar_scaled = False
    if cvar > cvar_budget and cvar > 1e-9:
        scale = cvar_budget / cvar
        dollars = [d * scale for d in dollars]
        cvar = cvar * scale
        cvar_scaled = True

    alloc_dollars_map: dict[str, float] = {}
    alloc_contracts_map: dict[str, int] = {}
    exp_pnl = 0.0
    for i, cand in enumerate(candidates):
        c = max(0.02, min(0.98, float(cand.cost_per_contract)))
        cts = int(math.floor(dollars[i] / c))
        used_d = round(cts * c, 2)
        alloc_contracts_map[cand.market_ticker] = cts
        alloc_dollars_map[cand.market_ticker] = used_d
        exp_pnl += used_d * mu[i]

    return {
        "allocations_dollars": alloc_dollars_map,
        "allocations_contracts": alloc_contracts_map,
        "total_deployed_dollars": round(sum(alloc_dollars_map.values()), 2),
        "expected_pnl_dollars": round(exp_pnl, 2),
        "portfolio_cvar_dollars": round(cvar, 2),
        "cvar_budget_dollars": round(cvar_budget, 2),
        "cvar_scaled": cvar_scaled,
    }
