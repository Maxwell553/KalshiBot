"""Offline forecast research on captured `trade_decisions` history.

Evaluates ONE fixed, un-tuned alternative weather probability signal:
    a conservative log-odds blend of captured market midpoint (75%) and
    captured model probability (25%), compared against the standalone captured
    `model` and `market` probabilities on subsequent disjoint dates.

Scope and assumptions:
- Opens SQLite strictly read-only (`mode=ro`, `PRAGMA query_only = ON`).
- Reads captured inputs EXCLUSIVELY from `trade_decisions` (zero joins to
  `markets`, `market_snapshots`, forecast/MOS/observation tables, or any
  revised/mutable feature table).
- Reads official final outcomes EXCLUSIVELY from `settlements` (`result` in
  `{'yes', 'no'}`), joined ONLY during the post-signal scoring stage.
- Selects at most ONE observation per `(target_date_lst, market_ticker)` at a
  predetermined pre-day UTC horizon (`target_date_lst T00:00:00Z` with a fixed
  12-hour lookback window), strictly before the target LST meteorological day
  begins in every US timezone.
- Evaluates net returns ONLY via hypothetical 1-contract crossing-spread
  (taker) trades against the captured displayed `yes_bid`/`yes_ask` minus exact
  Kalshi taker fees (`compute_taker_fee`). Zero fabricated maker fills and zero
  parameter tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from kalshi_weather.fees import compute_taker_fee

# ---------------------------------------------------------------------------
# Fixed, predetermined research parameters (never tuned on outcomes)
# ---------------------------------------------------------------------------
FIXED_BLEND_MODEL_WEIGHT: float = 0.25  # Conservative: 75% market / 25% model in log-odds
FIXED_HORIZON_OFFSET_HOURS: float = 0.0  # target_date_lst T00:00:00Z (pre-day across all US LST zones)
FIXED_LOOKBACK_WINDOW_HOURS: float = 12.0  # [horizon - 12h, horizon]
FIXED_PROB_CLIP_EPS: float = 0.005
FIXED_TIGHT_TWO_SIDED_MAX_SPREAD: float = 0.20
FIXED_TAKER_MIN_NET_EDGE: float = 0.02  # $0.02/contract minimum expected net-of-fee edge
FIXED_CALIBRATION_BINS: int = 10


@dataclass(frozen=True)
class ResearchSpec:
    """Immutable, predetermined specification for the offline alpha comparison."""

    blend_model_weight: float = FIXED_BLEND_MODEL_WEIGHT
    horizon_offset_hours: float = FIXED_HORIZON_OFFSET_HOURS
    lookback_window_hours: float = FIXED_LOOKBACK_WINDOW_HOURS
    prob_clip_eps: float = FIXED_PROB_CLIP_EPS
    tight_two_sided_max_spread: float = FIXED_TIGHT_TWO_SIDED_MAX_SPREAD
    taker_min_net_edge: float = FIXED_TAKER_MIN_NET_EDGE
    calibration_bins: int = FIXED_CALIBRATION_BINS

    def __post_init__(self) -> None:
        if not (0.0 < self.blend_model_weight < 1.0):
            raise ValueError(f"blend_model_weight must be in (0, 1), got {self.blend_model_weight}")
        if self.lookback_window_hours <= 0.0:
            raise ValueError(f"lookback_window_hours must be > 0, got {self.lookback_window_hours}")
        if not (0.0 < self.prob_clip_eps < 0.25):
            raise ValueError(f"prob_clip_eps must be in (0, 0.25), got {self.prob_clip_eps}")
        if not (0.0 < self.tight_two_sided_max_spread <= 1.0):
            raise ValueError(
                f"tight_two_sided_max_spread must be in (0, 1], got {self.tight_two_sided_max_spread}"
            )
        if self.taker_min_net_edge < 0.0:
            raise ValueError(f"taker_min_net_edge must be >= 0, got {self.taker_min_net_edge}")
        if self.calibration_bins < 2:
            raise ValueError(f"calibration_bins must be >= 2, got {self.calibration_bins}")


@dataclass(frozen=True)
class CapturedDecisionRow:
    """Raw captured row read directly from `trade_decisions`."""

    decision_id: int
    decision_ts: str
    market_ticker: str
    series_ticker: str
    event_ticker: str
    station_icao: str
    region: str
    target_date_lst: str
    model_prob: float
    yes_bid: float
    yes_ask: float
    dry_run: int


@dataclass(frozen=True)
class HorizonObservation:
    """Single selected pre-horizon observation for one market (zero outcome fields)."""

    decision_id: int
    decision_ts: str
    horizon_ts: str
    lag_hours: float
    market_ticker: str
    series_ticker: str
    event_ticker: str
    station_icao: str
    region: str
    target_date_lst: str
    yes_bid: float
    yes_ask: float
    spread: float
    quote_regime: str  # "two_sided", "one_sided", "empty"
    is_tight_two_sided: bool
    p_model: float
    p_market: float
    p_blend: float
    dry_run: int


@dataclass(frozen=True)
class ExecutableTradeDecision:
    """Hypothetical 1-contract taker decision against captured quote (zero outcome fields)."""

    market_ticker: str
    target_date_lst: str
    event_ticker: str
    estimator: str  # "model", "market", "blend"
    side: str | None  # "buy_yes", "sell_yes", or None (no trade)
    exec_yes_price: float | None
    taker_fee: float
    expected_net_ev: float
    capital_at_risk: float


# ---------------------------------------------------------------------------
# Pure math helpers
# ---------------------------------------------------------------------------
def parse_utc_iso(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into a timezone-aware UTC datetime."""
    cleaned = str(ts).strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        raise ValueError("Decision timestamp missing timezone")
    return dt.astimezone(timezone.utc)


def format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def horizon_utc_for_date(target_date_lst: str, offset_hours: float = FIXED_HORIZON_OFFSET_HOURS) -> datetime:
    """Compute the predetermined UTC cutoff timestamp for a `target_date_lst` date."""
    d = date.fromisoformat(target_date_lst)
    base = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=timezone.utc)
    return base + timedelta(hours=offset_hours)


def clip_prob(p: float, eps: float = FIXED_PROB_CLIP_EPS) -> float:
    return min(max(float(p), eps), 1.0 - eps)


def _logit(p: float, eps: float = FIXED_PROB_CLIP_EPS) -> float:
    q = clip_prob(p, eps=eps)
    return math.log(q / (1.0 - q))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def compute_conservative_blend_prob(
    *,
    model_prob: float,
    market_prob: float,
    model_weight: float = FIXED_BLEND_MODEL_WEIGHT,
    eps: float = FIXED_PROB_CLIP_EPS,
) -> float:
    """Compute fixed conservative log-odds blend of market and model probabilities.

    `logit(p_blend) = (1 - model_weight) * logit(p_market) + model_weight * logit(p_model)`.
    Default `model_weight = 0.25` anchors 75% to market consensus and 25% to model.
    """
    if not (0.0 < model_weight < 1.0):
        raise ValueError(f"model_weight must be in (0, 1), got {model_weight}")
    z = (1.0 - model_weight) * _logit(market_prob, eps=eps) + model_weight * _logit(model_prob, eps=eps)
    return clip_prob(_sigmoid(z), eps=eps)


def classify_quote_regime(yes_bid: float, yes_ask: float) -> str:
    """Classify a captured `(yes_bid, yes_ask)` quote strictly from its own values."""
    if yes_bid <= 0.0 and yes_ask >= 1.0:
        return "empty"
    if yes_bid > 0.0 and yes_ask < 1.0 and yes_ask >= yes_bid:
        return "two_sided"
    return "one_sided"


# ---------------------------------------------------------------------------
# Strict read-only SQLite access (zero writes, zero joins to revised features)
# ---------------------------------------------------------------------------
def open_readonly_sqlite(db_path: Path | str) -> sqlite3.Connection:
    """Open an existing SQLite database strictly in read-only mode."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"SQLite database does not exist: {path}")
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def load_captured_trade_decisions(conn: sqlite3.Connection) -> list[CapturedDecisionRow]:
    """Load captured input rows EXCLUSIVELY from `trade_decisions`."""
    rows = conn.execute(
        """
        SELECT
            decision_id,
            decision_ts,
            market_ticker,
            series_ticker,
            COALESCE(event_ticker, '') AS event_ticker,
            COALESCE(station_icao, '') AS station_icao,
            COALESCE(region, '') AS region,
            target_date_lst,
            model_prob,
            yes_bid,
            yes_ask,
            COALESCE(dry_run, 0) AS dry_run
        FROM trade_decisions
        WHERE dry_run = 0 AND target_date_lst IS NOT NULL
          AND decision_ts IS NOT NULL
          AND market_ticker IS NOT NULL
          AND model_prob IS NOT NULL
          AND yes_bid IS NOT NULL
          AND yes_ask IS NOT NULL
        ORDER BY decision_ts ASC, decision_id ASC
        """
    ).fetchall()

    out: list[CapturedDecisionRow] = []
    for r in rows:
        bid = float(r["yes_bid"])
        ask = float(r["yes_ask"])
        mp = float(r["model_prob"])
        if not (0.0 <= bid <= ask <= 1.0) or not (0.0 <= mp <= 1.0):
            continue
        out.append(
            CapturedDecisionRow(
                decision_id=int(r["decision_id"]),
                decision_ts=str(r["decision_ts"]),
                market_ticker=str(r["market_ticker"]),
                series_ticker=str(r["series_ticker"] or ""),
                event_ticker=str(r["event_ticker"] or ""),
                station_icao=str(r["station_icao"] or ""),
                region=str(r["region"] or ""),
                target_date_lst=str(r["target_date_lst"]),
                model_prob=mp,
                yes_bid=bid,
                yes_ask=ask,
                dry_run=int(r["dry_run"]),
            )
        )
    return out


def load_official_settlement_outcomes(conn: sqlite3.Connection) -> dict[str, int]:
    """Load official binary final outcomes (`yes` -> 1, `no` -> 0) ONLY from `settlements`.

    This function is called ONLY during the post-signal scoring step.
    """
    rows = conn.execute(
        """
        SELECT market_ticker, LOWER(TRIM(result)) AS res
        FROM settlements
        WHERE market_ticker IS NOT NULL
          AND LOWER(TRIM(COALESCE(result, ''))) IN ('yes', 'no')
        """
    ).fetchall()
    return {str(r["market_ticker"]): (1 if str(r["res"]) == "yes" else 0) for r in rows}


# ---------------------------------------------------------------------------
# Leak-free horizon selection & signal generation (NO outcome access)
# ---------------------------------------------------------------------------
def select_horizon_observations(
    rows: Sequence[CapturedDecisionRow],
    spec: ResearchSpec = ResearchSpec(),
) -> tuple[list[HorizonObservation], dict[str, dict[str, Any]]]:
    """Select at most ONE captured observation per `(target_date_lst, market_ticker)` at the fixed horizon.

    Strictly causal: for each market on date `d`, considers ONLY rows with
    `horizon_utc(d) - lookback_window <= decision_ts <= horizon_utc(d)`, and selects
    the single latest row by `(decision_ts, decision_id)`. Any row with
    `decision_ts > horizon_utc(d)` is ignored completely.

    Returns `(observations, date_coverage_audit)`.
    """
    all_markets_by_date: dict[str, set[str]] = defaultdict(set)
    min_ts_by_date: dict[str, str] = {}
    max_ts_by_date: dict[str, str] = {}
    best_by_key: dict[tuple[str, str], tuple[datetime, int, CapturedDecisionRow, datetime]] = {}

    for row in rows:
        dt_str = row.target_date_lst
        all_markets_by_date[dt_str].add(row.market_ticker)
        if dt_str not in min_ts_by_date or row.decision_ts < min_ts_by_date[dt_str]:
            min_ts_by_date[dt_str] = row.decision_ts
        if dt_str not in max_ts_by_date or row.decision_ts > max_ts_by_date[dt_str]:
            max_ts_by_date[dt_str] = row.decision_ts

        h_dt = horizon_utc_for_date(dt_str, spec.horizon_offset_hours)
        w_start = h_dt - timedelta(hours=spec.lookback_window_hours)
        obs_dt = parse_utc_iso(row.decision_ts)

        # Strict causal gate: never allow decision_ts > horizon_ts
        if obs_dt > h_dt or obs_dt < w_start:
            continue

        key = (dt_str, row.market_ticker)
        prev = best_by_key.get(key)
        if prev is None or (obs_dt, row.decision_id) > (prev[0], prev[1]):
            best_by_key[key] = (obs_dt, row.decision_id, row, h_dt)

    observations: list[HorizonObservation] = []
    obs_count_by_date: dict[str, int] = defaultdict(int)
    for (dt_str, _ticker), (obs_dt, _did, row, h_dt) in sorted(best_by_key.items()):
        spread = round(row.yes_ask - row.yes_bid, 6)
        regime = classify_quote_regime(row.yes_bid, row.yes_ask)
        is_tight_2s = regime == "two_sided" and spread <= spec.tight_two_sided_max_spread + 1e-12
        p_model = clip_prob(row.model_prob, eps=spec.prob_clip_eps)
        p_market = clip_prob(0.5 * (row.yes_bid + row.yes_ask), eps=spec.prob_clip_eps)
        p_blend = compute_conservative_blend_prob(
            model_prob=p_model,
            market_prob=p_market,
            model_weight=spec.blend_model_weight,
            eps=spec.prob_clip_eps,
        )
        lag_hours = max(0.0, (h_dt - obs_dt).total_seconds() / 3600.0)
        observations.append(
            HorizonObservation(
                decision_id=row.decision_id,
                decision_ts=row.decision_ts,
                horizon_ts=format_utc_iso(h_dt),
                lag_hours=round(lag_hours, 4),
                market_ticker=row.market_ticker,
                series_ticker=row.series_ticker,
                event_ticker=row.event_ticker,
                station_icao=row.station_icao,
                region=row.region,
                target_date_lst=dt_str,
                yes_bid=row.yes_bid,
                yes_ask=row.yes_ask,
                spread=spread,
                quote_regime=regime,
                is_tight_two_sided=is_tight_2s,
                p_model=p_model,
                p_market=p_market,
                p_blend=p_blend,
                dry_run=row.dry_run,
            )
        )
        obs_count_by_date[dt_str] += 1

    date_coverage: dict[str, dict[str, Any]] = {}
    for dt_str in sorted(all_markets_by_date):
        h_dt = horizon_utc_for_date(dt_str, spec.horizon_offset_hours)
        date_coverage[dt_str] = {
            "target_date_lst": dt_str,
            "horizon_ts": format_utc_iso(h_dt),
            "total_markets_in_trade_decisions": len(all_markets_by_date[dt_str]),
            "markets_observed_at_horizon": obs_count_by_date.get(dt_str, 0),
            "min_decision_ts": min_ts_by_date[dt_str],
            "max_decision_ts": max_ts_by_date[dt_str],
        }

    return observations, date_coverage


def evaluate_executable_taker_decision(
    obs: HorizonObservation,
    *,
    estimator: str,
    min_net_edge: float = FIXED_TAKER_MIN_NET_EDGE,
) -> ExecutableTradeDecision:
    """Decide a hypothetical 1-contract crossing-spread (taker) trade against captured quotes.

    Uses ONLY `obs` (zero outcome information) and exact Kalshi taker fees.
    Never fabricates passive maker fills.
    """
    if estimator == "model":
        p_hat = obs.p_model
    elif estimator == "market":
        p_hat = obs.p_market
    elif estimator == "blend":
        p_hat = obs.p_blend
    else:
        raise ValueError(f"Unknown estimator: {estimator!r}")

    buy_yes_ev = -math.inf
    buy_yes_fee = 0.0
    if 0.0 < obs.yes_ask < 1.0:
        buy_yes_fee = float(compute_taker_fee(1, obs.yes_ask))
        buy_yes_ev = (p_hat - obs.yes_ask) - buy_yes_fee

    sell_yes_ev = -math.inf
    sell_yes_fee = 0.0
    if 0.0 < obs.yes_bid < 1.0:
        sell_yes_fee = float(compute_taker_fee(1, obs.yes_bid))
        sell_yes_ev = (obs.yes_bid - p_hat) - sell_yes_fee

    if buy_yes_ev >= min_net_edge and buy_yes_ev >= sell_yes_ev:
        return ExecutableTradeDecision(
            market_ticker=obs.market_ticker,
            target_date_lst=obs.target_date_lst,
            event_ticker=obs.event_ticker,
            estimator=estimator,
            side="buy_yes",
            exec_yes_price=obs.yes_ask,
            taker_fee=buy_yes_fee,
            expected_net_ev=round(buy_yes_ev, 6),
            capital_at_risk=round(obs.yes_ask + buy_yes_fee, 6),
        )
    if sell_yes_ev >= min_net_edge and sell_yes_ev > buy_yes_ev:
        return ExecutableTradeDecision(
            market_ticker=obs.market_ticker,
            target_date_lst=obs.target_date_lst,
            event_ticker=obs.event_ticker,
            estimator=estimator,
            side="sell_yes",
            exec_yes_price=obs.yes_bid,
            taker_fee=sell_yes_fee,
            expected_net_ev=round(sell_yes_ev, 6),
            capital_at_risk=round((1.0 - obs.yes_bid) + sell_yes_fee, 6),
        )

    return ExecutableTradeDecision(
        market_ticker=obs.market_ticker,
        target_date_lst=obs.target_date_lst,
        event_ticker=obs.event_ticker,
        estimator=estimator,
        side=None,
        exec_yes_price=None,
        taker_fee=0.0,
        expected_net_ev=0.0,
        capital_at_risk=0.0,
    )


def verify_future_observation_invariance(
    rows: Sequence[CapturedDecisionRow],
    *,
    cutoff_target_date_lst: str,
    spec: ResearchSpec = ResearchSpec(),
) -> bool:
    """Verify bit-for-bit invariance of observations and trade decisions to future rows.

    Compares the output on the full dataset (filtered to dates `<= cutoff_target_date_lst`)
    against the output when ALL future rows — both rows with `target_date_lst > cutoff_target_date_lst`
    and rows with `decision_ts > horizon_utc(target_date_lst)` — are removed before selection.
    """
    full_obs, _ = select_horizon_observations(rows, spec=spec)
    full_scoped = [o for o in full_obs if o.target_date_lst <= cutoff_target_date_lst]

    past_only_rows = [
        r
        for r in rows
        if r.target_date_lst <= cutoff_target_date_lst
        and parse_utc_iso(r.decision_ts)
        <= horizon_utc_for_date(r.target_date_lst, spec.horizon_offset_hours)
    ]
    past_obs, _ = select_horizon_observations(past_only_rows, spec=spec)

    if full_scoped != past_obs:
        return False

    for est in ("model", "market", "blend"):
        d_full = [
            evaluate_executable_taker_decision(o, estimator=est, min_net_edge=spec.taker_min_net_edge)
            for o in full_scoped
        ]
        d_past = [
            evaluate_executable_taker_decision(o, estimator=est, min_net_edge=spec.taker_min_net_edge)
            for o in past_obs
        ]
        if d_full != d_past:
            return False

    return True


# ---------------------------------------------------------------------------
# Post-signal scoring: proper scoring rules, calibration, clustered SE, taker PnL
# ---------------------------------------------------------------------------
def binary_log_loss(p: float, y: int, eps: float = FIXED_PROB_CLIP_EPS) -> float:
    q = clip_prob(p, eps=eps)
    return -(math.log(q) if y == 1 else math.log(1.0 - q))


def brier_score(p: float, y: int) -> float:
    return (float(p) - float(y)) ** 2


def compute_calibration_summary(
    probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    num_bins: int = FIXED_CALIBRATION_BINS,
) -> dict[str, Any]:
    """Compute ECE, mean bias, and fixed-width calibration bin table."""
    n = len(probs)
    if n == 0:
        return {
            "n": 0,
            "mean_pred": None,
            "mean_outcome": None,
            "calibration_bias": None,
            "ece": None,
            "bins": [],
        }

    buckets: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
    for p, y in zip(probs, outcomes):
        idx = min(num_bins - 1, max(0, int(p * num_bins)))
        buckets[idx].append((p, y))

    bins_out: list[dict[str, Any]] = []
    ece = 0.0
    for i, items in enumerate(buckets):
        lo = i / num_bins
        hi = (i + 1) / num_bins
        cnt = len(items)
        if cnt == 0:
            bins_out.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == num_bins - 1 else ')'}",
                    "count": 0,
                    "mean_pred": None,
                    "empirical_rate": None,
                    "gap": None,
                }
            )
            continue
        mp = sum(x[0] for x in items) / cnt
        mr = sum(x[1] for x in items) / cnt
        gap = mp - mr
        ece += (cnt / n) * abs(gap)
        bins_out.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if i == num_bins - 1 else ')'}",
                "count": cnt,
                "mean_pred": round(mp, 5),
                "empirical_rate": round(mr, 5),
                "gap": round(gap, 5),
            }
        )

    mean_pred = sum(probs) / n
    mean_out = sum(outcomes) / n
    return {
        "n": n,
        "mean_pred": round(mean_pred, 5),
        "mean_outcome": round(mean_out, 5),
        "calibration_bias": round(mean_pred - mean_out, 5),
        "ece": round(ece, 5),
        "bins": bins_out,
    }


def _paired_cluster_stats(
    diffs: Sequence[float],
    cluster_keys: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Compute paired mean difference plus market-level and event-clustered SE / 95% CI."""
    n = len(diffs)
    if n == 0:
        return {
            "n_markets": 0,
            "n_event_clusters": 0,
            "mean_diff": None,
            "market_se": None,
            "event_cluster_se": None,
            "event_cluster_ci95": None,
        }
    mean_d = sum(diffs) / n
    if n > 1:
        var_m = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se_m = math.sqrt(var_m / n)
    else:
        se_m = None

    by_cluster: dict[tuple[str, str], list[float]] = defaultdict(list)
    for d, ck in zip(diffs, cluster_keys):
        by_cluster[ck].append(d)

    # Cluster-robust SE for ratio mean (sum_c sum_{i in c} (d_i - mean_d))^2 / n^2 * G/(G-1)
    g = len(by_cluster)
    if g > 1:
        cluster_resid_sums = [sum(val - mean_d for val in vals) for vals in by_cluster.values()]
        var_c = (g / (g - 1)) * sum(s * s for s in cluster_resid_sums) / (n * n)
        se_c = math.sqrt(var_c)
        ci95 = [round(mean_d - 1.96 * se_c, 6), round(mean_d + 1.96 * se_c, 6)]
    else:
        se_c = None
        ci95 = None

    return {
        "n_markets": n,
        "n_event_clusters": g,
        "mean_diff": round(mean_d, 6),
        "market_se": round(se_m, 6) if se_m is not None else None,
        "event_cluster_se": round(se_c, 6) if se_c is not None else None,
        "event_cluster_ci95": ci95,
    }


def score_cohort(
    observations: Sequence[HorizonObservation],
    outcomes_by_ticker: dict[str, int],
    spec: ResearchSpec = ResearchSpec(),
) -> dict[str, Any]:
    """Score `model`, `market`, and `blend` on a cohort of observations using official outcomes."""
    scored_obs: list[tuple[HorizonObservation, int]] = []
    missing_tickers: list[str] = []
    for obs in observations:
        y = outcomes_by_ticker.get(obs.market_ticker)
        if y is None:
            missing_tickers.append(obs.market_ticker)
        else:
            scored_obs.append((obs, y))

    n_scored = len(scored_obs)
    if n_scored == 0:
        return {
            "n_observed": len(observations),
            "n_scored": 0,
            "n_missing_outcomes": len(missing_tickers),
            "missing_outcome_tickers": sorted(missing_tickers),
            "estimators": {},
            "paired_comparisons": {},
        }

    outcomes = [y for _, y in scored_obs]
    clusters = [(obs.target_date_lst, obs.event_ticker or obs.market_ticker) for obs, _ in scored_obs]

    est_metrics: dict[str, dict[str, Any]] = {}
    ll_by_est: dict[str, list[float]] = {}
    brier_by_est: dict[str, list[float]] = {}

    for est, attr in (("model", "p_model"), ("market", "p_market"), ("blend", "p_blend")):
        probs = [getattr(obs, attr) for obs, _ in scored_obs]
        lls = [binary_log_loss(p, y, eps=spec.prob_clip_eps) for p, y in zip(probs, outcomes)]
        brs = [brier_score(p, y) for p, y in zip(probs, outcomes)]
        ll_by_est[est] = lls
        brier_by_est[est] = brs

        # Hypothetical 1-contract taker trades (zero fabricated maker fills)
        n_trades = 0
        n_buy_yes = 0
        n_sell_yes = 0
        n_wins = 0
        total_gross_pnl = 0.0
        total_fees = 0.0
        total_net_pnl = 0.0
        total_capital_at_risk = 0.0
        total_expected_net_ev = 0.0
        pnl_by_event: dict[tuple[str, str], float] = defaultdict(float)

        for obs, y in scored_obs:
            dec = evaluate_executable_taker_decision(
                obs, estimator=est, min_net_edge=spec.taker_min_net_edge
            )
            if dec.side is None or dec.exec_yes_price is None:
                continue
            n_trades += 1
            if dec.side == "buy_yes":
                n_buy_yes += 1
                gross = float(y) - dec.exec_yes_price
                won = y == 1
            else:
                n_sell_yes += 1
                gross = dec.exec_yes_price - float(y)
                won = y == 0
            net = gross - dec.taker_fee
            if won:
                n_wins += 1
            total_gross_pnl += gross
            total_fees += dec.taker_fee
            total_net_pnl += net
            total_capital_at_risk += dec.capital_at_risk
            total_expected_net_ev += dec.expected_net_ev
            pnl_by_event[(obs.target_date_lst, obs.event_ticker or obs.market_ticker)] += net

        est_metrics[est] = {
            "log_loss": round(sum(lls) / n_scored, 6),
            "brier_score": round(sum(brs) / n_scored, 6),
            "calibration": compute_calibration_summary(
                probs, outcomes, num_bins=spec.calibration_bins
            ),
            "executable_taker": {
                "n_trades": n_trades,
                "n_buy_yes": n_buy_yes,
                "n_sell_yes": n_sell_yes,
                "win_rate": round(n_wins / n_trades, 4) if n_trades > 0 else None,
                "total_gross_pnl_dollars": round(total_gross_pnl, 4),
                "total_taker_fees_dollars": round(total_fees, 4),
                "total_net_pnl_dollars": round(total_net_pnl, 4),
                "total_expected_net_ev_dollars": round(total_expected_net_ev, 4),
                "total_capital_at_risk_dollars": round(total_capital_at_risk, 4),
                "net_roi_on_capital": (
                    round(total_net_pnl / total_capital_at_risk, 5)
                    if total_capital_at_risk > 0.0
                    else None
                ),
                "mean_net_pnl_per_trade_dollars": (
                    round(total_net_pnl / n_trades, 5) if n_trades > 0 else None
                ),
                "n_traded_event_clusters": len(pnl_by_event),
            },
        }

    paired = {
        "blend_minus_model_log_loss": _paired_cluster_stats(
            [b - m for b, m in zip(ll_by_est["blend"], ll_by_est["model"])],
            clusters,
        ),
        "blend_minus_market_log_loss": _paired_cluster_stats(
            [b - mk for b, mk in zip(ll_by_est["blend"], ll_by_est["market"])],
            clusters,
        ),
        "model_minus_market_log_loss": _paired_cluster_stats(
            [m - mk for m, mk in zip(ll_by_est["model"], ll_by_est["market"])],
            clusters,
        ),
        "blend_minus_model_brier": _paired_cluster_stats(
            [b - m for b, m in zip(brier_by_est["blend"], brier_by_est["model"])],
            clusters,
        ),
        "blend_minus_market_brier": _paired_cluster_stats(
            [b - mk for b, mk in zip(brier_by_est["blend"], brier_by_est["market"])],
            clusters,
        ),
    }

    return {
        "n_observed": len(observations),
        "n_scored": n_scored,
        "n_missing_outcomes": len(missing_tickers),
        "missing_outcome_tickers": sorted(missing_tickers),
        "yes_base_rate": round(sum(outcomes) / n_scored, 5),
        "estimators": est_metrics,
        "paired_comparisons": paired,
    }


def _filter_cohorts(observations: Sequence[HorizonObservation]) -> dict[str, list[HorizonObservation]]:
    """Partition observations into predetermined, non-overlapping-bias quote-quality cohorts."""
    return {
        "all_markets": list(observations),
        "non_empty_books": [o for o in observations if o.quote_regime != "empty"],
        "two_sided_books": [o for o in observations if o.quote_regime == "two_sided"],
        "tight_two_sided_books": [o for o in observations if o.is_tight_two_sided],
    }


def run_alpha_research(
    db_path: Path | str,
    *,
    spec: ResearchSpec = ResearchSpec(),
) -> dict[str, Any]:
    """Execute the full offline alpha research on a read-only SQLite database."""
    conn = open_readonly_sqlite(db_path)
    try:
        captured_rows = load_captured_trade_decisions(conn)
        outcomes_by_ticker = load_official_settlement_outcomes(conn)
    finally:
        conn.close()

    observations, date_coverage = select_horizon_observations(captured_rows, spec=spec)

    # Group observations by disjoint target_date_lst
    obs_by_date: dict[str, list[HorizonObservation]] = defaultdict(list)
    for obs in observations:
        obs_by_date[obs.target_date_lst].append(obs)

    # Check future-observation invariance at every observed date boundary
    invariance_checks: dict[str, bool] = {}
    for dt_str in sorted(obs_by_date):
        invariance_checks[dt_str] = verify_future_observation_invariance(
            captured_rows,
            cutoff_target_date_lst=dt_str,
            spec=spec,
        )

    # Per-date disjoint audit & scores
    by_date: dict[str, Any] = {}
    settled_dates: list[str] = []
    unsettled_dates: list[str] = []
    pre_horizon_absent_dates: list[str] = []
    total_missing_outcomes = 0

    for dt_str, cov in date_coverage.items():
        day_obs = obs_by_date.get(dt_str, [])
        if not day_obs:
            pre_horizon_absent_dates.append(dt_str)
            by_date[dt_str] = {
                "coverage": cov,
                "status": "no_observations_at_horizon",
                "cohorts": {},
            }
            continue

        day_cohorts = {
            cname: score_cohort(cobs, outcomes_by_ticker, spec=spec)
            for cname, cobs in _filter_cohorts(day_obs).items()
        }
        all_info = day_cohorts["all_markets"]
        total_missing_outcomes += int(all_info["n_missing_outcomes"])

        if all_info["n_scored"] > 0:
            settled_dates.append(dt_str)
            status = (
                "settled_complete"
                if all_info["n_missing_outcomes"] == 0
                else "settled_partial"
            )
        else:
            unsettled_dates.append(dt_str)
            status = "unsettled_no_outcomes"

        regime_counts = {
            "two_sided": sum(1 for o in day_obs if o.quote_regime == "two_sided"),
            "tight_two_sided": sum(1 for o in day_obs if o.is_tight_two_sided),
            "one_sided": sum(1 for o in day_obs if o.quote_regime == "one_sided"),
            "empty": sum(1 for o in day_obs if o.quote_regime == "empty"),
        }
        lags = [o.lag_hours for o in day_obs]
        by_date[dt_str] = {
            "coverage": cov,
            "status": status,
            "quote_regimes": regime_counts,
            "lag_hours_range": [round(min(lags), 3), round(max(lags), 3)],
            "cohorts": day_cohorts,
        }

    # Pooled evaluation across ALL observations at the horizon (only settled rows enter scores;
    # missing outcomes are explicitly counted & reported).
    pooled_cohorts = {
        cname: score_cohort(cobs, outcomes_by_ticker, spec=spec)
        for cname, cobs in _filter_cohorts(observations).items()
    }

    # Evidence limitations explicitly enumerated from the measured sample
    settled_obs = [o for o in observations if o.market_ticker in outcomes_by_ticker]
    empty_share = (
        sum(1 for o in settled_obs if o.quote_regime == "empty") / len(settled_obs)
        if settled_obs
        else 0.0
    )
    tight_share = (
        sum(1 for o in settled_obs if o.is_tight_two_sided) / len(settled_obs)
        if settled_obs
        else 0.0
    )
    limitations = [
        (
            f"Very small number of disjoint settled target dates at the pre-day horizon: "
            f"{len(settled_dates)} settled date(s) ({', '.join(settled_dates) or 'none'}), "
            f"{len(unsettled_dates)} unsettled date(s) ({', '.join(unsettled_dates) or 'none'}), "
            f"and {len(pre_horizon_absent_dates)} date(s) with no pre-horizon logging "
            f"({', '.join(pre_horizon_absent_dates) or 'none'}). Statistical power across "
            "independent synoptic weather regimes is severely limited."
        ),
        (
            "Quotes in `trade_decisions` come from the Kalshi Demo orderbook rather than deep "
            f"Production liquidity: among settled pre-horizon observations, {empty_share:.1%} "
            f"had empty 0.00/1.00 books and only {tight_share:.1%} had tight two-sided books "
            f"(spread <= {spec.tight_two_sided_max_spread:.2f}). Midpoint prices on wide/empty "
            "Demo books do not represent efficient Production market consensus."
        ),
        (
            "Captured `model_prob` in `trade_decisions` is the runtime `p_fair` logged by "
            "`demo_trader.py`, which in live cycles may already incorporate runtime Bayesian "
            "shrinkage toward the traded or reference book. Consequently, the observed `model` "
            "series is not guaranteed to be a pure unblended meteorological prior across all cycles."
        ),
        (
            "Daemon capture gaps cause uneven observation staleness across dates (for example, "
            "a 7.5-hour lag before 00:00Z on dates where logging paused mid-afternoon). This "
            "changes forecast lead time across dates even under a fixed UTC horizon."
        ),
        (
            "Hypothetical net-return measurements assume 1-contract top-of-book taker execution at "
            "the captured displayed `yes_bid`/`yes_ask` minus exact Kalshi taker fees, because "
            "`trade_decisions` does not log displayed size or trade-tape consumption. Maker fills "
            "are intentionally NOT fabricated, and real-money slippage/queue risk is unmeasured here."
        ),
        (
            "Markets within the same `(target_date_lst, event_ticker)` bracket partition are "
            "mutually exclusive and synoptically correlated across neighboring stations; "
            "event-clustered standard errors are reported, and day-level independence is limited "
            "to the number of disjoint dates."
        ),
    ]

    return {
        "db_path": str(Path(db_path).resolve()),
        "live_authorized": False,
        "execution_verified": False,
        "input_availability_verified": False,
        "spec": asdict(spec),
        "total_trade_decisions_rows_read": len(captured_rows),
        "total_horizon_observations": len(observations),
        "settled_dates": settled_dates,
        "unsettled_dates": unsettled_dates,
        "pre_horizon_absent_dates": pre_horizon_absent_dates,
        "total_missing_outcomes_at_horizon": total_missing_outcomes,
        "future_observation_invariance_passed": bool(invariance_checks) and all(invariance_checks.values()),
        "future_observation_invariance_by_date": invariance_checks,
        "pooled_cohorts": pooled_cohorts,
        "by_date": by_date,
        "evidence_limitations": limitations,
    }


def format_research_report(result: dict[str, Any]) -> str:
    """Render a compact, auditable plain-text/Markdown summary of research measurements."""
    spec = result["spec"]
    lines: list[str] = [
        "# Offline Weather Alpha Research Report (Fixed Conservative Market/Model Blend)",
        f"- Database (read-only): `{result['db_path']}`",
        (
            f"- Fixed spec: `w_model={spec['blend_model_weight']:.2f}` / "
            f"`w_market={1.0 - spec['blend_model_weight']:.2f}` (log-odds), "
            f"horizon=`target_date_lst + {spec['horizon_offset_hours']:.1f}h UTC`, "
            f"lookback=`{spec['lookback_window_hours']:.1f}h`, "
            f"tight_two_sided_spread<=`{spec['tight_two_sided_max_spread']:.2f}`, "
            f"taker_min_net_edge>=`${spec['taker_min_net_edge']:.2f}`"
        ),
        "The recorded timestamp marks the start of a trader cycle. Individual forecast availability "
        "and exact order arrival times cannot be reconstructed. All taker results are hypothetical.",
        f"- Total `trade_decisions` rows read: `{result['total_trade_decisions_rows_read']}`",
        f"- Selected horizon observations (1/market): `{result['total_horizon_observations']}`",
        f"- Settled dates: `{result['settled_dates']}` | Unsettled dates: `{result['unsettled_dates']}` | Pre-horizon absent: `{result['pre_horizon_absent_dates']}`",
        f"- Missing outcomes at horizon: `{result['total_missing_outcomes_at_horizon']}`",
        f"- Future-observation invariance check: `{'PASS' if result['future_observation_invariance_passed'] else 'FAIL'}`",
        "",
        "## Pooled Cohorts (Settled Markets Only; Missing Outcomes Reported)",
    ]

    for cname in ("all_markets", "non_empty_books", "two_sided_books", "tight_two_sided_books"):
        c = result["pooled_cohorts"].get(cname)
        if not c:
            continue
        lines.append(
            f"\n### Cohort: `{cname}` (observed={c['n_observed']}, scored={c['n_scored']}, missing={c['n_missing_outcomes']})"
        )
        if c["n_scored"] == 0:
            lines.append("  No settled outcomes in this cohort.")
            continue
        lines.append(f"  Realized YES base rate: {c['yes_base_rate']:.4f}")
        lines.append(
            "  | Estimator | Log Loss | Brier | ECE | Mean Pred | Cal Bias | Taker Trades | Taker Fees | Taker Net PnL | Net ROI |"
        )
        lines.append(
            "  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for est in ("model", "market", "blend"):
            em = c["estimators"][est]
            cal = em["calibration"]
            tk = em["executable_taker"]
            roi_s = f"{tk['net_roi_on_capital']:.2%}" if tk["net_roi_on_capital"] is not None else "n/a"
            lines.append(
                f"  | {est} | {em['log_loss']:.5f} | {em['brier_score']:.5f} | "
                f"{cal['ece']:.5f} | {cal['mean_pred']:.4f} | {cal['calibration_bias']:+.4f} | "
                f"{tk['n_trades']} | ${tk['total_taker_fees_dollars']:.2f} | "
                f"${tk['total_net_pnl_dollars']:+.2f} | {roi_s} |"
            )
        pc = c["paired_comparisons"]
        for key in ("blend_minus_model_log_loss", "blend_minus_market_log_loss", "model_minus_market_log_loss"):
            st = pc[key]
            ci = st["event_cluster_ci95"]
            ci_s = f"[{ci[0]:+.5f}, {ci[1]:+.5f}]" if ci is not None else "n/a"
            lines.append(
                f"  - `{key}`: {st['mean_diff']:+.6f} "
                f"(event-clustered SE={st['event_cluster_se']}, 95% CI={ci_s}, clusters={st['n_event_clusters']})"
            )

    lines.append("\n## Disjoint Dates Breakdown")
    for dt_str, dinfo in result["by_date"].items():
        cov = dinfo["coverage"]
        lines.append(
            f"- `{dt_str}` [{dinfo['status']}]: total_mkts={cov['total_markets_in_trade_decisions']}, "
            f"obs_at_horizon={cov['markets_observed_at_horizon']}, "
            f"ts_span=[{cov['min_decision_ts']} .. {cov['max_decision_ts']}]"
        )
        if dinfo.get("cohorts"):
            all_c = dinfo["cohorts"]["all_markets"]
            tight_c = dinfo["cohorts"]["tight_two_sided_books"]
            lines.append(
                f"  regimes={dinfo['quote_regimes']}, lag_h={dinfo['lag_hours_range']}, "
                f"scored={all_c['n_scored']}, missing={all_c['n_missing_outcomes']}"
            )
            if all_c["n_scored"] > 0:
                lines.append(
                    "  all_markets LL: "
                    f"model={all_c['estimators']['model']['log_loss']:.5f}, "
                    f"market={all_c['estimators']['market']['log_loss']:.5f}, "
                    f"blend={all_c['estimators']['blend']['log_loss']:.5f} | "
                    "taker net PnL: "
                    f"model=${all_c['estimators']['model']['executable_taker']['total_net_pnl_dollars']:+.2f} "
                    f"({all_c['estimators']['model']['executable_taker']['n_trades']}t), "
                    f"blend=${all_c['estimators']['blend']['executable_taker']['total_net_pnl_dollars']:+.2f} "
                    f"({all_c['estimators']['blend']['executable_taker']['n_trades']}t)"
                )
            if tight_c["n_scored"] > 0:
                lines.append(
                    f"  tight_two_sided (n={tight_c['n_scored']}) LL: "
                    f"model={tight_c['estimators']['model']['log_loss']:.5f}, "
                    f"market={tight_c['estimators']['market']['log_loss']:.5f}, "
                    f"blend={tight_c['estimators']['blend']['log_loss']:.5f} | "
                    "taker net PnL: "
                    f"model=${tight_c['estimators']['model']['executable_taker']['total_net_pnl_dollars']:+.2f} "
                    f"({tight_c['estimators']['model']['executable_taker']['n_trades']}t), "
                    f"blend=${tight_c['estimators']['blend']['executable_taker']['total_net_pnl_dollars']:+.2f} "
                    f"({tight_c['estimators']['blend']['executable_taker']['n_trades']}t)"
                )

    lines.append("\n## Evidence Limitations")
    for idx, lim in enumerate(result["evidence_limitations"], start=1):
        lines.append(f"{idx}. {lim}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline weather alpha research on read-only trade_decisions SQLite history."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("./data/kalshi_weather.sqlite"),
        help="Path to SQLite database (opened strictly read-only).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured JSON instead of Markdown report.",
    )
    args = parser.parse_args(argv)
    result = run_alpha_research(args.db)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_research_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
