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

import json
import math
import random
import sqlite3
import statistics
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from kalshi_weather.config import StrategyConfig
from kalshi_weather.fees import compute_fee, net_ev_per_contract
from kalshi_weather.model import (
    BracketSpec,
    CalibrationParams,
    RemainingRainGuidance,
    build_temp_distribution,
    fit_calibration_from_errors,
    is_temp_physically_locked,
    price_rain_probability,
    price_temperature_brackets,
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
from kalshi_weather.stations import is_celsius_contract, lst_day_utc_bounds
from kalshi_weather.strategy import evaluate_market_opportunity, get_station_region
from kalshi_weather.weather_mos import MosGuidance, extract_mos_daily_summary
from kalshi_weather.observation_index import ObservationIndex, _parse_utc_dt, _receipt_bound


_MAX_UTC_DT = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
_HIGHRES_MODEL_IDS = frozenset(
    {
        "ncep_nbm_conus",
        "gfs_hrrr",
        "ecmwf_aifs025_single",
        "icon_seamless",
        "ecmwf_ifs025",
    }
)
_HIGH_MODEL_WEIGHTS: dict[str, float] = {
    "ecmwf_aifs025_ensemble": 0.45,
    "ecmwf_ifs025_ensemble": 0.35,
    "ncep_gefs025": 0.20,
}
_LOW_MODEL_WEIGHTS: dict[str, float] = {
    "ecmwf_aifs025_ensemble": 0.65,
    "ecmwf_ifs025_ensemble": 0.35,
}


def _validate_timezone(tz_name: Any) -> str | None:
    """Return validated IANA timezone name, or None if missing/invalid (never invent a default)."""
    if tz_name is None:
        return None
    s = str(tz_name).strip()
    if not s:
        return None
    try:
        ZoneInfo(s)
    except ZoneInfoNotFoundError:
        return None
    return s


def _bucket_key_utc(dt: datetime) -> str:
    """Return canonical UTC 30-minute bucket key `YYYY-MM-DDTHH:00` or `YYYY-MM-DDTHH:30`."""
    utc_dt = dt.astimezone(timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:") + ("00" if utc_dt.minute < 30 else "30")


def _open_readonly_sqlite(db_path: Path | str) -> sqlite3.Connection:
    """Open SQLite strictly read-only (`mode=ro` + `PRAGMA query_only = ON`)."""
    raw = str(db_path)
    if raw == ":memory:":
        conn = sqlite3.connect(":memory:")
    else:
        resolved = Path(db_path).resolve()
        conn = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    conn.row_factory = sqlite3.Row
    return conn


class _PointInTimeAudit:
    """Tracks unsupported, missing-timestamp, and ingestion-lag-blocked rows during replay."""

    def __init__(self) -> None:
        self._sets: dict[str, set[Any]] = {
            "settlements_missing_or_invalid_settlement_ts": set(),
            "settlements_missing_or_invalid_receipt": set(),
            "settlements_missing_or_invalid_timezone": set(),
            "snapshots_missing_or_invalid_ts": set(),
            "snapshots_at_or_after_settlement": set(),
            "snapshots_at_or_after_close": set(),
            "open_meteo_orphan_members": set(),
            "open_meteo_missing_or_invalid_timestamps": set(),
            "open_meteo_runs_blocked_by_ingestion_lag": set(),
            "nws_forecasts_missing_or_invalid_timestamps": set(),
            "nws_forecasts_blocked_by_ingestion_lag": set(),
            "mos_forecasts_missing_or_invalid_timestamps": set(),
            "mos_forecasts_blocked_by_ingestion_lag": set(),
            "nws_observations_unverified_receipt": set(),
            "nws_observations_missing_or_invalid_timestamps": set(),
            "nws_observations_blocked_by_ingestion_lag": set(),
            "nws_dsm_missing_or_invalid_timestamps": set(),
            "nws_dsm_blocked_by_ingestion_lag": set(),
            "calibration_settlements_missing_or_invalid_timestamps": set(),
            "calibration_settlements_invalid_or_conflicting_value": set(),
            "calibration_settlements_blocked_by_settlement_ts": set(),
            "calibration_settlements_blocked_by_fetched_at": set(),
            "historical_bias_missing_or_invalid_timestamps": set(),
            "historical_bias_blocked_by_ingestion_lag": set(),
            "historical_bias_blocked_preliminary_cli": set(),
        }

    def record(self, category: str, key: Any) -> None:
        self._sets[category].add(key)

    def to_dict(self) -> dict[str, Any]:
        counts = {k: len(v) for k, v in self._sets.items()}
        notes: list[str] = []
        if counts["settlements_missing_or_invalid_settlement_ts"]:
            notes.append(
                f"Excluded {counts['settlements_missing_or_invalid_settlement_ts']} settled market(s) "
                "lacking a valid timezone-aware settlement_ts (no timestamp invented)."
            )
        if counts["settlements_missing_or_invalid_receipt"]:
            notes.append(f"Excluded {counts['settlements_missing_or_invalid_receipt']} settled market(s) "
                         "without a valid local settlement receipt.")
        if counts["settlements_missing_or_invalid_timezone"]:
            notes.append(
                f"Excluded {counts['settlements_missing_or_invalid_timezone']} settled market(s) "
                "lacking a valid station timezone in station_mappings."
            )
        if counts["snapshots_missing_or_invalid_ts"]:
            notes.append(
                f"Excluded {counts['snapshots_missing_or_invalid_ts']} snapshot(s) with missing or naive snapshot_ts."
            )
        if counts["snapshots_at_or_after_settlement"]:
            notes.append(
                f"Excluded {counts['snapshots_at_or_after_settlement']} snapshot(s) at or after settlement_ts."
            )
        if counts["snapshots_at_or_after_close"]:
            notes.append(
                f"Excluded {counts['snapshots_at_or_after_close']} snapshot(s) at or after close_time."
            )
        if counts["open_meteo_orphan_members"] or counts["open_meteo_missing_or_invalid_timestamps"]:
            notes.append(
                f"Excluded {counts['open_meteo_orphan_members']} orphan Open-Meteo member key(s) and "
                f"{counts['open_meteo_missing_or_invalid_timestamps']} Open-Meteo run(s) with missing/invalid timestamps."
            )
        if counts["open_meteo_runs_blocked_by_ingestion_lag"]:
            notes.append(
                f"Blocked {counts['open_meteo_runs_blocked_by_ingestion_lag']} Open-Meteo run(s) whose fetched_at "
                "or availability_time_utc was strictly after decision time."
            )
        if counts["nws_forecasts_missing_or_invalid_timestamps"]:
            notes.append(
                f"Excluded {counts['nws_forecasts_missing_or_invalid_timestamps']} NWS forecast run(s) with missing/invalid timestamps."
            )
        if counts["nws_forecasts_blocked_by_ingestion_lag"]:
            notes.append(
                f"Blocked {counts['nws_forecasts_blocked_by_ingestion_lag']} NWS forecast run(s) whose fetched_at "
                "or generated_at was strictly after decision time."
            )
        if counts["mos_forecasts_missing_or_invalid_timestamps"]:
            notes.append(
                f"Excluded {counts['mos_forecasts_missing_or_invalid_timestamps']} MOS run(s) with missing/invalid timestamps."
            )
        if counts["mos_forecasts_blocked_by_ingestion_lag"]:
            notes.append(
                f"Blocked {counts['mos_forecasts_blocked_by_ingestion_lag']} MOS run(s) whose fetched_at was strictly "
                "after decision time (e.g., post-hoc backfilled MOS bulletins)."
            )
        if counts["nws_observations_unverified_receipt"]:
            notes.append(
                f"Excluded {counts['nws_observations_unverified_receipt']} observation(s) with an unverified "
                "receipt exactly two minutes after observation."
            )
        if counts["nws_observations_missing_or_invalid_timestamps"]:
            notes.append(
                f"Excluded {counts['nws_observations_missing_or_invalid_timestamps']} NWS observation(s) with missing/invalid timestamps."
            )
        if counts["nws_observations_blocked_by_ingestion_lag"]:
            notes.append(
                f"Blocked {counts['nws_observations_blocked_by_ingestion_lag']} NWS observation(s) whose fetched_at "
                "was strictly after decision time (e.g., delayed 24h backfill or post-hoc RMK overwrite)."
            )
        if counts["nws_dsm_missing_or_invalid_timestamps"]:
            notes.append(
                f"Excluded {counts['nws_dsm_missing_or_invalid_timestamps']} NWS DSM report(s) with missing/invalid timestamps."
            )
        if counts["nws_dsm_blocked_by_ingestion_lag"]:
            notes.append(
                f"Blocked {counts['nws_dsm_blocked_by_ingestion_lag']} NWS DSM report(s) whose fetched_at was strictly after decision time."
            )
        if counts["calibration_settlements_missing_or_invalid_timestamps"]:
            notes.append(
                f"Excluded {counts['calibration_settlements_missing_or_invalid_timestamps']} calibration settlement city-day(s) "
                "lacking valid settlement_ts, fetched_at, or station timezone."
            )
        if counts["calibration_settlements_invalid_or_conflicting_value"]:
            notes.append(
                f"Excluded {counts['calibration_settlements_invalid_or_conflicting_value']} calibration "
                "city-days with invalid or conflicting measurements visible at decision time."
            )
        if counts["calibration_settlements_blocked_by_settlement_ts"]:
            notes.append(
                f"Blocked {counts['calibration_settlements_blocked_by_settlement_ts']} prior-date settlement city-day(s) "
                "whose actual settlement_ts was strictly after decision time."
            )
        if counts["calibration_settlements_blocked_by_fetched_at"]:
            notes.append(
                f"Blocked {counts['calibration_settlements_blocked_by_fetched_at']} settled calibration city-day(s) "
                "whose settlements.fetched_at was strictly after decision time (including rows overwritten by later upserts)."
            )
        if (
            counts["historical_bias_missing_or_invalid_timestamps"]
            or counts["historical_bias_blocked_by_ingestion_lag"]
            or counts["historical_bias_blocked_preliminary_cli"]
        ):
            notes.append(
                "Rolling historical bias tables (historical_cli_daily lacks issuance_time_utc; "
                "historical_model_daily lacks init/availability timestamps): excluded "
                f"{counts['historical_bias_missing_or_invalid_timestamps']} invalid-timestamp, "
                f"{counts['historical_bias_blocked_by_ingestion_lag']} future-fetched/backfilled, and "
                f"{counts['historical_bias_blocked_preliminary_cli']} preliminary same-day row(s)."
            )
        return {
            "counts": counts,
            "unsupported_data_notes": notes,
        }


class _AsOfDataIndex(ObservationIndex):
    """Strictly causal, point-in-time SQLite data loader for historical strategy replays.

    Every timestamp comparison uses parsed UTC datetimes (never lexicographical SQLite strings),
    enforces actual ingestion (`fetched_at <= as_of_dt`) alongside source publication/settlement
    timestamps, never invents missing timestamps, and records unsupported/blocked artifacts.
    """

    def __init__(
        self, conn: sqlite3.Connection | sqlite3.Cursor, audit: _PointInTimeAudit,
        *, forecast_station: str | None = None,
    ) -> None:
        super().__init__(conn, audit)

        # Station -> validated IANA timezone
        self._station_tz: dict[str, str] = {}
        try:
            for r in conn.execute(
                "SELECT icao_station, timezone FROM station_mappings WHERE icao_station IS NOT NULL"
            ).fetchall():
                icao = str(r["icao_station"]).strip().upper()
                tz = _validate_timezone(r["timezone"])
                if icao and tz and icao not in self._station_tz:
                    self._station_tz[icao] = tz
        except sqlite3.OperationalError:
            pass

        # Preload Open-Meteo run availability metadata (~9k rows)
        # Keyed by (station_icao, model_id, init_time_utc_raw) -> (init_dt, avail_dt, fetched_dt, effective_avail_dt, has_hourly)
        self._om_runs: dict[
            tuple[str, str, str], tuple[datetime, datetime | None, datetime, datetime, bool]
        ] = {}
        self._om_hourly_by_stn_model: dict[
            tuple[str, str], list[tuple[str, datetime, datetime | None, datetime, datetime]]
        ] = defaultdict(list)
        try:
            for r in conn.execute(
                """
                SELECT station_icao, model_id, init_time_utc, availability_time_utc, fetched_at,
                       length(COALESCE(hourly_json, '')) AS hlen
                FROM open_meteo_runs
                """ + (" WHERE station_icao = ?" if forecast_station is not None else ""),
                (forecast_station.upper(),) if forecast_station is not None else (),
            ).fetchall():
                icao = str(r["station_icao"] or "").strip().upper()
                mid = str(r["model_id"] or "").strip()
                init_raw = str(r["init_time_utc"] or "")
                avail_raw = r["availability_time_utc"]
                fetched_raw = r["fetched_at"]
                init_dt = _parse_utc_dt(init_raw)
                fetched_dt = _receipt_bound(fetched_raw)
                avail_dt = _parse_utc_dt(avail_raw) if (avail_raw is not None and str(avail_raw).strip() != "") else None
                if (
                    init_dt is None
                    or fetched_dt is None
                    or (avail_raw is not None and str(avail_raw).strip() != "" and avail_dt is None)
                ):
                    self.audit.record("open_meteo_missing_or_invalid_timestamps", (icao, mid, init_raw))
                    continue
                eff_dt = max(d for d in (init_dt, avail_dt, fetched_dt) if d is not None)
                has_hourly = int(r["hlen"] or 0) > 10
                self._om_runs[(icao, mid, init_raw)] = (init_dt, avail_dt, fetched_dt, eff_dt, has_hourly)
                if has_hourly:
                    self._om_hourly_by_stn_model[(icao, mid)].append((init_raw, init_dt, avail_dt, fetched_dt, eff_dt))
        except sqlite3.OperationalError:
            pass

        # Preload calibration candidate settlements grouped by (series_ticker, station_icao, target_date)
        # Value: list of (actual_f, tz_name, settlement_dt, fetched_dt)
        self._cal_settlements: dict[
            tuple[str, str, str], list[tuple[float, str, datetime, datetime]]
        ] = defaultdict(list)
        if forecast_station is None:
            try:
                for r in conn.execute(
                    """
                    SELECT s.series_ticker, s.station_icao, s.target_date, s.expiration_value,
                           s.settlement_ts, s.fetched_at
                    FROM settlements s
                    WHERE s.target_date IS NOT NULL
                      AND s.station_icao IS NOT NULL
                      AND s.result IN ('yes', 'no')
                      AND (s.series_ticker LIKE 'KXHIGH%' OR s.series_ticker LIKE 'KXLOWT%')
                    """
                ).fetchall():
                    st = str(r["series_ticker"])
                    icao = str(r["station_icao"]).strip().upper()
                    rdate = str(r["target_date"]).strip()
                    try:
                        actual = float(r["expiration_value"])
                    except (TypeError, ValueError):
                        # Keep the receipt clock. Only disqualify the group when
                        # this malformed settlement would have been visible.
                        actual = math.nan
                    tz = self._station_tz.get(icao)
                    s_dt = _parse_utc_dt(r["settlement_ts"])
                    f_dt = _receipt_bound(r["fetched_at"])
                    if tz is None or s_dt is None or f_dt is None:
                        self.audit.record("calibration_settlements_missing_or_invalid_timestamps", (st, icao, rdate))
                        continue
                    self._cal_settlements[(st, icao, rdate)].append((actual, tz, s_dt, f_dt))
            except sqlite3.OperationalError:
                pass

        # Preload historical rolling bias candidate pairs (historical_cli_daily JOIN historical_model_daily)
        # Tuple: (station_icao, model_id, target_date_lst, err_hi, err_lo, cli_f_dt, mod_f_dt, day_end_dt)
        self._hist_bias_rows: list[
            tuple[str, str, str, float | None, float | None, datetime, datetime, datetime]
        ] = []
        if forecast_station is None:
            try:
                for r in conn.execute(
                    """
                    SELECT m.station_icao, m.model_id, m.target_date_lst,
                           c.high_temp_f - m.max_temp_f AS err_high,
                           c.low_temp_f - m.min_temp_f AS err_low,
                           c.fetched_at AS cli_fetched_at,
                           m.fetched_at AS mod_fetched_at
                    FROM historical_model_daily m
                    JOIN historical_cli_daily c
                      ON c.station_icao = m.station_icao
                     AND c.target_date_lst = m.target_date_lst
                    """
                ).fetchall():
                    icao = str(r["station_icao"] or "").strip().upper()
                    mid = str(r["model_id"] or "").strip()
                    d_str = str(r["target_date_lst"] or "").strip()
                    tz = self._station_tz.get(icao)
                    cli_dt = _receipt_bound(r["cli_fetched_at"])
                    mod_dt = _receipt_bound(r["mod_fetched_at"])
                    try:
                        d_obj = date.fromisoformat(d_str)
                    except ValueError:
                        d_obj = None
                    if tz is None or cli_dt is None or mod_dt is None or d_obj is None:
                        self.audit.record("historical_bias_missing_or_invalid_timestamps", (icao, mid, d_str))
                        continue
                    _, day_end_dt = lst_day_utc_bounds(d_obj, tz)
                    err_hi = float(r["err_high"]) if r["err_high"] is not None else None
                    err_lo = float(r["err_low"]) if r["err_low"] is not None else None
                    self._hist_bias_rows.append((icao, mid, d_str, err_hi, err_lo, cli_dt, mod_dt, day_end_dt))
            except sqlite3.OperationalError:
                pass

        # Lazy per-key caches to keep DB queries fast and exact
        self._om_members_cache: dict[tuple[str, str], list[tuple[str, str, float | None, float | None, float | None]]] = {}
        self._nws_runs_cache: dict[tuple[str, str], list[tuple[str, datetime, datetime | None, datetime]]] = {}
        self._nws_periods_cache: dict[tuple[str, str, str], list[tuple[str | None, int, float | None, float | None, datetime | None, datetime]]] = {}
        self._mos_history = bool(conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='mos_forecast_revisions'"
        ).fetchone())
        self._mos_cycles: dict[tuple[str, str], dict[datetime, list[str]]] = {}
        self._mos_versions: dict[tuple[str, str, str], list[tuple[Any, ...]]] = {}
        self._cal_result_cache: dict[tuple[Any, ...], dict[str, CalibrationParams]] = {}
        self._station_bias_result_cache: dict[tuple[Any, ...], dict[tuple[str, str], float]] = {}
        self._rolling_bias_result_cache: dict[tuple[Any, ...], dict[tuple[str, str], dict[str, float]]] = {}
        self._eligible_cal_by_ts: dict[tuple[datetime, str], list[tuple[str, str, str, float, str]]] = {}

        # Pre-sort historical bias rows by max(cli_dt, mod_dt) for O(log N) bisect lookup
        self._hist_bias_rows.sort(key=lambda r: max(r[5], r[6]))
        self._hist_bias_avail_dts: list[datetime] = [max(r[5], r[6]) for r in self._hist_bias_rows]
        self._hist_bias_audit_recorded_anchors: set[tuple[str, str, datetime]] = set()

    def get_timezone(self, station_icao: str) -> str | None:
        return self._station_tz.get(str(station_icao).strip().upper())

    def _get_om_members(self, station_icao: str, target_date_lst: str) -> list[tuple[str, str, float | None, float | None, float | None]]:
        key = (station_icao.upper(), target_date_lst)
        cached = self._om_members_cache.get(key)
        if cached is not None:
            return cached
        try:
            rows = self.conn.execute(
                """
                SELECT model_id, init_time_utc, max_temp_f, min_temp_f, precip_in
                FROM open_meteo_daily_members
                WHERE station_icao = ?
                  AND target_date_lst = ?
                  AND COALESCE(hours_count, 24) >= 22
                """,
                key,
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        parsed = [
            (
                str(r["model_id"]),
                str(r["init_time_utc"]),
                float(r["max_temp_f"]) if r["max_temp_f"] is not None else None,
                float(r["min_temp_f"]) if r["min_temp_f"] is not None else None,
                float(r["precip_in"]) if r["precip_in"] is not None else None,
            )
            for r in rows
        ]
        self._om_members_cache[key] = parsed
        return parsed

    def load_ensemble_members(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        as_of_dt: datetime,
        track_audit: bool = True,
    ) -> dict[str, Any]:
        icao = station_icao.upper()
        members_raw = self._get_om_members(icao, target_date_lst)

        # Find latest eligible run per model_id strictly enforcing init_dt, avail_dt, and fetched_dt <= as_of_dt
        best_run_by_model: dict[str, tuple[datetime, datetime, str]] = {}
        seen_runs: set[tuple[str, str]] = set()
        for mid, init_raw, _, _, _ in members_raw:
            rkey = (mid, init_raw)
            if rkey in seen_runs:
                continue
            seen_runs.add(rkey)
            meta = self._om_runs.get((icao, mid, init_raw))
            if meta is None:
                if track_audit:
                    self.audit.record("open_meteo_orphan_members", (icao, mid, init_raw))
                continue
            init_dt, avail_dt, fetched_dt, eff_dt, _ = meta
            if eff_dt > as_of_dt:
                if track_audit and init_dt <= as_of_dt and (avail_dt is None or avail_dt <= as_of_dt) and fetched_dt > as_of_dt:
                    self.audit.record("open_meteo_runs_blocked_by_ingestion_lag", (icao, mid, init_raw))
                elif track_audit and init_dt <= as_of_dt and avail_dt is not None and avail_dt > as_of_dt:
                    self.audit.record("open_meteo_runs_blocked_by_ingestion_lag", (icao, mid, init_raw))
                continue
            prev = best_run_by_model.get(mid)
            if prev is None or (init_dt, eff_dt) > (prev[0], prev[1]):
                best_run_by_model[mid] = (init_dt, eff_dt, init_raw)

        selected_init = {mid: tup[2] for mid, tup in best_run_by_model.items()}
        by_model_max: dict[str, list[float]] = {}
        by_model_min: dict[str, list[float]] = {}
        by_model_precip: dict[str, list[float]] = {}
        highres_max: dict[str, float] = {}
        highres_min: dict[str, float] = {}
        highres_precip: dict[str, float] = {}
        precips: list[float] = []

        for mid, init_raw, mx, mn, pr in members_raw:
            if selected_init.get(mid) != init_raw:
                continue
            if mid in _HIGHRES_MODEL_IDS:
                if mx is not None:
                    highres_max[mid] = mx
                if mn is not None:
                    highres_min[mid] = mn
                if pr is not None:
                    highres_precip[mid] = pr
                continue
            if mx is not None:
                by_model_max.setdefault(mid, []).append(mx)
            if mn is not None:
                by_model_min.setdefault(mid, []).append(mn)
            if pr is not None:
                precips.append(pr)
                by_model_precip.setdefault(mid, []).append(pr)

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
            aligned: list[float] = []
            for k, vals in valid.items():
                mm = model_means[k]
                model_shift = (mm - grand_mean) * 0.35
                for v in vals:
                    aligned.append(grand_mean + model_shift + (v - mm))
            return aligned

        return {
            "max_temp_f": _align_model_members(by_model_max, weights_map=_HIGH_MODEL_WEIGHTS),
            "min_temp_f": _align_model_members(by_model_min, weights_map=_LOW_MODEL_WEIGHTS),
            "precip_in": precips,
            "precip_by_model": by_model_precip,
            "highres_max_f": highres_max,
            "highres_min_f": highres_min,
            "highres_precip_in": highres_precip,
        }

    def _get_nws_runs(self, station_icao: str, forecast_type: str) -> list[tuple[str, datetime, datetime | None, datetime]]:
        key = (station_icao.upper(), forecast_type)
        cached = self._nws_runs_cache.get(key)
        if cached is not None:
            return cached
        try:
            rows = self.conn.execute(
                """
                SELECT issued_at, generated_at, MIN(fetched_at) AS min_fetched_at
                FROM nws_forecasts
                WHERE station_icao = ? AND forecast_type = ?
                GROUP BY issued_at, generated_at
                """,
                key,
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        out: list[tuple[str, datetime, datetime | None, datetime]] = []
        for r in rows:
            iss_raw = str(r["issued_at"] or "")
            gen_raw = r["generated_at"]
            f_raw = r["min_fetched_at"]
            iss_dt = _parse_utc_dt(iss_raw)
            f_dt = _receipt_bound(f_raw)
            gen_dt = _parse_utc_dt(gen_raw) if (gen_raw is not None and str(gen_raw).strip() != "") else None
            if (
                iss_dt is None
                or f_dt is None
                or (gen_raw is not None and str(gen_raw).strip() != "" and gen_dt is None)
            ):
                self.audit.record("nws_forecasts_missing_or_invalid_timestamps", (key[0], key[1], iss_raw))
                continue
            out.append((iss_raw, iss_dt, gen_dt, f_dt))
        self._nws_runs_cache[key] = out
        return out

    def _get_nws_periods(
        self, station_icao: str, forecast_type: str, issued_at_raw: str
    ) -> list[tuple[str | None, int, float | None, float | None, datetime | None, datetime]]:
        key = (station_icao.upper(), forecast_type, issued_at_raw)
        cached = self._nws_periods_cache.get(key)
        if cached is not None:
            return cached
        try:
            rows = self.conn.execute(
                """
                SELECT valid_start, is_daytime, temp_f, precip_prob_pct, generated_at, fetched_at
                FROM nws_forecasts
                WHERE station_icao = ?
                  AND forecast_type = ?
                  AND issued_at = ?
                """,
                key,
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        out: list[tuple[str | None, int, float | None, float | None, datetime | None, datetime]] = []
        for r in rows:
            f_dt = _receipt_bound(r["fetched_at"])
            gen_raw = r["generated_at"]
            gen_dt = _parse_utc_dt(gen_raw) if (gen_raw is not None and str(gen_raw).strip() != "") else None
            if f_dt is None or (gen_raw is not None and str(gen_raw).strip() != "" and gen_dt is None):
                self.audit.record("nws_forecasts_missing_or_invalid_timestamps", (key[0], key[1], issued_at_raw))
                continue
            out.append(
                (
                    str(r["valid_start"]) if r["valid_start"] is not None else None,
                    int(r["is_daytime"] or 0),
                    float(r["temp_f"]) if r["temp_f"] is not None else None,
                    float(r["precip_prob_pct"]) if r["precip_prob_pct"] is not None else None,
                    gen_dt,
                    f_dt,
                )
            )
        self._nws_periods_cache[key] = out
        return out

    def _latest_nws_issued(
        self, station_icao: str, forecast_type: str, as_of_dt: datetime, *, track_audit: bool
    ) -> str | None:
        icao = station_icao.upper()
        runs = self._get_nws_runs(icao, forecast_type)
        best_iss_dt: datetime | None = None
        best_iss_raw: str | None = None
        for iss_raw, iss_dt, gen_dt, min_f_dt in runs:
            if iss_dt > as_of_dt:
                continue
            eff_dt = max(d for d in (iss_dt, gen_dt, min_f_dt) if d is not None)
            if eff_dt > as_of_dt:
                if track_audit:
                    self.audit.record("nws_forecasts_blocked_by_ingestion_lag", (icao, forecast_type, iss_raw))
                continue
            if best_iss_dt is None or iss_dt > best_iss_dt:
                best_iss_dt = iss_dt
                best_iss_raw = iss_raw
        return best_iss_raw

    def load_nws_point_forecast(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        metric: str,
        as_of_dt: datetime,
        tz_name: str,
        track_audit: bool = True,
    ) -> tuple[float | None, float | None]:
        icao = station_icao.upper()
        nws_temp: float | None = None
        nws_pop: float | None = None

        latest_daily = self._latest_nws_issued(icao, "daily", as_of_dt, track_audit=track_audit)
        if latest_daily is not None:
            day_temps: list[float] = []
            day_pops: list[float] = []
            for vs, is_day, tf, pp, gen_dt, f_dt in self._get_nws_periods(icao, "daily", latest_daily):
                if f_dt > as_of_dt or (gen_dt is not None and gen_dt > as_of_dt):
                    if track_audit:
                        self.audit.record("nws_forecasts_blocked_by_ingestion_lag", (icao, "daily", latest_daily))
                    continue
                if not vs or vs[:10] != target_date_lst:
                    continue
                if is_day == 1:
                    if metric == "high" and tf is not None:
                        day_temps.append(tf)
                    if pp is not None:
                        day_pops.append(pp)
            if metric == "high" and day_temps:
                nws_temp = day_temps[0]
            if day_pops:
                nws_pop = max(day_pops)

        latest_hourly = self._latest_nws_issued(icao, "hourly", as_of_dt, track_audit=track_audit)
        if latest_hourly is not None:
            d = date.fromisoformat(target_date_lst)
            start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
            in_day_pops: list[float] = []
            in_day_temps: list[float] = []
            for vs, _, tf, pp, gen_dt, f_dt in self._get_nws_periods(icao, "hourly", latest_hourly):
                if f_dt > as_of_dt or (gen_dt is not None and gen_dt > as_of_dt):
                    if track_audit:
                        self.audit.record("nws_forecasts_blocked_by_ingestion_lag", (icao, "hourly", latest_hourly))
                    continue
                dt = _parse_utc_dt(vs)
                if dt is None:
                    continue
                if start_dt <= dt < end_dt:
                    if pp is not None:
                        in_day_pops.append(pp)
                    if tf is not None:
                        in_day_temps.append(tf)
            if in_day_pops:
                nws_pop = max(in_day_pops)
            if len(in_day_temps) >= 16:
                if metric == "low":
                    nws_temp = min(in_day_temps)
                elif nws_temp is None:
                    nws_temp = max(in_day_temps)
                else:
                    nws_temp = max(nws_temp, max(in_day_temps))

        return nws_temp, nws_pop

    def _mos_runtimes(self, station: str, model: str) -> dict[datetime, list[str]]:
        """Index only run IDs. A live sweep rarely needs more than one cycle per model."""
        key = station, model
        if key not in self._mos_cycles:
            predicate = "WHERE station_icao=? AND model=?"
            sql = f"SELECT DISTINCT runtime_utc FROM mos_forecasts {predicate}"
            params = key
            if self._mos_history:
                sql += f" UNION SELECT runtime_utc FROM mos_forecast_revisions {predicate}"
                params += key
            try:
                rows = self.conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError as exc:
                if str(exc) != "no such table: mos_forecasts":
                    raise
                rows = []
            cycles = defaultdict(list)
            for (raw,) in rows:
                rt = _parse_utc_dt(raw)
                if rt is None:
                    self.audit.record("mos_forecasts_missing_or_invalid_timestamps", (station, model, raw))
                else:
                    cycles[rt].append(raw)
            self._mos_cycles[key] = dict(sorted(cycles.items(), reverse=True))
        return self._mos_cycles[key]

    def _mos_periods(self, station: str, model: str, runtime: str) -> list[tuple[Any, ...]]:
        """Read a run's forecasts and receipt intervals together in one SQLite statement."""
        key = station, model, runtime
        if key in self._mos_versions:
            return self._mos_versions[key]
        columns = """runtime_utc, available_at_utc, fetched_at, ftime_utc,
                     tmp_f, txn_f, xnd_f, p06_pct, p12_pct"""
        predicate = "WHERE station_icao=? AND model=? AND runtime_utc=?"
        query = f"SELECT {columns}, NULL FROM mos_forecasts {predicate}"
        params = key
        if self._mos_history:
            query += f" UNION ALL SELECT {columns}, superseded_at FROM mos_forecast_revisions {predicate}"
            params += key
        rows = self.conn.execute(query, params).fetchall()
        result = []
        clocks = {}
        for row in rows:
            raw, issued, seen, ft, *values, until = row
            receipt = raw, issued, seen, until
            if receipt not in clocks:
                clocks[receipt] = (_parse_utc_dt(raw), _parse_utc_dt(issued), _receipt_bound(seen),
                                   _receipt_bound(until) if until is not None else None)
            rt, av, received, replaced = clocks[receipt]
            if (rt is None or av is None or received is None or rt > av or rt >= received
                    or (until is not None and (replaced is None or replaced <= received))):
                self.audit.record("mos_forecasts_missing_or_invalid_timestamps", (station, model, raw))
                continue
            result.append((ft, av, received, replaced, values, raw))
        self._mos_versions[key] = result
        return self._mos_versions[key]

    def _load_latest_mos_rows(
        self, station_icao: str, model_name: str, as_of_dt: datetime, *, track_audit: bool
    ) -> list[tuple[Any, ...]]:
        icao, model = station_icao.upper(), model_name.upper()
        # Each version is visible from its own release and receipt until the
        # replacement receipt. Never combine minimum clocks from different rows.
        for rt, cycles in self._mos_runtimes(icao, model).items():
            if rt > as_of_dt:
                continue
            eligible = {}
            periods = (row for cycle in cycles for row in self._mos_periods(icao, model, cycle))
            for ft, av, received, replaced, values, raw in periods:
                if av > as_of_dt or (replaced is not None and as_of_dt >= replaced):
                    continue
                if received > as_of_dt:
                    if track_audit:
                        self.audit.record("mos_forecasts_blocked_by_ingestion_lag", (icao, model, raw))
                    continue
                if ft in eligible:
                    raise ValueError("Overlapping MOS forecast revisions")
                eligible[ft] = (ft, *(float(v) if v is not None else None for v in values))
            if eligible:
                return [eligible[ft] for ft in sorted(eligible)]
        return []

    def load_mos_guidance(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        metric: str,
        as_of_dt: datetime,
        tz_name: str,
        track_audit: bool = True,
    ) -> MosGuidance:
        as_of_iso = as_of_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        nbs_rows = self._load_latest_mos_rows(station_icao, "NBS", as_of_dt, track_audit=track_audit)
        gfs_rows = self._load_latest_mos_rows(station_icao, "GFS", as_of_dt, track_audit=track_audit)
        lav_rows = self._load_latest_mos_rows(station_icao, "LAV", as_of_dt, track_audit=track_audit)

        nbs_t, nbs_xnd, nbs_rem, nbs_cur, nbs_pop = extract_mos_daily_summary(
            rows=nbs_rows,
            target_date_lst=target_date_lst,
            tz_name=tz_name,
            metric=metric,
            as_of_utc=as_of_iso,
        )
        gfs_t, _, _, _, gfs_pop = extract_mos_daily_summary(
            rows=gfs_rows,
            target_date_lst=target_date_lst,
            tz_name=tz_name,
            metric=metric,
            as_of_utc=as_of_iso,
        )
        _, _, lav_rem, lav_cur, _ = extract_mos_daily_summary(
            rows=lav_rows,
            target_date_lst=target_date_lst,
            tz_name=tz_name,
            metric=metric,
            as_of_utc=as_of_iso,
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

    def load_remaining_day_nws_extreme(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        metric: str,
        as_of_dt: datetime,
        tz_name: str,
        track_audit: bool = True,
    ) -> tuple[float | None, float]:
        d = date.fromisoformat(target_date_lst)
        start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
        hours_to_end = (end_dt - as_of_dt).total_seconds() / 3600.0
        if as_of_dt <= start_dt or as_of_dt >= end_dt:
            return None, hours_to_end

        icao = station_icao.upper()
        latest_hourly = self._latest_nws_issued(icao, "hourly", as_of_dt, track_audit=track_audit)
        if latest_hourly is None:
            return None, hours_to_end

        window_start = as_of_dt - timedelta(minutes=59)
        rem_temps: list[float] = []
        for vs, _, tf, _, gen_dt, f_dt in self._get_nws_periods(icao, "hourly", latest_hourly):
            if f_dt > as_of_dt or (gen_dt is not None and gen_dt > as_of_dt):
                continue
            if tf is None:
                continue
            dt = _parse_utc_dt(vs)
            if dt is not None and window_start <= dt < end_dt:
                rem_temps.append(tf)
        if not rem_temps:
            return None, hours_to_end
        return (max(rem_temps) if metric == "high" else min(rem_temps)), hours_to_end

    def load_remaining_day_nowcast_extreme(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        metric: str,
        as_of_dt: datetime,
        tz_name: str,
        persistence_tau_hours: float = 4.5,
        track_audit: bool = True,
    ) -> tuple[float | None, float]:
        d = date.fromisoformat(target_date_lst)
        start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
        hours_to_end = (end_dt - as_of_dt).total_seconds() / 3600.0
        if as_of_dt <= start_dt or as_of_dt >= end_dt:
            return None, hours_to_end

        icao = station_icao.upper()
        latest_obs_f = self.latest_temperature(icao, as_of_dt, track_audit=track_audit)

        sources: list[tuple[float, float]] = []
        window_start = as_of_dt - timedelta(minutes=59)

        for mid, weight in (("gfs_hrrr", 0.45), ("ncep_nbm_conus", 0.35)):
            best_init_dt: datetime | None = None
            best_init_raw: str | None = None
            for init_raw, init_dt, avail_dt, fetched_dt, eff_dt in self._om_hourly_by_stn_model.get((icao, mid), []):
                if eff_dt > as_of_dt:
                    if track_audit and init_dt <= as_of_dt and (avail_dt is None or avail_dt <= as_of_dt) and fetched_dt > as_of_dt:
                        self.audit.record("open_meteo_runs_blocked_by_ingestion_lag", (icao, mid, init_raw))
                    continue
                if best_init_dt is None or init_dt > best_init_dt:
                    best_init_dt = init_dt
                    best_init_raw = init_raw
            if best_init_raw is None:
                continue
            run_row = self.conn.execute(
                """
                SELECT hourly_json FROM open_meteo_runs
                WHERE station_icao = ? AND model_id = ? AND init_time_utc = ?
                LIMIT 1
                """,
                (icao, mid, best_init_raw),
            ).fetchone()
            if not run_row or not run_row[0]:
                continue
            try:
                payload = json.loads(str(run_row[0]))
            except Exception:
                continue
            times = payload.get("time") or []
            temps = payload.get("temperature_2m") or []
            if not times or not temps:
                continue

            delta_now = 0.0
            if latest_obs_f is not None:
                best_dt_sec = 4500.0
                best_mod_t: float | None = None
                for ts_str, tf in zip(times, temps):
                    if tf is None:
                        continue
                    try:
                        # Open-Meteo `hourly.time` is explicitly requested with `timezone=GMT`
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
                sources.append((max(rem_vals) if metric == "high" else min(rem_vals), weight))

        mos = self.load_mos_guidance(
            station_icao=icao,
            target_date_lst=target_date_lst,
            metric=metric,
            as_of_dt=as_of_dt,
            tz_name=tz_name,
            track_audit=track_audit,
        )
        if mos.lav_rem_extreme_f is not None:
            lav_adj = 0.0
            if latest_obs_f is not None and mos.lav_cur_temp_f is not None:
                lav_adj = max(-4.0, min(4.0, (latest_obs_f - mos.lav_cur_temp_f) * 0.45))
            sources.append((mos.lav_rem_extreme_f + lav_adj, 0.35))
        if mos.nbs_rem_extreme_f is not None:
            nbs_adj = 0.0
            if latest_obs_f is not None and mos.nbs_cur_temp_f is not None:
                nbs_adj = max(-6.0, min(6.0, (latest_obs_f - mos.nbs_cur_temp_f) * 0.45))
            samp_adj = 0.8 if metric == "high" else -0.4
            sources.append((mos.nbs_rem_extreme_f + samp_adj + nbs_adj, 0.22))

        nws_ext, _ = self.load_remaining_day_nws_extreme(
            station_icao=icao,
            target_date_lst=target_date_lst,
            metric=metric,
            as_of_dt=as_of_dt,
            tz_name=tz_name,
            track_audit=track_audit,
        )
        if nws_ext is not None:
            nws_adj = 0.0
            if latest_obs_f is not None and mos.nbs_cur_temp_f is not None:
                nws_adj = max(-6.0, min(6.0, (latest_obs_f - mos.nbs_cur_temp_f) * 0.35))
            sources.append((nws_ext + nws_adj, 0.25))

        if not sources:
            return None, hours_to_end
        w_sum = sum(w for _, w in sources)
        return round(sum(v * w for v, w in sources) / w_sum, 2), hours_to_end

    def load_remaining_day_rain_guidance(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        as_of_dt: datetime,
        tz_name: str,
        track_audit: bool = True,
    ) -> RemainingRainGuidance:
        icao = station_icao.upper()
        d = date.fromisoformat(target_date_lst)
        start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
        is_same_day = as_of_dt >= start_dt
        hrs_rem = max(0.0, (end_dt - as_of_dt).total_seconds() / 3600.0)
        eff_start = max(start_dt, as_of_dt - timedelta(minutes=30))

        _, _, already_rained, *_ = self.load_intraday_observed_extremes_detailed(
            station_icao=icao,
            target_date_lst=target_date_lst,
            tz_name=tz_name,
            as_of_dt=as_of_dt,
            track_audit=track_audit,
        )
        if already_rained:
            return RemainingRainGuidance(
                nws_rem_pop_pct=99.5,
                nbs_rem_pop=0.995,
                gfs_rem_pop=0.995,
                already_rained=True,
                is_same_day=is_same_day,
                hours_to_day_end=hrs_rem,
                active_rain_today=True,
                active_rain_recent=True,
            )

        active_rain_today, active_rain_recent = (
            self.load_intraday_active_liquid_rain(
                station_icao=icao,
                target_date_lst=target_date_lst,
                tz_name=tz_name,
                as_of_dt=as_of_dt,
                track_audit=track_audit,
            )
            if is_same_day
            else (False, False)
        )

        nws_rem_pop_pct: float | None = None
        latest_hourly = self._latest_nws_issued(icao, "hourly", as_of_dt, track_audit=track_audit)
        if latest_hourly is not None:
            rem_pops: list[float] = []
            for vs, _, _, pp, gen_dt, f_dt in self._get_nws_periods(icao, "hourly", latest_hourly):
                if f_dt > as_of_dt or (gen_dt is not None and gen_dt > as_of_dt):
                    continue
                if pp is None:
                    continue
                dt = _parse_utc_dt(vs)
                if dt is not None and eff_start <= dt < end_dt:
                    rem_pops.append(pp)
            if rem_pops:
                nws_rem_pop_pct = min(max(max(rem_pops), 0.8), 98.5)

        def _mos_rem_pop(model_name: str) -> float | None:
            mrows = self._load_latest_mos_rows(icao, model_name, as_of_dt, track_audit=track_audit)
            if not mrows:
                return None
            p_dry = 1.0
            found = False
            for ft, _, _, _, p6, _ in mrows:
                if not ft or p6 is None:
                    continue
                dt = _parse_utc_dt(ft)
                if dt is None:
                    continue
                ov_h = (min(dt, end_dt) - max(dt - timedelta(hours=6), eff_start)).total_seconds() / 3600.0
                if ov_h >= 1.5:
                    frac = min(1.0, ov_h / 6.0)
                    p_seg = min(max(float(p6) / 100.0, 0.0), 0.99)
                    p_dry *= (1.0 - p_seg) ** frac
                    found = True
            if found:
                return min(max(1.0 - p_dry, 0.008), 0.985)

            for ft, _, _, _, _, p12 in mrows:
                if not ft or p12 is None:
                    continue
                dt = _parse_utc_dt(ft)
                if dt is None:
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
            active_rain_today=active_rain_today,
            active_rain_recent=active_rain_recent,
        )

    def _eligible_calibration_settlements(
        self,
        as_of_dt: datetime,
        *,
        target_date_lst: str | None = None,
    ) -> list[tuple[str, str, str, float, str]]:
        """Only train on prior weather dates after settlement and local receipt."""
        prior_date_limit = target_date_lst or as_of_dt.date().isoformat()
        memo_key = (as_of_dt, prior_date_limit)
        cached = self._eligible_cal_by_ts.get(memo_key)
        if cached is not None:
            return cached

        eligible: list[tuple[str, str, str, float, str]] = []
        for (st, icao, rdate), rows in sorted(self._cal_settlements.items()):
            if rdate >= prior_date_limit:
                continue
            visible: set[tuple[float, str]] = set()
            any_settled_before_asof = False
            any_unsettled_prior_date = False
            for actual, tz, s_dt, f_dt in rows:
                if s_dt <= as_of_dt:
                    any_settled_before_asof = True
                    if f_dt <= as_of_dt:
                        visible.add((actual, tz))
                else:
                    any_unsettled_prior_date = True
            # The brackets of a given event measure the same high or low.
            # A later correction cannot retroactively invalidate earlier inputs.
            if visible:
                if len(visible) != 1 or not math.isfinite(next(iter(visible))[0]):
                    self.audit.record("calibration_settlements_invalid_or_conflicting_value", (st, icao, rdate))
                    continue
                value, zone = next(iter(visible))
                eligible.append((st, icao, rdate, value, zone))
            elif any_settled_before_asof:
                self.audit.record("calibration_settlements_blocked_by_fetched_at", (st, icao, rdate))
            elif any_unsettled_prior_date:
                self.audit.record("calibration_settlements_blocked_by_settlement_ts", (st, icao, rdate))
        self._eligible_cal_by_ts[memo_key] = eligible
        return eligible

    def load_empirical_calibrations(
        self,
        as_of_dt: datetime,
        *,
        prior: CalibrationParams | None = None,
        target_date_lst: str | None = None,
    ) -> dict[str, CalibrationParams]:
        base = prior or CalibrationParams()
        eligible = self._eligible_calibration_settlements(as_of_dt, target_date_lst=target_date_lst)
        cache_key = (
            base,
            tuple(
                (
                    st,
                    icao,
                    rdate,
                    actual,
                    min(datetime.fromisoformat(f"{rdate}T12:00:00+00:00"), as_of_dt),
                )
                for st, icao, rdate, actual, _ in eligible
            ),
        )
        cached = self._cal_result_cache.get(cache_key)
        if cached is not None:
            return cached

        high_ens_means, high_blended_errs, high_stds, high_actuals = [], [], [], []
        low_ens_means, low_blended_errs, low_stds, low_actuals = [], [], [], []

        for series_tk, icao, rdate, actual, tz_name in eligible:
            cutoff_dt = min(datetime.fromisoformat(f"{rdate}T12:00:00+00:00"), as_of_dt)
            ens = self.load_ensemble_members(
                station_icao=icao,
                target_date_lst=rdate,
                as_of_dt=cutoff_dt,
                track_audit=False,
            )
            is_high = series_tk.startswith("KXHIGH")
            metric = "high" if is_high else "low"
            members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
            if len(members) < 5:
                continue
            ens_mean = statistics.fmean(members)
            ens_std = statistics.pstdev(members)
            nws_pt, _ = self.load_nws_point_forecast(
                station_icao=icao,
                target_date_lst=rdate,
                metric=metric,
                as_of_dt=cutoff_dt,
                tz_name=tz_name,
                track_audit=False,
            )
            if is_high:
                high_ens_means.append(ens_mean)
                high_stds.append(ens_std)
                high_actuals.append(actual)
                ens_adj = ens_mean + base.uncalibrated_high_bias_f
                pred = (
                    (1.0 - base.nws_blend_weight) * ens_adj
                    + base.nws_blend_weight * (nws_pt + base.nws_high_bias_f)
                    if nws_pt is not None
                    else ens_adj
                )
                high_blended_errs.append(actual - pred)
            else:
                low_ens_means.append(ens_mean)
                low_stds.append(ens_std)
                low_actuals.append(actual)
                ens_adj = ens_mean + base.uncalibrated_low_bias_f
                pred = (
                    (1.0 - base.nws_blend_weight) * ens_adj
                    + base.nws_blend_weight * (nws_pt + base.nws_low_bias_f)
                    if nws_pt is not None
                    else ens_adj
                )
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
        res = {
            "high": _fit_blended(high_ens_means, high_blended_errs, high_stds, high_actuals, high_prior),
            "low": _fit_blended(low_ens_means, low_blended_errs, low_stds, low_actuals, low_prior),
        }
        self._cal_result_cache[cache_key] = res
        return res

    def load_station_bias_adjustments(
        self,
        calibrations: dict[str, CalibrationParams],
        as_of_dt: datetime,
        *,
        target_date_lst: str | None = None,
        shrinkage_n: float = 6.0,
        max_abs_bias_f: float = 4.5,
    ) -> dict[tuple[str, str], float]:
        eligible = self._eligible_calibration_settlements(as_of_dt, target_date_lst=target_date_lst)
        cache_key = (
            calibrations.get("high"),
            calibrations.get("low"),
            shrinkage_n, max_abs_bias_f,
            tuple(
                (
                    st,
                    icao,
                    rdate,
                    actual,
                    min(
                        datetime.fromisoformat(
                            f"{rdate}T12:00:00+00:00" if st.startswith("KXHIGH") else f"{rdate}T05:00:00+00:00"
                        ),
                        as_of_dt,
                    ),
                )
                for st, icao, rdate, actual, _ in eligible
            ),
        )
        cached = self._station_bias_result_cache.get(cache_key)
        if cached is not None:
            return cached

        residuals: dict[tuple[str, str], list[float]] = {}
        for series_tk, icao, rdate, actual, tz_name in eligible:
            is_high = series_tk.startswith("KXHIGH")
            metric = "high" if is_high else "low"
            cal = calibrations.get(metric) or CalibrationParams()
            raw_cutoff = datetime.fromisoformat(
                f"{rdate}T12:00:00+00:00" if is_high else f"{rdate}T05:00:00+00:00"
            )
            cutoff_dt = min(raw_cutoff, as_of_dt)
            ens = self.load_ensemble_members(
                station_icao=icao,
                target_date_lst=rdate,
                as_of_dt=cutoff_dt,
                track_audit=False,
            )
            members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
            if len(members) < 5:
                continue
            nws_pt, _ = self.load_nws_point_forecast(
                station_icao=icao,
                target_date_lst=rdate,
                metric=metric,
                as_of_dt=cutoff_dt,
                tz_name=tz_name,
                track_audit=False,
            )
            hr_pts = ens.get("highres_max_f" if is_high else "highres_min_f") or {}
            dist = build_temp_distribution(
                station_icao=icao,
                target_date_lst=rdate,
                metric=metric,
                raw_members_f=members,
                calibration=cal,
                nws_point_f=nws_pt,
                highres_points_f=hr_pts,
            )
            err = actual - dist.corrected_mean_f
            if abs(err) > 12.0:
                continue
            residuals.setdefault((icao, metric), []).append(err)

        out: dict[tuple[str, str], float] = {}
        for key, errs in residuals.items():
            n = len(errs)
            if n < 2:
                continue
            raw_mean = statistics.fmean(errs)
            shrunk = raw_mean * (n / (n + shrinkage_n))
            out[key] = round(max(-max_abs_bias_f, min(max_abs_bias_f, shrunk)), 3)
        self._station_bias_result_cache[cache_key] = out
        return out

    def load_rolling_model_station_biases(
        self,
        as_of_dt: datetime,
        *,
        target_date_lst: str,
        lookback_days: int = 32,
        shrinkage_n: float = 5.0,
        max_abs_bias_f: float = 6.5,
    ) -> dict[tuple[str, str], dict[str, float]]:
        """Strictly as-of rolling 30-day model-station biases from `historical_cli_daily` + `historical_model_daily`.

        Enforces `cli.fetched_at <= as_of_dt`, `model.fetched_at <= as_of_dt`, AND full LST day
        completion before CLI ingestion (`lst_day_end_utc <= cli.fetched_at`).
        """
        try:
            anchor_d = min(date.fromisoformat(target_date_lst), as_of_dt.date())
        except ValueError:
            return {}
        end_iso = anchor_d.isoformat()
        start_iso = (anchor_d - timedelta(days=lookback_days)).isoformat()

        cut_idx = bisect_right(self._hist_bias_avail_dts, as_of_dt)
        audit_key = (start_iso, end_iso, as_of_dt)
        if audit_key not in self._hist_bias_audit_recorded_anchors:
            self._hist_bias_audit_recorded_anchors.add(audit_key)
            for icao, mid, d_str, _, _, cli_dt, _, day_end_dt in self._hist_bias_rows[cut_idx:]:
                if not (start_iso <= d_str < end_iso):
                    continue
                if cli_dt < day_end_dt:
                    self.audit.record("historical_bias_blocked_preliminary_cli", (icao, mid, d_str))
                else:
                    self.audit.record("historical_bias_blocked_by_ingestion_lag", (icao, mid, d_str))

        eligible_rows: list[tuple[str, str, str, float | None, float | None]] = []
        for icao, mid, d_str, err_hi, err_lo, cli_dt, _, day_end_dt in self._hist_bias_rows[:cut_idx]:
            if not (start_iso <= d_str < end_iso):
                continue
            if cli_dt < day_end_dt:
                self.audit.record("historical_bias_blocked_preliminary_cli", (icao, mid, d_str))
                continue
            eligible_rows.append((icao, mid, d_str, err_hi, err_lo))

        cache_key = (start_iso, end_iso, shrinkage_n, max_abs_bias_f, tuple(eligible_rows))
        cached = self._rolling_bias_result_cache.get(cache_key)
        if cached is not None:
            return cached

        buckets: dict[tuple[str, str, str], list[float]] = {}
        for icao, mid, _, err_hi, err_lo in eligible_rows:
            if err_hi is not None and abs(err_hi) <= 15.0:
                buckets.setdefault((icao, "high", mid), []).append(err_hi)
            if err_lo is not None and abs(err_lo) <= 15.0:
                buckets.setdefault((icao, "low", mid), []).append(err_lo)

        out: dict[tuple[str, str], dict[str, float]] = {}
        for (ic, metric, md), errs in buckets.items():
            n = len(errs)
            if n < 3:
                continue
            raw_mean = statistics.fmean(errs)
            shrunk = raw_mean * (n / (n + shrinkage_n))
            clamped = round(max(-max_abs_bias_f, min(max_abs_bias_f, shrunk)), 3)
            out.setdefault((ic, metric), {})[md] = clamped
        self._rolling_bias_result_cache[cache_key] = out
        return out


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
    obs_is_dsm_confirmed: bool = False
    strike_type: str | None = None
    floor_strike: float | None = None
    cap_strike: float | None = None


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
    audit: _PointInTimeAudit | None = None,
) -> list[EvaluatedBracket]:
    """Build out-of-sample evaluation rows strictly from collected snapshots + settlements.

    Enforces actual point-in-time availability (`fetched_at <= entry_dt`, valid `settlement_ts`,
    valid station timezone, parsed UTC comparisons, and zero cross-timestamp event mixing).
    """
    pit_audit = audit if audit is not None else _PointInTimeAudit()
    asof = _AsOfDataIndex(conn, pit_audit)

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

    evaluated: list[EvaluatedBracket] = []
    for er in event_rows:
        event_ticker = str(er["event_ticker"])
        series_ticker = str(er["series_ticker"])
        target_date = str(er["target_date"])
        station_icao = str(er["station_icao"]).strip().upper()
        fee_type = er["fee_type"] or "quadratic"
        fee_multiplier = float(er["fee_multiplier"] or 1.0)

        tz_name = asof.get_timezone(station_icao)
        if tz_name is None:
            pit_audit.record("settlements_missing_or_invalid_timezone", (event_ticker, station_icao))
            continue

        # Pick snapshots strictly for this (event_ticker, station_icao) — critical for KXRAIN
        # where 38 different cities share one event_ticker!
        raw_snaps = conn.execute(
            """
            SELECT ms.*, s.result, s.strike_type, s.floor_strike, s.cap_strike,
                   s.settlement_ts
            FROM market_snapshots ms
            JOIN settlements s ON s.market_ticker = ms.market_ticker
            WHERE s.event_ticker = ?
              AND s.station_icao = ?
              AND s.result IN ('yes', 'no')
            """,
            (event_ticker, station_icao),
        ).fetchall()
        if not raw_snaps:
            continue

        # Enforce valid settlement_ts + parsed UTC snapshot_dt < settlement_dt (and < close_dt)
        by_ticker: dict[str, list[tuple[datetime, sqlite3.Row]]] = defaultdict(list)
        for r in raw_snaps:
            tk = str(r["market_ticker"])
            settle_dt = _parse_utc_dt(r["settlement_ts"])
            if settle_dt is None:
                pit_audit.record("settlements_missing_or_invalid_settlement_ts", tk)
                continue
            snap_dt = _parse_utc_dt(r["snapshot_ts"])
            if snap_dt is None:
                pit_audit.record("snapshots_missing_or_invalid_ts", (tk, str(r["snapshot_ts"])))
                continue
            if snap_dt >= settle_dt:
                pit_audit.record("snapshots_at_or_after_settlement", (tk, str(r["snapshot_ts"])))
                continue
            close_dt = _parse_utc_dt(r["close_time"])
            if close_dt is not None and snap_dt >= close_dt:
                pit_audit.record("snapshots_at_or_after_close", (tk, str(r["snapshot_ts"])))
                continue
            by_ticker[tk].append((snap_dt, r))

        if not by_ticker:
            continue
        for tk in by_ticker:
            by_ticker[tk].sort(key=lambda pair: pair[0])

        # Group brackets by their own earliest snapshot timestamp so no later bracket quote
        # can ever leak into an earlier bracket's event-level evaluation or shrinkage!
        by_entry_dt: dict[datetime, dict[str, list[tuple[datetime, sqlite3.Row]]]] = defaultdict(dict)
        for tk, pairs in by_ticker.items():
            by_entry_dt[pairs[0][0]][tk] = pairs

        if is_celsius_contract(series_ticker):
            continue
        is_high = series_ticker.startswith("KXHIGH")
        is_low = series_ticker.startswith("KXLOWT")
        is_rain = series_ticker == "KXRAIN"

        for entry_dt in sorted(by_entry_dt.keys()):
            group_by_ticker = by_entry_dt[entry_dt]
            ens = asof.load_ensemble_members(
                station_icao=station_icao,
                target_date_lst=target_date,
                as_of_dt=entry_dt,
            )

            has_highres_nwp = False
            is_phys_locked = False
            obs_is_dsm = False

            if is_high or is_low:
                metric = "high" if is_high else "low"
                members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
                if not members:
                    continue
                st_bias = asof.load_station_bias_adjustments(
                    cal_by_metric,
                    entry_dt,
                    target_date_lst=target_date,
                ).get((station_icao, metric), 0.0)
                model_st_biases = asof.load_rolling_model_station_biases(
                    entry_dt,
                    target_date_lst=target_date,
                ).get((station_icao, metric))
                nws_temp, _ = asof.load_nws_point_forecast(
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    metric=metric,
                    as_of_dt=entry_dt,
                    tz_name=tz_name,
                )
                mos_g = asof.load_mos_guidance(
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    metric=metric,
                    as_of_dt=entry_dt,
                    tz_name=tz_name,
                )
                (
                    obs_max,
                    obs_min,
                    _,
                    obs_exact,
                    obs_covers_start,
                    obs_dsm_max,
                    obs_dsm_min,
                ) = asof.load_intraday_observed_extremes_detailed(
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    tz_name=tz_name,
                    as_of_dt=entry_dt,
                )
                rem_ext, hrs_to_end = asof.load_remaining_day_nowcast_extreme(
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    metric=metric,
                    as_of_dt=entry_dt,
                    tz_name=tz_name,
                )
                obs_constraint = obs_max if is_high else obs_min
                obs_is_dsm = bool(obs_dsm_max if is_high else obs_dsm_min)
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
                    obs_is_dsm_confirmed=obs_is_dsm,
                    remaining_extreme_f=rem_ext,
                    hours_to_day_end=hrs_to_end,
                )
                is_phys_locked = is_temp_physically_locked(
                    metric=metric,
                    obs_constraint_f=obs_constraint,
                    obs_is_exact=obs_exact,
                    remaining_extreme_f=rem_ext,
                    remaining_sigma_f=dist.remaining_sigma_f,
                    hours_to_day_end=hrs_to_end,
                    obs_covers_day_start=obs_covers_start if is_low else True,
                )
                specs = [
                    BracketSpec(
                        ticker=tk,
                        strike_type=pairs[0][1]["strike_type"],
                        floor_strike=pairs[0][1]["floor_strike"],
                        cap_strike=pairs[0][1]["cap_strike"],
                    )
                    for tk, pairs in group_by_ticker.items()
                    if pairs[0][1]["strike_type"]
                ]
                probs = price_temperature_brackets(dist, specs)
            elif is_rain:
                if not ens["precip_in"]:
                    continue
                _, nws_pop = asof.load_nws_point_forecast(
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    metric="high",
                    as_of_dt=entry_dt,
                    tz_name=tz_name,
                )
                mos_g = asof.load_mos_guidance(
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    metric="high",
                    as_of_dt=entry_dt,
                    tz_name=tz_name,
                )
                _, _, rained, *_ = asof.load_intraday_observed_extremes_detailed(
                    station_icao=station_icao,
                    target_date_lst=target_date,
                    tz_name=tz_name,
                    as_of_dt=entry_dt,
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
                probs = {tk: p_rain for tk in group_by_ticker.keys()}
            else:
                continue

            short_ttl_cutoff_dt = entry_dt + timedelta(hours=2)

            for tk, pairs in group_by_ticker.items():
                if tk not in probs:
                    continue
                _, first = pairs[0]
                yb = first["yes_bid_dollars"]
                ya = first["yes_ask_dollars"]
                if yb is None and ya is None:
                    continue
                if yb is not None and ya is not None:
                    mid = 0.5 * (float(yb) + float(ya))
                else:
                    mid = float(ya if ya is not None else yb)

                subsequent = pairs[1:]
                sub_asks = [float(r["yes_ask_dollars"]) for _, r in subsequent if r["yes_ask_dollars"] is not None]
                sub_bids = [float(r["yes_bid_dollars"]) for _, r in subsequent if r["yes_bid_dollars"] is not None]
                ttl_asks = [
                    float(r["yes_ask_dollars"])
                    for dt_s, r in subsequent
                    if dt_s <= short_ttl_cutoff_dt and r["yes_ask_dollars"] is not None
                ]
                ttl_bids = [
                    float(r["yes_bid_dollars"])
                    for dt_s, r in subsequent
                    if dt_s <= short_ttl_cutoff_dt and r["yes_bid_dollars"] is not None
                ]
                ttl_path = tuple(
                    (
                        float(r["yes_bid_dollars"]) if r["yes_bid_dollars"] is not None else None,
                        float(r["yes_ask_dollars"]) if r["yes_ask_dollars"] is not None else None,
                        float(r["last_price_dollars"]) if r["last_price_dollars"] is not None else None,
                        float(r["volume_fp"]) if r["volume_fp"] is not None else None,
                    )
                    for dt_s, r in subsequent
                    if dt_s <= short_ttl_cutoff_dt
                )

                evaluated.append(
                    EvaluatedBracket(
                        event_ticker=event_ticker,
                        series_ticker=series_ticker,
                        market_ticker=tk,
                        station_icao=station_icao,
                        target_date_lst=target_date,
                        snapshot_ts=str(first["snapshot_ts"]),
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
                        obs_is_dsm_confirmed=obs_is_dsm,
                        strike_type=str(first["strike_type"]) if first["strike_type"] else None,
                        floor_strike=float(first["floor_strike"]) if first["floor_strike"] is not None else None,
                        cap_strike=float(first["cap_strike"]) if first["cap_strike"] is not None else None,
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
    pit_audit = _PointInTimeAudit()
    conn = _open_readonly_sqlite(db_path)
    try:
        items = _load_settled_evaluation_set(conn, calibration=calibration, audit=pit_audit)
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
            "point_in_time_audit": pit_audit.to_dict(),
        }

    model_probs = [x.model_prob for x in items]
    mkt_probs = [x.market_mid_prob for x in items]
    outcomes = [x.outcome_yes for x in items]
    # Real-world Kolmogorov event-normalized log-odds shrunk posterior strictly grouped by
    # (event_ticker, station_icao, snapshot_ts) so no later bracket quote ever leaks backward.
    by_evt_idx: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, x in enumerate(items):
        by_evt_idx[(x.event_ticker, x.station_icao, x.snapshot_ts)].append(i)
    shrunk_probs = [x.model_prob for x in items]
    evt_mid_sums: dict[tuple[str, str, str], float] = {}
    for ekey, idxs in by_evt_idx.items():
        et = ekey[0]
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
        b_specs = (
            {
                items[i].market_ticker: BracketSpec(
                    ticker=items[i].market_ticker,
                    strike_type=items[i].strike_type,
                    floor_strike=items[i].floor_strike,
                    cap_strike=items[i].cap_strike,
                )
                for i in idxs
                if items[i].strike_type
            }
            if is_temp_evt
            else None
        )
        evt_dsm = any(items[i].obs_is_dsm_confirmed for i in idxs)
        e_probs, e_mid_sum = shrink_event_probs_with_traded_books(
            entries,
            is_partition=is_temp_evt,
            bracket_specs=b_specs,
            obs_is_dsm_confirmed=evt_dsm,
            use_parametric_model=True,
        )
        evt_mid_sums[ekey] = e_mid_sum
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
        allow_buy = (p_post >= 0.45) or (
            evt_mid_sums.get((x.event_ticker, x.station_icao, x.snapshot_ts), 1.0) < 0.98
        )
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
        "point_in_time_audit": pit_audit.to_dict(),
    }


def _snapshot_evidence() -> dict[str, Any]:
    """Selection and execution limitations apply even when the as-of input audit passes."""
    return {
        "evidence_scope": "settled_snapshot_proxy",
        "fill_method": "aggregate_volume_delta",
        "eligible_for_promotion": False,
        "live_authorized": False,
    }


def _empty_portfolio_summary(initial_bankroll: float, volume_capture_frac: float) -> dict[str, Any]:
    return {
        **_snapshot_evidence(),
        "initial_bankroll_dollars": round(initial_bankroll, 2),
        "final_equity_dollars": round(initial_bankroll, 2),
        "peak_pending_dollars": 0.0,
        "calendar_days": 0,
        "net_pnl_dollars": 0.0,
        "total_return_pct": 0.0,
        "volume_capture_frac": volume_capture_frac,
        "all_days_daily_return_pct": 0.0,
        "live_cadence_daily_return_pct": 0.0,
        "live_cadence_days": 0,
        **_realized_path(initial_bankroll, initial_bankroll, (), {}),
        "filled_markets": 0,
        "winning_markets": 0,
        "win_rate_pct": 0.0,
        "total_fees_dollars": 0.0,
        "winning_days": 0,
        "active_days": 0,
        "city_day_pnl_95pct_ci": [None, None],
        "daily_breakdown": [],
    }


def _price_snapshot_events(
    asof: _AsOfDataIndex,
    mkt_meta: dict[str, dict[str, Any]],
    sweeps_by_ts: dict[str, list[tuple]],
    sweep_dt_by_ts: dict[str, datetime],
) -> tuple[dict, dict]:
    """Price observed brackets using only the current sweep and time-filtered weather inputs.

    Both historical replay and prospective observations can call this without
    supplying any future outcomes, quotes, printed trades or settlement times.
    """
    # Cache raw model probabilities per ((event_ticker, station_icao), 30-min bucket) at earliest UTC ts in bucket
    raw_cache: dict[tuple[tuple[str, str], str], tuple[dict[str, float], bool, bool, int]] = {}
    dsm_cache: dict[tuple[tuple[str, str], str], bool] = {}
    for ts_iso in sorted(sweeps_by_ts.keys(), key=lambda t: sweep_dt_by_ts[t]):
        ts_dt = sweep_dt_by_ts[ts_iso]
        bucket = _bucket_key_utc(ts_dt)
        # Price only the contracts visible together when the bucket starts.
        # A later listing can otherwise change normalization for earlier quotes.
        event_tickers_map: dict[tuple[str, str], list[str]] = defaultdict(list)
        for row in sweeps_by_ts[ts_iso]:
            meta = mkt_meta[row[0]]
            event_tickers_map[(str(meta["event_ticker"]), str(meta["station_icao"]))].append(row[0])
        for ekey, tickers in event_tickers_map.items():
            m0 = mkt_meta[tickers[0]]
            ck = (ekey, bucket)
            if ck in raw_cache:
                continue

            st = str(m0["series_ticker"])
            icao = str(m0["station_icao"])
            tdate = str(m0["target_date_lst"])
            tz_name = str(m0["timezone"])
            if is_celsius_contract(st, m0):
                continue
            is_high = st.startswith("KXHIGH")
            is_low = st.startswith("KXLOWT")
            is_rain = st == "KXRAIN"

            ens = asof.load_ensemble_members(
                station_icao=icao,
                target_date_lst=tdate,
                as_of_dt=ts_dt,
            )
            if is_high or is_low:
                metric = "high" if is_high else "low"
                members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
                if not members:
                    raw_cache[ck] = ({}, False, False, 0)
                    dsm_cache[ck] = False
                    continue
                cal_by_metric = asof.load_empirical_calibrations(
                    ts_dt,
                    target_date_lst=tdate,
                )
                st_bias = asof.load_station_bias_adjustments(
                    cal_by_metric,
                    ts_dt,
                    target_date_lst=tdate,
                ).get((icao, metric), 0.0)
                model_st_biases = asof.load_rolling_model_station_biases(
                    ts_dt,
                    target_date_lst=tdate,
                ).get((icao, metric))
                nws_temp, _ = asof.load_nws_point_forecast(
                    station_icao=icao,
                    target_date_lst=tdate,
                    metric=metric,
                    as_of_dt=ts_dt,
                    tz_name=tz_name,
                )
                mos_g = asof.load_mos_guidance(
                    station_icao=icao,
                    target_date_lst=tdate,
                    metric=metric,
                    as_of_dt=ts_dt,
                    tz_name=tz_name,
                )
                (
                    obs_max,
                    obs_min,
                    _,
                    obs_exact,
                    obs_covers_start,
                    obs_dsm_max,
                    obs_dsm_min,
                ) = asof.load_intraday_observed_extremes_detailed(
                    station_icao=icao,
                    target_date_lst=tdate,
                    tz_name=tz_name,
                    as_of_dt=ts_dt,
                )
                obs_is_dsm = bool(obs_dsm_max if is_high else obs_dsm_min)
                rem_ext, hrs_to_end = asof.load_remaining_day_nowcast_extreme(
                    station_icao=icao,
                    target_date_lst=tdate,
                    metric=metric,
                    as_of_dt=ts_dt,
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
                phys_locked = is_temp_physically_locked(
                    metric=metric,
                    obs_constraint_f=obs_constraint,
                    obs_is_exact=obs_exact,
                    remaining_extreme_f=rem_ext,
                    remaining_sigma_f=dist.remaining_sigma_f,
                    hours_to_day_end=hrs_to_end,
                    obs_covers_day_start=obs_covers_start if is_low else True,
                )
                specs = [
                    BracketSpec(
                        ticker=tk,
                        strike_type=mkt_meta[tk]["strike_type"],
                        floor_strike=mkt_meta[tk]["floor_strike"],
                        cap_strike=mkt_meta[tk]["cap_strike"],
                    )
                    for tk in tickers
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
                rain_g = asof.load_remaining_day_rain_guidance(
                    station_icao=icao,
                    target_date_lst=tdate,
                    as_of_dt=ts_dt,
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
                    active_rain_today=rain_g.active_rain_today,
                    active_rain_recent=rain_g.active_rain_recent,
                )
                probs = {tk: p_rain for tk in tickers}
                raw_cache[ck] = (probs, has_hr, phys_locked, len(ens["precip_in"]))
                dsm_cache[ck] = bool(rain_g.already_rained)
            else:
                raw_cache[ck] = ({}, False, False, 0)
                dsm_cache[ck] = False
    return raw_cache, dsm_cache


def _precompute_portfolio_replay(db_path: Path, *, pricing_max_age: int | None = None) -> dict[str, Any]:
    """Precompute as-of event probabilities on the settled-only research sample.

    The pilot passes pricing_max_age so rejected collection windows cannot
    set the forecast bucket for later valid quotes. Retain the full original
    calendar for reporting coverage, even on days with no accepted sweeps.

    Enforces actual point-in-time availability at every decision timestamp:
    - Read-only SQLite access (`mode=ro` + `PRAGMA query_only = ON`)
    - Parsed UTC datetime comparisons everywhere (never raw ISO string comparisons)
    - Actual ingestion (`fetched_at <= as_of_dt`) alongside publication/settlement timestamps
      for Open-Meteo, NWS, MOS, ASOS observations, DSMs, calibration settlements, and rolling biases
    - Never invents missing `settlement_ts` or station timezones; reports unsupported rows explicitly
    - Per-snapshot `close_time` tracking so later snapshots never backfill earlier ones
    """
    pit_audit = _PointInTimeAudit()
    conn = _open_readonly_sqlite(db_path)
    try:
        asof = _AsOfDataIndex(conn, pit_audit)

        settled_rows = conn.execute(
            """
            SELECT s.market_ticker, s.series_ticker, s.event_ticker, s.station_icao,
                   s.target_date AS target_date_lst, s.strike_type, s.floor_strike, s.cap_strike,
                   COALESCE(sr.fee_type, 'quadratic') AS fee_type,
                   COALESCE(sr.fee_multiplier, 1.0) AS fee_multiplier,
                   s.result, s.settlement_ts, s.fetched_at AS settlement_fetched_at
            FROM settlements s
            LEFT JOIN series sr ON sr.ticker = s.series_ticker
            WHERE s.result IN ('yes', 'no')
              AND s.target_date IS NOT NULL
              AND s.station_icao IS NOT NULL
            """
        ).fetchall()

        mkt_meta: dict[str, dict[str, Any]] = {}
        for r in settled_rows:
            tk = str(r["market_ticker"])
            icao = str(r["station_icao"]).strip().upper()
            settle_dt = _parse_utc_dt(r["settlement_ts"])
            if settle_dt is None:
                pit_audit.record("settlements_missing_or_invalid_settlement_ts", tk)
                continue
            tz_name = asof.get_timezone(icao)
            if tz_name is None:
                pit_audit.record("settlements_missing_or_invalid_timezone", tk)
                continue
            row_dict = dict(r)
            row_dict["station_icao"] = icao
            row_dict["timezone"] = tz_name
            fetched = _receipt_bound(r["settlement_fetched_at"])
            if fetched is None:
                pit_audit.record("settlements_missing_or_invalid_receipt", tk)
                continue
            # Local receipts are truncated to seconds. Wait through that second,
            # while still using the exchange clock to exclude post-settlement books.
            row_dict["settlement_available_dt"] = max(settle_dt, fetched)
            row_dict["settlement_dt"] = settle_dt
            mkt_meta[tk] = row_dict

        if not mkt_meta:
            return {
                "mkt_meta": {},
                "sweeps_by_ts": {},
                "next_snap_map": {},
                "sweeps_per_day": {},
                "raw_cache": {},
                "dsm_cache": {},
                "snap_close_time_map": {},
                "point_in_time_audit": pit_audit.to_dict(),
            }

        snap_rows = conn.execute(
            """
            SELECT ms.market_ticker, ms.snapshot_ts, ms.yes_bid_dollars, ms.yes_ask_dollars,
                   ms.yes_bid_size_fp, ms.yes_ask_size_fp, ms.volume_fp, ms.close_time
            FROM market_snapshots ms
            JOIN settlements s ON s.market_ticker = ms.market_ticker
            WHERE s.result IN ('yes', 'no')
              AND s.target_date IS NOT NULL
              AND s.station_icao IS NOT NULL
              AND ms.yes_bid_dollars IS NOT NULL
              AND ms.yes_ask_dollars IS NOT NULL
            """
        ).fetchall()

        snaps_by_ticker_dt: dict[
            str, list[tuple[datetime, str, float, float, float | None, float | None, float | None, str | None]]
        ] = defaultdict(list)
        sweeps_by_ts: dict[str, list[tuple[str, float, float, float | None, float | None, float | None]]] = defaultdict(list)
        sweep_dt_by_ts: dict[str, datetime] = {}
        sweeps_per_day: dict[str, set[str]] = defaultdict(set)
        snap_close_time_map: dict[tuple[str, str], str | None] = {}

        for r in snap_rows:
            tk = str(r["market_ticker"])
            meta = mkt_meta.get(tk)
            if meta is None:
                continue
            ts_iso = str(r["snapshot_ts"])
            snap_dt = _parse_utc_dt(ts_iso)
            if snap_dt is None:
                pit_audit.record("snapshots_missing_or_invalid_ts", (tk, ts_iso))
                continue
            if snap_dt >= meta["settlement_dt"]:
                pit_audit.record("snapshots_at_or_after_settlement", (tk, ts_iso))
                continue
            close_raw = str(r["close_time"]) if r["close_time"] else None
            close_dt = _parse_utc_dt(close_raw) if close_raw else None
            if close_dt is not None and snap_dt >= close_dt:
                pit_audit.record("snapshots_at_or_after_close", (tk, ts_iso))
                continue

            bid = float(r["yes_bid_dollars"])
            ask = float(r["yes_ask_dollars"])
            bsz = float(r["yes_bid_size_fp"]) if r["yes_bid_size_fp"] is not None else None
            asz = float(r["yes_ask_size_fp"]) if r["yes_ask_size_fp"] is not None else None
            vol = float(r["volume_fp"]) if r["volume_fp"] is not None else None

            snaps_by_ticker_dt[tk].append((snap_dt, ts_iso, bid, ask, bsz, asz, vol, close_raw))
            sweeps_by_ts[ts_iso].append((tk, bid, ask, bsz, asz, vol))
            sweep_dt_by_ts[ts_iso] = snap_dt
            snap_close_time_map[(tk, ts_iso)] = close_raw
            utc_str = snap_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            sweeps_per_day[str(meta["target_date_lst"])].add(utc_str[:13])

        for ts_iso in sweeps_by_ts:
            sweeps_by_ts[ts_iso].sort(key=lambda row: row[0])

        next_snap_map: dict[tuple[str, str], tuple[str, float, float, float | None]] = {}
        for tk, arr in snaps_by_ticker_dt.items():
            arr.sort(key=lambda item: item[0])
            # Populate mkt_meta close_time ONLY from the earliest snapshot if it had one (never from later snapshots)
            if arr and arr[0][7]:
                mkt_meta[tk]["close_time"] = arr[0][7]
            for i in range(len(arr) - 1):
                ts_cur = arr[i][1]
                _, ts_nxt, nb, na, _, _, nv, _ = arr[i + 1]
                next_snap_map[(tk, ts_cur)] = (ts_nxt, nb, na, nv)

        pricing_sweeps = sweeps_by_ts
        if pricing_max_age is not None:
            from kalshi_weather.market_receipts import timed_sweeps
            pricing_sweeps, _, _ = timed_sweeps(conn, mkt_meta, sweeps_by_ts, snap_close_time_map,
                                                max_age=pricing_max_age)
        raw_cache, dsm_cache = _price_snapshot_events(asof, mkt_meta, pricing_sweeps, sweep_dt_by_ts)
    finally:
        conn.close()

    return {
        "mkt_meta": mkt_meta,
        "sweeps_by_ts": sweeps_by_ts,
        "next_snap_map": next_snap_map,
        "sweeps_per_day": sweeps_per_day,
        "raw_cache": raw_cache,
        "dsm_cache": dsm_cache,
        "snap_close_time_map": snap_close_time_map,
        "point_in_time_audit": pit_audit.to_dict(),
    }


def _realized_path(bankroll, final_equity, sweeps, net_by_receipt):
    """Measure settled equity at each distinct receipt, including after the final sweep.

    A quote poll can batch many settlements. Keep ties atomic, and never
    attribute their payouts to earlier weather dates in this path.
    """
    times = [at for ts in sweeps if (at := _parse_utc_dt(ts)) is not None]
    equity = peak = float(bankroll)
    drawdown = 0.0
    daily = defaultdict(list)
    for at, amounts in sorted(net_by_receipt.items()):
        delta = math.fsum(amounts)
        equity += delta
        peak = max(peak, equity)
        if peak > 0:
            drawdown = max(drawdown, (peak-equity)/peak)
        daily[at.astimezone(timezone.utc).date().isoformat()].append(delta)
        times.append(at.astimezone(timezone.utc))
    if not math.isclose(equity, final_equity, abs_tol=1e-7, rel_tol=1e-10):
        raise AssertionError("Receipt timeline does not reconcile with final equity")
    days = (max(times).date()-min(times).date()).days+1 if times else 0
    return {
        "max_drawdown_pct": round(drawdown*100, 2),
        "drawdown_basis": "settled equity at distinct local receipt times, open positions at cost",
        "receipt_calendar_days": days,
        "net_by_receipt_date_utc": {day:round(math.fsum(values), 6) for day,values in daily.items()},
        "mean_daily_net_pct_initial": round(100*(equity-bankroll)/bankroll/days, 6)
        if days and bankroll > 0 else None,
    }


def _weather_calendar(sweeps, meta):
    """Continuous target dates before any trade selection, including idle days."""
    days = {date.fromisoformat(meta[row[0]]["target_date_lst"])
            for rows in sweeps.values() for row in rows}
    if not days:
        return []
    first, last = min(days), max(days)
    return [(first + timedelta(days=i)).isoformat() for i in range((last-first).days+1)]


def _fund_order(requested, price, side, maker, meta, budget):
    """Fit principal and rounded fees under the tightest available cap."""
    if not math.isfinite(budget) or budget <= 0 or not 0 < price < 1 or side not in ("bid", "ask"):
        return 0, 0.0
    principal = price if side == "bid" else 1.0-price
    def liability(n):
        return n * principal + float(compute_fee(n, price, is_maker=maker, fee_type=meta["fee_type"],
                                                fee_multiplier=meta["fee_multiplier"]))

    lo, hi = 0, min(int(requested), math.floor((budget+1e-9)/principal))
    while lo < hi:
        mid = (lo+hi+1)//2
        if liability(mid) <= budget+1e-9:
            lo = mid
        else:
            hi = mid-1
    return lo, liability(lo) if lo else 0.0


def _maker_resolution(start, ttl_hours, close, next_book):
    """Missing or late observations imply no modeled fill and lock cash to expiry."""
    if not math.isfinite(ttl_hours) or ttl_hours <= 0:
        raise ValueError("Invalid passive quote lifetime")
    expiry = start + timedelta(hours=ttl_hours)
    close_dt = _parse_utc_dt(close)
    if close_dt is not None:
        expiry = min(expiry, close_dt)
    observed = _parse_utc_dt(next_book[0]) if next_book else None
    if observed is None or not start < observed < expiry:
        return max(expiry, start), None
    return observed, next_book


def run_portfolio_backtest(
    db_path: Path,
    *,
    initial_bankroll: float = 1000.0,
    kelly_fraction: float = 0.85,
    max_market_pct: float = 0.10,
    max_region_pct: float = 0.40,
    max_total_pct: float = 0.95,
    volume_capture_frac: float = 0.50,
    max_ttl_hours: float = 2.0,
    maker_safety_margin: float = 0.02,
    max_contracts_per_order: int = 500,
    precomputed: dict[str, Any] | None = None,
    record_decisions: bool = False,
) -> dict[str, Any]:
    """Simulate a portfolio using historical snapshots and aggregate volume.

    Executes the exact production `evaluate_market_opportunity` strategy across all settled
    Production `market_snapshots`, enforcing:
    - Zero lookahead (`fetched_at <= snapshot_ts` for NWS, NWP ensembles, MOS, ASOS obs, DSM, and calibrations)
    - Causal fill timing (passive maker fills resolve strictly at their future check timestamp `ts_nxt`,
      never mutating state at `ts_iso` from future snapshots)
    - Exact Kalshi fee schedule ($0 maker / quadratic taker)
    - Hold filled collateral through both exchange settlement and local receipt
    - Realistic multi-sweep partial-fill accumulation capped per sweep by actual observed
      Production `volume_fp` delta (`volume_capture_frac * dv`) within `max_ttl_hours`
    """
    if not 0 <= volume_capture_frac <= 1 or not math.isfinite(max_ttl_hours) or max_ttl_hours <= 0:
        raise ValueError("Invalid volume capture or maker lifetime")
    data = precomputed if precomputed is not None else _precompute_portfolio_replay(db_path)
    mkt_meta: dict[str, dict[str, Any]] = data["mkt_meta"]
    sweeps_by_ts: dict[str, list[tuple[str, float, float, float | None, float | None, float | None]]] = data["sweeps_by_ts"]
    next_snap_map: dict[tuple[str, str], tuple[str, float, float, float | None]] = data["next_snap_map"]
    sweeps_per_day: dict[str, set[str]] = data["sweeps_per_day"]
    raw_cache: dict[tuple[tuple[str, str], str], tuple[dict[str, float], bool, bool, int]] = data["raw_cache"]
    dsm_cache: dict[tuple[tuple[str, str], str], bool] = data.get("dsm_cache", {})
    snap_close_time_map: dict[tuple[str, str], str | None] = data.get("snap_close_time_map") or {}
    pit_audit_dict = data.get("point_in_time_audit")

    if not mkt_meta or not sweeps_by_ts:
        empty = _empty_portfolio_summary(initial_bankroll, volume_capture_frac)
        if pit_audit_dict is not None:
            empty["point_in_time_audit"] = pit_audit_dict
        if record_decisions:
            empty["decisions"] = []
        return empty

    # Portfolio state
    cash = float(initial_bankroll)
    net_by_receipt: dict[datetime, list[float]] = defaultdict(list)
    total_fees = 0.0

    open_positions: list[dict[str, Any]] = []
    open_exp_by_ticker: dict[str, float] = defaultdict(float)
    open_exp_by_region: dict[str, float] = defaultdict(float)
    prev_mid_by_ticker: dict[str, float] = {}
    prev_vol_by_ticker: dict[str, float] = {}

    pnl_by_market: dict[str, float] = defaultdict(float)
    pnl_by_day: dict[str, float] = defaultdict(float)
    deployed_by_day: dict[str, float] = defaultdict(float)
    fills_by_day: dict[str, int] = defaultdict(int)
    pnl_by_city_day: dict[tuple[str, str], float] = defaultdict(float)
    settled_trade_dates: set[str] = set()
    decisions_log: list[dict[str, Any]] = []

    # Pending passive maker orders resolved strictly when replay clock reaches `fill_dt == ts_nxt`
    pending_maker_checks: list[tuple[datetime, int, dict[str, Any]]] = []
    submit_seq = 0
    held = peak_held = 0.0

    def _settle_up_to(now_dt: datetime) -> None:
        nonlocal cash
        remaining: list[dict[str, Any]] = []
        for pos in open_positions:
            if pos["settlement_dt"] <= now_dt:
                payout = pos["contracts"] * (1.0 if pos["won"] else 0.0)
                cash += payout
                net = payout - pos["total_cost"]
                net_by_receipt[pos["settlement_dt"]].append(net)
                open_exp_by_ticker[pos["ticker"]] = max(0.0, open_exp_by_ticker[pos["ticker"]] - pos["total_cost"])
                open_exp_by_region[pos["region"]] = max(0.0, open_exp_by_region[pos["region"]] - pos["total_cost"])
                pnl_by_market[pos["ticker"]] += net
                pnl_by_day[pos["target_date_lst"]] += net
                pnl_by_city_day[(pos["station_icao"], pos["target_date_lst"])] += net
                settled_trade_dates.add(pos["target_date_lst"])
            else:
                remaining.append(pos)
        open_positions[:] = remaining

    def _apply_fill(
        *,
        tk: str,
        meta: dict[str, Any],
        side: str,
        px: float,
        is_maker: bool,
        reg: str,
        fill_qty: int,
        reserved: float,
    ) -> None:
        nonlocal cash, total_fees
        qty = fill_qty
        if qty <= 0:
            return
        fee = float(compute_fee(qty, px, is_maker=is_maker, fee_type=meta["fee_type"],
                                fee_multiplier=meta["fee_multiplier"]))
        total_cost = qty * (px if side == "bid" else 1.0-px) + fee
        if total_cost > min(reserved, cash-held) + 1e-8:
            raise AssertionError("Fill exceeded funded amount")

        settle_dt = meta["settlement_available_dt"]
        if settle_dt is None:
            return

        cash -= total_cost
        total_fees += fee
        open_exp_by_ticker[tk] += total_cost
        open_exp_by_region[reg] += total_cost
        deployed_by_day[str(meta["target_date_lst"])] += total_cost
        fills_by_day[str(meta["target_date_lst"])] += 1

        outcome_yes = 1 if meta["result"] == "yes" else 0
        won = (outcome_yes == 1) if side == "bid" else (outcome_yes == 0)
        open_positions.append(
            {
                "ticker": tk,
                "station_icao": str(meta["station_icao"]),
                "region": reg,
                "target_date_lst": str(meta["target_date_lst"]),
                "contracts": qty,
                "total_cost": total_cost,
                "won": won,
                "settlement_dt": settle_dt,
            }
        )

    def _resolve_pending_up_to(now_dt: datetime) -> None:
        nonlocal held
        if not pending_maker_checks:
            return
        pending_maker_checks.sort(key=lambda item: (item[0], item[1]))
        still_pending: list[tuple[datetime, int, dict[str, Any]]] = []
        for fill_dt, seq_id, item in pending_maker_checks:
            if fill_dt <= now_dt:
                _settle_up_to(fill_dt)
                # Convert this reservation to filled risk without re-sizing
                # an accepted order against later prices or later equity.
                held -= item["reserved"]
                open_exp_by_ticker[item["tk"]] -= item["reserved"]
                open_exp_by_region[item["reg"]] -= item["reserved"]
                _apply_fill(
                    tk=item["tk"],
                    meta=item["meta"],
                    side=item["side"],
                    px=item["px"],
                    is_maker=True,
                    reg=item["reg"],
                    fill_qty=item["max_fill_qty"],
                    reserved=item["reserved"],
                )
            else:
                still_pending.append((fill_dt, seq_id, item))
        pending_maker_checks[:] = still_pending

    sorted_sweeps = sorted(
        sweeps_by_ts.keys(),
        key=lambda ts: _parse_utc_dt(ts) or _MAX_UTC_DT,
    )

    for ts_iso in sorted_sweeps:
        ref_dt = _parse_utc_dt(ts_iso)
        if ref_dt is None:
            continue
        _resolve_pending_up_to(ref_dt)
        _settle_up_to(ref_dt)
        bucket = _bucket_key_utc(ref_dt)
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

        candidates: list[tuple[float, Any, dict[str, Any], tuple[str, float, float, float | None, float | None, float | None], float, float]] = []
        for ekey, evt_rows in by_event.items():
            evt = ekey[0]
            raw_probs, has_hr, phys_locked, sample_count = raw_cache.get((ekey, bucket), ({}, False, False, 0))
            if not raw_probs:
                for tk, bid, ask, *_ in evt_rows:
                    prev_mid_by_ticker[tk] = 0.5 * (bid + ask)
                continue

            is_temp_evt = not evt.startswith("KXRAIN")
            obs_is_dsm = bool(dsm_cache.get((ekey, bucket), False))
            entries = [
                (tk, raw_probs[tk], bid, ask, has_hr, phys_locked)
                for tk, bid, ask, *_ in evt_rows
                if tk in raw_probs
            ]
            if not entries:
                continue
            b_specs = (
                {
                    tk: BracketSpec(
                        ticker=tk,
                        strike_type=str(mkt_meta[tk]["strike_type"]),
                        floor_strike=mkt_meta[tk].get("floor_strike"),
                        cap_strike=mkt_meta[tk].get("cap_strike"),
                    )
                    for tk, *_ in evt_rows
                    if tk in raw_probs and mkt_meta[tk].get("strike_type")
                }
                if is_temp_evt
                else None
            )
            shrunk_probs, e_mid_sum = shrink_event_probs_with_traded_books(
                entries,
                is_partition=is_temp_evt,
                bracket_specs=b_specs,
                obs_is_dsm_confirmed=obs_is_dsm,
                use_parametric_model=True,
            )

            for row in evt_rows:
                tk, bid, ask, bsz, asz, vol = row
                meta = mkt_meta[tk]
                icao = str(meta["station_icao"])
                reg = get_station_region(icao)
                tz_name = str(meta["timezone"])
                p_raw = raw_probs.get(tk)
                p_fair = shrunk_probs.get(tk)
                prev_mid = prev_mid_by_ticker.get(tk)
                prev_mid_by_ticker[tk] = 0.5 * (bid + ask)
                pv = prev_vol_by_ticker.get(tk)
                dv_prev = max(0.0, vol - pv) if (vol is not None and pv is not None) else 0.0
                if vol is not None:
                    prev_vol_by_ticker[tk] = vol

                if p_raw is None or p_fair is None:
                    continue

                snap_close_time = (
                    snap_close_time_map[(tk, ts_iso)]
                    if (tk, ts_iso) in snap_close_time_map
                    else meta.get("close_time")
                )

                tot_exp = held + sum(p["total_cost"] for p in open_positions)
                prop = evaluate_market_opportunity(
                    market_ticker=tk,
                    series_ticker=str(meta["series_ticker"]),
                    event_ticker=evt,
                    station_icao=icao,
                    target_date_lst=str(meta["target_date_lst"]),
                    model_prob_yes=p_fair,
                    yes_bid=bid,
                    yes_ask=ask,
                    close_time_iso=snap_close_time,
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
                    roc = (prop.net_ev_per_contract / cost_pc) * (1.0 + min(3.0, math.log1p(dv_prev)))
                    candidates.append((roc, prop, meta, row, p_fair, p_raw))

        candidates.sort(key=lambda x: (-x[0], x[1].market_ticker))
        submitted = []
        if record_decisions:
            decisions_log.append(dict(snapshot_ts=ts_iso, cash_before_sweep=round(cash-held, 6),
                                      pending_before_sweep=round(held, 6),
                                      equity_before_sweep=round(cur_equity, 6), submitted_orders=submitted))

        for _, prop, meta, row, p_fair, p_raw in candidates:
            tk, bid, ask, bsz, asz, vol = row
            px, side, reg = float(prop.limit_price), str(prop.side), prop.region
            budget = min(cash-held, cfg.max_dollars_per_trade-open_exp_by_ticker[tk],
                         cfg.max_region_exposure_dollars-open_exp_by_region[reg],
                         max_total_exp-held-sum(p["total_cost"] for p in open_positions))
            requested = int(prop.contracts)
            if not prop.is_maker:
                requested = min(requested, math.floor((asz if side == "bid" else bsz) or 0))
            qty, amount = _fund_order(requested, px, side, prop.is_maker, meta, budget)
            if not qty:
                continue
            if record_decisions:
                submitted.append(dict(market_ticker=tk, side=side, is_maker=bool(prop.is_maker),
                                      limit_price=px, contracts=qty, reserved=round(amount, 6),
                                      model_prob=round(float(p_fair), 6), raw_model_prob=round(float(p_raw), 6),
                                      net_ev_per_contract=round(float(prop.net_ev_per_contract), 6)))
            if not prop.is_maker:
                _apply_fill(tk=tk, meta=meta, side=side, px=px, is_maker=False, reg=reg,
                            fill_qty=qty, reserved=amount)
                continue

            # Reserve every posted order. Future data may affect only the
            # resolution event, never which orders compete for today's funds.
            held += amount
            peak_held = max(peak_held, held)
            open_exp_by_ticker[tk] += amount
            open_exp_by_region[reg] += amount
            close = snap_close_time_map.get((tk, ts_iso), meta.get("close_time"))
            due, check = _maker_resolution(ref_dt, max_ttl_hours, close, next_snap_map.get((tk, ts_iso)))
            modeled = 0
            if check is not None:
                _, nb, na, nv = check
                dv = max(0.0, nv-vol) if nv is not None and vol is not None else 0.0
                crossed = na <= px if side == "bid" else nb >= px
                if crossed or nb-1e-9 <= px <= na+1e-9:
                    modeled = min(qty, max(0, math.floor(dv*volume_capture_frac)))
            submit_seq += 1
            pending_maker_checks.append((due, submit_seq, dict(tk=tk, meta=meta, side=side, px=px,
                                        reg=reg, reserved=amount, max_fill_qty=modeled)))

    _resolve_pending_up_to(_MAX_UTC_DT)
    _settle_up_to(_MAX_UTC_DT)

    if abs(held) > 1e-7 or open_positions:
        raise AssertionError("Pending collateral or open positions remain at end of replay")
    final_equity = cash
    net_pnl = final_equity - initial_bankroll
    total_ret_pct = (net_pnl / initial_bankroll) * 100.0 if initial_bankroll > 0 else 0.0

    sorted_days = _weather_calendar(sweeps_by_ts, mkt_meta)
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

    n_active_days = len(settled_trade_dates)
    calendar_days = len(sorted_days)
    all_days_geom = (
        ((final_equity / initial_bankroll) ** (1.0 / calendar_days) - 1.0) * 100.0
        if (calendar_days > 0 and final_equity >= 0 and initial_bankroll > 0)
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

    result: dict[str, Any] = {
        **_snapshot_evidence(),
        "initial_bankroll_dollars": round(initial_bankroll, 2),
        "final_equity_dollars": round(final_equity, 2),
        "peak_pending_dollars": round(peak_held, 4),
        "net_pnl_dollars": round(net_pnl, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "volume_capture_frac": volume_capture_frac,
        "all_days_daily_return_pct": round(all_days_geom, 2),
        "live_cadence_daily_return_pct": round(live_days_geom, 2),
        "live_cadence_days": len(live_day_factors),
        **_realized_path(initial_bankroll, final_equity, sorted_sweeps, net_by_receipt),
        "filled_markets": filled_markets,
        "winning_markets": winning_markets,
        "win_rate_pct": round(win_rate, 1),
        "total_fees_dollars": round(total_fees, 2),
        "winning_days": winning_days,
        "active_days": n_active_days,
        "calendar_days": calendar_days,
        "city_day_pnl_95pct_ci": list(bootstrap_ci(list(pnl_by_city_day.values()))),
        "daily_breakdown": daily_breakdown,
    }
    if pit_audit_dict is not None:
        result["point_in_time_audit"] = pit_audit_dict
    if record_decisions:
        result["decisions"] = decisions_log
    return result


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
    record_decisions: bool = False,
) -> dict[str, Any]:
    """Simulate a scaled portfolio using historical snapshots and aggregate volume.

    Research assumptions for the historical replay include the following.
    1. Remaining-hours calibrated `KXRAIN` maker channel (750k contracts/day pool)
    2. Multi-level passive ladders (`L1` price-improved + `L2` top-of-book join + optional `L3`)
       with strict non-double-counted observed volume allocation (`dv * volume_capture_frac`)
    3. Liquidity-proportional per-rung clip caps (`PortfolioScaleAllocator`) to eliminate
       adverse fill-size skew
    4. High-certainty Temperature Favorite `BUY YES >= 70¢` + DSM physical lock-in bond channels
    5. The first book that implies a fill supplies an immediate risk signal.
       Only a later sweep in the corresponding time window supplies a horizon mark.
    """
    if not 0 <= volume_capture_frac <= 1 or not math.isfinite(max_ttl_hours) or max_ttl_hours <= 0:
        raise ValueError("Invalid volume capture or maker lifetime")
    data = precomputed if precomputed is not None else _precompute_portfolio_replay(db_path)
    mkt_meta: dict[str, dict[str, Any]] = data["mkt_meta"]
    sweeps_by_ts: dict[str, list[tuple[str, float, float, float | None, float | None, float | None]]] = data["sweeps_by_ts"]
    next_snap_map: dict[tuple[str, str], tuple[str, float, float, float | None]] = data["next_snap_map"]
    sweeps_per_day: dict[str, set[str]] = data["sweeps_per_day"]
    raw_cache: dict[tuple[tuple[str, str], str], tuple[dict[str, float], bool, bool, int]] = data["raw_cache"]
    dsm_cache: dict[tuple[tuple[str, str], str], bool] = data.get("dsm_cache", {})
    snap_close_time_map: dict[tuple[str, str], str | None] = data.get("snap_close_time_map") or {}
    pit_audit_dict = data.get("point_in_time_audit")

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
        if pit_audit_dict is not None:
            base["point_in_time_audit"] = pit_audit_dict
        if record_decisions:
            base["decisions"] = []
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
    net_by_receipt: dict[datetime, list[float]] = defaultdict(list)
    total_fees = 0.0

    open_positions: list[dict[str, Any]] = []
    prev_mid_by_ticker: dict[str, float] = {}

    pnl_by_market: dict[str, float] = defaultdict(float)
    pnl_by_day: dict[str, float] = defaultdict(float)
    deployed_by_day: dict[str, float] = defaultdict(float)
    fills_by_day: dict[str, int] = defaultdict(int)
    pnl_by_city_day: dict[tuple[str, str], float] = defaultdict(float)
    settled_trade_dates: set[str] = set()
    decisions_log: list[dict[str, Any]] = []

    seg_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"fills": 0, "contracts": 0, "deployed": 0.0, "pnl": 0.0, "wins": 0, "markets": set()}
    )

    pending_maker_ladders: list[tuple[datetime, int, dict[str, Any]]] = []
    submit_seq = 0
    held = peak_held = 0.0

    def _settle_up_to(now_dt: datetime) -> None:
        nonlocal cash
        remaining: list[dict[str, Any]] = []
        settled_tickers: dict[str, int] = {}
        for pos in open_positions:
            if pos["settlement_dt"] <= now_dt:
                payout = pos["contracts"] * (1.0 if pos["won"] else 0.0)
                cash += payout
                net = payout - pos["total_cost"]
                net_by_receipt[pos["settlement_dt"]].append(net)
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

    def _resolve_pending_ladders_up_to(now_dt: datetime) -> None:
        nonlocal cash, total_fees, held
        if not pending_maker_ladders:
            return
        pending_maker_ladders.sort(key=lambda item: (item[0], item[1]))
        still_pending: list[tuple[datetime, int, dict[str, Any]]] = []
        for fill_dt, seq_id, item in pending_maker_ladders:
            if fill_dt > now_dt:
                still_pending.append((fill_dt, seq_id, item))
                continue
            _settle_up_to(fill_dt)
            tk = item["tk"]
            meta = item["meta"]
            side = item["side"]
            icao = item["icao"]
            reserved = sum(r.max_loss_dollars for r in item["rungs"])
            held -= reserved
            allocator.release(market_ticker=tk, station_icao=icao, dollars=reserved)
            if item["book"] is None:
                continue
            seg = item["seg"]
            p_fair = item["p_fair"]
            fill_ts_iso, nb, na, nv = item["book"]
            vol = item["volume"]
            dv = max(0.0, nv-vol) if nv is not None and vol is not None else 0.0
            nxt_mid = 0.5*(nb+na)
            settle_dt = meta["settlement_available_dt"]
            if settle_dt is None:
                continue

            rem_vol_pool = int(math.floor(max(dv, 0.0) * volume_capture_frac))
            outcome_yes = 1 if meta["result"] == "yes" else 0

            for rung in item["rungs"]:
                px = float(rung.limit_price)
                cost_pc = px if side == "bid" else (1.0 - px)
                crossed = (na <= px) if side == "bid" else (nb >= px)
                printed_at_px = (dv > 0.0) and (nb - 1e-9 <= px <= na + 1e-9)
                if not (crossed or printed_at_px):
                    continue
                # A crossed snapshot alone does not demonstrate traded quantity.
                if rem_vol_pool <= 0:
                    break
                fill_qty = min(rung.contracts, rem_vol_pool)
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
                if total_cost > min(rung.max_loss_dollars, cash-held) + 1e-8:
                    raise AssertionError("Ladder fill exceeded funded amount")

                rem_vol_pool = max(0, rem_vol_pool - fill_qty)
                cash -= total_cost
                total_fees += fee
                allocator.reserve(market_ticker=tk, station_icao=icao, dollars=total_cost)
                deployed_by_day[str(meta["target_date_lst"])] += total_cost
                fills_by_day[str(meta["target_date_lst"])] += 1

                # Immediate adverse moves still inform the throttle at this sweep.
                rec = markout_mon.record_fill(
                    market_ticker=tk,
                    segment=seg,
                    side=side,
                    fill_price=px,
                    contracts=float(fill_qty),
                    model_prob=p_fair,
                    fill_ts=fill_ts_iso,
                    fee_dollars=fee,
                )
                if 0 < nb < na < 1:
                    rec.fill_book_markout = round(nxt_mid-px if side == "bid" else px-nxt_mid, 5)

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
                        "settlement_dt": settle_dt,
                        "segment": seg,
                        "outcome_yes": outcome_yes,
                    }
                )
        pending_maker_ladders[:] = still_pending

    sorted_sweeps = sorted(
        sweeps_by_ts.keys(),
        key=lambda ts: _parse_utc_dt(ts) or _MAX_UTC_DT,
    )

    for ts_iso in sorted_sweeps:
        ref_dt = _parse_utc_dt(ts_iso)
        if ref_dt is None:
            continue
        _resolve_pending_ladders_up_to(ref_dt)
        _settle_up_to(ref_dt)
        bucket = _bucket_key_utc(ref_dt)
        sweep_rows = sweeps_by_ts[ts_iso]
        markout_mon.update_markouts_from_live_mids(
            {tk: (bid+ask)/2 for tk, bid, ask, *_ in sweep_rows if 0 < bid < ask < 1},
            now=ref_dt,
        )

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
            b_specs = (
                {
                    tk: BracketSpec(
                        ticker=tk,
                        strike_type=str(mkt_meta[tk]["strike_type"]),
                        floor_strike=mkt_meta[tk].get("floor_strike"),
                        cap_strike=mkt_meta[tk].get("cap_strike"),
                    )
                    for tk, *_ in evt_rows
                    if tk in raw_probs and mkt_meta[tk].get("strike_type")
                }
                if is_temp_evt
                else None
            )
            shrunk_probs, e_mid_sum = shrink_event_probs_with_traded_books(
                entries,
                is_partition=is_temp_evt,
                bracket_specs=b_specs,
                obs_is_dsm_confirmed=obs_is_dsm,
                use_parametric_model=True,
            )

            for row in evt_rows:
                tk, bid, ask, bsz, asz, vol = row
                meta = mkt_meta[tk]
                icao = str(meta["station_icao"])
                reg = get_station_region(icao)
                tz_name = str(meta["timezone"])
                p_raw = raw_probs.get(tk)
                p_fair = shrunk_probs.get(tk)
                prev_mid = prev_mid_by_ticker.get(tk)
                prev_mid_by_ticker[tk] = 0.5 * (bid + ask)

                if p_raw is None or p_fair is None:
                    continue

                snap_close_time = (
                    snap_close_time_map[(tk, ts_iso)]
                    if (tk, ts_iso) in snap_close_time_map
                    else meta.get("close_time")
                )

                prop = evaluate_market_opportunity(
                    market_ticker=tk,
                    series_ticker=str(meta["series_ticker"]),
                    event_ticker=evt,
                    station_icao=icao,
                    target_date_lst=str(meta["target_date_lst"]),
                    model_prob_yes=p_fair,
                    yes_bid=bid,
                    yes_ask=ask,
                    close_time_iso=snap_close_time,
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

        candidates.sort(key=lambda x: (-x[0], x[1].market_ticker))

        held_before = held
        # Build ALL passive ladders strictly from ref_dt state BEFORE checking any future next_snap_map
        planned_ladders: list[tuple[Any, dict[str, Any], tuple[str, float, float, float | None, float | None, float | None], float, float, bool, bool, str, list[Any]]] = []
        for _, prop, meta, row, p_fair, p_raw, obs_is_dsm, phys_locked in candidates:
            tk, bid, ask, bsz, asz, vol = row
            side = str(prop.side)
            series_tk = str(meta["series_ticker"])
            is_dsm_bond = bool(obs_is_dsm and phys_locked and series_tk != "KXRAIN")
            seg = classify_strategy_segment(
                series_ticker=series_tk,
                side=side,
                limit_price=float(prop.limit_price),
                obs_is_dsm_confirmed=obs_is_dsm,
                obs_physically_locked=phys_locked,
            )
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
            funded = []
            for rung in rungs:
                station = str(meta["station_icao"])
                budget = min(cash-held, allocator.remaining_budget_dollars(
                    market_ticker=tk, station_icao=station, is_dsm_bond=is_dsm_bond))
                qty, amount = _fund_order(rung.contracts, rung.limit_price, side, True, meta, budget)
                if qty:
                    allocator.reserve(market_ticker=tk, station_icao=station, dollars=amount)
                    held += amount
                    peak_held = max(peak_held, held)
                    funded.append(replace(rung, contracts=qty, max_loss_dollars=amount))
            planned_ladders.append((prop, meta, row, p_fair, p_raw, obs_is_dsm, phys_locked, seg, funded))

        if record_decisions:
            decisions_log.append(
                {
                    "snapshot_ts": ts_iso,
                    "cash_before_sweep": round(cash-held_before, 6),
                    "pending_before_sweep": round(held_before, 6),
                    "equity_before_sweep": round(cur_equity, 6),
                    "submitted_orders": [
                        {
                            "market_ticker": prop.market_ticker,
                            "side": str(prop.side),
                            "is_maker": bool(prop.is_maker),
                            "segment": seg,
                            "throttle_status": (
                                markout_mon.get_segment_throttle(seg).status
                                if enable_markout_throttle
                                else "DISABLED"
                            ),
                            "model_prob": round(float(p_fair), 6),
                            "raw_model_prob": round(float(p_raw), 6),
                            "obs_physically_locked": bool(phys_locked),
                            "obs_is_dsm_confirmed": bool(obs_is_dsm),
                            "rungs": [
                                {
                                    "level_index": int(r.level_index),
                                    "limit_price": float(r.limit_price),
                                    "contracts": int(r.contracts),
                                    "reserved": round(r.max_loss_dollars, 6),
                                    "net_ev_per_contract": round(float(r.net_ev_per_contract), 6),
                                }
                                for r in rungs
                            ],
                        }
                        for prop, _, _, p_fair, p_raw, obs_is_dsm, phys_locked, seg, rungs in planned_ladders
                    ],
                }
            )

        # Schedule passive maker ladders for causal fill evaluation at their respective ts_nxt
        for prop, meta, row, p_fair, p_raw, obs_is_dsm, phys_locked, seg, rungs in planned_ladders:
            if not (prop.is_maker and rungs):
                continue
            tk, bid, ask, bsz, asz, vol = row
            close = snap_close_time_map.get((tk, ts_iso), meta.get("close_time"))
            due, check = _maker_resolution(ref_dt, max_ttl_hours, close, next_snap_map.get((tk, ts_iso)))
            submit_seq += 1
            pending_maker_ladders.append((due, submit_seq, dict(
                tk=tk, meta=meta, side=str(prop.side), icao=str(meta["station_icao"]), seg=seg,
                p_fair=p_fair, book=check, volume=vol, rungs=rungs)))

    _resolve_pending_ladders_up_to(_MAX_UTC_DT)
    _settle_up_to(_MAX_UTC_DT)

    if abs(held) > 1e-7 or open_positions:
        raise AssertionError("Pending collateral or open positions remain at end of replay")
    final_equity = cash
    net_pnl = final_equity - initial_bankroll
    total_ret_pct = (net_pnl / initial_bankroll) * 100.0 if initial_bankroll > 0 else 0.0
    total_deployed = sum(deployed_by_day.values())
    roi_on_dep = (net_pnl / total_deployed) * 100.0 if total_deployed > 0 else 0.0

    sorted_days = _weather_calendar(sweeps_by_ts, mkt_meta)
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

    n_active_days = len(settled_trade_dates)
    calendar_days = len(sorted_days)
    all_days_geom = (
        ((final_equity / initial_bankroll) ** (1.0 / calendar_days) - 1.0) * 100.0
        if (calendar_days > 0 and final_equity >= 0 and initial_bankroll > 0)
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
    avg_daily_dep = (total_deployed / calendar_days) if calendar_days > 0 else 0.0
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

    result: dict[str, Any] = {
        **_snapshot_evidence(),
        "initial_bankroll_dollars": round(initial_bankroll, 2),
        "final_equity_dollars": round(final_equity, 2),
        "peak_pending_dollars": round(peak_held, 4),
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
        **_realized_path(initial_bankroll, final_equity, sorted_sweeps, net_by_receipt),
        "filled_markets": filled_markets,
        "winning_markets": winning_markets,
        "win_rate_pct": round(win_rate, 1),
        "total_fees_dollars": round(total_fees, 2),
        "winning_days": winning_days,
        "active_days": n_active_days,
        "calendar_days": calendar_days,
        "city_day_pnl_95pct_ci": list(bootstrap_ci(list(pnl_by_city_day.values()))),
        "by_segment": by_segment_out,
        "markout_summary": markout_mon.summary_by_segment(),
        "daily_breakdown": daily_breakdown,
    }
    if pit_audit_dict is not None:
        result["point_in_time_audit"] = pit_audit_dict
    if record_decisions:
        result["decisions"] = decisions_log
    return result


def format_scaled_backtest_markdown(
    scaled: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> str:
    """Render $50k+ scaled portfolio backtest report as concise Markdown."""
    mean = scaled.get("mean_daily_net_pct_initial")
    daily_line = (
        f"- **Mean daily net return on starting bankroll** over {scaled['receipt_calendar_days']} UTC days "
        f"including idle days was {mean:+.4f}%."
        if mean is not None else "- Mean daily return unavailable for this sample."
    )
    lines = [
        "# Scaled $50k+ Portfolio Backtest Report",
        "",
        "**Research only.** Selection depends on eventual settlement coverage. "
        "Historical snapshots approximate fills using aggregate volume. They cannot establish queue "
        "priority or which side traded. The model was developed on overlapping dates.",
        "",
        f"- **Bankroll:** `${scaled['initial_bankroll_dollars']:,.2f}` -> `${scaled['final_equity_dollars']:,.2f}` (**`${scaled['net_pnl_dollars']:+,.2f}`**, `{scaled['total_return_pct']:+.2f}%`)",
        f"- **Capital Deployed:** `${scaled['total_deployed_dollars']:,.2f}` total (`${scaled['avg_daily_deployed_dollars']:,.2f}`/day avg, `${scaled['max_daily_deployed_dollars']:,.2f}`/day peak)",
        daily_line,
        f"- **ROI on Deployed Capital:** **{scaled['roi_on_deployed_pct']:+.2f}%** | **Settled Drawdown:** `{scaled['max_drawdown_pct']:.2f}%`",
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
    pit_notes = (scaled.get("point_in_time_audit") or {}).get("unsupported_data_notes") or []
    if pit_notes:
        lines.extend(["", "## Point-in-Time Data Availability Audit"])
        for note in pit_notes:
            lines.append(f"- {note}")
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
                        f"- Daily Compounded Return: **{b['all_days_daily_return_pct']:+.2f}%/day** (all {b['calendar_days']} weather dates) | "
                        f"**{b['live_cadence_daily_return_pct']:+.2f}%/day** (dates with 12+ sampled hours, n={b.get('live_cadence_days', 0)})"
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
    pit_notes = (result.get("point_in_time_audit") or {}).get("unsupported_data_notes") or []
    if pit_notes:
        lines.extend(["", "## Point-in-Time Data Availability Audit"])
        for note in pit_notes:
            lines.append(f"- {note}")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Phase 3: FIFO Queue-Position & Trade-Through Backtest Simulator
# ----------------------------------------------------------------------
@dataclass
class SimulatedQuote:
    """Passive maker quote tracked inside the FIFO queue-position tape simulator."""

    order_id: str
    market_ticker: str
    side: str  # "bid" (buy YES) or "ask" (sell YES)
    limit_price: float
    contracts: float
    entry_ts_ms: int
    fair_prob_yes: float = 0.50
    segment: str = "TEMP_LONGSHOT_SELL"
    cancel_latency_ms: int | None = None  # inherit the simulator default, including zero
    queue_ahead: float = 0.0
    remaining_contracts: float = 0.0
    cancel_requested_ts_ms: int | None = None
    active: bool = True

    def __post_init__(self) -> None:
        if self.remaining_contracts <= 0.0:
            self.remaining_contracts = float(self.contracts)


@dataclass(frozen=True)
class SimulatedFill:
    """Single passive fill generated by the FIFO queue-position simulator, with optional post-fill grading."""

    order_id: str
    market_ticker: str
    side: str
    segment: str
    fill_price: float
    contracts: float
    fill_ts_ms: int
    was_trade_through: bool
    was_in_cancel_flight: bool
    post_fill_mid: float | None
    markout_dollars: float | None
    is_toxic: bool | None
    settled_pnl_dollars: float | None = None  # gross, before simulated fees
    trade_id: str = ""
    fee_dollars: float = 0.0


class FIFOQueueSimulator:
    """Replay passive orders against public depth and unique, directional trades.

    Default fees assume a direct account and a zero maker rate. Set maker_rate
    to the effective quadratic coefficient for another fee schedule. Missing
    depth prevents entry. Missing observations leave markouts ungraded.
    """

    def __init__(
        self,
        *,
        cancel_latency_ms: int = 250,
        cancel_ahead_reduction_frac: float = 0.0,
        toxic_jump_threshold: float = 0.02,
        toxic_lookahead_ms: int = 60_000,
        max_book_age_ms: int = 35_000,
        maker_rate: float = 0.0,
    ) -> None:
        if cancel_ahead_reduction_frac != 0:
            raise ValueError("Public depth changes cannot identify cancellations ahead")
        if (any(type(t) is not int or t < 0 for t in
                (cancel_latency_ms, toxic_lookahead_ms, max_book_age_ms))
                or not toxic_lookahead_ms or not max_book_age_ms
                or not 0 <= toxic_jump_threshold <= 1 or not 0 <= maker_rate <= 1):
            raise ValueError("Invalid FIFO parameters")
        self.cancel_latency_ms = cancel_latency_ms
        self.toxic_jump_threshold = toxic_jump_threshold
        self.toxic_lookahead_ms = toxic_lookahead_ms
        self.max_book_age_ms = max_book_age_ms
        self.maker_rate = maker_rate

    def simulate(
        self,
        *,
        tape_events: list[Any],
        quotes: list[SimulatedQuote],
        cancel_triggers_by_order_id: dict[str, int] | None = None,
        outcomes_by_ticker: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        from kalshi_weather.fifo import replay

        return replay(self, tape_events, quotes, cancel_triggers_by_order_id or {},
                      outcomes_by_ticker or {})


def run_fifo_tape_backtest(
    tape_dir: Path | str,
    *,
    quotes: list[SimulatedQuote],
    cancel_triggers_by_order_id: dict[str, int] | None = None,
    outcomes_by_ticker: dict[str, str] | None = None,
    cancel_latency_ms: int = 250,
    toxic_jump_threshold: float = 0.02,
    toxic_lookahead_ms: int = 60_000,
) -> dict[str, Any]:
    """Run a FIFO queue-position & trade-through backtest directly from recorded public WS tape."""
    from kalshi_weather.tape_recorder import iter_tape_events

    events = list(iter_tape_events(tape_dir))
    sim = FIFOQueueSimulator(
        cancel_latency_ms=cancel_latency_ms,
        toxic_jump_threshold=toxic_jump_threshold,
        toxic_lookahead_ms=toxic_lookahead_ms,
    )
    return sim.simulate(
        tape_events=events,
        quotes=quotes,
        cancel_triggers_by_order_id=cancel_triggers_by_order_id,
        outcomes_by_ticker=outcomes_by_ticker,
    )
