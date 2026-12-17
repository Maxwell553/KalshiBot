"""Auditable, replay-bound station weather freshness for the pilot and demo paths.

Every freshness decision is bound to:
- station ICAO and LST target day,
- exact UTC cutoff,
- the original observation timestamp, fetch receipt, corroborating poll receipt
  (required for 120-second timestamps), and valid temperature reading, and
- an ensemble run's model, init/publication/fetch times, and full usable member
  coverage (`usable_members == member_count > 1`, `22 <= min_hours_count <= 24`).

Replay recomputes expiry strictly from captured evidence at cutoff and never
trusts caller-supplied `valid_until` values or silently grandfathers unproven
receipts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import math
import sqlite3
from typing import Any

from kalshi_weather.observation_index import (
    _observation_rows,
    _observation_times,
    _parse_utc_dt,
    _receipt_bound,
)

SCHEMA = "station_freshness_v1"
ENSEMBLE_MODELS: tuple[str, ...] = (
    "ecmwf_aifs025_ensemble",
    "ecmwf_ifs025_ensemble",
    "ncep_gefs025",
    "cmc_gem_geps",
)
MIN_HOURS_COUNT = 22
MAX_HOURS_COUNT = 24
MIN_TEMP_F = -55.0
MAX_TEMP_F = 135.0
OBS_AVAILABILITY_LAG = timedelta(minutes=2)
IMPUTED_RECEIPT_LAG = timedelta(seconds=120)

_RECEIPT_KEYS = frozenset({
    "schema",
    "station_icao",
    "target_date_lst",
    "cutoff_utc",
    "observation",
    "ensemble",
    "valid_until",
})
_OBS_KEYS = frozenset({
    "station_icao",
    "obs_time_utc",
    "fetched_at",
    "recorded_at",
    "temp_f",
})
_ENS_KEYS = frozenset({
    "station_icao",
    "target_date_lst",
    "model_id",
    "init_time_utc",
    "availability_time_utc",
    "fetched_at",
    "member_count",
    "usable_members",
    "min_hours_count",
})


@dataclass(frozen=True)
class ObservationEvidence:
    station_icao: str
    obs_time_utc: str
    fetched_at: str
    recorded_at: str | None
    temp_f: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "station_icao": self.station_icao,
            "obs_time_utc": self.obs_time_utc,
            "fetched_at": self.fetched_at,
            "recorded_at": self.recorded_at,
            "temp_f": self.temp_f,
        }


@dataclass(frozen=True)
class EnsembleEvidence:
    station_icao: str
    target_date_lst: str
    model_id: str
    init_time_utc: str
    availability_time_utc: str
    fetched_at: str
    member_count: int
    usable_members: int
    min_hours_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "station_icao": self.station_icao,
            "target_date_lst": self.target_date_lst,
            "model_id": self.model_id,
            "init_time_utc": self.init_time_utc,
            "availability_time_utc": self.availability_time_utc,
            "fetched_at": self.fetched_at,
            "member_count": self.member_count,
            "usable_members": self.usable_members,
            "min_hours_count": self.min_hours_count,
        }


@dataclass(frozen=True)
class StationFreshness:
    station_icao: str
    target_date_lst: str
    cutoff_utc: str
    observation: ObservationEvidence | None
    ensemble: EnsembleEvidence | None
    obs_valid_until: datetime | None
    ensemble_valid_until: datetime | None
    valid_until: datetime | None
    reason: str | None

    @property
    def is_fresh(self) -> bool:
        return self.valid_until is not None

    @property
    def valid_until_iso(self) -> str | None:
        return self.valid_until.isoformat() if self.valid_until is not None else None

    def to_receipt(self) -> dict[str, Any]:
        """Serialize canonical JSON receipt bound to station, target day, and cutoff."""
        return {
            "schema": SCHEMA,
            "station_icao": self.station_icao,
            "target_date_lst": self.target_date_lst,
            "cutoff_utc": self.cutoff_utc,
            "observation": self.observation.to_dict() if self.observation is not None else None,
            "ensemble": self.ensemble.to_dict() if self.ensemble is not None else None,
            "valid_until": self.valid_until_iso,
        }


def _require_station(value: Any) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or value != value.upper()
        or not value.isascii()
        or not value.isalnum()
    ):
        raise ValueError("Invalid station ICAO")
    return value


def _require_day(value: Any) -> str:
    if type(value) is not str:
        raise ValueError("Invalid target day")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Invalid target day") from exc
    if parsed.isoformat() != value:
        raise ValueError("Target day must be canonical YYYY-MM-DD")
    return value


def _require_cutoff(cutoff: Any) -> datetime:
    if not isinstance(cutoff, datetime) or cutoff.tzinfo is None:
        raise ValueError("Timezone-aware UTC cutoff required")
    return cutoff.astimezone(timezone.utc)


def _require_limits(limits: Any) -> tuple[float, float]:
    obs_minutes = getattr(limits, "max_obs_age_minutes", None)
    forecast_hours = getattr(limits, "max_forecast_age_hours", None)
    if (
        type(obs_minutes) not in (int, float)
        or not math.isfinite(obs_minutes)
        or obs_minutes <= 0
        or type(forecast_hours) not in (int, float)
        or not math.isfinite(forecast_hours)
        or forecast_hours <= 0
    ):
        raise ValueError("Invalid freshness limits")
    return float(obs_minutes), float(forecast_hours)


def _parse_strict_utc(value: Any, label: str) -> datetime:
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"Invalid {label} timestamp")
    dt = _parse_utc_dt(value)
    if dt is None:
        raise ValueError(f"Invalid {label} timestamp")
    return dt


def _require_receipt_bound(value: str, label: str) -> datetime:
    bound = _receipt_bound(value)
    if bound is None:
        raise ValueError(f"Invalid {label} receipt bound")
    return bound


def _valid_temp(value: Any) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and MIN_TEMP_F <= float(value) <= MAX_TEMP_F
    )


def _evaluate_evidence(
    *,
    station_icao: str,
    target_date_lst: str,
    cutoff: datetime,
    limits: Any,
    observation: ObservationEvidence | None,
    ensemble: EnsembleEvidence | None,
) -> StationFreshness:
    station = _require_station(station_icao)
    day = _require_day(target_date_lst)
    cutoff_utc = _require_cutoff(cutoff)
    obs_minutes, forecast_hours = _require_limits(limits)

    obs_valid_until: datetime | None = None
    if observation is not None:
        if observation.station_icao != station:
            raise ValueError("Cross-station observation freshness evidence")
        obs_dt = _parse_strict_utc(observation.obs_time_utc, "observation")
        fetched_dt = _parse_strict_utc(observation.fetched_at, "observation fetch")
        if fetched_dt < obs_dt:
            raise ValueError("Observation fetch precedes observation time")
        if obs_dt > cutoff_utc - OBS_AVAILABILITY_LAG:
            raise ValueError("Observation timestamp is future or within availability lag")
        rec_dt: datetime | None = None
        if observation.recorded_at is not None:
            rec_dt = _parse_strict_utc(observation.recorded_at, "observation recorded_at")
            if rec_dt < obs_dt:
                raise ValueError("Observation receipt precedes observation time")
            if _require_receipt_bound(observation.recorded_at, "observation recorded_at") > cutoff_utc:
                raise ValueError("Observation receipt is after cutoff")
        if fetched_dt - obs_dt == IMPUTED_RECEIPT_LAG:
            if rec_dt is None:
                raise ValueError("Unverified two-minute observation receipt")
            effective_receipt = max(fetched_dt, rec_dt)
        else:
            effective_receipt = fetched_dt
        if _require_receipt_bound(effective_receipt.isoformat(), "observation fetch") > cutoff_utc:
            raise ValueError("Observation fetch receipt is after cutoff")
        if not _valid_temp(observation.temp_f):
            raise ValueError("Invalid observation temperature")
        obs_expiry = obs_dt + timedelta(minutes=obs_minutes)
        if cutoff_utc < obs_expiry:
            obs_valid_until = obs_expiry

    ensemble_valid_until: datetime | None = None
    if ensemble is not None:
        if ensemble.station_icao != station:
            raise ValueError("Cross-station ensemble freshness evidence")
        if ensemble.target_date_lst != day:
            raise ValueError("Cross-day ensemble freshness evidence")
        if ensemble.model_id not in ENSEMBLE_MODELS:
            raise ValueError("Unsupported ensemble model for freshness")
        init_dt = _parse_strict_utc(ensemble.init_time_utc, "ensemble init")
        avail_dt = _parse_strict_utc(ensemble.availability_time_utc, "ensemble publication")
        fetched_dt = _parse_strict_utc(ensemble.fetched_at, "ensemble fetch")
        seen_dt = _require_receipt_bound(ensemble.fetched_at, "ensemble fetch")
        if avail_dt < init_dt:
            raise ValueError("Ensemble publication precedes initialization")
        if fetched_dt < init_dt:
            raise ValueError("Ensemble fetch precedes initialization")
        if max(init_dt, avail_dt, seen_dt) > cutoff_utc:
            raise ValueError("Ensemble run timestamps exceed cutoff")
        if type(ensemble.member_count) is not int or ensemble.member_count <= 1:
            raise ValueError("Invalid ensemble member_count")
        if type(ensemble.usable_members) is not int or ensemble.usable_members != ensemble.member_count:
            raise ValueError("Partial or inconsistent ensemble member coverage")
        if (
            type(ensemble.min_hours_count) is not int
            or not MIN_HOURS_COUNT <= ensemble.min_hours_count <= MAX_HOURS_COUNT
        ):
            raise ValueError("Insufficient ensemble daily hour coverage")
        ens_expiry = init_dt + timedelta(hours=forecast_hours)
        if cutoff_utc < ens_expiry:
            ensemble_valid_until = ens_expiry

    if obs_valid_until is not None and ensemble_valid_until is not None:
        valid_until: datetime | None = min(obs_valid_until, ensemble_valid_until)
        reason: str | None = None
    else:
        valid_until = None
        reasons: list[str] = []
        if observation is None:
            reasons.append("missing_observation")
        elif obs_valid_until is None:
            reasons.append("stale_observation")
        if ensemble is None:
            reasons.append("missing_ensemble")
        elif ensemble_valid_until is None:
            reasons.append("stale_ensemble")
        reason = ",".join(reasons)

    return StationFreshness(
        station_icao=station,
        target_date_lst=day,
        cutoff_utc=cutoff_utc.isoformat(),
        observation=observation,
        ensemble=ensemble,
        obs_valid_until=obs_valid_until,
        ensemble_valid_until=ensemble_valid_until,
        valid_until=valid_until,
        reason=reason,
    )


def _capture_observation(
    db: sqlite3.Connection,
    station: str,
    cutoff_utc: datetime,
    obs_minutes: float,
) -> ObservationEvidence | None:
    lookback = max(timedelta(days=2), timedelta(minutes=obs_minutes) + timedelta(days=1))
    try:
        rows = _observation_rows(db, station, cutoff_utc - lookback)
    except sqlite3.OperationalError:
        return None
    best: tuple[datetime, datetime, tuple[str, str, str, float], ObservationEvidence] | None = None
    for obs_raw, fetched_raw, temp, _, _, recorded_raw, replaced_raw in rows:
        if replaced_raw is not None:
            superseded = _receipt_bound(replaced_raw)
            if superseded is None or cutoff_utc >= superseded:
                continue
        obs_dt, available_dt = _observation_times(obs_raw, fetched_raw, recorded_raw)
        if (
            obs_dt is None
            or available_dt is None
            or available_dt > cutoff_utc
            or obs_dt > cutoff_utc - OBS_AVAILABILITY_LAG
            or not _valid_temp(temp)
        ):
            continue
        fetched_dt = _parse_utc_dt(fetched_raw)
        if fetched_dt is None or fetched_dt < obs_dt:
            continue
        rec_iso: str | None = None
        if recorded_raw is not None:
            rec_dt = _parse_utc_dt(recorded_raw)
            rec_avail = _receipt_bound(recorded_raw)
            if rec_dt is not None and rec_dt >= obs_dt and rec_avail is not None and rec_avail <= cutoff_utc:
                rec_iso = rec_dt.isoformat()
        if fetched_dt - obs_dt == IMPUTED_RECEIPT_LAG and rec_iso is None:
            continue
        ev = ObservationEvidence(
            station_icao=station,
            obs_time_utc=obs_dt.isoformat(),
            fetched_at=fetched_dt.isoformat(),
            recorded_at=rec_iso,
            temp_f=float(temp),
        )
        rank = (obs_dt, available_dt, (ev.obs_time_utc, ev.fetched_at, ev.recorded_at or "", ev.temp_f))
        if best is None or rank > best[:3]:
            best = (*rank, ev)
    return best[3] if best is not None else None


def _capture_ensemble(
    db: sqlite3.Connection,
    station: str,
    day: str,
    cutoff_utc: datetime,
) -> EnsembleEvidence | None:
    placeholders = ",".join("?" for _ in ENSEMBLE_MODELS)
    try:
        rows = db.execute(
            f"""
            SELECT
                r.model_id,
                r.init_time_utc,
                r.availability_time_utc,
                r.fetched_at,
                r.member_count,
                COUNT(*) AS total_rows,
                COUNT(DISTINCT CASE
                    WHEN typeof(d.member_index) = 'integer' AND d.member_index BETWEEN 0 AND r.member_count - 1
                     AND typeof(d.hours_count) = 'integer'
                     AND d.hours_count BETWEEN ? AND ?
                     AND typeof(d.min_temp_f) IN ('integer', 'real')
                     AND typeof(d.max_temp_f) IN ('integer', 'real')
                     AND d.min_temp_f BETWEEN ? AND ?
                     AND d.max_temp_f BETWEEN d.min_temp_f AND ?
                    THEN d.member_index
                END) AS usable_members,
                MIN(CASE
                    WHEN typeof(d.member_index) = 'integer' AND d.member_index BETWEEN 0 AND r.member_count - 1
                     AND typeof(d.hours_count) = 'integer'
                     AND d.hours_count BETWEEN ? AND ?
                     AND typeof(d.min_temp_f) IN ('integer', 'real')
                     AND typeof(d.max_temp_f) IN ('integer', 'real')
                     AND d.min_temp_f BETWEEN ? AND ?
                     AND d.max_temp_f BETWEEN d.min_temp_f AND ?
                    THEN d.hours_count
                END) AS min_hours_count
            FROM open_meteo_runs r
            JOIN open_meteo_daily_members d
              ON d.station_icao = r.station_icao
             AND d.model_id = r.model_id
             AND d.init_time_utc = r.init_time_utc
            WHERE r.station_icao = ?
              AND d.target_date_lst = ?
              AND r.model_id IN ({placeholders})
              AND typeof(r.member_count) = 'integer'
              AND r.member_count > 1
            GROUP BY r.model_id, r.init_time_utc, r.availability_time_utc, r.fetched_at, r.member_count
            """,
            (
                MIN_HOURS_COUNT, MAX_HOURS_COUNT, MIN_TEMP_F, MAX_TEMP_F, MAX_TEMP_F,
                MIN_HOURS_COUNT, MAX_HOURS_COUNT, MIN_TEMP_F, MAX_TEMP_F, MAX_TEMP_F,
                station, day, *ENSEMBLE_MODELS,
            ),
        ).fetchall()
    except sqlite3.OperationalError:
        return None

    best: tuple[datetime, int, int, datetime, datetime, EnsembleEvidence] | None = None
    for model_id, init_raw, avail_raw, fetched_raw, member_count, total_rows, usable_members, min_hours in rows:
        if (
            model_id not in ENSEMBLE_MODELS
            or type(member_count) is not int
            or member_count <= 1
            or type(total_rows) is not int
            or total_rows != member_count
            or type(usable_members) is not int
            or usable_members != member_count
            or type(min_hours) is not int
            or not MIN_HOURS_COUNT <= min_hours <= MAX_HOURS_COUNT
        ):
            continue
        init_dt = _parse_utc_dt(init_raw)
        avail_dt = _parse_utc_dt(avail_raw)
        fetched_dt = _parse_utc_dt(fetched_raw)
        seen_dt = _receipt_bound(fetched_raw)
        if (
            init_dt is None
            or avail_dt is None
            or fetched_dt is None
            or seen_dt is None
            or avail_dt < init_dt
            or fetched_dt < init_dt
            or max(init_dt, avail_dt, seen_dt) > cutoff_utc
        ):
            continue
        ev = EnsembleEvidence(
            station_icao=station,
            target_date_lst=day,
            model_id=model_id,
            init_time_utc=init_dt.isoformat(),
            availability_time_utc=avail_dt.isoformat(),
            fetched_at=fetched_dt.isoformat(),
            member_count=member_count,
            usable_members=usable_members,
            min_hours_count=min_hours,
        )
        rank = (init_dt, usable_members, -ENSEMBLE_MODELS.index(model_id), avail_dt, fetched_dt)
        if best is None or rank > best[:5]:
            best = (*rank, ev)
    return best[5] if best is not None else None


def capture_station_freshness(
    db: sqlite3.Connection,
    station_icao: str,
    target_date_lst: str,
    limits: Any,
    cutoff: datetime,
) -> StationFreshness:
    """Capture auditable station/day freshness evidence from SQLite at UTC `cutoff`."""
    station = _require_station(station_icao)
    day = _require_day(target_date_lst)
    cutoff_utc = _require_cutoff(cutoff)
    obs_minutes, _ = _require_limits(limits)
    obs = _capture_observation(db, station, cutoff_utc, obs_minutes)
    ens = _capture_ensemble(db, station, day, cutoff_utc)
    return _evaluate_evidence(
        station_icao=station,
        target_date_lst=day,
        cutoff=cutoff_utc,
        limits=limits,
        observation=obs,
        ensemble=ens,
    )


def verify_station_freshness(
    receipt: Any,
    *,
    station_icao: str,
    target_date_lst: str,
    limits: Any,
    cutoff: datetime,
) -> StationFreshness:
    """Validate a captured freshness receipt and recompute expiry strictly at `cutoff`."""
    station = _require_station(station_icao)
    day = _require_day(target_date_lst)
    cutoff_utc = _require_cutoff(cutoff)
    _require_limits(limits)

    if type(receipt) is not dict or set(receipt.keys()) != _RECEIPT_KEYS:
        raise ValueError("Missing or malformed station freshness receipt")
    if receipt["schema"] != SCHEMA:
        raise ValueError("Unsupported or unproven freshness receipt schema")
    if receipt["station_icao"] != station:
        raise ValueError("Freshness receipt station mismatch")
    if receipt["target_date_lst"] != day:
        raise ValueError("Freshness receipt target day mismatch")
    if _parse_strict_utc(receipt["cutoff_utc"], "freshness cutoff") != cutoff_utc:
        raise ValueError("Freshness receipt cutoff mismatch")

    obs_raw = receipt["observation"]
    obs: ObservationEvidence | None = None
    if obs_raw is not None:
        if type(obs_raw) is not dict or set(obs_raw.keys()) != _OBS_KEYS:
            raise ValueError("Malformed observation freshness evidence")
        if obs_raw["recorded_at"] is not None and type(obs_raw["recorded_at"]) is not str:
            raise ValueError("Invalid observation recorded_at")
        if not _valid_temp(obs_raw["temp_f"]):
            raise ValueError("Invalid observation temperature")
        obs = ObservationEvidence(
            station_icao=_require_station(obs_raw["station_icao"]),
            obs_time_utc=obs_raw["obs_time_utc"],
            fetched_at=obs_raw["fetched_at"],
            recorded_at=obs_raw["recorded_at"],
            temp_f=float(obs_raw["temp_f"]),
        )

    ens_raw = receipt["ensemble"]
    ens: EnsembleEvidence | None = None
    if ens_raw is not None:
        if type(ens_raw) is not dict or set(ens_raw.keys()) != _ENS_KEYS:
            raise ValueError("Malformed ensemble freshness evidence")
        if type(ens_raw["model_id"]) is not str:
            raise ValueError("Invalid ensemble model_id")
        ens = EnsembleEvidence(
            station_icao=_require_station(ens_raw["station_icao"]),
            target_date_lst=_require_day(ens_raw["target_date_lst"]),
            model_id=ens_raw["model_id"],
            init_time_utc=ens_raw["init_time_utc"],
            availability_time_utc=ens_raw["availability_time_utc"],
            fetched_at=ens_raw["fetched_at"],
            member_count=ens_raw["member_count"],
            usable_members=ens_raw["usable_members"],
            min_hours_count=ens_raw["min_hours_count"],
        )

    verified = _evaluate_evidence(
        station_icao=station,
        target_date_lst=day,
        cutoff=cutoff_utc,
        limits=limits,
        observation=obs,
        ensemble=ens,
    )

    claimed = receipt["valid_until"]
    if verified.valid_until is None:
        if claimed is not None:
            raise ValueError("Forged valid_until on stale freshness receipt")
    else:
        if claimed != verified.valid_until_iso:
            raise ValueError("Claimed valid_until disagrees with recomputed expiry")
    return verified


def station_valid_until(
    db: sqlite3.Connection,
    station_icao: str,
    target_date_lst: str,
    limits: Any,
    cutoff: datetime,
) -> datetime | None:
    """Reusable demo-path helper: return verified station/day expiry or None if stale/incomplete."""
    try:
        return capture_station_freshness(db, station_icao, target_date_lst, limits, cutoff).valid_until
    except ValueError:
        return None


def bound_order_expiry(
    *,
    captured: StationFreshness,
    renewed: StationFreshness,
    requested_expiry: datetime,
    now: datetime,
) -> datetime | None:
    """Reusable demo-path helper: bound dispatch expiry to the earlier of pricing and refresh freshness.

    A later poll (`renewed`) can never extend the lifetime of an already-priced order
    (`captured`), and both checks must agree on station and target day and remain
    strictly fresh after `now`.
    """
    now_utc = _require_cutoff(now)
    req_utc = _require_cutoff(requested_expiry)
    if (
        not isinstance(captured, StationFreshness)
        or not isinstance(renewed, StationFreshness)
        or captured.station_icao != renewed.station_icao
        or captured.target_date_lst != renewed.target_date_lst
    ):
        raise ValueError("Captured and renewed freshness checks must bind the same station and target day")
    if captured.valid_until is None or renewed.valid_until is None:
        return None
    if captured.valid_until <= now_utc or renewed.valid_until <= now_utc:
        return None
    bounded = min(req_utc, captured.valid_until, renewed.valid_until)
    return bounded if bounded > now_utc else None


def capture_sweep_freshness(
    db: sqlite3.Connection,
    meta: dict[str, dict[str, Any]],
    candidates: list[dict[str, Any]],
    limits: Any,
    cutoff: datetime,
) -> tuple[dict[str, dict[str, Any]], dict[str, str | None]]:
    """Capture per-ticker freshness receipts and recomputed `valid_until` for a screened sweep."""
    cutoff_utc = _require_cutoff(cutoff)
    obs_minutes, _ = _require_limits(limits)
    obs_cache: dict[str, ObservationEvidence | None] = {}
    day_cache: dict[tuple[str, str], StationFreshness] = {}
    receipts: dict[str, dict[str, Any]] = {}
    deadlines: dict[str, str | None] = {}

    for q in candidates:
        tk = q["ticker"]
        if tk not in meta:
            raise ValueError(f"Unknown candidate ticker {tk}")
        station = _require_station(meta[tk]["station_icao"])
        day = _require_day(meta[tk]["target_date_lst"])
        if q["day"] != day:
            raise ValueError("Candidate target day disagrees with metadata")
        key = (station, day)
        if key not in day_cache:
            if station not in obs_cache:
                obs_cache[station] = _capture_observation(db, station, cutoff_utc, obs_minutes)
            ens = _capture_ensemble(db, station, day, cutoff_utc)
            day_cache[key] = _evaluate_evidence(
                station_icao=station,
                target_date_lst=day,
                cutoff=cutoff_utc,
                limits=limits,
                observation=obs_cache[station],
                ensemble=ens,
            )
        state = day_cache[key]
        receipts[tk] = state.to_receipt()
        deadlines[tk] = state.valid_until_iso
    return receipts, deadlines


def verify_sweep_freshness(
    freshness_by_ticker: Any,
    valid_until_by_ticker: Any,
    *,
    meta: dict[str, dict[str, Any]],
    candidates: list[dict[str, Any]],
    limits: Any,
    cutoff: datetime,
    weather_records: dict[str, Any] | None = None,
) -> dict[str, str | None]:
    """Verify every candidate's freshness receipt and return recomputed `valid_until` map."""
    cutoff_utc = _require_cutoff(cutoff)
    _require_limits(limits)
    if type(freshness_by_ticker) is not dict or type(valid_until_by_ticker) is not dict:
        raise ValueError("Missing or malformed freshness evidence")

    expected_tickers = {q["ticker"] for q in candidates}
    if len(expected_tickers) != len(candidates):
        raise ValueError("Duplicate screened candidate")
    if set(freshness_by_ticker.keys()) != expected_tickers or set(valid_until_by_ticker.keys()) != expected_tickers:
        raise ValueError("Incomplete or mismatched sweep freshness coverage")

    seen_station_obs: dict[str, ObservationEvidence | None] = {}
    seen_station_day: dict[tuple[str, str], tuple[EnsembleEvidence | None, datetime | None]] = {}
    recomputed: dict[str, str | None] = {}

    for q in candidates:
        tk = q["ticker"]
        if tk not in meta:
            raise ValueError(f"Unknown candidate ticker {tk}")
        station = _require_station(meta[tk]["station_icao"])
        day = _require_day(meta[tk]["target_date_lst"])
        if q["day"] != day:
            raise ValueError("Candidate target day disagrees with metadata")

        verified = verify_station_freshness(
            freshness_by_ticker[tk],
            station_icao=station,
            target_date_lst=day,
            limits=limits,
            cutoff=cutoff_utc,
        )
        if valid_until_by_ticker[tk] != verified.valid_until_iso:
            raise ValueError("Claimed valid_until disagrees with recomputed freshness expiry")

        if station in seen_station_obs:
            if seen_station_obs[station] != verified.observation:
                raise ValueError("Conflicting station observation evidence within sweep")
        else:
            seen_station_obs[station] = verified.observation

        sd = (station, day)
        if sd in seen_station_day:
            if seen_station_day[sd] != (verified.ensemble, verified.valid_until):
                raise ValueError("Conflicting station-day freshness evidence within sweep")
        else:
            seen_station_day[sd] = (verified.ensemble, verified.valid_until)

        if weather_records is not None and verified.ensemble is not None:
            ens_key = json.dumps(
                [
                    "load_ensemble_members",
                    [],
                    {
                        "as_of_dt": cutoff_utc.isoformat(),
                        "station_icao": station,
                        "target_date_lst": day,
                    },
                ],
                sort_keys=True,
                allow_nan=False,
            )
            ens_payload = weather_records.get(ens_key)
            if (
                not isinstance(ens_payload, dict)
                or len(ens_payload.get("max_temp_f") or ()) < 2
                or len(ens_payload.get("min_temp_f") or ()) < 2
            ):
                raise ValueError("Ensemble freshness evidence disagrees with frozen weather snapshot")
            precip_by_model = ens_payload.get("precip_by_model")
            if (
                isinstance(precip_by_model, dict)
                and verified.ensemble.model_id in precip_by_model
                and len(precip_by_model[verified.ensemble.model_id]) > verified.ensemble.member_count
            ):
                raise ValueError("Ensemble member count disagrees with frozen weather snapshot")

        recomputed[tk] = verified.valid_until_iso
    return recomputed
