"""Multi-Run NWP Revision & Meteorological Regime Archive (Zero-Lookahead).

Systematically archives hourly/synoptic runs across HRRR, NBM, ECMWF IFS, ECMWF AIFS,
GEFS, NAM, and RAP with exact `init_time_utc` and `available_at_utc` timestamps, and
computes zero-lookahead:
- Run-over-run forecast revision momentum (`delta_1run_f`, `delta_2run_f`, cross-model consensus)
- Synoptic & coastal marine-layer regime features (cloud cover, onshore vs offshore marine
  wind vector for coastal stations like KLAX/KSFO/KSAN/KBOS/KSEA/KMIA, and frontal timing).
"""

from __future__ import annotations

import json
import sqlite3
import statistics
from dataclasses import dataclass
from typing import Any, Sequence

from kalshi_weather.storage import utc_now_iso

SUPPORTED_NWP_MODELS: tuple[str, ...] = (
    "hrrr",
    "nbm",
    "ecmwf_ifs",
    "ecmwf_aifs",
    "gefs",
    "nam",
    "rap",
)

# Onshore marine-layer wind azimuth sectors (degrees meteorological, wind blowing FROM ocean)
COASTAL_ONSHORE_SECTORS: dict[str, tuple[float, float]] = {
    "KLAX": (190.0, 310.0),  # W / SW Pacific sea breeze
    "KSFO": (220.0, 330.0),  # W / NW Pacific marine layer
    "KSAN": (210.0, 320.0),  # W / NW Pacific marine layer
    "KSEA": (180.0, 315.0),  # SW / W Puget Sound marine flow
    "KBOS": (30.0, 150.0),   # NE / E / SE Atlantic backdoor cold front / sea breeze
    "KJFK": (90.0, 210.0),   # E / SE / S Atlantic sea breeze
    "KLGA": (80.0, 200.0),   # E / SE / S Sound/Atlantic flow
    "KMIA": (40.0, 160.0),   # NE / E / SE Atlantic trade flow
}

NWP_ARCHIVE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS nwp_run_archive (
    station_icao TEXT NOT NULL,
    model_id TEXT NOT NULL,
    init_time_utc TEXT NOT NULL,
    available_at_utc TEXT NOT NULL,
    target_date_lst TEXT NOT NULL,
    max_temp_f REAL,
    min_temp_f REAL,
    precip_in REAL,
    cloud_cover_pct REAL,
    wind_dir_deg REAL,
    wind_speed_kt REAL,
    hourly_temp_json TEXT,
    hourly_wind_dir_json TEXT,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (station_icao, model_id, init_time_utc, target_date_lst)
);

CREATE INDEX IF NOT EXISTS idx_nwp_archive_lookup
    ON nwp_run_archive(station_icao, target_date_lst, available_at_utc);
"""


def _normalize_model_id(raw: str) -> str:
    s = raw.strip().lower()
    aliases = {
        "ncep_hrrr_conus": "hrrr",
        "ncep_nbm_conus": "nbm",
        "nbs": "nbm",
        "ecmwf_ifs025": "ecmwf_ifs",
        "ecmwf_ifs025_ensemble": "ecmwf_ifs",
        "ecmwf_aifs025": "ecmwf_aifs",
        "ecmwf_aifs025_ensemble": "ecmwf_aifs",
        "ncep_gefs025": "gefs",
        "gfs": "gefs",
        "ncep_nam_conus": "nam",
        "ncep_rap_conus": "rap",
    }
    return aliases.get(s, s)


def _angular_diff_deg(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 360.0
    return 360.0 - d if d > 180.0 else d


def is_onshore_marine_flow(station_icao: str, wind_dir_deg: float | None) -> bool | None:
    """Return True if wind direction is onshore marine-layer flow for coastal cities, else False/None."""
    sector = COASTAL_ONSHORE_SECTORS.get(station_icao.strip().upper())
    if sector is None or wind_dir_deg is None:
        return None
    d = float(wind_dir_deg) % 360.0
    lo, hi = sector
    if lo <= hi:
        return lo <= d <= hi
    return d >= lo or d <= hi


@dataclass(frozen=True)
class RevisionMomentum:
    """Zero-lookahead run-over-run forecast revision momentum across NWP models."""

    station_icao: str
    target_date_lst: str
    metric: str
    models_with_revisions: int
    consensus_delta_1run_f: float
    consensus_delta_2run_f: float
    warming_agreement_frac: float
    per_model_deltas_f: dict[str, float]


@dataclass(frozen=True)
class RegimeFeatures:
    """Zero-lookahead synoptic & coastal marine-layer regime features for modeling."""

    station_icao: str
    target_date_lst: str
    mean_cloud_cover_pct: float | None
    is_overcast: bool
    is_clear_radiative: bool
    is_coastal_station: bool
    is_onshore_marine_layer: bool | None
    max_3h_temp_drop_f: float | None
    max_3h_wind_shift_deg: float | None
    frontal_passage_detected: bool
    frontal_hour_index: int | None


class NWPRevisionArchive:
    """Zero-lookahead multi-run NWP archive for revision momentum & regime features."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.conn.executescript(NWP_ARCHIVE_SCHEMA_SQL)
        self.conn.commit()

    def upsert_runs(self, rows: Sequence[dict[str, Any]]) -> int:
        if not rows:
            return 0
        now = utc_now_iso()
        tuples = [
            (
                str(r["station_icao"]).strip().upper(),
                _normalize_model_id(str(r["model_id"])),
                str(r["init_time_utc"]),
                str(r["available_at_utc"]),
                str(r["target_date_lst"]),
                float(r["max_temp_f"]) if r.get("max_temp_f") is not None else None,
                float(r["min_temp_f"]) if r.get("min_temp_f") is not None else None,
                float(r["precip_in"]) if r.get("precip_in") is not None else None,
                float(r["cloud_cover_pct"]) if r.get("cloud_cover_pct") is not None else None,
                float(r["wind_dir_deg"]) if r.get("wind_dir_deg") is not None else None,
                float(r["wind_speed_kt"]) if r.get("wind_speed_kt") is not None else None,
                json.dumps(r["hourly_temps_f"]) if r.get("hourly_temps_f") is not None else None,
                json.dumps(r["hourly_wind_dirs_deg"]) if r.get("hourly_wind_dirs_deg") is not None else None,
                now,
            )
            for r in rows
            if r.get("station_icao") and r.get("model_id") and r.get("init_time_utc") and r.get("available_at_utc") and r.get("target_date_lst")
        ]
        if not tuples:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO nwp_run_archive (
                    station_icao, model_id, init_time_utc, available_at_utc, target_date_lst,
                    max_temp_f, min_temp_f, precip_in, cloud_cover_pct, wind_dir_deg, wind_speed_kt,
                    hourly_temp_json, hourly_wind_dir_json, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, model_id, init_time_utc, target_date_lst) DO UPDATE SET
                    available_at_utc=excluded.available_at_utc,
                    max_temp_f=COALESCE(excluded.max_temp_f, nwp_run_archive.max_temp_f),
                    min_temp_f=COALESCE(excluded.min_temp_f, nwp_run_archive.min_temp_f),
                    precip_in=COALESCE(excluded.precip_in, nwp_run_archive.precip_in),
                    cloud_cover_pct=COALESCE(excluded.cloud_cover_pct, nwp_run_archive.cloud_cover_pct),
                    wind_dir_deg=COALESCE(excluded.wind_dir_deg, nwp_run_archive.wind_dir_deg),
                    wind_speed_kt=COALESCE(excluded.wind_speed_kt, nwp_run_archive.wind_speed_kt),
                    hourly_temp_json=COALESCE(excluded.hourly_temp_json, nwp_run_archive.hourly_temp_json),
                    hourly_wind_dir_json=COALESCE(excluded.hourly_wind_dir_json, nwp_run_archive.hourly_wind_dir_json),
                    fetched_at=excluded.fetched_at
                """,
                tuples,
            )
        return cur.rowcount

    def compute_revision_momentum(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        metric: str = "high",
        as_of_utc: str,
    ) -> RevisionMomentum:
        """Compute strictly causal (`available_at_utc <= as_of_utc`) run-over-run forecast revisions."""
        icao = station_icao.strip().upper()
        col = "max_temp_f" if metric == "high" else "min_temp_f"
        rows = self.conn.execute(
            f"""
            SELECT model_id, init_time_utc, {col} AS val
            FROM nwp_run_archive
            WHERE station_icao = ?
              AND target_date_lst = ?
              AND available_at_utc <= ?
              AND {col} IS NOT NULL
            ORDER BY model_id ASC, init_time_utc ASC
            """,
            (icao, target_date_lst, as_of_utc),
        ).fetchall()

        by_model: dict[str, list[float]] = {}
        for r in rows:
            by_model.setdefault(str(r[0]), []).append(float(r[2]))

        d1: dict[str, float] = {}
        d2: list[float] = []
        for mid, vals in by_model.items():
            if len(vals) >= 2:
                d1[mid] = round(vals[-1] - vals[-2], 4)
            if len(vals) >= 3:
                d2.append(vals[-1] - vals[-3])

        if not d1:
            return RevisionMomentum(
                station_icao=icao,
                target_date_lst=target_date_lst,
                metric=metric,
                models_with_revisions=0,
                consensus_delta_1run_f=0.0,
                consensus_delta_2run_f=0.0,
                warming_agreement_frac=0.5,
                per_model_deltas_f={},
            )

        vals_1 = list(d1.values())
        warming_cnt = sum(1 for v in vals_1 if v > 0.05)
        return RevisionMomentum(
            station_icao=icao,
            target_date_lst=target_date_lst,
            metric=metric,
            models_with_revisions=len(vals_1),
            consensus_delta_1run_f=round(statistics.fmean(vals_1), 4),
            consensus_delta_2run_f=round(statistics.fmean(d2), 4) if d2 else round(statistics.fmean(vals_1), 4),
            warming_agreement_frac=round(warming_cnt / len(vals_1), 4),
            per_model_deltas_f=d1,
        )

    def extract_regime_features(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        as_of_utc: str,
    ) -> RegimeFeatures:
        """Compute strictly causal (`available_at_utc <= as_of_utc`) cloud, coastal marine-layer & frontal features."""
        icao = station_icao.strip().upper()
        rows = self.conn.execute(
            """
            SELECT model_id, cloud_cover_pct, wind_dir_deg, hourly_temp_json, hourly_wind_dir_json
            FROM nwp_run_archive
            WHERE station_icao = ?
              AND target_date_lst = ?
              AND available_at_utc <= ?
            ORDER BY init_time_utc DESC
            """,
            (icao, target_date_lst, as_of_utc),
        ).fetchall()

        # Take latest available run per model
        latest_by_model: dict[str, Any] = {}
        for r in rows:
            mid = str(r[0])
            if mid not in latest_by_model:
                latest_by_model[mid] = r

        clouds = [float(r[1]) for r in latest_by_model.values() if r[1] is not None]
        mean_cloud = round(statistics.fmean(clouds), 2) if clouds else None

        # Prefer high-res HRRR/NBM wind direction if present
        wind_dir: float | None = None
        for pref in ("hrrr", "nbm", "nam", "rap", "ecmwf_ifs", "gefs"):
            if pref in latest_by_model and latest_by_model[pref][2] is not None:
                wind_dir = float(latest_by_model[pref][2])
                break
        if wind_dir is None:
            for r in latest_by_model.values():
                if r[2] is not None:
                    wind_dir = float(r[2])
                    break

        is_coastal = icao in COASTAL_ONSHORE_SECTORS
        onshore = is_onshore_marine_flow(icao, wind_dir)

        # Frontal passage detection from hourly temp drops (>= 8F in 3h) + sharp wind shifts (>= 60 deg in 3h)
        max_3h_drop: float | None = None
        max_3h_wshift: float | None = None
        frontal_hr: int | None = None

        for pref in ("hrrr", "nbm", "nam", "rap", *latest_by_model.keys()):
            r = latest_by_model.get(pref)
            if r is None or not r[3]:
                continue
            try:
                htemps = [float(x) for x in json.loads(r[3])]
            except Exception:
                continue
            hwinds: list[float] = []
            if r[4]:
                try:
                    hwinds = [float(x) for x in json.loads(r[4])]
                except Exception:
                    hwinds = []
            if len(htemps) >= 4:
                best_drop = 0.0
                best_hr: int | None = None
                for i in range(len(htemps) - 3):
                    drop = htemps[i] - htemps[i + 3]
                    if drop > best_drop:
                        best_drop = drop
                        best_hr = i + 3
                max_3h_drop = round(best_drop, 2)
                if len(hwinds) >= 4:
                    best_ws = max(
                        _angular_diff_deg(hwinds[i], hwinds[i + 3]) for i in range(len(hwinds) - 3)
                    )
                    max_3h_wshift = round(best_ws, 2)
                if (max_3h_drop >= 8.0) or (max_3h_drop >= 5.0 and (max_3h_wshift or 0.0) >= 60.0):
                    frontal_hr = best_hr
                break

        frontal_detected = frontal_hr is not None
        return RegimeFeatures(
            station_icao=icao,
            target_date_lst=target_date_lst,
            mean_cloud_cover_pct=mean_cloud,
            is_overcast=(mean_cloud is not None and mean_cloud >= 75.0),
            is_clear_radiative=(mean_cloud is not None and mean_cloud <= 20.0),
            is_coastal_station=is_coastal,
            is_onshore_marine_layer=onshore,
            max_3h_temp_drop_f=max_3h_drop,
            max_3h_wind_shift_deg=max_3h_wshift,
            frontal_passage_detected=frontal_detected,
            frontal_hour_index=frontal_hr,
        )
