"""Open-Meteo Ensemble API client with run-initialization metadata and LST aggregation.

Verified endpoints:
- Run metadata: `https://ensemble-api.open-meteo.com/data/{model_id}/static/meta.json`
  returns `last_run_initialisation_time` and `last_run_availability_time` (Unix seconds).
- Ensemble forecasts: `https://ensemble-api.open-meteo.com/v1/ensemble`
  returns per-member hourly series (`temperature_2m`, `temperature_2m_member01`, ...).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from kalshi_weather.read_budget import ReadBudget
from kalshi_weather.http_client import RateLimitedHttpClient
from kalshi_weather.stations import standard_utc_offset

logger = logging.getLogger(__name__)

OPEN_METEO_ENSEMBLE_HOST = "https://ensemble-api.open-meteo.com"
OPEN_METEO_FORECAST_HOST = "https://api.open-meteo.com"
HIGHRES_CONUS_MODELS: tuple[str, ...] = (
    "ncep_nbm_conus",
    "gfs_hrrr",
    "ecmwf_aifs025_single",
    "icon_seamless",
    "ecmwf_ifs025",
)
MEMBER_SUFFIX_RE = re.compile(r"_member(\d+)(?:_|$)")


@dataclass(frozen=True)
class EnsembleModelMeta:
    """Run metadata returned by Open-Meteo's `static/meta.json`."""

    model_id: str
    init_time_utc: str
    availability_time_utc: str
    temporal_resolution_seconds: int | None
    update_interval_seconds: int | None


@dataclass(frozen=True)
class DailyMemberSummary:
    """Single ensemble member's LST-day high, low, and precipitation total."""

    station_icao: str
    model_id: str
    init_time_utc: str
    target_date_lst: str  # YYYY-MM-DD in Local Standard Time
    member_index: int  # 0 = control run, 1..N = perturbed members
    max_temp_f: float | None
    min_temp_f: float | None
    precip_in: float | None
    hours_count: int


def _unix_to_iso_utc(ts: int | float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def aggregate_hourly_members_to_lst_days(
    *,
    station_icao: str,
    model_id: str,
    init_time_utc: str,
    tz_name: str,
    hourly: dict[str, list[Any]],
) -> tuple[int, list[DailyMemberSummary]]:
    """Aggregate UTC hourly ensemble arrays into exact Local Standard Time (LST) days.

    Returns `(member_count, daily_member_summaries)`.
    Note: Open-Meteo `hourly.time` is in GMT when `timezone=GMT` is requested. We shift
    each UTC timestamp by the station's standard (non-DST) offset so daily boundaries
    align with NWS Daily Climate Report (CLI) midnight-to-midnight LST.
    """
    times_raw: list[str] = hourly.get("time") or []
    if not times_raw:
        return 0, []

    std_offset = standard_utc_offset(tz_name)
    lst_dates: list[str] = []
    for t_str in times_raw:
        # Format from Open-Meteo GMT is "YYYY-MM-DDTHH:MM"
        dt_utc = datetime.fromisoformat(t_str).replace(tzinfo=timezone.utc)
        dt_lst = dt_utc + std_offset
        lst_dates.append(dt_lst.date().isoformat())

    # Identify member keys for temperature_2m and precipitation
    temp_by_member: dict[int, list[float | None]] = {}
    precip_by_member: dict[int, list[float | None]] = {}

    for key, values in hourly.items():
        if key == "time":
            continue
        if key.startswith("temperature_2m"):
            m = MEMBER_SUFFIX_RE.search(key)
            idx = int(m.group(1)) if m else 0
            temp_by_member[idx] = values
        elif key.startswith("precipitation"):
            m = MEMBER_SUFFIX_RE.search(key)
            idx = int(m.group(1)) if m else 0
            precip_by_member[idx] = values

    member_indices = sorted(set(temp_by_member.keys()) | set(precip_by_member.keys()))
    if not member_indices:
        return 0, []

    # Group hour positions by LST calendar date
    indices_by_day: dict[str, list[int]] = {}
    for pos, d_str in enumerate(lst_dates):
        indices_by_day.setdefault(d_str, []).append(pos)

    summaries: list[DailyMemberSummary] = []
    for d_str, positions in sorted(indices_by_day.items()):
        # Only emit full or near-full days (>= 18 hours) to avoid partial-day edge artifacts
        if len(positions) < 18:
            continue
        for m_idx in member_indices:
            t_arr = temp_by_member.get(m_idx)
            p_arr = precip_by_member.get(m_idx)

            temps = [
                float(t_arr[pos])
                for pos in positions
                if t_arr is not None and pos < len(t_arr) and t_arr[pos] is not None
            ]
            precips = [
                float(p_arr[pos])
                for pos in positions
                if p_arr is not None and pos < len(p_arr) and p_arr[pos] is not None
            ]
            valid_hours = len(temps) if temps else len(precips)
            # Reject truncated horizon days (e.g. HRRR +48h stopping at 10 AM local with None afternoon slots)
            if valid_hours < 22:
                continue

            summaries.append(
                DailyMemberSummary(
                    station_icao=station_icao,
                    model_id=model_id,
                    init_time_utc=init_time_utc,
                    target_date_lst=d_str,
                    member_index=m_idx,
                    max_temp_f=round(max(temps), 2) if temps else None,
                    min_temp_f=round(min(temps), 2) if temps else None,
                    precip_in=round(sum(precips), 4) if precips else None,
                    hours_count=valid_hours,
                )
            )

    return len(member_indices), summaries


class OpenMeteoEnsembleClient:
    """Client for Open-Meteo Ensemble API and per-model run metadata."""

    def __init__(
        self,
        http_client: RateLimitedHttpClient | None = None,
        budget: ReadBudget | None = None,
    ) -> None:
        self._owns_http = http_client is None
        self._http = http_client or RateLimitedHttpClient(
            user_agent="kalshi-weather-collector/0.1",
            min_interval_seconds=0.2,
            timeout_seconds=30.0,
            budget=budget,
        )

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> OpenMeteoEnsembleClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_model_meta(self, model_id: str) -> EnsembleModelMeta | None:
        """Fetch `last_run_initialisation_time` and availability time for `model_id`."""
        url = f"{OPEN_METEO_ENSEMBLE_HOST}/data/{model_id}/static/meta.json"
        try:
            data = self._http.get_json(url)
        except Exception as exc:
            logger.warning("Could not fetch Open-Meteo meta.json for %s: %s", model_id, exc)
            return None
        init_ts = data.get("last_run_initialisation_time")
        avail_ts = data.get("last_run_availability_time") or init_ts
        if init_ts is None:
            return None
        return EnsembleModelMeta(
            model_id=model_id,
            init_time_utc=_unix_to_iso_utc(init_ts),
            availability_time_utc=_unix_to_iso_utc(avail_ts),
            temporal_resolution_seconds=data.get("temporal_resolution_seconds"),
            update_interval_seconds=data.get("update_interval_seconds"),
        )

    def fetch_ensemble_batch(
        self,
        *,
        stations: list[dict[str, Any]],
        model_id: str,
        forecast_days: int = 4,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Fetch hourly ensemble forecasts for a batch of stations for one `model_id`.

        Batching one model across multiple coordinates keeps member key names clean
        (no cross-model suffix collisions) and drastically reduces request count.
        """
        if not stations:
            return []
        lats = ",".join(f"{float(s['latitude']):.4f}" for s in stations)
        lons = ",".join(f"{float(s['longitude']):.4f}" for s in stations)
        params = {
            "latitude": lats,
            "longitude": lons,
            "models": model_id,
            "hourly": "temperature_2m,precipitation",
            "temperature_unit": "fahrenheit",
            "precipitation_unit": "inch",
            "timezone": "GMT",
            "forecast_days": forecast_days,
        }
        payload = self._http.get_json(
            f"{OPEN_METEO_ENSEMBLE_HOST}/v1/ensemble",
            params=params,
        )
        # Open-Meteo returns a single dict for 1 coordinate, or a list of dicts for >1
        results_list = payload if isinstance(payload, list) else [payload]
        if len(results_list) != len(stations):
            logger.warning(
                "Open-Meteo batch size mismatch for %s: sent %d stations, got %d payloads",
                model_id,
                len(stations),
                len(results_list),
            )
        return list(zip(stations, results_list))

    def fetch_highres_conus_batch(
        self,
        *,
        stations: list[dict[str, Any]],
        models: tuple[str, ...] = HIGHRES_CONUS_MODELS,
        forecast_days: int = 3,
        include_hourly: bool = False,
    ) -> dict[str, list[tuple[Any, ...]]]:
        """Fetch high-resolution CONUS deterministic models (NOAA NBM 2.5km, HRRR 3km).

        Returns `{model_id: [(station_dict, daily_summaries, init_time_utc), ...]}` (or 4-tuples
        including compact `{"time": [...], "temperature_2m": [...]}` when `include_hourly=True`)
        using a single batched HTTP call (<0.5s for all CONUS stations).
        """
        if not stations or not models:
            return {}
        lats = ",".join(f"{float(s['latitude']):.4f}" for s in stations)
        lons = ",".join(f"{float(s['longitude']):.4f}" for s in stations)
        params = {
            "latitude": lats,
            "longitude": lons,
            "models": ",".join(models),
            "hourly": "temperature_2m,precipitation",
            "temperature_unit": "fahrenheit",
            "precipitation_unit": "inch",
            "timezone": "GMT",
            "forecast_days": forecast_days,
        }
        payload = self._http.get_json(
            f"{OPEN_METEO_FORECAST_HOST}/v1/forecast",
            params=params,
        )
        results_list = payload if isinstance(payload, list) else [payload]
        # Round current UTC down to the hour as an accurate proxy for latest hourly HRRR/NBM cycle
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        init_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        out: dict[str, list[tuple[Any, ...]]] = {m: [] for m in models}
        for st, item in zip(stations, results_list):
            hourly = item.get("hourly") or {}
            times = hourly.get("time") or []
            if not times:
                continue
            icao = str(st["icao_station"])
            tz_name = str(st.get("timezone") or "America/New_York")
            for mid in models:
                t_key = f"temperature_2m_{mid}" if len(models) > 1 else "temperature_2m"
                p_key = f"precipitation_{mid}" if len(models) > 1 else "precipitation"
                t_vals = hourly.get(t_key)
                p_vals = hourly.get(p_key)
                if not t_vals and not p_vals:
                    continue
                single_hourly: dict[str, list[Any]] = {"time": times}
                if t_vals:
                    single_hourly["temperature_2m"] = t_vals
                if p_vals:
                    single_hourly["precipitation"] = p_vals
                _, summaries = aggregate_hourly_members_to_lst_days(
                    station_icao=icao,
                    model_id=mid,
                    init_time_utc=init_iso,
                    tz_name=tz_name,
                    hourly=single_hourly,
                )
                if summaries:
                    if include_hourly:
                        compact_hourly = {"time": times, "temperature_2m": t_vals or []}
                        out[mid].append((st, summaries, init_iso, compact_hourly))
                    else:
                        out[mid].append((st, summaries, init_iso))
        return out
