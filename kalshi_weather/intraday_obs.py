"""Sub-minute intraday observation pipeline for 5-minute ASOS METARs, SPECIs, and NWS DSM/CLI bulletins.

Prioritizes low-latency polling during each station's local critical snap windows:
- Pre-dawn Low window (04:00–08:30 local time)
- Afternoon High window (12:30–17:30 local time)

Emits structured `WeatherObsEvent` alerts whenever new exact 0.1C ASOS METARs, SPECIs,
or 1-minute DSM/CLI bulletins arrive so the execution layer can reprice and cancel
vulnerable resting maker quotes within milliseconds.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Sequence
from zoneinfo import ZoneInfo

from kalshi_weather.storage import WeatherStorage
from kalshi_weather.weather_nws import (
    fetch_live_asos_metars,
    fetch_live_nws_cli_reports,
    fetch_live_nws_dsm_reports,
)

logger = logging.getLogger(__name__)

_WIND_RE = re.compile(r"\b(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT\b")
_CLOUD_TOKENS = ("OVC", "BKN", "SCT", "FEW", "CLR", "SKC")
_CLOUD_COVER_PCT = {
    "CLR": 0.0,
    "SKC": 0.0,
    "FEW": 18.0,
    "SCT": 44.0,
    "BKN": 75.0,
    "OVC": 100.0,
}


@dataclass(frozen=True)
class ParsedMetarMicroFeatures:
    """Regime & special-report metadata extracted directly from raw METAR/SPECI text."""

    is_speci: bool
    wind_dir_deg: int | None
    wind_speed_kt: int | None
    wind_gust_kt: int | None
    cloud_cover_pct: float | None
    sky_code: str | None


@dataclass(frozen=True)
class WeatherObsEvent:
    """Low-latency observation update emitted whenever fresh intraday weather data arrives."""

    source: str  # "METAR", "SPECI", "DSM", "CLI"
    station_icao: str
    obs_time_utc: str
    temp_f: float | None = None
    max_temp_f: float | None = None
    min_temp_f: float | None = None
    precip_in: float | None = None
    is_speci: bool = False
    wind_dir_deg: int | None = None
    cloud_cover_pct: float | None = None
    raw_text: str | None = None


def parse_metar_micro_features(raw_text: str | None) -> ParsedMetarMicroFeatures:
    """Extract SPECI flag, wind direction/speed/gust, and cloud cover % from a raw METAR/SPECI string."""
    txt = str(raw_text or "").upper()
    is_speci = "SPECI" in txt.split()[:3]

    wind_dir: int | None = None
    wind_kt: int | None = None
    gust_kt: int | None = None
    wm = _WIND_RE.search(txt)
    if wm:
        if wm.group(1) != "VRB":
            wind_dir = int(wm.group(1))
        wind_kt = int(wm.group(2))
        if wm.group(3):
            gust_kt = int(wm.group(3))

    max_cloud: float | None = None
    sky_code: str | None = None
    for tok in txt.split():
        for code in _CLOUD_TOKENS:
            if tok == code or (code in ("FEW", "SCT", "BKN", "OVC") and tok.startswith(code) and len(tok) >= 6):
                pct = _CLOUD_COVER_PCT[code]
                if max_cloud is None or pct >= max_cloud:
                    max_cloud = pct
                    sky_code = code

    return ParsedMetarMicroFeatures(
        is_speci=is_speci,
        wind_dir_deg=wind_dir,
        wind_speed_kt=wind_kt,
        wind_gust_kt=gust_kt,
        cloud_cover_pct=max_cloud,
        sky_code=sky_code,
    )


def classify_station_snap_window(tz_name: str, *, now_utc: datetime | None = None) -> str:
    """Classify whether a station is inside a critical High/Low bracket snap window.

    Returns `"PRE_DAWN_LOW"`, `"AFTERNOON_HIGH"`, or `"NORMAL"`.
    """
    ref = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    try:
        local_dt = ref.astimezone(ZoneInfo(tz_name))
    except Exception:
        local_dt = ref
    hm = local_dt.hour + local_dt.minute / 60.0
    if 4.0 <= hm <= 8.5:
        return "PRE_DAWN_LOW"
    if 12.5 <= hm <= 17.5:
        return "AFTERNOON_HIGH"
    return "NORMAL"


class SubMinuteObsPipeline:
    """Low-latency intraday ASOS METAR / SPECI / NWS DSM / CLI ingestion pipeline.

    Polls stations in local pre-dawn low or afternoon high snap windows at sub-minute
    cadence (`critical_interval_seconds`, default 30s) while keeping off-window stations
    on a lighter cadence (`normal_interval_seconds`, default 180s), invoking `on_events`
    immediately on any new observation or SPECI so resting maker orders can be pulled fast.
    """

    def __init__(
        self,
        storage: WeatherStorage,
        *,
        on_events: Callable[[list[WeatherObsEvent]], None] | None = None,
        critical_interval_seconds: float = 30.0,
        normal_interval_seconds: float = 180.0,
        dsm_interval_seconds: float = 60.0,
        fetch_metars_fn: Callable[..., list[dict[str, Any]]] = fetch_live_asos_metars,
        fetch_dsm_fn: Callable[..., list[dict[str, Any]]] = fetch_live_nws_dsm_reports,
        fetch_cli_fn: Callable[..., list[dict[str, Any]]] = fetch_live_nws_cli_reports,
    ) -> None:
        self.storage = storage
        self.on_events = on_events
        self.critical_interval_seconds = max(5.0, float(critical_interval_seconds))
        self.normal_interval_seconds = max(self.critical_interval_seconds, float(normal_interval_seconds))
        self.dsm_interval_seconds = max(15.0, float(dsm_interval_seconds))
        self._fetch_metars = fetch_metars_fn
        self._fetch_dsm = fetch_dsm_fn
        self._fetch_cli = fetch_cli_fn
        self._last_metar_poll: dict[str, float] = {}
        self._last_dsm_poll: float = 0.0
        self._seen_obs_keys: set[tuple[str, str]] = set()
        self._seen_dsm_keys: set[tuple[str, str, str]] = set()

    def select_due_stations(
        self,
        stations: Sequence[dict[str, Any]],
        *,
        now_utc: datetime | None = None,
        now_mono: float | None = None,
    ) -> tuple[list[str], list[str]]:
        """Partition stations into `(critical_due_icaos, normal_due_icaos)` based on local snap windows."""
        ref = now_utc or datetime.now(timezone.utc)
        m = now_mono if now_mono is not None else time.monotonic()
        critical_due: list[str] = []
        normal_due: list[str] = []

        for st in stations:
            icao = str(st.get("icao_station") or "").strip().upper()
            if not icao:
                continue
            tz_name = str(st.get("timezone") or "America/New_York")
            win = classify_station_snap_window(tz_name, now_utc=ref)
            last_t = self._last_metar_poll.get(icao, -1e9)
            if win in ("PRE_DAWN_LOW", "AFTERNOON_HIGH"):
                if (m - last_t) >= self.critical_interval_seconds:
                    critical_due.append(icao)
            else:
                if (m - last_t) >= self.normal_interval_seconds:
                    normal_due.append(icao)

        return critical_due, normal_due

    def poll_once(
        self,
        *,
        stations: Sequence[dict[str, Any]] | None = None,
        now_utc: datetime | None = None,
        now_mono: float | None = None,
        include_cli: bool = False,
    ) -> dict[str, Any]:
        """Run one low-latency poll pass, store new obs/DSM/CLI, and emit `WeatherObsEvent`s."""
        ref = now_utc or datetime.now(timezone.utc)
        m = now_mono if now_mono is not None else time.monotonic()
        st_list = list(stations) if stations is not None else self.storage.get_unique_stations()

        critical_due, normal_due = self.select_due_stations(st_list, now_utc=ref, now_mono=m)
        due_icaos = list(dict.fromkeys(critical_due + normal_due))
        events: list[WeatherObsEvent] = []
        metars_stored = 0
        dsm_stored = 0
        cli_stored = 0

        if due_icaos:
            obs_rows = self._fetch_metars(due_icaos, hours=2, timeout_seconds=8.0) or []
            for icao in due_icaos:
                self._last_metar_poll[icao] = m
            if obs_rows:
                metars_stored = self.storage.insert_nws_observations(obs_rows)
                for o in obs_rows:
                    icao = str(o.get("station_icao") or "").upper()
                    ots = str(o.get("obs_time_utc") or "")
                    key = (icao, ots)
                    if not icao or not ots or key in self._seen_obs_keys:
                        continue
                    self._seen_obs_keys.add(key)
                    micro = parse_metar_micro_features(o.get("raw_text"))
                    events.append(
                        WeatherObsEvent(
                            source="SPECI" if micro.is_speci else "METAR",
                            station_icao=icao,
                            obs_time_utc=ots,
                            temp_f=o.get("temp_f"),
                            is_speci=micro.is_speci,
                            wind_dir_deg=micro.wind_dir_deg,
                            cloud_cover_pct=micro.cloud_cover_pct,
                            raw_text=o.get("raw_text"),
                        )
                    )

        all_icaos = [str(s.get("icao_station") or "").upper() for s in st_list if s.get("icao_station")]
        if all_icaos and (m - self._last_dsm_poll) >= self.dsm_interval_seconds:
            self._last_dsm_poll = m
            dsm_rows = self._fetch_dsm(all_icaos, timeout_seconds=8.0) or []
            if dsm_rows:
                dsm_stored = self.storage.upsert_nws_dsm_reports(dsm_rows)
                for d in dsm_rows:
                    icao = str(d.get("station_icao") or "").upper()
                    tdate = str(d.get("target_date_lst") or "")
                    as_of = str(d.get("as_of_lst_hhmm") or "2400")
                    dkey = (icao, tdate, as_of)
                    if dkey in self._seen_dsm_keys:
                        continue
                    self._seen_dsm_keys.add(dkey)
                    events.append(
                        WeatherObsEvent(
                            source="DSM",
                            station_icao=icao,
                            obs_time_utc=ref.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            max_temp_f=d.get("max_temp_f"),
                            min_temp_f=d.get("min_temp_f"),
                            raw_text=d.get("raw_text"),
                        )
                    )
            if include_cli:
                cli_rows = self._fetch_cli(all_icaos, timeout_seconds=8.0) or []
                if cli_rows:
                    cli_stored = self.storage.upsert_nws_dsm_reports(cli_rows)

        if events and self.on_events is not None:
            try:
                self.on_events(events)
            except Exception as exc:
                logger.warning("SubMinuteObsPipeline on_events callback error: %s", exc)

        return {
            "critical_stations_polled": len(critical_due),
            "normal_stations_polled": len(normal_due),
            "metars_stored": metars_stored,
            "dsm_stored": dsm_stored,
            "cli_stored": cli_stored,
            "events_emitted": len(events),
            "speci_count": sum(1 for e in events if e.is_speci),
        }
