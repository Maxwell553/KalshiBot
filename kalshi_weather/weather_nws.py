"""NWS api.weather.gov client for station metadata, forecasts, observations, and CLI reports."""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Sequence

import httpx

from kalshi_weather.http_client import RateLimitedHttpClient
from kalshi_weather.read_budget import ReadBudget, retry_delay

logger = logging.getLogger(__name__)

NWS_BASE_URL = "https://api.weather.gov"
AVIATION_WEATHER_METAR_URL = "https://aviationweather.gov/api/data/metar"
IEM_AFOS_RETRIEVE_URL = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"

DSM_BULLETIN_RE = re.compile(
    r"\b(K[A-Z]{3})\s+DS\s+(?:COR\s+)?(?:(\d{4})\s+)?(\d{2})/(\d{2})\s+"
    r"(M?\d{1,3}|M)(\d{4})?/\s*(M?\d{1,3}|M)(\d{4})?//"
)

METAR_T_GROUP_RE = re.compile(r"(?<!\S)T([01])(\d{3})(?:([01])(\d{3}))?(?!\S)")
METAR_6H_MAX_RE = re.compile(r"(?<!\S)1([01])(\d{3})(?!\S)")
METAR_6H_MIN_RE = re.compile(r"(?<!\S)2([01])(\d{3})(?!\S)")
METAR_1H_PRECIP_RE = re.compile(r"(?<!\S)P(\d{4})(?!\S)")
METAR_6H_PRECIP_RE = re.compile(r"(?<!\S)6(\d{4})(?!\S)")

CLI_DATE_RE = re.compile(
    r"CLIMATE SUMMARY FOR\s+([A-Z]+)\s+(\d{1,2})\s+(\d{4})",
    re.IGNORECASE,
)


def nws_observations_query_params(
    *,
    limit: int,
    lookback_hours: float = 3.0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build `/observations` params that do not hit the stale `limit=` CDN cache.

    api.weather.gov caches `?limit=N` for minutes and can hide newer 5-min rows
    (live KHOU `limit=6` stuck at 21:20Z while `start=` already had 22:05Z).
    A rolling `start` window changes the cache key and returns current obs.
    """
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    start = (now_utc - timedelta(hours=float(lookback_hours))).replace(second=0, microsecond=0)
    return {
        "limit": max(1, int(limit)),
        "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
CLI_MAX_RE = re.compile(
    r"^[ \t]*MAXIMUM[ \t]+(-?\d+)R?(?=\s|$)",
    re.MULTILINE | re.IGNORECASE,
)
CLI_MIN_RE = re.compile(
    r"^[ \t]*MINIMUM[ \t]+(-?\d+)R?(?=\s|$)",
    re.MULTILINE | re.IGNORECASE,
)
CLI_TEMPERATURE_RE = re.compile(
    r"^[ \t]*TEMPERATURE[ \t]*\(F\)(.*?)(?=\n[ \t]*(?:PRECIPITATION|SNOWFALL|"
    r"DEGREE DAYS|WIND|NORMALS FOR TOMORROW|RELATIVE HUMIDITY)|\Z)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE,
)
CLI_PRECIP_SECTION_RE = re.compile(
    r"PRECIPITATION\s*\(IN\)(.*?)(?:\n\s*\n|\n[A-Z]{4,}|\Z)",
    re.DOTALL | re.IGNORECASE,
)
CLI_PRECIP_YESTERDAY_RE = re.compile(
    r"^[ \t]*(YESTERDAY|TODAY)[ \t]+(?:(\d+\.\d+)R?|(T|MM?))(?=\s|$)",
    re.MULTILINE | re.IGNORECASE,
)

MONTH_MAP: dict[str, int] = {
    "JANUARY": 1,
    "FEBRUARY": 2,
    "MARCH": 3,
    "APRIL": 4,
    "MAY": 5,
    "JUNE": 6,
    "JULY": 7,
    "AUGUST": 8,
    "SEPTEMBER": 9,
    "OCTOBER": 10,
    "NOVEMBER": 11,
    "DECEMBER": 12,
}


@dataclass(frozen=True)
class ParsedCliReport:
    """Structured fields parsed from an NWS Daily Climate Report (CLI) text bulletin."""

    cli_code: str
    product_id: str
    report_date: date | None
    issuance_time_utc: str
    max_temp_f: int | None
    min_temp_f: int | None
    precip_in: float | None
    precip_is_trace: bool
    raw_text: str


def parse_cli_text(
    *,
    cli_code: str,
    product_id: str,
    issuance_time_utc: str,
    text: str,
) -> ParsedCliReport:
    """Parse MAXIMUM temp (°F), MINIMUM temp (°F), and PRECIPITATION (IN) from NWS CLI text.

    Handles:
    - Negative temperatures (e.g. `-5`)
    - Record markers on the observed value (`86R` or `1.96R`)
    - Missing values (`M` or `MM` -> `None`)
    - Trace precipitation (`T` -> `0.0` inches with `precip_is_trace=True`, matching Kalshi's
      explicit rule that trace precipitation counts as 0 inches)
    """
    report_date: date | None = None
    m_date = CLI_DATE_RE.search(text)
    if m_date:
        month_num = MONTH_MAP.get(m_date.group(1).upper())
        if month_num:
            try:
                report_date = date(int(m_date.group(3)), month_num, int(m_date.group(2)))
            except ValueError:
                report_date = None

    section = CLI_TEMPERATURE_RE.search(text)
    temps = section.group(1) if section else ""
    m_max = CLI_MAX_RE.search(temps)
    m_min = CLI_MIN_RE.search(temps)
    max_temp_f = int(m_max.group(1)) if m_max else None
    min_temp_f = int(m_min.group(1)) if m_min else None

    precip_in: float | None = None
    precip_is_trace = False
    m_sec = CLI_PRECIP_SECTION_RE.search(text)
    if m_sec:
        m_p = CLI_PRECIP_YESTERDAY_RE.search(m_sec.group(1))
        if m_p:
            if (m_p.group(3) or "").upper() == "T":
                precip_in = 0.0
                precip_is_trace = True
            elif m_p.group(2):
                precip_in = float(m_p.group(2))

    return ParsedCliReport(
        cli_code=cli_code,
        product_id=product_id,
        report_date=report_date,
        issuance_time_utc=issuance_time_utc,
        max_temp_f=max_temp_f,
        min_temp_f=min_temp_f,
        precip_in=precip_in,
        precip_is_trace=precip_is_trace,
        raw_text=text,
    )


def c_to_f(temp_c: float | None) -> float | None:
    if temp_c is None:
        return None
    return round(temp_c * 9.0 / 5.0 + 32.0, 2)


class NWSClient:
    """Client for NWS api.weather.gov public endpoints."""

    def __init__(
        self,
        *,
        user_agent: str,
        http_client: RateLimitedHttpClient | None = None,
        budget: ReadBudget | None = None,
    ) -> None:
        self._owns_http = http_client is None
        self._http = http_client or RateLimitedHttpClient(
            user_agent=user_agent,
            default_headers={"Accept": "application/geo+json"},
            budget=budget,
            min_interval_seconds=0.2,
            timeout_seconds=20.0,
        )

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> NWSClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_station_metadata(self, icao_station: str) -> dict[str, Any] | None:
        """Fetch verified coordinates, name, and timezone for an NWS station ID."""
        try:
            data = self._http.get_json(f"{NWS_BASE_URL}/stations/{icao_station}")
        except Exception as exc:
            logger.warning("Failed NWS station lookup for %s: %s", icao_station, exc)
            return None
        props = data.get("properties") or {}
        coords = (data.get("geometry") or {}).get("coordinates") or [None, None]
        return {
            "icao_station": icao_station,
            "name": props.get("name"),
            "longitude": coords[0],
            "latitude": coords[1],
            "timezone": props.get("timeZone"),
        }

    def get_point_metadata(self, latitude: float, longitude: float) -> dict[str, Any]:
        """Resolve a lat/lon coordinate to its NWS forecast gridpoint URLs."""
        url = f"{NWS_BASE_URL}/points/{latitude:.4f},{longitude:.4f}"
        data = self._http.get_json(url)
        props = data.get("properties") or {}
        return {
            "grid_id": props.get("gridId"),
            "grid_x": props.get("gridX"),
            "grid_y": props.get("gridY"),
            "forecast_url": props.get("forecast"),
            "forecast_hourly_url": props.get("forecastHourly"),
            "timezone": props.get("timeZone"),
        }

    def get_forecast_periods(
        self,
        forecast_url: str,
        *,
        forecast_type: str,
    ) -> dict[str, Any]:
        """Fetch NWS daily or hourly forecast periods along with issue timestamps."""
        data = self._http.get_json(forecast_url)
        props = data.get("properties") or {}
        # NWS returns `updateTime` (when forecast was updated) and `generatedAt`
        issued_at = props.get("updateTime") or props.get("generatedAt") or ""
        generated_at = props.get("generatedAt") or issued_at

        periods: list[dict[str, Any]] = []
        for p in props.get("periods") or []:
            temp_val = p.get("temperature")
            unit = (p.get("temperatureUnit") or "F").upper()
            temp_f: float | None = None
            if temp_val is not None:
                temp_f = float(temp_val) if unit == "F" else c_to_f(float(temp_val))
            pop = (p.get("probabilityOfPrecipitation") or {}).get("value")
            periods.append(
                {
                    "valid_start": p.get("startTime"),
                    "valid_end": p.get("endTime"),
                    "period_name": p.get("name"),
                    "is_daytime": bool(p.get("isDaytime")),
                    "temp_f": temp_f,
                    "precip_prob_pct": float(pop) if pop is not None else None,
                    "short_forecast": p.get("shortForecast"),
                }
            )
        return {
            "forecast_type": forecast_type,
            "issued_at": issued_at,
            "generated_at": generated_at,
            "periods": periods,
        }

    def get_recent_observations(
        self,
        icao_station: str,
        *,
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        """Fetch recent intraday observations for an NWS station (`/stations/{id}/observations`)."""
        data = self._http.get_json(
            f"{NWS_BASE_URL}/stations/{icao_station}/observations",
            params=nws_observations_query_params(limit=limit, lookback_hours=48.0),
        )
        return _nws_observation_rows(data, icao_station)

    def get_cli_reports(
        self,
        cli_code: str,
        *,
        limit: int = 3,
    ) -> list[ParsedCliReport]:
        """Fetch and parse the most recent NWS Daily Climate Reports (CLI) for `cli_code`."""
        listing = self._http.get_json(
            f"{NWS_BASE_URL}/products/types/CLI/locations/{cli_code}"
        )
        items = (listing.get("@graph") or [])[:limit]
        reports: list[ParsedCliReport] = []
        for item in items:
            prod_url = item.get("@id")
            if not prod_url:
                continue
            prod = self._http.get_json(prod_url)
            product_id = str(prod.get("id") or prod_url.rsplit("/", 1)[-1])
            issuance = str(prod.get("issuanceTime") or "")
            text = str(prod.get("productText") or "")
            if not text:
                continue
            reports.append(
                parse_cli_text(
                    cli_code=cli_code,
                    product_id=product_id,
                    issuance_time_utc=issuance,
                    text=text,
                )
            )
        return reports


def _decode_signed_tenths_c(sign_digit: str, digits: str) -> float:
    val = int(digits) / 10.0
    return -val if sign_digit == "1" else val


def parse_metar_exact_temps_f(
    raw_metar: str | None,
) -> tuple[float | None, float | None, float | None]:
    """Parse exact 0.1°C ASOS METAR remarks: `(temp_f, max_6h_f, min_6h_f)`.

    US ASOS stations append exact 0.1°C groups after `RMK`:
    - `Tsnnnsnnn`: exact instant temperature / dewpoint (e.g. `T10611111` -> `-6.1°C`)
    - `1snnn`: exact 6-hour maximum temperature (captures sub-hourly 1-min peaks!)
    - `2snnn`: exact 6-hour minimum temperature (captures sub-hourly 1-min troughs!)
    """
    if not raw_metar or "RMK" not in raw_metar:
        return None, None, None
    rmk = raw_metar.split("RMK", 1)[1]

    temp_f: float | None = None
    max_6h_f: float | None = None
    min_6h_f: float | None = None
    m_t = METAR_T_GROUP_RE.search(rmk)
    if m_t:
        temp_f = c_to_f(_decode_signed_tenths_c(m_t.group(1), m_t.group(2)))
        # Per FMH-1 METAR RMK spec, 6-hour 1snnn / 2snnn temperature extremes strictly
        # follow Tsnnnsnnn as standalone whitespace-bounded tokens (never PK WND 20026/1717).
        after_t = rmk[m_t.end() :]
        m_max = METAR_6H_MAX_RE.search(after_t)
        if m_max:
            max_6h_f = c_to_f(_decode_signed_tenths_c(m_max.group(1), m_max.group(2)))
        m_min = METAR_6H_MIN_RE.search(after_t)
        if m_min:
            min_6h_f = c_to_f(_decode_signed_tenths_c(m_min.group(1), m_min.group(2)))

    return temp_f, max_6h_f, min_6h_f


def parse_metar_precip_observed(raw_metar: str | None) -> tuple[bool, bool]:
    """Return `(has_1h_measurable_rain, has_6h_measurable_rain)` from ASOS METAR remarks.

    Checks `Pxxxx` (hourly precip in hundredths of an inch, `P0001` = 0.01") and `6xxxx`
    (3/6-hour precip in `RMK`, which per FMH-1 appears before `Tsnnnsnnn`, `60001` = 0.01").
    Trace (`P0000` / `60000`) returns False, matching Kalshi's rule that Trace counts as 0.00".
    When the ASOS maintenance indicator (`$`) or snow-only remarks (`SN` without `RA`) are
    present, require at least `0.02"` (`>= 2` hundredths) so a single noisy `0.01"` tipping-bucket
    pulse (often downgraded to Trace on the official NWS CLI) cannot trigger a 99.5% lock-in.
    """
    if not raw_metar or "RMK" not in raw_metar:
        return False, False
    head, rmk = raw_metar.split("RMK", 1)
    has_maint_flag = "$" in rmk
    has_snow_only = bool(re.search(r"(?:^|\s)[+-]?SN|\bSN[BE]\d", raw_metar)) and not bool(
        re.search(r"(?:^|\s)[+-]?RA|\bRA[BE]\d", head + " " + rmk)
    )
    min_hundredths = 2 if (has_maint_flag or has_snow_only) else 1
    has_1h = False
    has_6h = False
    m1 = METAR_1H_PRECIP_RE.search(rmk)
    if m1 and int(m1.group(1)) >= min_hundredths:
        has_1h = True
    m6 = METAR_6H_PRECIP_RE.search(rmk)
    if m6 and int(m6.group(1)) >= min_hundredths:
        has_6h = True
    return has_1h, has_6h


METAR_ACTIVE_LIQUID_RAIN_RE = re.compile(
    r"(?:^|\s)(?:[+-]?(?:SH|TS|FZ)?RA|[+-]?DZ)(?:\s|$)|\bRAB\d{2}"
)
NWS_TEXT_LIQUID_RAIN_RE = re.compile(r"\b(?:rain|drizzle|showers|thunderstorm)\b", re.IGNORECASE)


_METAR_BODY_RE = re.compile(r"^[A-Z0-9]{4}\s+\d{6}Z\b")


def _normalize_nws_raw_text(raw_msg: Any, text_desc: Any) -> str | None:
    """Normalize bare NWS METAR rawMessage (`KMCO 190153Z ...`) to canonical `METAR ...` format."""
    if raw_msg is not None:
        s = str(raw_msg).strip()
        if s:
            if _METAR_BODY_RE.match(s):
                return f"METAR {s}"
            return s
    if text_desc is not None:
        s = str(text_desc).strip()
        return s or None
    return None


def parse_metar_active_liquid_rain(raw_text: str | None) -> bool:
    """Return True when a METAR or NWS station obs reports active liquid rain/drizzle.

    Captures `-RA`, `RA`, `+RA`, `SHRA`, `TSRA`, `FZRA`, `DZ`, `RABxx` remarks, or plain
    NWS text descriptions like `Light Rain`, while explicitly ignoring snow-only reports (`-SN`).
    """
    if not raw_text:
        return False
    text = str(raw_text).strip()
    if not text:
        return False
    if "METAR" in text or "SPECI" in text or "RMK" in text:
        return bool(METAR_ACTIVE_LIQUID_RAIN_RE.search(text))
    return bool(NWS_TEXT_LIQUID_RAIN_RE.search(text))


_METAR_DDHHMMZ_RE = re.compile(r"\b(\d{2})(\d{2})(\d{2})Z\b")


def _resolve_metar_obs_time_utc(
    item: dict[str, Any],
    raw_ob: str,
) -> str | None:
    """Resolve the TRUE UTC observation timestamp of an AviationWeather METAR item.

    IMPORTANT: AviationWeather's `reportTime` rounds `:51Z-:56Z` hourly METARs forward
    to `:00:00Z` of the NEXT hour (up to 9 minutes in the future!). Using `reportTime`
    both drops the freshest hourly observation under `obs_time_utc <= as_of_utc` AND
    misassigns `23:51-23:56 LST` observations across midnight onto the next LST day.

    Priority:
      1. `obsTime` (exact Unix epoch seconds of observation)
      2. Exact `DDHHMMZ` token parsed from `rawOb` anchored to `reportTime`
      3. `reportTime` fallback only if neither is present
    """
    obs_time = item.get("obsTime")
    if isinstance(obs_time, (int, float)):
        return datetime.fromtimestamp(float(obs_time), tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    if isinstance(obs_time, str) and obs_time.strip():
        try:
            return datetime.fromtimestamp(float(obs_time.strip()), tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        except ValueError:
            s = obs_time.strip().replace(".000Z", "Z")
            if not s.endswith("Z") and "+" not in s:
                s += "Z"
            return s

    rep_raw = item.get("reportTime")
    rep_dt: datetime | None = None
    if isinstance(rep_raw, (int, float)):
        rep_dt = datetime.fromtimestamp(float(rep_raw), tz=timezone.utc)
    elif isinstance(rep_raw, str) and rep_raw.strip():
        try:
            rep_dt = datetime.fromisoformat(rep_raw.strip().replace("Z", "+00:00")).astimezone(
                timezone.utc
            )
        except ValueError:
            rep_dt = None

    m = _METAR_DDHHMMZ_RE.search(raw_ob or "")
    if m is not None and rep_dt is not None:
        dd, hh, mm = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= dd <= 31 and 0 <= hh <= 23 and 0 <= mm <= 59:
            # Search candidate dates within +/- 2 days of reportTime to handle month/year rollovers
            for delta_days in (0, -1, 1, -2):
                cand_date = (rep_dt + timedelta(days=delta_days)).date()
                if cand_date.day == dd:
                    cand_dt = datetime(
                        cand_date.year,
                        cand_date.month,
                        cand_date.day,
                        hh,
                        mm,
                        0,
                        tzinfo=timezone.utc,
                    )
                    if abs((rep_dt - cand_dt).total_seconds()) <= 7200:
                        return cand_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    if rep_dt is not None:
        return rep_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(rep_raw, str) and rep_raw.strip():
        s = rep_raw.strip().replace(".000Z", "Z")
        if not s.endswith("Z") and "+" not in s:
            s += "Z"
        return s
    return None


def _finite_value(value: Any) -> float | None:
    """Bad optional fields must not discard a station's other measurements."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _observation_time(timestamp: Any, station: str, raw: str | None) -> str | None:
    try:
        dt = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return None
        dt = dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None
    if dt > datetime.now(timezone.utc):
        return None
    header = re.match(r"^(?:(?:METAR|SPECI)\s+)?([A-Z0-9]{4})\s+(\d{6}Z)\b", raw or "")
    if header and (header[1] != station or header[2] != dt.strftime("%d%H%MZ")):
        return None
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _nws_observation_rows(data: Any, station: str) -> list[dict[str, Any]]:
    """Use the same station, UTC and temperature checks for collector and trader."""
    features = data.get("features") if isinstance(data, dict) else None
    if not isinstance(features, list):
        return []
    rows = []
    for feature in features:
        props = feature.get("properties") if isinstance(feature, dict) else None
        if not isinstance(props, dict):
            continue
        source = props.get("station")
        if source and str(source).rstrip("/").rsplit("/", 1)[-1].upper() != station:
            continue
        raw = _normalize_nws_raw_text(props.get("rawMessage"), props.get("textDescription"))
        obs_time = _observation_time(props.get("timestamp"), station, raw)
        if not obs_time:
            continue

        def measurement(key: str) -> float | None:
            field = props.get(key)
            return _finite_value(field.get("value")) if isinstance(field, dict) else None

        temp = props.get("temperature")
        if isinstance(temp, dict) and temp.get("unitCode") not in (None, "wmoUnit:degC", "unit:degC"):
            continue
        tc = measurement("temperature")
        tf = c_to_f(tc)
        if tc is None:
            tf, _, _ = parse_metar_exact_temps_f(raw)
            if tf is not None:
                tc = round((tf - 32.0) * 5.0 / 9.0, 2)
        rows.append({
            "station_icao": station,
            "obs_time_utc": obs_time,
            "temp_c": tc,
            "temp_f": tf,
            "dewpoint_c": measurement("dewpoint"),
            "precip_last_hour_mm": measurement("precipitationLastHour"),
            "precip_6h_mm": measurement("precipitationLast6Hours"),
            "wind_speed_kmh": measurement("windSpeed"),
            "raw_text": raw,
        })
    return rows


def fetch_live_asos_metars(
    station_icaos: Sequence[str],
    *,
    hours: int = 24,
    timeout_seconds: float = 12.0,
    budget: ReadBudget | None = None,
) -> list[dict[str, Any]]:
    """Fetch exact 0.1°C ASOS METARs for all stations in a single fast AviationWeather.gov call.

    Returns rows compatible with `Storage.upsert_nws_observations`, plus `max_6h_f`, `min_6h_f`,
    and `has_exact_t_group` for high-precision intraday physical temperature locking.
    """
    ids = sorted({str(s).strip().upper() for s in station_icaos if str(s).strip()})
    if not ids:
        return []

    rows: list[dict[str, Any]] = []
    # AviationWeather hard-caps each response at ~400 rows and throttles rapid bursts.
    # For <=6h intraday refreshes (40 stations * ~7 obs = ~280 < 400), 1 single call covers all 40 stations!
    batch_size = 45 if int(hours) <= 6 else 18
    for idx, i in enumerate(range(0, len(ids), batch_size)):
        if idx > 0:
            time.sleep(0.35)
        batch = ids[i : i + batch_size]
        try:
            if budget:
                budget.acquire("aviationweather.gov", .65, max_wait=2)
            resp = httpx.get(
                AVIATION_WEATHER_METAR_URL,
                params={"ids": ",".join(batch), "hours": int(hours), "format": "json"},
                headers={"User-Agent": "kalshi-weather-bot/1.0 (real-world-asos)"},
                timeout=timeout_seconds,
            )
            if resp.status_code == 429 and budget:
                budget.defer("aviationweather.gov", retry_delay(resp.headers, 60))
                break
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if not isinstance(payload, list):
                continue
        except Exception as exc:
            logger.debug("AviationWeather METAR batch fetch failed: %s", exc)
            continue

        rows.extend(_metar_rows(payload, batch))
    return rows


def _metar_rows(payload, batch):
    """Normalize JSON and bulk-cache reports with the same clock and precision checks."""
    rows = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        icao = str(item.get("icaoId") or "").strip().upper()
        raw_ob = str(item.get("rawOb") or "")
        try:
            resolved = _resolve_metar_obs_time_utc(item, raw_ob)
        except (ValueError, OverflowError, OSError):
            continue
        obs_ts = _observation_time(resolved, icao, raw_ob)
        if icao not in batch or not obs_ts:
            continue

        t_exact_f, max6_f, min6_f = parse_metar_exact_temps_f(raw_ob)

        temp_c = _finite_value(item.get("temp"))
        if t_exact_f is not None:
            temp_f = t_exact_f
            temp_c_val = round((t_exact_f - 32.0) * 5.0 / 9.0, 2)
        elif temp_c is not None:
            temp_c_val = float(temp_c)
            temp_f = c_to_f(temp_c_val)
        else:
            temp_c_val = None
            temp_f = None

        if max6_f is None:
            max6_f = c_to_f(_finite_value(item.get("maxT")))
        if min6_f is None:
            min6_f = c_to_f(_finite_value(item.get("minT")))

        dew_c = _finite_value(item.get("dewp"))
        p1h_in = _finite_value(item.get("precip"))
        p1h_mm = round(p1h_in * 25.4, 3) if p1h_in is not None else None
        p6h_in = _finite_value(item.get("pcp6hr"))
        p6h_mm = round(p6h_in * 25.4, 3) if p6h_in is not None else None

        rows.append(
            {
                "station_icao": icao,
                "obs_time_utc": obs_ts,
                "temp_c": temp_c_val,
                "temp_f": temp_f,
                "dewpoint_c": dew_c,
                "precip_last_hour_mm": p1h_mm,
                "precip_6h_mm": p6h_mm,
                "wind_speed_kmh": None,
                "raw_text": raw_ob,
                "max_6h_f": max6_f,
                "min_6h_f": min6_f,
                "has_exact_t_group": t_exact_f is not None,
            }
        )
    return rows


def _parse_dsm_temp_f(token: str | None) -> float | None:
    if not token:
        return None
    tok = token.strip().upper()
    if tok == "M":
        return None
    if tok.startswith("M") and tok[1:].isdigit():
        return -float(int(tok[1:]))
    if tok.isdigit():
        return float(int(tok))
    return None


def _resolve_dsm_date(day_num: int, month_num: int, reference_date: date) -> str | None:
    best_d: date | None = None
    best_dist = 99999
    for yr in (reference_date.year - 1, reference_date.year, reference_date.year + 1):
        try:
            cand = date(yr, month_num, day_num)
        except ValueError:
            continue
        dist = abs((cand - reference_date).days)
        if dist < best_dist:
            best_dist = dist
            best_d = cand
    return best_d.isoformat() if best_d is not None else None


def parse_nws_dsm_bulletins(
    raw_text: str,
    *,
    reference_date: date | None = None,
) -> list[dict[str, Any]]:
    """Parse official NWS ASOS Daily Summary Messages (DSM) into exact integer-°F daily extremes.

    Format (NOAA ASOS User's Guide):
      `<ICAO> DS [COR] [HHMM] DD/MM <MAX><HHMM>/ <MIN><HHMM>// ...`
    When `HHMM` is omitted, the bulletin is a full-day summary (`as_of_lst_hhmm = "2400"`).
    """
    ref_d = reference_date or datetime.now(timezone.utc).date()
    dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for m in DSM_BULLETIN_RE.finditer(raw_text or ""):
        icao, obs_hhmm, dd_s, mm_s, max_tok, max_t, min_tok, min_t = m.groups()
        tdate = _resolve_dsm_date(int(dd_s), int(mm_s), ref_d)
        if tdate is None:
            continue
        max_f = _parse_dsm_temp_f(max_tok)
        min_f = _parse_dsm_temp_f(min_tok)
        if max_f is None and min_f is None:
            continue
        hhmm = obs_hhmm or "2400"
        dedup[(icao.upper(), tdate, hhmm)] = {
            "station_icao": icao.upper(),
            "target_date_lst": tdate,
            "as_of_lst_hhmm": hhmm,
            "max_temp_f": max_f,
            "max_time_lst": max_t,
            "min_temp_f": min_f,
            "min_time_lst": min_t,
            "raw_text": m.group(0),
        }
    return list(dedup.values())


def _http_get_text_with_deadline(
    url: str,
    *,
    params: Any,
    headers: dict[str, str],
    timeout_seconds: float,
    read_budget: ReadBudget | None = None,
) -> str | None:
    """GET response text with a hard wall-clock deadline so slow chunked streams never stall trading cycles."""
    budget = max(0.5, float(timeout_seconds))
    deadline = time.monotonic() + budget
    t_cfg = httpx.Timeout(
        connect=min(4.0, budget),
        read=min(5.0, budget),
        write=min(4.0, budget),
        pool=min(4.0, budget),
    )
    chunks: list[str] = []
    host = "mesonet.agron.iastate.edu"
    if read_budget:
        read_budget.acquire(host, .15, max_wait=.5, deadline=deadline)
    with httpx.Client(timeout=t_cfg) as client:
        with client.stream("GET", url, params=params, headers=headers) as resp:
            if read_budget and resp.status_code in (429, 503):
                read_budget.defer(host, retry_delay(resp.headers, 60))
            if resp.status_code != 200:
                return None
            for chunk in resp.iter_text():
                chunks.append(chunk)
                if time.monotonic() > deadline:
                    return None
    return "".join(chunks)


def fetch_live_nws_dsm_reports(
    station_icaos: Sequence[str],
    *,
    now_utc: datetime | None = None,
    timeout_seconds: float = 10.0,
    budget: ReadBudget | None = None,
) -> list[dict[str, Any]]:
    """Batch-fetch today's official NWS ASOS Daily Summary Messages (DSM) via IEM AFOS (<0.5s)."""
    now = now_utc or datetime.now(timezone.utc)
    pils = sorted({f"DSM{ic.strip().upper()[1:]}" for ic in station_icaos if len(ic.strip()) == 4 and ic.strip().upper().startswith("K")})
    if not pils:
        return []
    sdate_iso = (now - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%MZ")
    params: list[tuple[str, str]] = [("pil", p) for p in pils]
    params.extend([("sdate", sdate_iso), ("limit", "500")])
    try:
        text = _http_get_text_with_deadline(
            IEM_AFOS_RETRIEVE_URL,
            params=params,
            headers={"User-Agent": "kalshi-weather-bot/1.0 (real-world-asos-dsm)"},
            timeout_seconds=timeout_seconds,
            read_budget=budget,
        )
        if not text:
            return []
        return parse_nws_dsm_bulletins(text, reference_date=now.date())
    except Exception as exc:
        logger.debug("Live NWS DSM batch fetch failed: %s", exc)
        return []


_CLI_MONTHS: dict[str, int] = {
    "JANUARY": 1, "FEBRUARY": 2, "MARCH": 3, "APRIL": 4,
    "MAY": 5, "JUNE": 6, "JULY": 7, "AUGUST": 8,
    "SEPTEMBER": 9, "OCTOBER": 10, "NOVEMBER": 11, "DECEMBER": 12,
}
_CLI_PIL_RE = re.compile(r"(?m)^\s*CLI([A-Z0-9]{3})\s*$")
_CLI_SUMMARY_DATE_RE = re.compile(
    r"CLIMATE\s+SUMMARY\s+FOR\s+([A-Z]+)\s+(\d{1,2})\s*,?\s*(\d{4})",
    re.IGNORECASE,
)
_CLI_VALID_AS_OF_RE = re.compile(
    r"VALID\s+(?:TODAY\s+)?AS\s+OF\s+(\d{1,2}):?(\d{2})\s*(AM|PM)",
    re.IGNORECASE,
)
_CLI_MAX_RE = re.compile(
    r"(?m)^\s*MAXIMUM\s+(-?\d+)R?\b(?:\s+(\d{1,2}:?\d{2}\s*(?:AM|PM)))?",
    re.IGNORECASE,
)
_CLI_MIN_RE = re.compile(
    r"(?m)^\s*MINIMUM\s+(-?\d+)R?\b(?:\s+(\d{1,2}:?\d{2}\s*(?:AM|PM)))?",
    re.IGNORECASE,
)


def final_cli_values(
    *, station: str, code: str, day: str, issued: str, raw: str,
) -> tuple[int | None, int | None, float | None] | None:
    """Reparse archived US daily reports for settlement comparison only.

    A preliminary bulletin may be issued after midnight UTC. Require both
    the observation-day label and the matching station and date inside it.
    """
    if (station != "K" + code or _CLI_PIL_RE.findall(raw) != [code]
            or len(CLI_DATE_RE.findall(raw)) != 1
            or re.search(r"VALID\s+(?:TODAY\s+)?AS\s+OF", raw, re.I)):
        return None
    section = CLI_TEMPERATURE_RE.search(raw)
    if not section or not re.match(r"\s*YESTERDAY\b", section.group(1), re.I):
        return None
    report = parse_cli_text(cli_code=code, product_id="", issuance_time_utc=issued, text=raw)
    try:
        ts = datetime.fromisoformat(issued)
    except (ValueError, TypeError):
        return None
    if (report.report_date is None or report.report_date.isoformat() != day or ts.tzinfo is None
            or ts.astimezone(timezone.utc).date() <= report.report_date):
        return None
    rain = CLI_PRECIP_SECTION_RE.search(raw)
    row = CLI_PRECIP_YESTERDAY_RE.search(rain.group(1)) if rain else None
    amount = report.precip_in if row and row.group(1).upper() == "YESTERDAY" else None
    return report.max_temp_f, report.min_temp_f, amount


def _to_hhmm_24(hour_12: int, minute: int, ampm: str) -> str:
    h = hour_12 % 12
    if ampm.upper() == "PM":
        h += 12
    return f"{h:02d}{minute:02d}"


def parse_nws_cli_bulletins(
    raw_text: str,
    *,
    pil_to_icao: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Parse official NWS Daily Climate Report (CLI) bulletins (Kalshi's settlement source).

    Handles both preliminary intraday bulletins (`VALID AS OF 0700 AM / 0400 PM LOCAL TIME`)
    and full-day final bulletins (`YESTERDAY` -> `as_of_lst_hhmm = "2400"`), negative values,
    record suffixes (`82R`), and missing (`MM`) tokens while strictly scoping parsing to the
    `TEMPERATURE (F)` section so `NORMALS FOR TOMORROW` are never matched.
    """
    dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    chunks = re.split(r"\x03|\$\$", raw_text or "")
    for chunk in chunks:
        if "TEMPERATURE" not in chunk.upper() or "SUMMARY FOR" not in chunk.upper():
            continue
        m_pil = _CLI_PIL_RE.search(chunk)
        if not m_pil:
            continue
        code = m_pil.group(1).upper()
        pil = f"CLI{code}"
        icao = (pil_to_icao or {}).get(pil, f"K{code}")

        m_date = _CLI_SUMMARY_DATE_RE.search(chunk)
        if not m_date:
            continue
        mon = _CLI_MONTHS.get(m_date.group(1).upper())
        if mon is None:
            continue
        try:
            tdate = date(int(m_date.group(3)), mon, int(m_date.group(2))).isoformat()
        except ValueError:
            continue

        # Isolate TEMPERATURE (F) section strictly before PRECIPITATION / SNOWFALL / NORMALS
        upper = chunk.upper()
        t_idx = upper.find("TEMPERATURE (F)")
        if t_idx < 0:
            continue
        section = chunk[t_idx:]
        for stop_kw in ("PRECIPITATION", "SNOWFALL", "DEGREE DAYS", "WIND", "NORMALS FOR TOMORROW"):
            s_idx = section.upper().find(stop_kw)
            if s_idx > 0:
                section = section[:s_idx]

        m_max = _CLI_MAX_RE.search(section)
        m_min = _CLI_MIN_RE.search(section)
        max_f = float(int(m_max.group(1))) if m_max else None
        min_f = float(int(m_min.group(1))) if m_min else None
        if max_f is None and min_f is None:
            continue

        m_valid = _CLI_VALID_AS_OF_RE.search(chunk)
        if m_valid:
            hhmm = _to_hhmm_24(int(m_valid.group(1)), int(m_valid.group(2)), m_valid.group(3))
        elif "YESTERDAY" in section.upper():
            hhmm = "2400"
        else:
            # Preliminary TODAY bulletin without explicit VALID AS OF; skip rather than guess cutoff
            continue

        dedup[(icao.upper(), tdate, hhmm)] = {
            "station_icao": icao.upper(),
            "target_date_lst": tdate,
            "as_of_lst_hhmm": hhmm,
            "max_temp_f": max_f,
            "max_time_lst": m_max.group(2).strip() if (m_max and m_max.group(2)) else None,
            "min_temp_f": min_f,
            "min_time_lst": m_min.group(2).strip() if (m_min and m_min.group(2)) else None,
            "raw_text": f"CLI:{pil}:{tdate}:{hhmm}",
        }
    return list(dedup.values())


def fetch_live_nws_cli_reports(
    station_icaos: Sequence[str],
    *,
    now_utc: datetime | None = None,
    timeout_seconds: float = 10.0,
    budget: ReadBudget | None = None,
) -> list[dict[str, Any]]:
    """Batch-fetch official NWS CLI bulletins (preliminary + final) for all stations via IEM AFOS."""
    now = now_utc or datetime.now(timezone.utc)
    pil_to_icao: dict[str, str] = {}
    for ic in station_icaos:
        s = ic.strip().upper()
        if len(s) == 4 and s.startswith("K"):
            pil_to_icao[f"CLI{s[1:]}"] = s
    if not pil_to_icao:
        return []
    sdate_iso = (now - timedelta(hours=36)).strftime("%Y-%m-%dT%H:%MZ")
    params: list[tuple[str, str]] = [("pil", p) for p in sorted(pil_to_icao)]
    params.extend([("sdate", sdate_iso), ("limit", "200")])
    try:
        text = _http_get_text_with_deadline(
            IEM_AFOS_RETRIEVE_URL,
            params=params,
            headers={"User-Agent": "kalshi-weather-bot/1.0 (real-world-asos-cli)"},
            timeout_seconds=timeout_seconds,
            read_budget=budget,
        )
        if not text:
            return []
        return parse_nws_cli_bulletins(text, pil_to_icao=pil_to_icao)
    except Exception as exc:
        logger.debug("Live NWS CLI batch fetch failed: %s", exc)
        return []


def fetch_live_nws_5min_observations(
    icao_stations: list[str],
    *,
    limit: int = 6,
    timeout_seconds: float = 4.0,
    max_workers: int = 10,
    max_retries: int = 1,
    user_agent: str = "kalshi-weather-bot/1.0 (real-world-asos-5min)",
    failures_out: dict[str, str] | None = None,
    budget: ReadBudget | None = None,
) -> list[dict[str, Any]]:
    """Poll stations concurrently and retain valid rows even during partial outages.

    Retry missing temperatures within the same budget as transport failures.
    Report lag separately from transport coverage. An hourly METAR may still
    be fresher than the latest five-minute NWS response for the same station.
    """
    from concurrent.futures import ThreadPoolExecutor

    clean = sorted({s.strip().upper() for s in icao_stations if s and s.strip().upper().startswith("K")})
    if not clean:
        return []

    attempts_max = max(1, int(max_retries) + 1)

    def _fetch_one(client: httpx.Client, icao: str) -> tuple[str, list[dict[str, Any]], str | None]:
        last_err: str | None = None
        query_limit = limit
        rows: list[dict[str, Any]] = []
        for attempt in range(1, attempts_max + 1):
            try:
                if budget:
                    budget.acquire("api.weather.gov", .075, max_wait=6)
                resp = client.get(
                    f"{NWS_BASE_URL}/stations/{icao}/observations",
                    params=nws_observations_query_params(limit=query_limit, lookback_hours=3.0),
                )
                if resp.status_code == 200:
                    batch = _nws_observation_rows(resp.json(), icao)
                    # Do not combine fields from different revisions of a report.
                    stamps = {row["obs_time_utc"] for row in batch}
                    rows = batch + [row for row in rows if row["obs_time_utc"] not in stamps]
                    if any(row["temp_f"] is not None for row in rows):
                        return icao, rows, None
                    # A longer window can reach past a run of null fields.
                    query_limit = max(limit, 12)
                    last_err = "no usable temperature observations"
                else:
                    last_err = f"HTTP {resp.status_code}"
                    if resp.status_code == 429 and budget:
                        budget.defer("api.weather.gov", retry_delay(resp.headers, 60))
                        break
                    if resp.status_code not in (429, 500, 502, 503, 504):
                        break
            except TimeoutError:
                last_err = "read budget deferred"
                break
            except Exception as exc:
                last_err = type(exc).__name__
            if attempt < attempts_max:
                time.sleep(0.4 * attempt)
        return icao, rows, last_err or "empty response"

    results: list[dict[str, Any]] = []
    failed: dict[str, str] = {}
    try:
        with httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            headers={
                "User-Agent": user_agent,
                "Accept": "application/geo+json",
                "Cache-Control": "no-cache",
            },
        ) as client:
            with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), len(clean)))) as pool:
                for icao, batch, err in pool.map(lambda s: _fetch_one(client, s), clean):
                    results.extend(batch)
                    if err is not None:
                        failed[icao] = err
    except Exception as exc:
        logger.warning("Live NWS 5-min ASOS batch fetch failed: %s", exc)
        for icao in clean:
            failed.setdefault(icao, f"{type(exc).__name__}: {exc}")
    latest: dict[str, str] = {}
    for row in results:
        station = row["station_icao"]
        if row["temp_f"] is not None:
            latest[station] = max(latest.get(station, ""), row["obs_time_utc"])
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    lagging = sorted(station for station, stamp in latest.items() if stamp < cutoff)
    if lagging:
        logger.warning(
            "NWS temperatures older than 30m at %d/%d responding stations: %s. "
            "Check combined METAR and station freshness before entry.",
            len(lagging), len(latest), ", ".join(lagging),
        )
    if failures_out is not None and failed:
        failures_out.update(failed)
    if failed:
        sample = ", ".join(f"{k}({v})" for k, v in sorted(failed.items())[:5])
        logger.warning(
            "Live NWS 5-min ASOS partial/failed coverage: %d/%d stations failed [%s%s]",
            len(failed),
            len(clean),
            sample,
            ", ..." if len(failed) > 5 else "",
        )
    return results

