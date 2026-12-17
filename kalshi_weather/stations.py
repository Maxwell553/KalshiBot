"""Explicit Kalshi market-rules -> weather station mapping and LST/DST utilities.

IMPORTANT:
- Never infer a settlement station from a city name alone. Always parse the market's
  `rules_primary` / `rules_secondary` text for the explicit CLI product code (e.g.,
  `CLINYC`, `CLIMDW`, `CLIHOU`, `CLIDJT`) or parenthetical ICAO code (e.g., `(KNYC)`).
- Several major cities settle on non-obvious stations, and Chicago even uses DIFFERENT
  airports for daily temperature (`CLIMDW` / Midway) vs. daily rain (`CLIORD` / O'Hare).
- NWS Daily Climate Reports (CLI) define the daily window as 00:00-23:59 Local Standard
  Time (LST) year-round; during Daylight Saving Time that shifts to 01:00-01:00 local
  daylight time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

# KXHIGHCHI is a US Fahrenheit market. Only the C + four-letter
# international station family denotes the observed Celsius series.
_CELSIUS_SERIES = re.compile(r"KX(?:HIGH|LOW)C[A-Z]{4}")
_CELSIUS_UNIT = re.compile(r"(?:°\s*C\b|\bcelsius\b|\bdegrees?\s+C\b)", re.I)


def is_celsius_contract(ticker: str, terms: dict[str, Any] | None = None) -> bool:
    """Exclude Celsius rules from Fahrenheit forecasts and integer-degree brackets."""
    series = ticker.split("-", 1)[0].upper()
    if _CELSIUS_SERIES.fullmatch(series):
        return True
    return bool(terms and any(
        _CELSIUS_UNIT.search(str(terms.get(k) or ""))
        for k in ("title", "yes_sub_title", "rules_primary", "rules_secondary")
    ))


CLI_CODE_RE = re.compile(r"\bCLI([A-Z0-9]{3,4})\b")
ICAO_PAREN_RE = re.compile(r"\(([A-Z]{4})\)")
AT_LOCATION_RE = re.compile(
    r"(?:recorded at|precipitation at)\s+([^(\n]+?)\s*(?:\(|in\s+)",
    re.IGNORECASE,
)

# Verified non-obvious station discrepancies where the settlement station differs from
# the most obvious major airport or downtown point, OR differs across series for the same city.
NON_OBVIOUS_STATION_FLAGS: dict[str, str] = {
    "KNYC": (
        "Settles on Central Park (CLINYC / KNYC), NOT JFK (KJFK), LaGuardia (KLGA), "
        "or Newark (KEWR). Urban park microclimate differs substantially from coastal airports."
    ),
    "KMDW": (
        "Chicago HIGH/LOW temperature settles on Chicago Midway Airport (CLIMDW / KMDW), "
        "NOT O'Hare (KORD) — whereas Chicago daily rain (KXRAIN-*-CHI) settles on O'Hare (CLIORD / KORD)!"
    ),
    "KORD": (
        "Chicago daily rain (KXRAIN-*-CHI) settles on O'Hare (CLIORD / KORD), whereas "
        "Chicago daily HIGH/LOW temperature settles on Midway (CLIMDW / KMDW)."
    ),
    "KHOU": (
        "Settles on Houston Hobby Airport (CLIHOU / KHOU), NOT George Bush Intercontinental "
        "(KIAH, Houston's larger primary hub)."
    ),
    "KDCA": (
        "Settles on Reagan National Airport (CLIDCA / KDCA), NOT Dulles (KIAD) or BWI (KBWI)."
    ),
    "KDFW": (
        "Settles on Dallas/Fort Worth International Airport (CLIDFW / KDFW), NOT Dallas Love Field (KDAL)."
    ),
    "KDJT": (
        "West Palm Beach settles on CLIDJT / KDJT (Palm Beach airport, re-coded from KPBI to KDJT in 2026)."
    ),
    "KLAX": (
        "Settles on LAX coastal airport (CLILAX / KLAX), which has a strong marine-layer cooling "
        "bias compared to Downtown LA (KCQT) or inland valleys."
    ),
    "KSFO": (
        "Settles on SFO airport (CLISFO / KSFO) south of the city on the bay, NOT Downtown San Francisco."
    ),
    "KDEN": (
        "Settles on Denver International Airport (CLIDEN / KDEN), ~25 miles northeast on the plains, "
        "NOT downtown Denver."
    ),
    "KSGF": (
        "Settles on Springfield-Branson National Airport, MO (CLISGF / KSGF) — NOT Springfield, IL or MA."
    ),
}

LST_DST_NOTE = (
    "NWS Daily Climate Reports (CLI) measure midnight-to-midnight Local Standard Time (LST), "
    "corresponding to 01:00-01:00 local clock time during Daylight Saving Time. Kalshi daily "
    "temperature/rain markets list The Weather Company (weather.com/kalshi) as primary source "
    "referencing the same CLI station codes (e.g. CLINYC, CLIMDW)."
)


@dataclass(frozen=True)
class ParsedStationRef:
    """Station identifier extracted directly from a Kalshi market's rules text."""

    cli_code: str | None  # e.g. "NYC", "MDW", "DJT" (without "CLI" prefix)
    icao_station: str  # e.g. "KNYC", "KMDW", "KDJT", "LFPG"
    city_label: str
    settlement_source: str
    rules_excerpt: str


@dataclass(frozen=True)
class StationMapping:
    """Explicit mapping from a Kalshi weather series/city target to a verified station."""

    target_key: str  # e.g. "KXHIGHNY" or "KXRAIN:CHI"
    series_ticker: str
    city_name: str
    cli_code: str | None
    icao_station: str
    station_name: str | None
    latitude: float | None
    longitude: float | None
    timezone: str | None
    settlement_source: str
    rules_excerpt: str
    is_non_obvious_station: bool
    non_obvious_reason: str | None
    dst_lst_note: str


def parse_station_from_rules(
    *,
    rules_primary: str,
    rules_secondary: str = "",
    settlement_sources: list[dict[str, Any]] | None = None,
    fallback_city_label: str = "",
) -> ParsedStationRef | None:
    """Extract the exact CLI product code and ICAO station from Kalshi rules text.

    Returns `None` if no explicit CLI or ICAO station identifier is present in the rules.
    """
    primary = (rules_primary or "").strip()
    secondary = (rules_secondary or "").strip()
    combined = f"{primary}\n{secondary}"

    source_names = [
        str(src.get("name", "")).strip()
        for src in (settlement_sources or [])
        if src.get("name")
    ]
    settlement_source = ", ".join(source_names) if source_names else "Unknown"

    cli_match = CLI_CODE_RE.search(primary) or CLI_CODE_RE.search(combined)
    icao_match = ICAO_PAREN_RE.search(primary) or ICAO_PAREN_RE.search(combined)

    cli_code: str | None = None
    icao_station: str | None = None

    if cli_match:
        cli_code = cli_match.group(1)
        # Check if an explicit 4-letter ICAO is also present (e.g. "(KNYC)")
        if icao_match and not icao_match.group(1).startswith("CLI"):
            icao_station = icao_match.group(1)
        elif len(cli_code) == 3:
            # Standard CONUS NWS CLI 3-letter code -> K + code (verified live for all 40 codes)
            icao_station = f"K{cli_code}"
        else:
            icao_station = cli_code
    elif icao_match:
        icao_station = icao_match.group(1)
        if icao_station.startswith("K") and len(icao_station) == 4:
            cli_code = icao_station[1:]

    if not icao_station:
        return None

    city_label = fallback_city_label.strip()
    if not city_label:
        m_loc = AT_LOCATION_RE.search(primary)
        if m_loc:
            city_label = m_loc.group(1).strip()

    return ParsedStationRef(
        cli_code=cli_code,
        icao_station=icao_station,
        city_label=city_label or icao_station,
        settlement_source=settlement_source,
        rules_excerpt=primary[:300],
    )


def build_target_key(series_ticker: str, market: dict[str, Any]) -> str:
    """Construct a unique target key for a series or multi-city market (e.g. KXRAIN).

    For single-city series (`KXHIGHNY`, `KXLOWTCHI`, etc.), returns `series_ticker`.
    For multi-city series (`KXRAIN`), returns `f"{series_ticker}:{city_suffix}"`.
    """
    if series_ticker == "KXRAIN":
        ticker = str(market.get("ticker", ""))
        parts = ticker.split("-")
        suffix = parts[-1] if len(parts) >= 3 else str(market.get("yes_sub_title", ""))
        return f"{series_ticker}:{suffix}"
    return series_ticker


def make_station_mapping(
    *,
    target_key: str,
    series_ticker: str,
    parsed: ParsedStationRef,
    station_meta: dict[str, Any] | None = None,
) -> StationMapping:
    """Combine a rules-extracted station reference with verified NWS station metadata."""
    icao = parsed.icao_station
    non_obvious_reason = NON_OBVIOUS_STATION_FLAGS.get(icao)
    return StationMapping(
        target_key=target_key,
        series_ticker=series_ticker,
        city_name=parsed.city_label,
        cli_code=parsed.cli_code,
        icao_station=icao,
        station_name=station_meta.get("name") if station_meta else None,
        latitude=station_meta.get("latitude") if station_meta else None,
        longitude=station_meta.get("longitude") if station_meta else None,
        timezone=station_meta.get("timezone") if station_meta else None,
        settlement_source=parsed.settlement_source,
        rules_excerpt=parsed.rules_excerpt,
        is_non_obvious_station=non_obvious_reason is not None,
        non_obvious_reason=non_obvious_reason,
        dst_lst_note=LST_DST_NOTE,
    )


def standard_utc_offset(tz_name: str) -> timedelta:
    """Return the standard-time (non-DST) UTC offset for an IANA timezone.

    For Northern Hemisphere US stations, January 1 is always in Local Standard Time.
    """
    tz = ZoneInfo(tz_name)
    jan1 = datetime(2026, 1, 1, 12, 0, tzinfo=tz)
    offset = jan1.utcoffset()
    if offset is None:
        return timedelta(0)
    return offset


def lst_day_utc_bounds(target_date: date, tz_name: str) -> tuple[datetime, datetime]:
    """Return `[start_utc, end_utc)` for `target_date` in Local Standard Time (LST).

    Example: for `America/New_York` (EST = UTC-5):
    - Winter (2026-12-08): 2026-12-08T05:00:00Z to 2026-12-09T05:00:00Z (00:00-24:00 EST)
    - Summer (2026-07-08): 2026-07-08T05:00:00Z to 2026-07-09T05:00:00Z (01:00-01:00 EDT!)
    """
    std_offset = standard_utc_offset(tz_name)
    start_utc = datetime(
        target_date.year, target_date.month, target_date.day, tzinfo=timezone.utc
    ) - std_offset
    end_utc = start_utc + timedelta(days=1)
    return start_utc, end_utc
