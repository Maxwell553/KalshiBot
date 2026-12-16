"""Unit tests for explicit Kalshi rules -> station mapping and LST/DST day bounds."""

from __future__ import annotations

from datetime import date, datetime, timezone

from kalshi_weather.stations import (
    build_target_key,
    lst_day_utc_bounds,
    make_station_mapping,
    parse_station_from_rules,
)


def test_parse_nyc_central_park_flagged_non_obvious() -> None:
    rules = (
        "If the maximum temperature recorded at New York City (CLINYC) for Dec 9, 2026, "
        "is greater than 55° fahrenheit according to The Weather Company, then the market resolves to Yes."
    )
    parsed = parse_station_from_rules(
        rules_primary=rules,
        settlement_sources=[{"name": "The Weather Company", "url": "https://weather.com/kalshi"}],
    )
    assert parsed is not None
    assert parsed.cli_code == "NYC"
    assert parsed.icao_station == "KNYC"
    assert parsed.settlement_source == "The Weather Company"

    mapping = make_station_mapping(
        target_key="KXHIGHNY",
        series_ticker="KXHIGHNY",
        parsed=parsed,
    )
    assert mapping.is_non_obvious_station is True
    assert "Central Park" in (mapping.non_obvious_reason or "")


def test_chicago_temp_vs_rain_uses_different_airports() -> None:
    temp_rules = (
        "If the maximum temperature recorded at Chicago (CLIMDW) for Dec 9, 2026, "
        "is greater than 52° fahrenheit according to The Weather Company, then the market resolves to Yes."
    )
    rain_rules = (
        "If the total precipitation at CLIORD in Chicago in Dec 8, 2026 is strictly "
        "greater than 0 inches, then the market resolves to Yes."
    )
    p_temp = parse_station_from_rules(rules_primary=temp_rules)
    p_rain = parse_station_from_rules(rules_primary=rain_rules, fallback_city_label="Chicago")

    assert p_temp is not None and p_rain is not None
    assert p_temp.icao_station == "KMDW"
    assert p_rain.icao_station == "KORD"
    assert p_temp.icao_station != p_rain.icao_station

    rain_key = build_target_key("KXRAIN", {"ticker": "KXRAIN-26DEC08-CHI", "yes_sub_title": "Chicago"})
    temp_key = build_target_key("KXHIGHCHI", {"ticker": "KXHIGHCHI-26DEC08-T50"})
    assert rain_key == "KXRAIN:CHI"
    assert temp_key == "KXHIGHCHI"


def test_west_palm_beach_clidjt_and_houston_hobby() -> None:
    wpb = parse_station_from_rules(
        rules_primary=(
            "If the total precipitation at CLIDJT in West Palm Beach in Dec 8, 2026 "
            "is strictly greater than 0 inches, then the market resolves to Yes."
        ),
        fallback_city_label="West Palm Beach",
    )
    assert wpb is not None
    assert wpb.cli_code == "DJT"
    assert wpb.icao_station == "KDJT"
    m_wpb = make_station_mapping(target_key="KXRAIN:WPB", series_ticker="KXRAIN", parsed=wpb)
    assert m_wpb.is_non_obvious_station is True

    hou = parse_station_from_rules(
        rules_primary=(
            "If the maximum temperature recorded at Houston (CLIHOU) for Dec 9, 2026, "
            "is greater than 64° fahrenheit according to The Weather Company, then the market resolves to Yes."
        )
    )
    assert hou is not None
    assert hou.icao_station == "KHOU"
    m_hou = make_station_mapping(target_key="KXHIGHTHOU", series_ticker="KXHIGHTHOU", parsed=hou)
    assert m_hou.is_non_obvious_station is True
    assert "Hobby" in (m_hou.non_obvious_reason or "")


def test_parse_international_icao_without_cli() -> None:
    paris = parse_station_from_rules(
        rules_primary=(
            "If total precipitation at Paris Charles de Gaulle Airport (LFPG) for "
            "The Weather Company reporting day dated September 3, 2027 is strictly greater than 0 millimeters."
        )
    )
    assert paris is not None
    assert paris.cli_code is None
    assert paris.icao_station == "LFPG"


def test_parse_returns_none_when_station_missing() -> None:
    assert parse_station_from_rules(rules_primary="Will it rain tomorrow in Gotham City?") is None


def test_lst_day_utc_bounds_preserves_standard_time_during_dst() -> None:
    # America/New_York standard offset is UTC-5 year-round (EST)
    # Winter date (EST): 00:00 EST -> 05:00Z
    w_start, w_end = lst_day_utc_bounds(date(2026, 12, 8), "America/New_York")
    assert w_start == datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)
    assert w_end == datetime(2026, 12, 9, 5, 0, tzinfo=timezone.utc)

    # Summer date (EDT = UTC-4, but NWS CLI stays on EST = UTC-5, so 01:00 EDT -> 05:00Z!)
    s_start, s_end = lst_day_utc_bounds(date(2026, 7, 8), "America/New_York")
    assert s_start == datetime(2026, 7, 8, 5, 0, tzinfo=timezone.utc)
    assert s_end == datetime(2026, 7, 9, 5, 0, tzinfo=timezone.utc)

    # America/Chicago standard offset is UTC-6 year-round (CST)
    c_start, c_end = lst_day_utc_bounds(date(2026, 7, 8), "America/Chicago")
    assert c_start == datetime(2026, 7, 8, 6, 0, tzinfo=timezone.utc)
    assert c_end == datetime(2026, 7, 9, 6, 0, tzinfo=timezone.utc)
