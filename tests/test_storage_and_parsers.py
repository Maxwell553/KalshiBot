"""Unit tests for orderbook parsing, NWS CLI parsing, Open-Meteo LST aggregation, and SQLite idempotency."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from kalshi_weather.kalshi_public import parse_orderbook_response
from kalshi_weather.storage import WeatherStorage
from kalshi_weather.weather_nws import parse_cli_text
from kalshi_weather.weather_open_meteo import aggregate_hourly_members_to_lst_days


def test_parse_orderbook_fp_levels() -> None:
    payload = {
        "orderbook_fp": {
            "yes_dollars": [["0.0100", "100.00"], ["0.4200", "250.00"]],
            "no_dollars": [["0.5000", "40.00"], ["0.5500", "300.00"]],
        }
    }
    ob = parse_orderbook_response(payload)
    # Best YES bid is last element of yes_dollars
    assert ob.best_yes_bid == 0.42
    assert ob.best_yes_bid_size == 250.0
    # Best YES ask is 1.00 - last element of no_dollars (1.00 - 0.55 = 0.45)
    assert ob.best_yes_ask == 0.45
    assert ob.best_yes_ask_size == 300.0
    assert ob.spread_dollars == 0.03
    assert ob.yes_bid_depth_5 == 350.0
    assert ob.yes_ask_depth_5 == 340.0


def test_parse_empty_orderbook() -> None:
    ob = parse_orderbook_response({"orderbook_fp": {"yes_dollars": [], "no_dollars": []}})
    assert ob.best_yes_bid is None
    assert ob.best_yes_ask is None
    assert ob.spread_dollars is None
    assert ob.yes_bid_depth_5 == 0.0
    assert ob.yes_ask_depth_5 == 0.0


def test_parse_cli_report_normal_and_trace_and_negative() -> None:
    normal_text = """
CLIMATE REPORT
...THE CENTRAL PARK NY CLIMATE SUMMARY FOR DECEMBER 7 2026...

TEMPERATURE (F)
 YESTERDAY
  MAXIMUM         67   1100 AM  75    1998  47     20       43
  MINIMUM         41   1107 PM  10    1926  36      5       34

PRECIPITATION (IN)
  YESTERDAY        0.65          1.98 1908   0.15   0.50     0.00
  MONTH TO DATE    1.39
"""
    r = parse_cli_text(
        cli_code="NYC",
        product_id="p1",
        issuance_time_utc="2026-12-08T06:20:00Z",
        text=normal_text,
    )
    assert r.report_date == date(2026, 12, 7)
    assert r.max_temp_f == 67
    assert r.min_temp_f == 41
    assert r.precip_in == 0.65
    assert r.precip_is_trace is False

    trace_neg_text = """
...THE TWIN CITIES MN CLIMATE SUMMARY FOR JANUARY 15 2026...

TEMPERATURE (F)
 YESTERDAY
  MAXIMUM         -2   200 PM
  MINIMUM        -18   700 AM

PRECIPITATION (IN)
  YESTERDAY          T
"""
    r2 = parse_cli_text(
        cli_code="MSP",
        product_id="p2",
        issuance_time_utc="2026-01-16T07:00:00Z",
        text=trace_neg_text,
    )
    assert r2.report_date == date(2026, 1, 15)
    assert r2.max_temp_f == -2
    assert r2.min_temp_f == -18
    assert r2.precip_in == 0.0
    assert r2.precip_is_trace is True


def test_open_meteo_lst_daily_aggregation() -> None:
    # Build 48 UTC hours starting 2026-12-08T05:00 (exactly 00:00 EST on Dec 8)
    start = datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)
    times = [(start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(48)]
    # Day 1 (hours 0..23): control temps 40..63, member01 temps 42..65
    # Day 2 (hours 24..47): control temps 30..53, member01 temps 31..54
    ctrl_t = [40.0 + h for h in range(24)] + [30.0 + h for h in range(24)]
    m01_t = [42.0 + h for h in range(24)] + [31.0 + h for h in range(24)]
    ctrl_p = [0.01] * 24 + [0.0] * 24
    m01_p = [0.0] * 24 + [0.05] * 24

    hourly = {
        "time": times,
        "temperature_2m": ctrl_t,
        "temperature_2m_member01": m01_t,
        "precipitation": ctrl_p,
        "precipitation_member01": m01_p,
    }
    count, summaries = aggregate_hourly_members_to_lst_days(
        station_icao="KNYC",
        model_id="ncep_gefs025",
        init_time_utc="2026-12-08T00:00:00Z",
        tz_name="America/New_York",
        hourly=hourly,
    )
    assert count == 2
    assert len(summaries) == 4  # 2 days x 2 members

    by_key = {(s.target_date_lst, s.member_index): s for s in summaries}
    assert by_key[("2026-12-08", 0)].min_temp_f == 40.0
    assert by_key[("2026-12-08", 0)].max_temp_f == 63.0
    assert by_key[("2026-12-08", 0)].precip_in == 0.24
    assert by_key[("2026-12-09", 1)].max_temp_f == 54.0
    assert by_key[("2026-12-09", 1)].precip_in == 1.2


def test_storage_idempotency_across_restarts() -> None:
    with WeatherStorage(":memory:") as db:
        snap = {
            "snapshot_ts": "2026-12-08T15:00:00Z",
            "market_ticker": "KXHIGHNY-26DEC08-T52",
            "series_ticker": "KXHIGHNY",
            "event_ticker": "KXHIGHNY-26DEC08",
            "status": "active",
            "yes_bid_dollars": 0.45,
            "yes_bid_size_fp": 100.0,
            "yes_ask_dollars": 0.48,
            "yes_ask_size_fp": 120.0,
            "no_bid_dollars": 0.52,
            "no_ask_dollars": 0.55,
            "spread_dollars": 0.03,
            "last_price_dollars": 0.46,
            "volume_fp": 500.0,
            "volume_24h_fp": 500.0,
            "open_interest_fp": 200.0,
            "close_time": "2026-12-09T06:00:00Z",
            "ob_best_yes_bid": 0.45,
            "ob_best_yes_bid_size": 100.0,
            "ob_best_yes_ask": 0.48,
            "ob_best_yes_ask_size": 120.0,
            "ob_bid_depth_5": 300.0,
            "ob_ask_depth_5": 350.0,
            "orderbook_json": "{}",
        }
        assert db.insert_market_snapshots([snap]) == 1
        # Duplicate insert ignored cleanly
        assert db.insert_market_snapshots([snap]) == 0

        # Duplicate Open-Meteo run ignored cleanly
        assert db.has_open_meteo_run(
            station_icao="KNYC",
            model_id="ncep_gefs025",
            init_time_utc="2026-12-08T00:00:00Z",
        ) is False
        n1 = db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="ncep_gefs025",
            init_time_utc="2026-12-08T00:00:00Z",
            availability_time_utc="2026-12-08T05:30:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=31,
            forecast_days=4,
            hourly_payload={"time": []},
            daily_summaries=[],
        )
        n2 = db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="ncep_gefs025",
            init_time_utc="2026-12-08T00:00:00Z",
            availability_time_utc="2026-12-08T05:30:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=31,
            forecast_days=4,
            hourly_payload={"time": []},
            daily_summaries=[],
        )
        assert n1 == 1
        assert n2 == 0
        assert db.has_open_meteo_run(
            station_icao="KNYC",
            model_id="ncep_gefs025",
            init_time_utc="2026-12-08T00:00:00Z",
        ) is True


def test_parse_metar_exact_temps_ignores_pk_wnd() -> None:
    """PK WND 20026/1618 or 10028/1430 must NEVER be misparsed as 6-hour 2snnn/1snnn temps."""
    from kalshi_weather.weather_nws import parse_metar_exact_temps_f

    # Real KSEA METAR where PK WND 20026/1618 previously false-matched as +2.6°C (36.68°F) min_6h!
    m1 = "KSEA 141653Z 19015G26KT 10SM FEW017 09/08 A3022 RMK AO2 PK WND 20026/1618 SLP240 T00940078 $"
    t1, mx1, mn1 = parse_metar_exact_temps_f(m1)
    assert t1 is not None and abs(t1 - 48.92) < 0.02
    assert mx1 is None
    assert mn1 is None

    # Real KSEA synoptic METAR with BOTH PK WND 20026/1717 AND true 10100 / 20089 after T01000072
    m2 = "KSEA 141753Z 19011KT 10SM -RA 10/07 A3022 RMK AO2 PK WND 20026/1717 SLP242 T01000072 10100 20089 55001 $"
    t2, mx2, mn2 = parse_metar_exact_temps_f(m2)
    assert t2 is not None and abs(t2 - 50.0) < 0.02
    assert mx2 is not None and abs(mx2 - 50.0) < 0.02
    assert mn2 is not None and abs(mn2 - 48.02) < 0.02

    # PK WND 10028/1430 before T-group must never match as 1snnn max_6h
    m3 = "KPHL 161554Z 10018G28KT 10SM CLR 04/M05 A3010 RMK AO2 PK WND 10028/1430 SLP195 T00391050"
    t3, mx3, mn3 = parse_metar_exact_temps_f(m3)
    assert t3 is not None and abs(t3 - 39.02) < 0.02
    assert mx3 is None
    assert mn3 is None


def test_aggregate_skips_truncated_hrrr_horizon_days() -> None:
    """Truncated HRRR +48h days with None afternoon slots must NEVER emit fake morning-only highs."""
    # 24 LST hours for 2026-12-17 in America/Los_Angeles (UTC-8 -> 08:00Z..07:00Z next day):
    # First 12 hours valid (morning 50-65°F), last 12 hours None (beyond HRRR horizon).
    from datetime import datetime, timedelta, timezone

    start = datetime(2026, 12, 17, 8, 0, tzinfo=timezone.utc)
    times = [(start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(24)]
    temps = [50.0 + h for h in range(12)] + [None] * 12
    _, summaries = aggregate_hourly_members_to_lst_days(
        station_icao="KLAX",
        model_id="gfs_hrrr",
        init_time_utc="2026-12-16T01:00:00Z",
        tz_name="America/Los_Angeles",
        hourly={"time": times, "temperature_2m": temps},
    )
    assert summaries == []


def test_parse_nws_dsm_bulletins() -> None:
    from datetime import date
    from kalshi_weather.weather_nws import parse_nws_dsm_bulletins

    raw = (
        "KPHL DS 0800 16/12 510012/ 430759// 44/ 43//9560159/02=\n"
        "KMSP DS COR 0700 16/12 180005/ M050642// 10/ M05//980=\n"
        "KLAX DS 15/12 751358/ 520508// 75/ 52//996=\n"
    )
    rows = parse_nws_dsm_bulletins(raw, reference_date=date(2026, 12, 16))
    by_key = {(r["station_icao"], r["target_date_lst"], r["as_of_lst_hhmm"]): r for r in rows}
    assert by_key[("KPHL", "2026-12-16", "0800")]["max_temp_f"] == 51.0
    assert by_key[("KPHL", "2026-12-16", "0800")]["min_temp_f"] == 43.0
    assert by_key[("KMSP", "2026-12-16", "0700")]["min_temp_f"] == -5.0
    assert by_key[("KLAX", "2026-12-15", "2400")]["max_temp_f"] == 75.0


def test_parse_nws_cli_bulletins() -> None:
    from kalshi_weather.weather_nws import parse_nws_cli_bulletins

    raw = (
        "\x01\nCLIAUS\n"
        "...THE AUSTIN BERGSTROM CLIMATE SUMMARY FOR DECEMBER 16 2026...\n"
        "VALID TODAY AS OF 0400 PM LOCAL TIME.\n"
        "TEMPERATURE (F)\n"
        " TODAY\n"
        "  MAXIMUM         66R   3:15 PM  66 2021 64 2\n"
        "  MINIMUM         26    5:36 AM  18 1989 39 -13\n"
        "PRECIPITATION (IN)\n"
        "  TODAY 0.00\n"
        "THE AUSTIN BERGSTROM CLIMATE NORMALS FOR TOMORROW\n"
        " MAXIMUM TEMPERATURE (F)   99\n"
        "$$\x03\x01\nCLISEA\n"
        "...THE SEATTLE-TACOMA WA AIRPORT CLIMATE SUMMARY FOR DECEMBER 16 2026...\n"
        "VALID AS OF 0500 PM LOCAL TIME.\n"
        "TEMPERATURE (F)\n"
        " TODAY\n"
        "  MAXIMUM         45    2:10 PM\n"
        "  MINIMUM         38    6:00 AM\n"
        "PRECIPITATION (IN)\n"
        "$$\x03\x01\nCLINYC\n"
        "...THE CENTRAL PARK NY CLIMATE SUMMARY FOR DECEMBER 15 2026...\n"
        "TEMPERATURE (F)\n"
        " YESTERDAY\n"
        "  MAXIMUM         65    303 AM\n"
        "  MINIMUM         -2   1159 PM\n"
        "PRECIPITATION (IN)\n"
        "$$\x03"
    )
    rows = parse_nws_cli_bulletins(raw)
    by_key = {(r["station_icao"], r["target_date_lst"], r["as_of_lst_hhmm"]): r for r in rows}
    assert by_key[("KAUS", "2026-12-16", "1600")]["max_temp_f"] == 66.0
    assert by_key[("KAUS", "2026-12-16", "1600")]["min_temp_f"] == 26.0
    assert by_key[("KSEA", "2026-12-16", "1700")]["max_temp_f"] == 45.0
    assert by_key[("KNYC", "2026-12-15", "2400")]["max_temp_f"] == 65.0
    assert by_key[("KNYC", "2026-12-15", "2400")]["min_temp_f"] == -2.0


def test_resolve_metar_obs_time_utc() -> None:
    """AviationWeather reportTime rounds :53Z forward to :00Z; prefer exact obsTime / DDHHMMZ."""
    from datetime import datetime, timezone
    from kalshi_weather.weather_nws import _resolve_metar_obs_time_utc

    # 1. Prefers exact Unix obsTime (17:53:00Z) over forward-rounded reportTime (18:00:00Z)
    ts_1753 = int(datetime(2026, 12, 16, 17, 53, 0, tzinfo=timezone.utc).timestamp())
    assert (
        _resolve_metar_obs_time_utc(
            {"obsTime": ts_1753, "reportTime": "2026-12-16T18:00:00.000Z"},
            "METAR KAUS 161753Z 20017G28KT 10SM CLR 17/M01",
        )
        == "2026-12-16T17:53:00Z"
    )

    # 2. When obsTime is absent, parses exact DDHHMMZ across midnight rollover cleanly
    assert (
        _resolve_metar_obs_time_utc(
            {"reportTime": "2026-12-16T00:00:00.000Z"},
            "METAR KMIA 152353Z 04010KT 10SM CLR 21/14",
        )
        == "2026-12-15T23:53:00Z"
    )

    # 3. Falls back cleanly to reportTime when neither obsTime nor DDHHMMZ exists
    assert (
        _resolve_metar_obs_time_utc(
            {"reportTime": "2026-12-16T18:00:00.000Z"},
            "Clear",
        )
        == "2026-12-16T18:00:00Z"
    )




