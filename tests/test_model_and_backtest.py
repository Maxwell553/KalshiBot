"""Unit tests for Stage 2 probability binning, calibration, intraday truncation, and backtest."""

from __future__ import annotations

import math
from unittest.mock import patch

from kalshi_weather.backtest import brier_score, calibration_bins, log_loss
from kalshi_weather.model import (
    BracketSpec,
    CalibrationParams,
    bracket_bounds_f,
    build_temp_distribution,
    fit_calibration_from_errors,
    price_rain_probability,
    price_temperature_brackets,
)


def _insert_timely_observations(store, rows):
    """Simulate timely arrival at ingestion, without backdating stored evidence."""
    for row in rows:
        with patch("kalshi_weather.storage.utc_now_iso", return_value=row["obs_time_utc"]):
            store.insert_nws_observations([row])


def _sample_nyc_brackets() -> list[BracketSpec]:
    return [
        BracketSpec("M-T45-L", "less", None, 45),        # <= 44
        BracketSpec("M-B45.5", "between", 45, 46),       # 45..46
        BracketSpec("M-B47.5", "between", 47, 48),       # 47..48
        BracketSpec("M-B49.5", "between", 49, 50),       # 49..50
        BracketSpec("M-B51.5", "between", 51, 52),       # 51..52
        BracketSpec("M-T52-G", "greater", 52, None),     # >= 53
    ]


def test_bracket_bounds_continuity_partition() -> None:
    brackets = _sample_nyc_brackets()
    bounds = [bracket_bounds_f(b) for b in brackets]
    assert bounds[0] == (-math.inf, 44.5)
    assert bounds[1] == (44.5, 46.5)
    assert bounds[2] == (46.5, 48.5)
    assert bounds[3] == (48.5, 50.5)
    assert bounds[4] == (50.5, 52.5)
    assert bounds[5] == (52.5, math.inf)
    # Contiguous partition with zero gaps or overlaps
    for i in range(len(bounds) - 1):
        assert bounds[i][1] == bounds[i + 1][0]


def test_temperature_bracket_probabilities_sum_to_one_and_center_properly() -> None:
    members = [47.0, 48.0, 48.5, 49.0, 49.5, 50.0, 50.5, 51.0]
    dist = build_temp_distribution(
        station_icao="KNYC",
        target_date_lst="2026-12-09",
        metric="high",
        raw_members_f=members,
        calibration=CalibrationParams(uncalibrated_high_bias_f=0.0),
    )
    probs = price_temperature_brackets(dist, _sample_nyc_brackets())
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    # Unbiased mean is ~49.2F -> 49..50 bracket should have highest probability
    assert probs["M-B49.5"] == max(probs.values())
    assert all(0.0 < p < 1.0 for p in probs.values())

    # Default uncalibrated high-temp prior shifts upward (+1.4F) for hourly-peak clipping
    dist_default = build_temp_distribution(
        station_icao="KNYC",
        target_date_lst="2026-12-09",
        metric="high",
        raw_members_f=members,
    )
    assert dist_default.corrected_mean_f > dist.corrected_mean_f + 1.0


def test_intraday_observed_high_truncates_impossible_lower_brackets() -> None:
    # Ensemble predicted ~48F, but station ALREADY hit 51F at noon!
    members = [46.5, 47.0, 48.0, 48.5, 49.0, 50.0]
    dist = build_temp_distribution(
        station_icao="KNYC",
        target_date_lst="2026-12-09",
        metric="high",
        raw_members_f=members,
        observed_constraint_f=51.0,
    )
    probs = price_temperature_brackets(dist, _sample_nyc_brackets())
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    # With +/-1.5F METAR quantization buffer (trunc_lo = 49.5), brackets strictly below 49.5
    # (<=44, 45-46, 47-48) are near-zero (<= 1e-4 residual floor), while >=51 dominates.
    assert probs["M-T45-L"] <= 2e-4
    assert probs["M-B45.5"] <= 2e-4
    assert probs["M-B47.5"] <= 2e-4
    assert probs["M-B51.5"] + probs["M-T52-G"] > 0.50


def test_rain_probability_and_already_rained() -> None:
    # 0 of 20 members rain -> small non-zero Jeffreys-smoothed prob
    p_dry = price_rain_probability(member_precips_in=[0.0] * 20)
    assert 0.005 <= p_dry < 0.05

    # 15 of 20 members rain (>=0.01") + 80% NWS PoP -> ~0.75-0.80
    p_wet = price_rain_probability(
        member_precips_in=[0.05] * 15 + [0.0] * 5,
        nws_pop_pct=80.0,
    )
    assert 0.70 < p_wet < 0.85

    # Already rained -> near certainty
    assert price_rain_probability(member_precips_in=[0.0] * 20, already_rained=True) >= 0.99


def test_calibration_fit_shrinks_toward_prior() -> None:
    prior = CalibrationParams(bias_f=0.0, spread_scale=1.15)
    # 30 days where actual was consistently +2.0F warmer than raw ensemble
    cal = fit_calibration_from_errors(
        forecast_means_f=[50.0] * 30,
        forecast_stds_f=[2.0] * 30,
        actuals_f=[52.0] * 30,
        prior=prior,
        shrinkage_n=15.0,
    )
    # 30 / (30 + 15) * 2.0 = 1.333F shrunk bias
    assert abs(cal.bias_f - 1.333) < 0.02
    assert cal.sample_count == 30


def test_scoring_rules() -> None:
    probs = [0.8, 0.2, 0.9, 0.1]
    outcomes = [1, 0, 1, 0]
    assert log_loss(probs, outcomes) < 0.25
    assert brier_score(probs, outcomes) < 0.05
    bins = calibration_bins(probs, outcomes, n_bins=5)
    assert sum(b["count"] for b in bins) == 4


def test_highres_blend_station_bias_and_frontal_disagreement_floor() -> None:
    # Tight ensemble around 50F, but NBM/HRRR/NWS strongly disagree (frontal boundary)
    cal = CalibrationParams(bias_f=0.0, spread_scale=1.0, sigma_floor_f=1.5, sample_count=30)
    dist_calm = build_temp_distribution(
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        metric="high",
        raw_members_f=[50.0, 50.5, 49.5, 50.2, 49.8],
        calibration=cal,
        nws_point_f=50.0,
        highres_points_f={"ncep_nbm_conus": 50.0, "gfs_hrrr": 50.0},
        station_bias_f=-2.0,
    )
    # Station bias shifts mean down by ~2F
    assert 47.5 <= dist_calm.corrected_mean_f <= 49.0

    dist_front = build_temp_distribution(
        station_icao="KSDF",
        target_date_lst="2026-12-14",
        metric="high",
        raw_members_f=[48.0, 48.5, 47.5, 48.2, 47.8],
        calibration=cal,
        nws_point_f=56.0,
        highres_points_f={"ncep_nbm_conus": 53.6, "gfs_hrrr": 53.8},
    )
    # Frontal disagreement widens uncertainty well beyond the calm elite D-1 floor
    assert dist_front.corrected_std_f >= 2.2
    assert dist_front.corrected_std_f > dist_calm.corrected_std_f + 0.5


def test_parse_metar_exact_asos_temps_and_remaining_day_envelope() -> None:
    from kalshi_weather.model import shrink_prob_with_traded_book
    from kalshi_weather.weather_nws import parse_metar_exact_temps_f

    # Exact 0.1C positive temp + 6h max (10172 = +17.2C = 62.96F) + 6h min (21044 = -4.4C = 24.08F)
    metar_pos = "KNYC 152351Z 27008KT 10SM CLR 12/11 A3010 RMK AO2 SLP191 T01170106 10172 21044"
    cur_f, max6_f, min6_f = parse_metar_exact_temps_f(metar_pos)
    assert cur_f is not None and abs(cur_f - 53.06) < 0.05
    assert max6_f is not None and abs(max6_f - 62.96) < 0.05
    assert min6_f is not None and abs(min6_f - 24.08) < 0.05

    # Exact 0.1C negative temp (T1061 = -6.1C = 21.02F)
    metar_neg = "KMDW 151153Z 32012KT 10SM FEW035 M06/M11 A3030 RMK AO2 T10611111"
    cur_neg, max6_neg, min6_neg = parse_metar_exact_temps_f(metar_neg)
    assert cur_neg is not None and abs(cur_neg - 21.02) < 0.05
    assert max6_neg is None and min6_neg is None

    # Physical remaining-day envelope: exact ASOS already hit 60.1F, remaining hours peak at 49.0F
    # -> Daily high H = max(O, R) MUST lock strongly into [59.5, 60.5] and crush >=61F!
    cal = CalibrationParams(bias_f=0.0, spread_scale=1.0, sigma_floor_f=1.5, sample_count=30)
    dist_locked = build_temp_distribution(
        station_icao="KBOS",
        target_date_lst="2026-12-15",
        metric="high",
        raw_members_f=[56.0, 57.0, 58.0, 59.0],
        calibration=cal,
        observed_constraint_f=60.1,
        obs_is_exact_asos=True,
        remaining_extreme_f=49.0,
        hours_to_day_end=4.0,
    )
    specs = [
        BracketSpec("KBOS-T58", "less", None, 58.0),
        BracketSpec("KBOS-B58.5", "between", 58.0, 59.0),
        BracketSpec("KBOS-B60.5", "between", 60.0, 61.0),
        BracketSpec("KBOS-T61", "greater", 61.0, None),
    ]
    probs = price_temperature_brackets(dist_locked, specs)
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["KBOS-B60.5"] > 0.70
    assert probs["KBOS-T58"] < 0.01
    assert probs["KBOS-T61"] < 0.05

    # Spread-aware shrinkage strictly toward traded book's own mid (zero external peeking)
    p_tight = shrink_prob_with_traded_book(
        p_weather=0.70, traded_bid=0.49, traded_ask=0.51, has_highres_nwp=True, obs_physically_locked=False
    )
    p_wide = shrink_prob_with_traded_book(
        p_weather=0.70, traded_bid=0.35, traded_ask=0.65, has_highres_nwp=True, obs_physically_locked=False
    )
    p_locked = shrink_prob_with_traded_book(
        p_weather=0.96, traded_bid=0.78, traded_ask=0.80, has_highres_nwp=True, obs_physically_locked=True
    )
    assert 0.50 < p_tight < p_wide < 0.70
    assert p_locked > 0.92


def test_remaining_day_nowcast_asos_persistence_anchoring(tmp_path) -> None:
    """Verify live 0.1°C ASOS current-hour tracking error dynamically anchors hourly HRRR/NBM nowcast."""
    from kalshi_weather.model import load_remaining_day_nowcast_extreme
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "nowcast.sqlite")
    # Insert live 0.1°C ASOS obs at 15:51Z: T0172 = +17.2°C = 62.96°F (+3.0°F warmer than HRRR's 60.0°F!)
    _insert_timely_observations(st,
        [
            {
                "station_icao": "KNYC",
                "obs_time_utc": "2026-12-16T15:51:00Z",
                "temp_f": 63.0,
                "dewpoint_f": 50.0,
                "precip_1h_in": 0.0,
                "raw_text": "KNYC 161551Z 21010KT 10SM CLR 17/10 A3005 RMK AO2 T01720100",
            }
        ]
    )
    # Insert hourly HRRR 3km run: 60.0°F at 16:00Z, peaking at 64.0°F at 19:00Z (+3h later)
    st.insert_open_meteo_run(
        station_icao="KNYC",
        model_id="gfs_hrrr",
        init_time_utc="2026-12-16T15:00:00Z",
        availability_time_utc="2026-12-16T15:00:00Z",
        latitude=40.78,
        longitude=-73.97,
        elevation_m=None,
        member_count=1,
        forecast_days=1,
        hourly_payload={
            "time": [
                "2026-12-16T15:00",
                "2026-12-16T16:00",
                "2026-12-16T17:00",
                "2026-12-16T18:00",
                "2026-12-16T19:00",
                "2026-12-16T21:00",
            ],
            "temperature_2m": [59.0, 60.0, 61.5, 63.0, 64.0, 61.0],
        },
        daily_summaries=[],
    )
    st.conn.execute("UPDATE open_meteo_runs SET fetched_at='2026-12-16T15:58:00Z'")
    missing, _ = load_remaining_day_nowcast_extreme(
        st.conn, station_icao="KNYC", target_date_lst="2026-12-16", metric="high",
        as_of_utc="2026-12-16T15:57:00Z", tz_name="America/New_York",
    )
    assert missing is None
    rem_hi, hrs_left = load_remaining_day_nowcast_extreme(
        st.conn,
        station_icao="KNYC",
        target_date_lst="2026-12-16",
        metric="high",
        as_of_utc="2026-12-16T16:00:00Z",
        tz_name="America/New_York",
    )
    # delta_now = 62.96 - 60.0 = +2.96°F; at 19:00Z (+3h), decay = exp(-3/4.5) = 0.513 -> 64.0 + 1.52 = ~65.52°F
    assert rem_hi is not None
    assert 65.2 <= rem_hi <= 65.9
    assert 12.5 <= hrs_left <= 13.5
    st.close()


def test_exact_asos_ignores_coarse_whole_c_rounding_ghost(tmp_path) -> None:
    """Coarse whole-°C 5-minute rows (e.g. 11°C=51.8°F rounded up from 10.6°C=51.08°F) must NOT
    override exact 0.1°C ASOS METAR readings within the ±0.5°C (±0.9°F) quantization band, while
    genuine > 0.9°F sub-hourly excursions are captured with obs_is_exact_asos=False."""
    from kalshi_weather.model import load_intraday_observed_extremes_detailed
    from kalshi_weather.storage import WeatherStorage

    # Case 1: Within ±0.5°C (±0.9°F) quantization band (10.6°C=51.08°F exact vs 11°C=51.8°F coarse)
    st = WeatherStorage(tmp_path / "kphl_ghost.sqlite")
    _insert_timely_observations(st,
        [
            {
                "station_icao": "KPHL",
                "obs_time_utc": "2026-12-16T05:00:00Z",
                "temp_f": 51.8,  # Coarse whole-°C 11°C rounding ghost (+0.72°F <= 0.9°F)
                "dewpoint_f": 48.2,
                "precip_1h_in": 0.0,
                "raw_text": "Cloudy",
            },
            {
                "station_icao": "KPHL",
                "obs_time_utc": "2026-12-16T05:54:00Z",
                "temp_f": 51.08,
                "dewpoint_f": 46.4,
                "precip_1h_in": 0.0,
                "raw_text": "KPHL 160554Z 31008KT 10SM BKN030 11/08 A2958 RMK AO2 T01060080",
            },
        ]
    )
    omax, omin, _, _ = load_intraday_observed_extremes_detailed(
        st.conn,
        station_icao="KPHL",
        target_date_lst="2026-12-16",
        tz_name="America/New_York",
        as_of_utc="2026-12-16T15:00:00Z",
    )
    assert omax == 51.08
    assert omin == 51.08
    st.close()

    # Case 2: Genuine > 0.9°F sub-hourly excursion (50.0°F exact vs 51.8°F coarse -> captured, not exact)
    st2 = WeatherStorage(tmp_path / "kphl_excursion.sqlite")
    _insert_timely_observations(st2,
        [
            {
                "station_icao": "KPHL",
                "obs_time_utc": "2026-12-16T05:00:00Z",
                "temp_f": 51.8,
                "dewpoint_f": 48.2,
                "precip_1h_in": 0.0,
                "raw_text": "Cloudy",
            },
            {
                "station_icao": "KPHL",
                "obs_time_utc": "2026-12-16T05:54:00Z",
                "temp_f": 50.0,
                "dewpoint_f": 46.4,
                "precip_1h_in": 0.0,
                "raw_text": "KPHL 160554Z 31008KT 10SM BKN030 10/08 A2958 RMK AO2 T01000080",
            },
        ]
    )
    omax2, omin2, _, is_exact2 = load_intraday_observed_extremes_detailed(
        st2.conn,
        station_icao="KPHL",
        target_date_lst="2026-12-16",
        tz_name="America/New_York",
        as_of_utc="2026-12-16T15:00:00Z",
    )
    assert omax2 == 51.8
    assert omin2 == 50.0
    assert is_exact2 is False
    st2.close()


def test_dsm_supersedes_pre_dsm_coarse_rounding_ghost(tmp_path) -> None:
    """Official NWS ASOS DSM (e.g. KPHL DS 0800 16/12 510012/ 430759//) supersedes pre-08:00 LST
    coarse whole-°C 5-minute ghosts (51.8°F) while still capturing post-DSM afternoon warming."""
    from kalshi_weather.model import load_intraday_observed_extremes_detailed
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "kphl_dsm.sqlite")
    _insert_timely_observations(st,
        [
            {
                "station_icao": "KPHL",
                "obs_time_utc": "2026-12-16T05:10:00Z",
                "temp_f": 51.8,  # Coarse whole-°C 11°C ghost before 08:00 LST (13:00Z)
                "dewpoint_f": 48.2,
                "precip_1h_in": 0.0,
                "raw_text": "Cloudy",
            },
            {
                "station_icao": "KPHL",
                "obs_time_utc": "2026-12-16T05:54:00Z",
                "temp_f": 50.0,
                "dewpoint_f": 46.4,
                "precip_1h_in": 0.0,
                "raw_text": "KPHL 160554Z 31008KT 10SM BKN030 10/08 A2958 RMK AO2 T01000080",
            },
        ]
    )
    st.upsert_nws_dsm_reports(
        [
            {
                "station_icao": "KPHL",
                "target_date_lst": "2026-12-16",
                "as_of_lst_hhmm": "0800",
                "max_temp_f": 51.0,
                "max_time_lst": "0012",
                "min_temp_f": 43.0,
                "min_time_lst": "0759",
                "raw_text": "KPHL DS 0800 16/12 510012/ 430759//",
            }
        ]
    )
    # Set fetched_at <= as_of_utc for deterministic zero-lookahead test
    st.conn.execute("UPDATE nws_dsm_reports SET fetched_at = '2026-12-16T13:35:00Z'")
    st.conn.commit()

    omax, omin, _, is_exact = load_intraday_observed_extremes_detailed(
        st.conn,
        station_icao="KPHL",
        target_date_lst="2026-12-16",
        tz_name="America/New_York",
        as_of_utc="2026-12-16T16:00:00Z",
    )
    assert omax == 51.0
    assert omin == 43.0
    assert is_exact is True

    from kalshi_weather.model import load_intraday_dsm_confirmed_flags

    dsm_max_conf, dsm_min_conf = load_intraday_dsm_confirmed_flags(
        st.conn,
        station_icao="KPHL",
        target_date_lst="2026-12-16",
        tz_name="America/New_York",
        as_of_utc="2026-12-16T16:00:00Z",
        obs_max_f=omax,
        obs_min_f=omin,
    )
    assert dsm_max_conf is True
    assert dsm_min_conf is True

    # With DSM confirming exact 51°F peak and remaining forecast 42°F, P(<=51°F) >= 97% (zero sub-hourly gap!)
    cal = CalibrationParams(bias_f=0.0, spread_scale=1.0, sigma_floor_f=1.5, sample_count=30)
    dist = build_temp_distribution(
        station_icao="KPHL",
        target_date_lst="2026-12-16",
        metric="high",
        raw_members_f=[43.0, 44.0, 42.5, 43.5],
        calibration=cal,
        observed_constraint_f=omax,
        obs_is_exact_asos=True,
        obs_is_dsm_confirmed=True,
        remaining_extreme_f=42.0,
        hours_to_day_end=13.0,
    )
    specs = [
        BracketSpec(ticker="T52", strike_type="less", floor_strike=None, cap_strike=52.0),
        BracketSpec(ticker="B52.5", strike_type="between", floor_strike=52.0, cap_strike=53.0),
        BracketSpec(ticker="T53", strike_type="greater", floor_strike=53.0, cap_strike=None),
    ]
    probs = price_temperature_brackets(dist, specs)
    assert probs["T52"] >= 0.97
    assert probs["B52.5"] <= 0.025

    # Post-DSM warming at 18:00Z (13:00 LST > 08:00 LST) is still captured!
    _insert_timely_observations(st,
        [
            {
                "station_icao": "KPHL",
                "obs_time_utc": "2026-12-16T18:00:00Z",
                "temp_f": 53.06,
                "dewpoint_f": 40.0,
                "precip_1h_in": 0.0,
                "raw_text": "KPHL 161800Z 31008KT 10SM SCT040 12/04 A2970 RMK AO2 T01170044",
            }
        ]
    )
    omax_pm, _, _, is_exact_pm = load_intraday_observed_extremes_detailed(
        st.conn,
        station_icao="KPHL",
        target_date_lst="2026-12-16",
        tz_name="America/New_York",
        as_of_utc="2026-12-16T18:30:00Z",
    )
    assert omax_pm is not None and abs(omax_pm - 53.06) < 0.02
    assert is_exact_pm is True
    st.close()


def test_mos_daily_summary_midnight_cold_front_and_pop() -> None:
    """Verify inclusive LST midnight cold-front low extraction, xnd spread, and p06/p12 daily PoP."""
    from kalshi_weather.weather_mos import extract_mos_daily_summary

    # America/Chicago on 2026-12-13: LST day is 2026-12-13T06:00:00Z .. 2026-12-14T06:00:00Z.
    # Midnight cold front arrives right at 2026-12-14T06:00:00Z (00:00 CST next day = 31°F!).
    rows = [
        ("2026-12-13T06:00:00Z", 52.0, None, None, 10.0, None),
        ("2026-12-13T12:00:00Z", 48.0, 47.0, 2.4, 35.0, 40.0),
        ("2026-12-13T18:00:00Z", 55.0, None, None, 20.0, None),
        ("2026-12-14T00:00:00Z", 40.0, 56.0, 2.1, 15.0, None),
        ("2026-12-14T06:00:00Z", 31.0, None, None, 5.0, None),
    ]
    low_t, xnd, rem_low, _, daily_pop = extract_mos_daily_summary(
        rows=rows,
        target_date_lst="2026-12-13",
        tz_name="America/Chicago",
        metric="low",
        as_of_utc="2026-12-12T18:00:00Z",
    )
    assert low_t == 31.0  # Captures midnight CST cold-front drop at inclusive end_dt!
    assert xnd == 2.4
    assert rem_low == 31.0
    # Damped-correlation combination of in-day 6h PoPs lies strictly between max single 6h PoP (0.35) and naive union
    assert daily_pop is not None and 0.40 < daily_pop < 0.65


def test_parse_metar_precip_observed() -> None:
    """Verify P0001+ (1h) and 60001+ (6h) measurable precip detection while ignoring Trace."""
    from kalshi_weather.weather_nws import parse_metar_precip_observed

    assert parse_metar_precip_observed("KNYC 161251Z 18008KT 5SM -RA RMK AO2 P0003 T01000090") == (True, False)
    assert parse_metar_precip_observed("KBOS 161154Z 09010KT 10SM OVC020 RMK AO2 60012 T00500044") == (False, True)
    assert parse_metar_precip_observed("KORD 161251Z 27010KT 10SM CLR RMK AO2 P0000 60000 T00101020") == (False, False)
    # Single-tip 0.01" under ASOS maintenance ($) or snow-only (-SN) must NOT trigger 99.5% lock-in
    assert parse_metar_precip_observed(
        "METAR KPIT 181651Z 27010G17KT 10SM SCT014 BKN024 OVC044 02/M01 A3003 RMK AO2 SNE50 SLP188 P0001 T00221006 $"
    ) == (False, False)
    assert parse_metar_precip_observed(
        "METAR KPIT 181751Z 26008G19KT 10SM -SN FEW014 BKN021 OVC047 02/M02 A3002 RMK AO2 SNB06E33B50 SLP183 P0000 60001 T00221017 $"
    ) == (False, False)
    # >= 0.02" even with $ or -SN still confirms measurable precip
    assert parse_metar_precip_observed(
        "METAR KPIT 181751Z 26008G19KT 10SM -SN RMK AO2 P0002 60003 T00221017 $"
    ) == (True, True)


def test_is_temp_physically_locked_prevents_premature_evening_front_lock() -> None:
    """Strict lock-in guard blocks premature lock with thin 1.5°F margin or missing morning obs."""
    from kalshi_weather.model import is_temp_physically_locked

    # KDEN Dec 11 scenario: obs=35.06°F, rem=36.67°F (+1.61°F margin), 10h left -> MUST NOT LOCK!
    assert not is_temp_physically_locked(
        metric="low",
        obs_constraint_f=35.06,
        obs_is_exact=True,
        remaining_extreme_f=36.67,
        remaining_sigma_f=2.0,
        hours_to_day_end=10.0,
        obs_covers_day_start=True,
    )
    # Missing start-of-day observations for a low -> MUST NOT LOCK even with huge remaining margin!
    assert not is_temp_physically_locked(
        metric="low",
        obs_constraint_f=41.0,
        obs_is_exact=True,
        remaining_extreme_f=55.0,
        remaining_sigma_f=1.5,
        hours_to_day_end=8.0,
        obs_covers_day_start=False,
    )
    # Genuine post-peak lock (obs high=72.0°F, remaining max=64.0°F, margin=8°F >= 4.4°F) -> LOCKED!
    assert is_temp_physically_locked(
        metric="high",
        obs_constraint_f=72.0,
        obs_is_exact=True,
        remaining_extreme_f=64.0,
        remaining_sigma_f=1.8,
        hours_to_day_end=6.0,
        obs_covers_day_start=True,
    )


def test_shrink_event_probs_kolmogorov_partition_and_pinned_tails() -> None:
    """Verify tight pinned tail books shrink cleanly and event-level pooling removes >1.15 overround."""
    from kalshi_weather.model import (
        shrink_event_probs_with_traded_books,
        shrink_prob_with_traded_book,
    )

    # Tight pinned tail book 0.00/0.02 MUST shrink toward ~0.01 instead of returning unshrunk 0.25!
    p_tail = shrink_prob_with_traded_book(
        p_weather=0.25, traded_bid=0.00, traded_ask=0.02, has_highres_nwp=True
    )
    assert p_tail < 0.05

    # 6-bracket temperature event with 1.20 raw midpoint overround -> normalized posterior sums to 1.0
    entries = [
        ("EVT-T40", 0.05, 0.00, 0.04, True, False),
        ("EVT-B41.5", 0.15, 0.14, 0.26, True, False),
        ("EVT-B43.5", 0.35, 0.34, 0.46, True, False),
        ("EVT-B45.5", 0.30, 0.28, 0.40, True, False),
        ("EVT-B47.5", 0.12, 0.12, 0.24, True, False),
        ("EVT-T48", 0.03, 0.00, 0.12, True, False),
    ]
    probs, mid_sum = shrink_event_probs_with_traded_books(entries, is_partition=True)
    assert mid_sum > 1.15
    assert abs(sum(probs.values()) - 1.0) < 1e-4


def test_rolling_model_station_biases_strictly_zero_lookahead(tmp_path) -> None:
    """Verify 30-day CLI station biases strictly exclude target_date >= before_date_lst."""
    from kalshi_weather.model import load_rolling_model_station_biases
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "bias.sqlite")
    # 4 prior days with consistent +2.0°F warm error, plus 1 future day with huge -12.0°F shock
    st.upsert_historical_cli_daily(
        [
            {"station_icao": "KNYC", "target_date_lst": f"2026-12-0{d}", "high_temp_f": 52.0, "low_temp_f": 38.0}
            for d in (1, 2, 3, 4)
        ]
        + [{"station_icao": "KNYC", "target_date_lst": "2026-12-05", "high_temp_f": 38.0, "low_temp_f": 25.0}]
    )
    st.upsert_historical_model_daily(
        [
            {
                "station_icao": "KNYC",
                "model_id": "ecmwf_aifs025_single",
                "target_date_lst": f"2026-12-0{d}",
                "lead_days": 1,
                "max_temp_f": 50.0,
                "min_temp_f": 39.0,
            }
            for d in (1, 2, 3, 4, 5)
        ]
    )
    st.conn.execute("""INSERT INTO station_mappings
        (target_key,series_ticker,city_name,icao_station,timezone,latitude,longitude,settlement_source,
         rules_excerpt,is_non_obvious_station,dst_lst_note,verified_at)
        VALUES ('KXHIGHNY','KXHIGHNY','New York','KNYC','America/New_York',40.78,-73.97,
                'NWS CLI','Central Park',0,'LST','2026-11-01T00:00:00Z')""")
    st.conn.execute("UPDATE historical_cli_daily SET fetched_at='2026-12-05T11:00:00Z'")
    st.conn.execute("UPDATE historical_model_daily SET fetched_at='2026-12-05T11:30:00Z'")
    assert not load_rolling_model_station_biases(st.conn, before_date_lst="2026-12-05")
    assert not load_rolling_model_station_biases(
        st.conn, before_date_lst="2026-12-05", as_of_utc="2026-12-05T11:30:00Z")
    biases = load_rolling_model_station_biases(
        st.conn, before_date_lst="2026-12-05", as_of_utc="2026-12-05T12:00:00Z")
    # 4 prior days at +2.0°F with shrinkage_n=5 -> 2.0 * (4/9) = +0.889°F (zero leakage from Dec 5!)
    assert abs(biases[("KNYC", "high")]["ecmwf_aifs025_single"] - 0.889) < 0.01
    assert abs(biases[("KNYC", "low")]["ecmwf_aifs025_single"] - (-0.444)) < 0.01
    st.close()


def test_completed_day_pure_obs_cdf_and_dsm_tail_guard() -> None:
    """Completed LST days (hours_to_day_end <= 0) must use pure obs CDF; DSM-pinned tails stay conservative."""
    from kalshi_weather.model import (
        BracketSpec,
        CalibrationParams,
        build_temp_distribution,
        price_temperature_brackets,
        shrink_prob_with_traded_book,
    )

    # Stale forecast centered at 30°F, but completed day observed exact ASOS max of 42.0°F
    dist = build_temp_distribution(
        station_icao="KNYC",
        target_date_lst="2026-12-14",
        metric="high",
        raw_members_f=[29.0, 30.0, 31.0, 30.5, 29.5],
        calibration=CalibrationParams(),
        observed_constraint_f=42.0,
        obs_is_exact_asos=True,
        remaining_extreme_f=None,
        hours_to_day_end=-0.5,
    )
    specs = [
        BracketSpec(ticker="B41.5", strike_type="between", floor_strike=41.0, cap_strike=42.0),
        BracketSpec(ticker="B43.5", strike_type="between", floor_strike=43.0, cap_strike=44.0),
        BracketSpec(ticker="T40", strike_type="less", floor_strike=None, cap_strike=41.0),
    ]
    probs = price_temperature_brackets(dist, specs)
    assert probs["B41.5"] > 0.70
    assert probs["T40"] < 0.05

    # Even with obs_physically_locked=True, tightly pinned 0.00/0.02 book keeps w_model conservative
    p_pinned = shrink_prob_with_traded_book(
        p_weather=0.80,
        traded_bid=0.00,
        traded_ask=0.02,
        has_highres_nwp=True,
        obs_physically_locked=True,
    )
    assert p_pinned < 0.15


def test_asos_sensor_spike_filter_rejects_corrupted_readings(tmp_path) -> None:
    """Corrupted ASOS sensor spikes (-77.8°F) must be filtered out of intraday extremes."""
    from kalshi_weather.model import load_intraday_observed_extremes_detailed
    from kalshi_weather.storage import WeatherStorage

    st = WeatherStorage(tmp_path / "obs_spike.sqlite")
    _insert_timely_observations(st,
        [
            {"station_icao": "KDCA", "obs_time_utc": "2026-12-14T10:52:00Z", "fetched_at": "2026-12-14T10:54:00Z", "temp_f": 38.5, "raw_metar": "KDCA RMK T0036"},
            {"station_icao": "KDCA", "obs_time_utc": "2026-12-14T11:52:00Z", "fetched_at": "2026-12-14T11:54:00Z", "temp_f": -77.8, "raw_metar": "KDCA RMK CORRUPT"},
            {"station_icao": "KDCA", "obs_time_utc": "2026-12-14T12:52:00Z", "fetched_at": "2026-12-14T12:54:00Z", "temp_f": 40.1, "raw_metar": "KDCA RMK T0045"},
            {"station_icao": "KDCA", "obs_time_utc": "2026-12-14T13:52:00Z", "fetched_at": "2026-12-14T13:54:00Z", "temp_f": 41.2, "raw_metar": "KDCA RMK T0051"},
        ]
    )
    obs_max, obs_min, _, _ = load_intraday_observed_extremes_detailed(
        st.conn,
        station_icao="KDCA",
        target_date_lst="2026-12-14",
        tz_name="America/New_York",
        as_of_utc="2026-12-14T15:00:00Z",
    )
    assert abs(obs_max - 41.2) < 1e-6
    assert abs(obs_min - 38.5) < 1e-6
    st.close()


def test_run_portfolio_backtest_cash_lock_and_zero_fee_maker(tmp_path) -> None:
    """Chronological portfolio backtest enforces cash locking, volume cap, and $0 maker fees."""
    from kalshi_weather.backtest import run_portfolio_backtest
    from kalshi_weather.storage import WeatherStorage

    db_path = tmp_path / "port.sqlite"
    st = WeatherStorage(db_path)
    st.conn.execute(
        """
        INSERT INTO station_mappings
        (target_key, series_ticker, city_name, icao_station, timezone, latitude, longitude,
         settlement_source, rules_excerpt, is_non_obvious_station, dst_lst_note, verified_at)
        VALUES ('KXHIGHNY:KNYC', 'KXHIGHNY', 'New York', 'KNYC', 'America/New_York', 40.78, -73.97,
                'NWS CLI', 'Central Park', 0, 'LST', '2026-12-13T00:00:00Z')
        """
    )
    st.conn.execute(
        "INSERT INTO series (ticker, title, fee_type, fee_multiplier, updated_at) "
        "VALUES ('KXHIGHNY', 'NYC High', 'quadratic', 1.0, '2026-12-13T00:00:00Z')"
    )
    st.conn.execute(
        """
        INSERT INTO open_meteo_runs
        (station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json)
        VALUES ('KNYC', 'ncep_gefs025', '2026-12-13T12:00:00Z', '2026-12-13T12:30:00Z', '2026-12-13T12:30:00Z', '{}')
        """
    )
    # 30 ensemble members tightly centered around 45°F -> T50 has p_raw << 0.12
    st.conn.executemany(
        """
        INSERT INTO open_meteo_daily_members
        (station_icao, model_id, init_time_utc, target_date_lst, member_index, max_temp_f, min_temp_f, precip_in, hours_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("KNYC", "ncep_gefs025", "2026-12-13T12:00:00Z", "2026-12-14", i, 44.5 + (i % 3) * 0.5, 34.0, 0.0, 24)
            for i in range(30)
        ],
    )
    # Full 3-bracket partition; T50 (greater 50) is wide-spread overpriced longshot (0.08/0.20) that settles NO
    st.conn.executemany(
        """
        INSERT INTO settlements
        (market_ticker, event_ticker, series_ticker, station_icao, target_date, strike_type,
         floor_strike, cap_strike, result, settlement_ts, fetched_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("KXHIGHNY-26DEC14-T43", "KXHIGHNY-26DEC14", "KXHIGHNY", "KNYC", "2026-12-14", "less", None, 43.0, "no", "2026-12-15T12:00:00Z", "2026-12-15T12:05:00Z"),
            ("KXHIGHNY-26DEC14-B48.5", "KXHIGHNY-26DEC14", "KXHIGHNY", "KNYC", "2026-12-14", "between", 43.0, 54.0, "yes", "2026-12-15T12:00:00Z", "2026-12-15T12:05:00Z"),
            ("KXHIGHNY-26DEC14-T54", "KXHIGHNY-26DEC14", "KXHIGHNY", "KNYC", "2026-12-14", "greater", 54.0, None, "no", "2026-12-15T12:00:00Z", "2026-12-15T12:05:00Z"),
        ],
    )
    # Snapshot 1 -> Snapshot 2 prints 20 contracts of volume within 30 min at non-escaping quote
    st.conn.executemany(
        """
        INSERT INTO market_snapshots
        (market_ticker, event_ticker, series_ticker, snapshot_ts, close_time,
         yes_bid_dollars, yes_ask_dollars, yes_bid_size_fp, yes_ask_size_fp, volume_fp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("KXHIGHNY-26DEC14-T43", "KXHIGHNY-26DEC14", "KXHIGHNY", "2026-12-13T15:00:00Z", "2026-12-15T04:59:00Z", 0.12, 0.14, 50.0, 50.0, 100.0),
            ("KXHIGHNY-26DEC14-B48.5", "KXHIGHNY-26DEC14", "KXHIGHNY", "2026-12-13T15:00:00Z", "2026-12-15T04:59:00Z", 0.78, 0.82, 50.0, 50.0, 100.0),
            ("KXHIGHNY-26DEC14-T54", "KXHIGHNY-26DEC14", "KXHIGHNY", "2026-12-13T15:00:00Z", "2026-12-15T04:59:00Z", 0.08, 0.20, 20.0, 40.0, 100.0),
            ("KXHIGHNY-26DEC14-T43", "KXHIGHNY-26DEC14", "KXHIGHNY", "2026-12-13T15:30:00Z", "2026-12-15T04:59:00Z", 0.12, 0.14, 50.0, 50.0, 100.0),
            ("KXHIGHNY-26DEC14-B48.5", "KXHIGHNY-26DEC14", "KXHIGHNY", "2026-12-13T15:30:00Z", "2026-12-15T04:59:00Z", 0.78, 0.82, 50.0, 50.0, 110.0),
            ("KXHIGHNY-26DEC14-T54", "KXHIGHNY-26DEC14", "KXHIGHNY", "2026-12-13T15:30:00Z", "2026-12-15T04:59:00Z", 0.09, 0.20, 20.0, 40.0, 120.0),
        ],
    )
    st.conn.commit()
    st.close()

    res = run_portfolio_backtest(db_path, initial_bankroll=100.0, volume_capture_frac=0.50)
    assert res["filled_markets"] == 1
    assert res["winning_markets"] == 1
    assert res["total_fees_dollars"] == 0.0
    assert res["net_pnl_dollars"] > 0.0
    assert abs(res["final_equity_dollars"] - (100.0 + res["net_pnl_dollars"])) < 1e-6




