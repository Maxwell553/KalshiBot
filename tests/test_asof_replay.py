"""Adversarial point-in-time & future-data invariance tests for historical weather replays.

Exercises the real replay entry points in `kalshi_weather.backtest`:
- `_precompute_portfolio_replay`
- `run_portfolio_backtest`
- `run_scaled_portfolio_backtest`
- `_load_settled_evaluation_set` / `run_stage2_backtest`

All tests use offline synthetic SQLite fixtures in `tmp_path` and never touch shared databases.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from kalshi_weather.backtest import (
    _load_settled_evaluation_set,
    _open_readonly_sqlite,
    _PointInTimeAudit,
    _precompute_portfolio_replay,
    format_backtest_markdown,
    format_scaled_backtest_markdown,
    run_portfolio_backtest,
    run_scaled_portfolio_backtest,
    run_stage2_backtest,
)
from kalshi_weather.scaling import ScalingProfile
from kalshi_weather.storage import WeatherStorage


def _build_base_db(db_path: Path) -> None:
    """Create a clean, causally valid offline SQLite fixture with D0 + D-1 weather markets."""
    st = WeatherStorage(db_path)
    try:
        st.conn.execute(
            """
            INSERT INTO station_mappings (
                target_key, series_ticker, city_name, icao_station, timezone,
                latitude, longitude, settlement_source, rules_excerpt,
                is_non_obvious_station, dst_lst_note, verified_at
            ) VALUES
                ('KXHIGHNY:KNYC', 'KXHIGHNY', 'New York', 'KNYC', 'America/New_York',
                 40.78, -73.97, 'NWS CLI', 'Central Park', 0, 'LST', '2026-12-10T00:00:00Z'),
                ('KXLOWNY:KNYC', 'KXLOWTNY', 'New York', 'KNYC', 'America/New_York',
                 40.78, -73.97, 'NWS CLI', 'Central Park', 0, 'LST', '2026-12-10T00:00:00Z'),
                ('KXRAIN:KNYC', 'KXRAIN', 'New York', 'KNYC', 'America/New_York',
                 40.78, -73.97, 'NWS CLI', 'Central Park', 0, 'LST', '2026-12-10T00:00:00Z'),
                ('KXHIGHLAX:KLAX', 'KXHIGHLAX', 'Los Angeles', 'KLAX', 'America/Los_Angeles',
                 33.94, -118.40, 'NWS CLI', 'LAX', 0, 'LST', '2026-12-10T00:00:00Z')
            """
        )
        st.conn.executemany(
            "INSERT INTO series (ticker, title, fee_type, fee_multiplier, updated_at) VALUES (?, ?, ?, ?, ?)",
            [
                ("KXHIGHNY", "NYC High", "quadratic", 1.0, "2026-12-10T00:00:00Z"),
                ("KXLOWTNY", "NYC Low", "quadratic", 1.0, "2026-12-10T00:00:00Z"),
                ("KXRAIN", "NYC Rain", "quadratic", 1.0, "2026-12-10T00:00:00Z"),
                ("KXHIGHLAX", "LAX High", "quadratic", 1.0, "2026-12-10T00:00:00Z"),
            ],
        )

        # Valid causal ensemble run ingested BEFORE 2026-12-15T14:30:00Z (centered ~45F, dry)
        st.conn.execute(
            """
            INSERT INTO open_meteo_runs (
                station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json
            ) VALUES (
                'KNYC', 'ecmwf_aifs025_ensemble',
                '2026-12-15T00:00:00Z', '2026-12-15T08:30:00Z', '2026-12-15T09:00:00Z', '{}'
            )
            """
        )
        st.conn.executemany(
            """
            INSERT INTO open_meteo_daily_members (
                station_icao, model_id, init_time_utc, target_date_lst, member_index,
                max_temp_f, min_temp_f, precip_in, hours_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KNYC", "ecmwf_aifs025_ensemble", "2026-12-15T00:00:00Z", "2026-12-15", i, 44.5 + (i % 3) * 0.5, 33.0 + (i % 3) * 0.5, 0.0, 24)
                for i in range(20)
            ],
        )

        # Valid causal NWS daily + hourly forecast ingested BEFORE 14:30:00Z
        st.conn.executemany(
            """
            INSERT INTO nws_forecasts (
                station_icao, forecast_type, issued_at, generated_at, fetched_at,
                valid_start, valid_end, is_daytime, temp_f, precip_prob_pct, short_forecast
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KNYC", "daily", "2026-12-15T10:00:00+00:00", "2026-12-15T10:05:00+00:00", "2026-12-15T10:15:00Z",
                 "2026-12-15T11:00:00-05:00", "2026-12-15T18:00:00-05:00", 1, 45.0, 5.0, "Sunny"),
                ("KNYC", "hourly", "2026-12-15T10:00:00+00:00", "2026-12-15T10:05:00+00:00", "2026-12-15T10:15:00Z",
                 "2026-12-15T16:00:00Z", "2026-12-15T17:00:00Z", 1, 45.0, 5.0, "Sunny"),
                ("KNYC", "hourly", "2026-12-15T10:00:00+00:00", "2026-12-15T10:05:00+00:00", "2026-12-15T10:15:00Z",
                 "2026-12-15T20:00:00Z", "2026-12-15T21:00:00Z", 1, 44.0, 5.0, "Clear"),
            ],
        )

        # Valid causal ASOS observation ingested BEFORE 14:30:00Z (and > 2m lag)
        st.conn.execute(
            """
            INSERT INTO nws_observations (
                station_icao, obs_time_utc, fetched_at, temp_c, temp_f, precip_last_hour_mm, raw_text
            ) VALUES (
                'KNYC', '2026-12-15T13:51:00Z', '2026-12-15T13:55:00Z', 5.0, 41.0, 0.0,
                'KNYC 151351Z 27008KT 10SM CLR 05/00 A3010 RMK AO2 T00500000'
            )
            """
        )

        # Settled markets for 2026-12-15 (NYC High 3-bracket partition + KXRAIN) settling on Dec 16
        st.conn.executemany(
            """
            INSERT INTO settlements (
                market_ticker, event_ticker, series_ticker, station_icao, target_date,
                strike_type, floor_strike, cap_strike, result, expiration_value,
                settlement_ts, close_time, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KXHIGHNY-26DEC15-T42", "KXHIGHNY-26DEC15", "KXHIGHNY", "KNYC", "2026-12-15",
                 "less", None, 42.0, "no", "45", "2026-12-16T13:10:00Z", "2026-12-16T04:59:00Z", "2026-12-16T13:15:00Z"),
                ("KXHIGHNY-26DEC15-B45.5", "KXHIGHNY-26DEC15", "KXHIGHNY", "KNYC", "2026-12-15",
                 "between", 42.0, 52.0, "yes", "45", "2026-12-16T13:10:00Z", "2026-12-16T04:59:00Z", "2026-12-16T13:15:00Z"),
                ("KXHIGHNY-26DEC15-T52", "KXHIGHNY-26DEC15", "KXHIGHNY", "KNYC", "2026-12-15",
                 "greater", 52.0, None, "no", "45", "2026-12-16T13:10:00Z", "2026-12-16T04:59:00Z", "2026-12-16T13:15:00Z"),
                ("KXRAIN-26DEC15-NYC", "KXRAIN-26DEC15", "KXRAIN", "KNYC", "2026-12-15",
                 "greater", 0.0, None, "no", "0.00", "2026-12-16T13:10:00Z", "2026-12-16T04:59:00Z", "2026-12-16T13:15:00Z"),
            ],
        )

        # Two sweeps: T1 = 14:30:00Z (decision time), T2 = 15:00:00Z (fill check)
        st.conn.executemany(
            """
            INSERT INTO market_snapshots (
                market_ticker, event_ticker, series_ticker, snapshot_ts, close_time,
                yes_bid_dollars, yes_ask_dollars, yes_bid_size_fp, yes_ask_size_fp, volume_fp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                # T1 = 14:30Z
                ("KXHIGHNY-26DEC15-T42", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-15T14:30:00Z", "2026-12-16T04:59:00Z", 0.10, 0.12, 40.0, 40.0, 100.0),
                ("KXHIGHNY-26DEC15-B45.5", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-15T14:30:00Z", "2026-12-16T04:59:00Z", 0.78, 0.82, 40.0, 40.0, 100.0),
                ("KXHIGHNY-26DEC15-T52", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-15T14:30:00Z", "2026-12-16T04:59:00Z", 0.08, 0.20, 30.0, 40.0, 100.0),
                ("KXRAIN-26DEC15-NYC", "KXRAIN-26DEC15", "KXRAIN", "2026-12-15T14:30:00Z", "2026-12-16T04:59:00Z", 0.28, 0.36, 50.0, 50.0, 200.0),
                # T2 = 15:00Z
                ("KXHIGHNY-26DEC15-T42", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-15T15:00:00Z", "2026-12-16T04:59:00Z", 0.10, 0.12, 40.0, 40.0, 100.0),
                ("KXHIGHNY-26DEC15-B45.5", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-15T15:00:00Z", "2026-12-16T04:59:00Z", 0.78, 0.82, 40.0, 40.0, 110.0),
                ("KXHIGHNY-26DEC15-T52", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-15T15:00:00Z", "2026-12-16T04:59:00Z", 0.09, 0.20, 30.0, 40.0, 130.0),
                ("KXRAIN-26DEC15-NYC", "KXRAIN-26DEC15", "KXRAIN", "2026-12-15T15:00:00Z", "2026-12-16T04:59:00Z", 0.28, 0.36, 50.0, 50.0, 250.0),
            ],
        )
        st.conn.commit()
    finally:
        st.close()


def _decision_at(res: dict[str, Any], ts_iso: str) -> dict[str, Any]:
    for d in res["decisions"]:
        if d["snapshot_ts"] == ts_iso:
            return d
    raise AssertionError(f"Decision at {ts_iso} not found in {res['decisions']}")


# ---------------------------------------------------------------------------
# 1. Forecast Ingestion Lag Invariance (Open-Meteo, NWS, MOS) + Control Proof
# ---------------------------------------------------------------------------


def test_adversarial_future_forecast_ingestion_invariance_and_control(tmp_path: Path) -> None:
    """Future-fetched forecasts (even with backdated init/issued/available_at <= T) MUST NOT alter decisions at T."""
    t_cutoff = "2026-12-15T14:30:00Z"
    base_db = tmp_path / "base.sqlite"
    adv_db = tmp_path / "adversarial.sqlite"
    ctrl_db = tmp_path / "control.sqlite"

    for p in (base_db, adv_db, ctrl_db):
        _build_base_db(p)

    def _inject_forecasts(db: Path, *, fetched_ts: str, nws_gen_ts: str) -> None:
        conn = sqlite3.connect(str(db))
        # (a) High-res gfs_hrrr whose init_time_utc == availability_time_utc == 14:00Z (<= T)
        #     but fetched_at is fetched_ts (e.g. 14:46Z > T!), predicting wildly hot 75F!
        conn.execute(
            """
            INSERT INTO open_meteo_runs (
                station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json
            ) VALUES (?, 'gfs_hrrr', '2026-12-15T14:00:00Z', '2026-12-15T14:00:00Z', ?, ?)
            """,
            (
                "KNYC",
                fetched_ts,
                json.dumps(
                    {
                        "time": ["2026-12-15T14:00", "2026-12-15T16:00", "2026-12-15T18:00"],
                        "temperature_2m": [72.0, 75.0, 74.0],
                    }
                ),
            ),
        )
        conn.execute(
            """
            INSERT INTO open_meteo_daily_members (
                station_icao, model_id, init_time_utc, target_date_lst, member_index,
                max_temp_f, min_temp_f, precip_in, hours_count
            ) VALUES ('KNYC', 'gfs_hrrr', '2026-12-15T14:00:00Z', '2026-12-15', 0, 75.0, 50.0, 1.5, 24)
            """
        )
        # (b) Ensemble run with init <= T, avail <= T, fetched_at = fetched_ts, predicting 78F + heavy rain
        conn.execute(
            """
            INSERT INTO open_meteo_runs (
                station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json
            ) VALUES ('KNYC', 'ecmwf_aifs025_ensemble', '2026-12-15T06:00:00Z', '2026-12-15T14:15:00Z', ?, '{}')
            """,
            (fetched_ts,),
        )
        conn.executemany(
            """
            INSERT INTO open_meteo_daily_members (
                station_icao, model_id, init_time_utc, target_date_lst, member_index,
                max_temp_f, min_temp_f, precip_in, hours_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KNYC", "ecmwf_aifs025_ensemble", "2026-12-15T06:00:00Z", "2026-12-15", i, 78.0, 60.0, 1.2, 24)
                for i in range(20)
            ],
        )
        # (c) NWS daily + hourly with issued_at <= T (using +00:00 offset!), generated_at/fetched_at = nws_gen_ts/fetched_ts
        conn.executemany(
            """
            INSERT INTO nws_forecasts (
                station_icao, forecast_type, issued_at, generated_at, fetched_at,
                valid_start, valid_end, is_daytime, temp_f, precip_prob_pct, short_forecast
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KNYC", "daily", "2026-12-15T14:00:00+00:00", nws_gen_ts, fetched_ts,
                 "2026-12-15T11:00:00-05:00", "2026-12-15T18:00:00-05:00", 1, 80.0, 99.0, "Thunderstorm"),
                ("KNYC", "hourly", "2026-12-15T14:00:00+00:00", nws_gen_ts, fetched_ts,
                 "2026-12-15T16:00:00Z", "2026-12-15T17:00:00Z", 1, 80.0, 99.0, "Thunderstorm"),
                ("KNYC", "hourly", "2026-12-15T14:00:00+00:00", nws_gen_ts, fetched_ts,
                 "2026-12-15T20:00:00Z", "2026-12-15T21:00:00Z", 1, 79.0, 99.0, "Thunderstorm"),
            ],
        )
        # (d) Backfilled NBS MOS with synthetic available_at_utc = 14:00Z <= T, but fetched_at = fetched_ts!
        conn.executemany(
            """
            INSERT INTO mos_forecasts (
                station_icao, model, runtime_utc, available_at_utc, ftime_utc,
                tmp_f, txn_f, xnd_f, p06_pct, p12_pct, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KNYC", "NBS", "2026-12-15T12:00:00Z", "2026-12-15T14:00:00Z", "2026-12-15T18:00:00Z",
                 77.0, None, None, 98.0, None, fetched_ts),
                ("KNYC", "NBS", "2026-12-15T12:00:00Z", "2026-12-15T14:00:00Z", "2026-12-16T00:00:00Z",
                 74.0, 78.0, 1.5, 98.0, None, fetched_ts),
            ],
        )
        conn.commit()
        conn.close()

    # Adversarial: fetched strictly AFTER T1 (14:46Z > 14:30Z)
    _inject_forecasts(adv_db, fetched_ts="2026-12-15T14:46:00Z", nws_gen_ts="2026-12-15T14:45:00+00:00")
    # Control: fetched BEFORE T1 (14:20Z <= 14:30Z)
    _inject_forecasts(ctrl_db, fetched_ts="2026-12-15T14:20:00Z", nws_gen_ts="2026-12-15T14:15:00+00:00")

    base_pre = _precompute_portfolio_replay(base_db)
    adv_pre = _precompute_portfolio_replay(adv_db)
    ctrl_pre = _precompute_portfolio_replay(ctrl_db)

    bkt = "2026-12-15T14:30"
    # 1) Precomputed probabilities at T1 MUST be bit-for-bit identical between base and adversarial!
    assert adv_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)] == base_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)]
    assert adv_pre["raw_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)] == base_pre["raw_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)]

    # 2) Real portfolio & scaled replay decisions at T1 MUST be bit-for-bit identical!
    base_port = run_portfolio_backtest(base_db, initial_bankroll=500.0, precomputed=base_pre, record_decisions=True)
    adv_port = run_portfolio_backtest(adv_db, initial_bankroll=500.0, precomputed=adv_pre, record_decisions=True)
    assert _decision_at(adv_port, t_cutoff) == _decision_at(base_port, t_cutoff)

    base_sc = run_scaled_portfolio_backtest(base_db, initial_bankroll=50000.0, precomputed=base_pre, record_decisions=True)
    adv_sc = run_scaled_portfolio_backtest(adv_db, initial_bankroll=50000.0, precomputed=adv_pre, record_decisions=True)
    assert _decision_at(adv_sc, t_cutoff) == _decision_at(base_sc, t_cutoff)

    # 3) Stage 2 evaluation set MUST be identical at T1!
    base_s2 = run_stage2_backtest(base_db)
    adv_s2 = run_stage2_backtest(adv_db)
    assert adv_s2["calibration"] == base_s2["calibration"]

    # 4) Explicit point-in-time audit MUST report the blocked forecast runs!
    counts = adv_pre["point_in_time_audit"]["counts"]
    assert counts["open_meteo_runs_blocked_by_ingestion_lag"] >= 2
    assert counts["nws_forecasts_blocked_by_ingestion_lag"] >= 2
    assert counts["mos_forecasts_blocked_by_ingestion_lag"] >= 1

    # 5) Control proof (anti-vacuity): when fetched_at <= T1, probabilities DO shift dramatically!
    p_base_t52 = base_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)][0]["KXHIGHNY-26DEC15-T52"]
    p_ctrl_t52 = ctrl_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)][0]["KXHIGHNY-26DEC15-T52"]
    assert p_ctrl_t52 > p_base_t52 + 0.50

    p_base_rain = base_pre["raw_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)][0]["KXRAIN-26DEC15-NYC"]
    p_ctrl_rain = ctrl_pre["raw_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)][0]["KXRAIN-26DEC15-NYC"]
    assert p_ctrl_rain > p_base_rain + 0.50


# ---------------------------------------------------------------------------
# 2. Observation & DSM Ingestion Lag + 2-min METAR Lag + No +1m Slop
# ---------------------------------------------------------------------------


def test_adversarial_future_observations_and_dsm_invariance(tmp_path: Path) -> None:
    """Backfilled METARs, <2m lag METARs, +30s DSMs, and missing-fetched_at DSMs MUST NOT leak."""
    base_db = tmp_path / "base_obs.sqlite"
    adv_db = tmp_path / "adv_obs.sqlite"
    ctrl_db = tmp_path / "ctrl_obs.sqlite"

    for p in (base_db, adv_db, ctrl_db):
        _build_base_db(p)

    # Inject adversarial future-fetched observation + <2min METAR + +30s DSM + missing fetched_at DSM
    conn = sqlite3.connect(str(adv_db))
    conn.executemany(
        """
        INSERT INTO nws_observations (
            station_icao, obs_time_utc, fetched_at, temp_c, temp_f, precip_last_hour_mm, raw_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            # Backfilled 24h METAR: obs_time <= T1 - 2m, but fetched_at = 14:40Z > 14:30Z!
            ("KNYC", "2026-12-15T14:10:00Z", "2026-12-15T14:40:00Z", 20.0, 68.0, 5.0,
             "KNYC 151410Z 27008KT 5SM +RA RMK AO2 P0050 T02000100"),
            # Inside 2-minute METAR dissemination lag (14:29:00Z vs T1=14:30:00Z)
            ("KNYC", "2026-12-15T14:29:00Z", "2026-12-15T14:29:30Z", 21.0, 69.8, 5.0,
             "KNYC 151429Z 27008KT 5SM +RA RMK AO2 P0050 T02100100"),
        ],
    )
    conn.executemany(
        """
        INSERT INTO nws_dsm_reports (
            station_icao, target_date_lst, as_of_lst_hhmm, max_temp_f, min_temp_f, fetched_at, raw_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            # Inside old +1 minute slop (14:30:30Z vs T1=14:30:00Z): MUST BE BLOCKED!
            ("KNYC", "2026-12-15", "0900", 70.0, 30.0, "2026-12-15T14:30:30Z", "KNYC DS 0900 15/12 700830/ 300500//"),
            # Missing fetched_at (old fail-open bug!): MUST BE BLOCKED & REPORTED!
            ("KNYC", "2026-12-15", "0800", 71.0, 29.0, "", "KNYC DS 0800 15/12 710730/ 290500//"),
        ],
    )
    conn.commit()
    conn.close()

    # Control: valid observation + DSM strictly before T1
    conn_c = sqlite3.connect(str(ctrl_db))
    conn_c.execute(
        """
        INSERT INTO nws_observations (
            station_icao, obs_time_utc, fetched_at, temp_c, temp_f, precip_last_hour_mm, raw_text
        ) VALUES (
            'KNYC', '2026-12-15T14:10:00Z', '2026-12-15T14:15:00Z', 20.0, 68.0, 5.0,
            'KNYC 151410Z 27008KT 5SM +RA RMK AO2 P0050 T02000100'
        )
        """
    )
    conn_c.execute(
        """
        INSERT INTO nws_dsm_reports (
            station_icao, target_date_lst, as_of_lst_hhmm, max_temp_f, min_temp_f, fetched_at, raw_text
        ) VALUES (
            'KNYC', '2026-12-15', '0900', 68.0, 30.0, '2026-12-15T14:20:00Z', 'KNYC DS 0900 15/12 680830/ 300500//'
        )
        """
    )
    conn_c.commit()
    conn_c.close()

    base_pre = _precompute_portfolio_replay(base_db)
    adv_pre = _precompute_portfolio_replay(adv_db)
    ctrl_pre = _precompute_portfolio_replay(ctrl_db)

    bkt = "2026-12-15T14:30"
    assert adv_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)] == base_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)]
    assert adv_pre["raw_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)] == base_pre["raw_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)]
    assert adv_pre["dsm_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)] is False
    assert adv_pre["dsm_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)] is False

    counts = adv_pre["point_in_time_audit"]["counts"]
    assert counts["nws_observations_blocked_by_ingestion_lag"] >= 1
    assert counts["nws_dsm_blocked_by_ingestion_lag"] >= 1
    assert counts["nws_dsm_missing_or_invalid_timestamps"] >= 1

    # Control: when available before T1, rain locks to 0.995 and DSM confirms high=68F!
    assert ctrl_pre["raw_cache"][(("KXRAIN-26DEC15", "KNYC"), bkt)][0]["KXRAIN-26DEC15-NYC"] == pytest.approx(0.995)
    assert ctrl_pre["dsm_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)] is True


# ---------------------------------------------------------------------------
# 3. Settlement Availability & Calibration Selection Invariance
# ---------------------------------------------------------------------------


def test_adversarial_settlement_and_calibration_selection_invariance(tmp_path: Path) -> None:
    """Unsettled prior-date markets, fractional-second settlement_ts > T, future-fetched settlements,
    and backfilled/preliminary historical_cli_daily/historical_model_daily MUST NOT leak into calibration."""
    base_db = tmp_path / "base_cal.sqlite"
    adv_db = tmp_path / "adv_cal.sqlite"
    ctrl_db = tmp_path / "ctrl_cal.sqlite"

    for p in (base_db, adv_db, ctrl_db):
        _build_base_db(p)
        # Add prior-day ensemble runs for Dec 11..14 so calibration WOULD use them if eligible
        conn = sqlite3.connect(str(p))
        for day in ("2026-12-11", "2026-12-12", "2026-12-13", "2026-12-14"):
            init_ts = f"{day}T00:00:00Z"
            avail_ts = f"{day}T08:00:00Z"
            for stn in ("KNYC", "KLAX"):
                conn.execute(
                    """
                    INSERT INTO open_meteo_runs (
                        station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json
                    ) VALUES (?, 'ecmwf_aifs025_ensemble', ?, ?, ?, '{}')
                    """,
                    (stn, init_ts, avail_ts, avail_ts),
                )
                conn.executemany(
                    """
                    INSERT INTO open_meteo_daily_members (
                        station_icao, model_id, init_time_utc, target_date_lst, member_index,
                        max_temp_f, min_temp_f, precip_in, hours_count
                    ) VALUES (?, 'ecmwf_aifs025_ensemble', ?, ?, ?, ?, ?, 0.0, 24)
                    """,
                    [(stn, init_ts, day, i, 45.0 + (i % 3) * 0.5, 34.0) for i in range(10)],
                )
        # Also add an earlier high-res ecmwf_aifs025_single for Dec 15 so rolling model bias is active when eligible
        conn.execute(
            """
            INSERT INTO open_meteo_runs (
                station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json
            ) VALUES ('KNYC', 'ecmwf_aifs025_single', '2026-12-15T12:00:00Z', '2026-12-15T12:00:00Z', '2026-12-15T12:15:00Z', '{}')
            """
        )
        conn.execute(
            """
            INSERT INTO open_meteo_daily_members (
                station_icao, model_id, init_time_utc, target_date_lst, member_index,
                max_temp_f, min_temp_f, precip_in, hours_count
            ) VALUES ('KNYC', 'ecmwf_aifs025_single', '2026-12-15T12:00:00Z', '2026-12-15', 0, 45.0, 34.0, 0.0, 24)
            """
        )
        conn.commit()
        conn.close()

    # Adversarial injections (ALL strictly unavailable at T1 = 2026-12-15T14:30:00Z):
    conn = sqlite3.connect(str(adv_db))
    conn.executemany(
        """
        INSERT INTO settlements (
            market_ticker, event_ticker, series_ticker, station_icao, target_date,
            strike_type, floor_strike, cap_strike, result, expiration_value,
            settlement_ts, close_time, fetched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            # (a) Dec 14 LAX settles at 15:06Z > T1 (old -14h heuristic LEAKED this!)
            ("KXHIGHLAX-26DEC14-T50", "KXHIGHLAX-26DEC14", "KXHIGHLAX", "KLAX", "2026-12-14",
             "greater", 50.0, None, "yes", "55", "2026-12-15T15:06:40.857375Z", "2026-12-15T09:00:00Z", "2026-12-15T15:10:00Z"),
            # (b) Fractional-second settlement 0.5s AFTER T1 (old SQLite '.' < 'Z' LEAKED this!)
            ("KXHIGHNY-26DEC14-T50", "KXHIGHNY-26DEC14", "KXHIGHNY", "KNYC", "2026-12-14",
             "greater", 50.0, None, "yes", "55", "2026-12-15T14:30:00.500000Z", "2026-12-15T05:00:00Z", "2026-12-15T14:30:00.600000Z"),
            # (c) Dec 13 settled on Dec 14, but fetched_at is AFTER T1 (16:00Z > 14:30Z)!
            ("KXHIGHNY-26DEC13-T50", "KXHIGHNY-26DEC13", "KXHIGHNY", "KNYC", "2026-12-13",
             "greater", 50.0, None, "yes", "55", "2026-12-14T13:10:00Z", "2026-12-14T05:00:00Z", "2026-12-15T16:00:00Z"),
            # (d) Dec 12 settled on Dec 13, but fetched_at is AFTER T1!
            ("KXHIGHNY-26DEC12-T50", "KXHIGHNY-26DEC12", "KXHIGHNY", "KNYC", "2026-12-12",
             "greater", 50.0, None, "yes", "55", "2026-12-13T13:10:00Z", "2026-12-13T05:00:00Z", "2026-12-15T16:00:00Z"),
        ],
    )
    # (e) Backfilled historical_cli_daily + historical_model_daily (fetched Dec 16 > T1) with +8F warm bias!
    #     PLUS a preliminary same-day CLI for Dec 14 fetched on Dec 14 18:00Z (BEFORE LST day end 2026-12-15T05:00Z!)
    conn.executemany(
        "INSERT INTO historical_cli_daily (station_icao, target_date_lst, high_temp_f, low_temp_f, precip_in, fetched_at) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("KNYC", "2026-12-11", 53.0, 35.0, 0.0, "2026-12-16T15:54:00Z"),
            ("KNYC", "2026-12-12", 53.0, 35.0, 0.0, "2026-12-16T15:54:00Z"),
            ("KNYC", "2026-12-13", 53.0, 35.0, 0.0, "2026-12-16T15:54:00Z"),
            # Preliminary same-day CLI (fetched BEFORE Dec 14 LST ended at 2026-12-15T05:00Z!)
            ("KNYC", "2026-12-14", 55.0, 35.0, 0.0, "2026-12-14T18:00:00Z"),
        ],
    )
    conn.executemany(
        "INSERT INTO historical_model_daily (station_icao, model_id, target_date_lst, max_temp_f, min_temp_f, source, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("KNYC", "ecmwf_aifs025_single", "2026-12-11", 45.0, 35.0, "previous_day1", "2026-12-16T15:54:00Z"),
            ("KNYC", "ecmwf_aifs025_single", "2026-12-12", 45.0, 35.0, "previous_day1", "2026-12-16T15:54:00Z"),
            ("KNYC", "ecmwf_aifs025_single", "2026-12-13", 45.0, 35.0, "previous_day1", "2026-12-16T15:54:00Z"),
            ("KNYC", "ecmwf_aifs025_single", "2026-12-14", 45.0, 35.0, "previous_day1", "2026-12-14T18:00:00Z"),
        ],
    )
    conn.commit()
    conn.close()

    # Control: those exact same prior settlements & CLI/model history genuinely settled & ingested BEFORE T1
    conn_c = sqlite3.connect(str(ctrl_db))
    conn_c.executemany(
        """
        INSERT INTO settlements (
            market_ticker, event_ticker, series_ticker, station_icao, target_date,
            strike_type, floor_strike, cap_strike, result, expiration_value,
            settlement_ts, close_time, fetched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("KXHIGHNY-26DEC12-T50", "KXHIGHNY-26DEC12", "KXHIGHNY", "KNYC", "2026-12-12",
             "greater", 50.0, None, "yes", "55", "2026-12-13T13:10:00Z", "2026-12-13T05:00:00Z", "2026-12-13T13:15:00Z"),
            ("KXHIGHNY-26DEC13-T50", "KXHIGHNY-26DEC13", "KXHIGHNY", "KNYC", "2026-12-13",
             "greater", 50.0, None, "yes", "55", "2026-12-14T13:10:00Z", "2026-12-14T05:00:00Z", "2026-12-14T13:15:00Z"),
            ("KXHIGHNY-26DEC14-T50", "KXHIGHNY-26DEC14", "KXHIGHNY", "KNYC", "2026-12-14",
             "greater", 50.0, None, "yes", "55", "2026-12-15T13:10:00Z", "2026-12-15T05:00:00Z", "2026-12-15T13:15:00Z"),
        ],
    )
    conn_c.executemany(
        "INSERT INTO historical_cli_daily (station_icao, target_date_lst, high_temp_f, low_temp_f, precip_in, fetched_at) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("KNYC", "2026-12-11", 53.0, 35.0, 0.0, "2026-12-12T14:00:00Z"),
            ("KNYC", "2026-12-12", 53.0, 35.0, 0.0, "2026-12-13T14:00:00Z"),
            ("KNYC", "2026-12-13", 53.0, 35.0, 0.0, "2026-12-14T14:00:00Z"),
        ],
    )
    conn_c.executemany(
        "INSERT INTO historical_model_daily (station_icao, model_id, target_date_lst, max_temp_f, min_temp_f, source, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("KNYC", "ecmwf_aifs025_single", "2026-12-11", 45.0, 35.0, "previous_day1", "2026-12-12T14:00:00Z"),
            ("KNYC", "ecmwf_aifs025_single", "2026-12-12", 45.0, 35.0, "previous_day1", "2026-12-13T14:00:00Z"),
            ("KNYC", "ecmwf_aifs025_single", "2026-12-13", 45.0, 35.0, "previous_day1", "2026-12-14T14:00:00Z"),
        ],
    )
    conn_c.commit()
    conn_c.close()

    base_pre = _precompute_portfolio_replay(base_db)
    adv_pre = _precompute_portfolio_replay(adv_db)
    ctrl_pre = _precompute_portfolio_replay(ctrl_db)

    bkt = "2026-12-15T14:30"
    assert adv_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)] == base_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)]

    counts = adv_pre["point_in_time_audit"]["counts"]
    assert counts["calibration_settlements_blocked_by_settlement_ts"] >= 2
    assert counts["calibration_settlements_blocked_by_fetched_at"] >= 2
    assert counts["historical_bias_blocked_by_ingestion_lag"] >= 3
    assert counts["historical_bias_blocked_preliminary_cli"] >= 1

    # Control: when genuinely settled & fetched <= T1, warm bias shifts P(T52) strictly higher
    # and P(T42) strictly lower (anti-vacuity proof that the prior rows are genuinely load-bearing)!
    p_base_t52 = base_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)][0]["KXHIGHNY-26DEC15-T52"]
    p_ctrl_t52 = ctrl_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)][0]["KXHIGHNY-26DEC15-T52"]
    p_base_t42 = base_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)][0]["KXHIGHNY-26DEC15-T42"]
    p_ctrl_t42 = ctrl_pre["raw_cache"][(("KXHIGHNY-26DEC15", "KNYC"), bkt)][0]["KXHIGHNY-26DEC15-T42"]
    assert p_ctrl_t52 > p_base_t52 * 2.5
    assert p_ctrl_t42 < p_base_t42 * 0.5


# ---------------------------------------------------------------------------
# 4. Causal Execution, Markout Deferral, Future Outcome & Close-Time Invariance
# ---------------------------------------------------------------------------


def test_causal_markout_deferral_future_snapshot_and_outcome_invariance(tmp_path: Path) -> None:
    """Mutating future snapshots (> T1), future markout jumps, future outcomes, or later close_time
    MUST NOT alter ANY decision, ladder, throttle status, or cash state at T1."""
    t1 = "2026-12-15T14:30:00Z"
    base_db = tmp_path / "base_exec.sqlite"
    adv_db = tmp_path / "adv_exec.sqlite"

    for p in (base_db, adv_db):
        _build_base_db(p)

    # Add a second temp market at T1 with a tight markout profile (min_samples=1) to verify
    # that candidate #1's future T2 mid-price jump CANNOT throttle candidate #2 during T1!
    for p in (base_db, adv_db):
        conn = sqlite3.connect(str(p))
        conn.execute(
            """
            INSERT INTO open_meteo_runs (
                station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json
            ) VALUES ('KLAX', 'ecmwf_aifs025_ensemble', '2026-12-15T00:00:00Z', '2026-12-15T08:30:00Z', '2026-12-15T09:00:00Z', '{}')
            """
        )
        conn.executemany(
            """
            INSERT INTO open_meteo_daily_members (
                station_icao, model_id, init_time_utc, target_date_lst, member_index,
                max_temp_f, min_temp_f, precip_in, hours_count
            ) VALUES ('KLAX', 'ecmwf_aifs025_ensemble', '2026-12-15T00:00:00Z', '2026-12-15', ?, ?, 50.0, 0.0, 24)
            """,
            [(i, 64.5 + (i % 3) * 0.5) for i in range(20)],
        )
        conn.executemany(
            """
            INSERT INTO settlements (
                market_ticker, event_ticker, series_ticker, station_icao, target_date,
                strike_type, floor_strike, cap_strike, result, expiration_value,
                settlement_ts, close_time, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KXHIGHLAX-26DEC15-T62", "KXHIGHLAX-26DEC15", "KXHIGHLAX", "KLAX", "2026-12-15",
                 "less", None, 62.0, "no", "65", "2026-12-16T15:10:00Z", "2026-12-16T08:59:00Z", "2026-12-16T15:15:00Z"),
                ("KXHIGHLAX-26DEC15-B65.5", "KXHIGHLAX-26DEC15", "KXHIGHLAX", "KLAX", "2026-12-15",
                 "between", 62.0, 72.0, "yes", "65", "2026-12-16T15:10:00Z", "2026-12-16T08:59:00Z", "2026-12-16T15:15:00Z"),
                ("KXHIGHLAX-26DEC15-T72", "KXHIGHLAX-26DEC15", "KXHIGHLAX", "KLAX", "2026-12-15",
                 "greater", 72.0, None, "no", "65", "2026-12-16T15:10:00Z", "2026-12-16T08:59:00Z", "2026-12-16T15:15:00Z"),
            ],
        )
        conn.executemany(
            """
            INSERT INTO market_snapshots (
                market_ticker, event_ticker, series_ticker, snapshot_ts, close_time,
                yes_bid_dollars, yes_ask_dollars, yes_bid_size_fp, yes_ask_size_fp, volume_fp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KXHIGHLAX-26DEC15-T62", "KXHIGHLAX-26DEC15", "KXHIGHLAX", t1, "2026-12-16T08:59:00Z", 0.10, 0.12, 40.0, 40.0, 100.0),
                ("KXHIGHLAX-26DEC15-B65.5", "KXHIGHLAX-26DEC15", "KXHIGHLAX", t1, "2026-12-16T08:59:00Z", 0.78, 0.82, 40.0, 40.0, 100.0),
                ("KXHIGHLAX-26DEC15-T72", "KXHIGHLAX-26DEC15", "KXHIGHLAX", t1, "2026-12-16T08:59:00Z", 0.08, 0.19, 30.0, 40.0, 100.0),
                ("KXHIGHLAX-26DEC15-T62", "KXHIGHLAX-26DEC15", "KXHIGHLAX", "2026-12-15T15:00:00Z", "2026-12-16T08:59:00Z", 0.10, 0.12, 40.0, 40.0, 100.0),
                ("KXHIGHLAX-26DEC15-B65.5", "KXHIGHLAX-26DEC15", "KXHIGHLAX", "2026-12-15T15:00:00Z", "2026-12-16T08:59:00Z", 0.78, 0.82, 40.0, 40.0, 100.0),
                ("KXHIGHLAX-26DEC15-T72", "KXHIGHLAX-26DEC15", "KXHIGHLAX", "2026-12-15T15:00:00Z", "2026-12-16T08:59:00Z", 0.08, 0.19, 30.0, 40.0, 130.0),
            ],
        )
        conn.commit()
        conn.close()

    # In adv_db, adversarially mutate EVERYTHING strictly AFTER T1:
    # 1. Massive toxic price spike at T2 = 15:00Z on NYC-T52 (0.80/0.86 -> -0.64 markout!)
    # 2. Flip future settlement outcomes (yes <-> no) & expiration_value on Dec 16!
    # 3. Set T1 close_time = NULL on both DBs for KXRAIN, then populate T2 close_time ONLY in adv_db
    #    (proving T2's close_time does NOT backfill into T1!)
    for p in (base_db, adv_db):
        c = sqlite3.connect(str(p))
        c.execute(
            "UPDATE market_snapshots SET close_time = NULL WHERE market_ticker = 'KXRAIN-26DEC15-NYC' AND snapshot_ts = ?",
            (t1,),
        )
        c.commit()
        c.close()

    c_base = sqlite3.connect(str(base_db))
    c_base.execute(
        "UPDATE market_snapshots SET close_time = NULL WHERE market_ticker = 'KXRAIN-26DEC15-NYC' AND snapshot_ts = '2026-12-15T15:00:00Z'"
    )
    c_base.commit()
    c_base.close()

    c_adv = sqlite3.connect(str(adv_db))
    c_adv.execute(
        """
        UPDATE market_snapshots
        SET yes_bid_dollars = 0.80, yes_ask_dollars = 0.86, volume_fp = 500.0
        WHERE market_ticker = 'KXHIGHNY-26DEC15-T52' AND snapshot_ts = '2026-12-15T15:00:00Z'
        """
    )
    c_adv.execute(
        """
        UPDATE settlements
        SET result = CASE WHEN result = 'yes' THEN 'no' ELSE 'yes' END,
            expiration_value = '99'
        WHERE target_date = '2026-12-15'
        """
    )
    c_adv.commit()
    c_adv.close()

    # Use markout_min_samples=1 so a single leaked future toxic markout WOULD immediately DISABLE TEMP_LONGSHOT_SELL!
    sensitive_prof = ScalingProfile(
        ladder_levels=2,
        markout_min_samples=1,
        markout_warn_cents=-0.01,
        markout_severe_cents=-0.02,
        markout_disable_cents=-0.05,
    )
    base_sc = run_scaled_portfolio_backtest(
        base_db, initial_bankroll=50000.0, profile=sensitive_prof, record_decisions=True
    )
    adv_sc = run_scaled_portfolio_backtest(
        adv_db, initial_bankroll=50000.0, profile=sensitive_prof, record_decisions=True
    )

    # At T1 = 14:30Z, BOTH NYC-T52 and LAX-T72 MUST have HEALTHY throttle and identical ladders!
    d_base_t1 = _decision_at(base_sc, t1)
    d_adv_t1 = _decision_at(adv_sc, t1)
    assert d_adv_t1 == d_base_t1
    assert all(o["throttle_status"] == "HEALTHY" for o in d_adv_t1["submitted_orders"])

    # At T2 = 15:00Z (strictly AFTER the 15:00Z toxic markout actually happened!), adv_sc DOES throttle!
    d_adv_t2 = _decision_at(adv_sc, "2026-12-15T15:00:00Z")
    temp_t2 = [o for o in d_adv_t2["submitted_orders"] if o["segment"] == "TEMP_LONGSHOT_SELL"]
    assert temp_t2 and all(o["throttle_status"] == "DISABLED" for o in temp_t2)

    # Portfolio backtest decisions at T1 MUST also be bit-for-bit identical!
    base_pt = run_portfolio_backtest(base_db, initial_bankroll=100.0, record_decisions=True)
    adv_pt = run_portfolio_backtest(adv_db, initial_bankroll=100.0, record_decisions=True)
    assert _decision_at(adv_pt, t1) == _decision_at(base_pt, t1)


def test_stage2_event_shrinkage_does_not_mix_later_bracket_timestamps(tmp_path: Path) -> None:
    """In run_stage2_backtest, a bracket whose first snapshot arrives at T2 > T1 must NOT leak
    its bid/ask into an earlier bracket's event-level shrinkage at T1."""
    db_a = tmp_path / "s2_a.sqlite"
    db_b = tmp_path / "s2_b.sqlite"
    for p in (db_a, db_b):
        _build_base_db(p)

    # Add a 4th bracket appearing ONLY at T2 = 15:00Z in db_b with extreme quotes
    conn = sqlite3.connect(str(db_b))
    conn.execute(
        """
        INSERT INTO settlements (
            market_ticker, event_ticker, series_ticker, station_icao, target_date,
            strike_type, floor_strike, cap_strike, result, expiration_value,
            settlement_ts, close_time, fetched_at
        ) VALUES (
            'KXHIGHNY-26DEC15-T60', 'KXHIGHNY-26DEC15', 'KXHIGHNY', 'KNYC', '2026-12-15',
            'greater', 60.0, NULL, 'no', '45', '2026-12-16T13:10:00Z', '2026-12-16T04:59:00Z', '2026-12-16T13:15:00Z'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO market_snapshots (
            market_ticker, event_ticker, series_ticker, snapshot_ts, close_time,
            yes_bid_dollars, yes_ask_dollars, yes_bid_size_fp, yes_ask_size_fp, volume_fp
        ) VALUES (
            'KXHIGHNY-26DEC15-T60', 'KXHIGHNY-26DEC15', 'KXHIGHNY', '2026-12-15T15:00:00Z', '2026-12-16T04:59:00Z',
            0.90, 0.95, 50.0, 50.0, 100.0
        )
        """
    )
    conn.commit()
    conn.close()

    conn_a = _open_readonly_sqlite(db_a)
    conn_b = _open_readonly_sqlite(db_b)
    try:
        items_a = _load_settled_evaluation_set(conn_a, audit=_PointInTimeAudit())
        items_b = _load_settled_evaluation_set(conn_b, audit=_PointInTimeAudit())
    finally:
        conn_a.close()
        conn_b.close()

    map_a = {x.market_ticker: x for x in items_a if x.snapshot_ts == "2026-12-15T14:30:00Z"}
    map_b = {x.market_ticker: x for x in items_b if x.snapshot_ts == "2026-12-15T14:30:00Z"}
    assert set(map_a.keys()) == set(map_b.keys())
    for tk in map_a:
        assert map_b[tk].model_prob == map_a[tk].model_prob


# ---------------------------------------------------------------------------
# 5. Unsupported Data Explicitly Reported, Zero Invented Timestamps, Read-Only DB
# ---------------------------------------------------------------------------


def test_unsupported_data_reported_explicitly_no_invented_timestamps_and_readonly_db(tmp_path: Path) -> None:
    """Missing settlement_ts, missing timezone, naive timestamps, post-settlement snapshots, and
    orphan Open-Meteo members MUST be excluded without inventing timestamps and reported explicitly."""
    db = tmp_path / "unsupported.sqlite"
    _build_base_db(db)

    conn = sqlite3.connect(str(db))
    # 1. Settled market missing settlement_ts (MUST NOT invent settlement_ts = close_time!)
    conn.execute(
        """
        INSERT INTO settlements (
            market_ticker, event_ticker, series_ticker, station_icao, target_date,
            strike_type, floor_strike, cap_strike, result, expiration_value,
            settlement_ts, close_time, fetched_at
        ) VALUES (
            'KXHIGHNY-26DEC15-MISSING-STS', 'KXHIGHNY-26DEC15-NOSTS', 'KXHIGHNY', 'KNYC', '2026-12-15',
            'greater', 52.0, NULL, 'no', '45', NULL, '2026-12-16T04:59:00Z', '2026-12-16T13:15:00Z'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO market_snapshots (
            market_ticker, event_ticker, series_ticker, snapshot_ts, close_time,
            yes_bid_dollars, yes_ask_dollars, yes_bid_size_fp, yes_ask_size_fp, volume_fp
        ) VALUES (
            'KXHIGHNY-26DEC15-MISSING-STS', 'KXHIGHNY-26DEC15-NOSTS', 'KXHIGHNY', '2026-12-15T14:30:00Z', '2026-12-16T04:59:00Z',
            0.08, 0.20, 30.0, 40.0, 100.0
        )
        """
    )
    # 2. Settled market whose station has NO timezone in station_mappings (MUST NOT invent America/New_York!)
    conn.execute(
        """
        INSERT INTO settlements (
            market_ticker, event_ticker, series_ticker, station_icao, target_date,
            strike_type, floor_strike, cap_strike, result, expiration_value,
            settlement_ts, close_time, fetched_at
        ) VALUES (
            'KXHIGHUNK-26DEC15-T50', 'KXHIGHUNK-26DEC15', 'KXHIGHNY', 'KUNK', '2026-12-15',
            'greater', 50.0, NULL, 'no', '45', '2026-12-16T13:10:00Z', '2026-12-16T04:59:00Z', '2026-12-16T13:15:00Z'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO market_snapshots (
            market_ticker, event_ticker, series_ticker, snapshot_ts, close_time,
            yes_bid_dollars, yes_ask_dollars, yes_bid_size_fp, yes_ask_size_fp, volume_fp
        ) VALUES (
            'KXHIGHUNK-26DEC15-T50', 'KXHIGHUNK-26DEC15', 'KXHIGHNY', '2026-12-15T14:30:00Z', '2026-12-16T04:59:00Z',
            0.08, 0.20, 30.0, 40.0, 100.0
        )
        """
    )
    # 3. Naive snapshot_ts, post-close snapshot, and post-settlement snapshot
    conn.executemany(
        """
        INSERT INTO market_snapshots (
            market_ticker, event_ticker, series_ticker, snapshot_ts, close_time,
            yes_bid_dollars, yes_ask_dollars, yes_bid_size_fp, yes_ask_size_fp, volume_fp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("KXHIGHNY-26DEC15-T52", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-15T14:45:00", "2026-12-16T04:59:00Z", 0.08, 0.20, 10.0, 10.0, 105.0),
            ("KXHIGHNY-26DEC15-T52", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-16T06:00:00Z", "2026-12-16T04:59:00Z", 0.08, 0.20, 10.0, 10.0, 140.0),
            ("KXHIGHNY-26DEC15-T52", "KXHIGHNY-26DEC15", "KXHIGHNY", "2026-12-16T13:15:00Z", "2026-12-16T04:59:00Z", 0.01, 0.02, 10.0, 10.0, 150.0),
        ],
    )
    # 4. Orphan open_meteo_daily_members row (no matching open_meteo_runs row) + naive fetched_at run
    conn.execute(
        """
        INSERT INTO open_meteo_daily_members (
            station_icao, model_id, init_time_utc, target_date_lst, member_index,
            max_temp_f, min_temp_f, precip_in, hours_count
        ) VALUES ('KNYC', 'orphan_model', '2026-12-15T06:00:00Z', '2026-12-15', 0, 90.0, 70.0, 2.0, 24)
        """
    )
    conn.execute(
        """
        INSERT INTO open_meteo_runs (
            station_icao, model_id, init_time_utc, availability_time_utc, fetched_at, hourly_json
        ) VALUES ('KNYC', 'naive_model', '2026-12-15T06:00:00Z', '2026-12-15T07:00:00Z', '2026-12-15T07:05:00', '{}')
        """
    )
    conn.commit()
    conn.close()

    # Checkpoint WAL and hash the DB file to verify backtest NEVER mutates SQLite
    c_chk = sqlite3.connect(str(db))
    c_chk.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c_chk.execute("PRAGMA journal_mode = DELETE")
    c_chk.close()
    digest_before = hashlib.sha256(db.read_bytes()).hexdigest()

    pre = _precompute_portfolio_replay(db)
    assert "KXHIGHNY-26DEC15-MISSING-STS" not in pre["mkt_meta"]
    assert "KXHIGHUNK-26DEC15-T50" not in pre["mkt_meta"]

    audit = pre["point_in_time_audit"]
    counts = audit["counts"]
    assert counts["settlements_missing_or_invalid_settlement_ts"] == 1
    assert counts["settlements_missing_or_invalid_timezone"] == 1
    assert counts["snapshots_missing_or_invalid_ts"] == 1
    assert counts["snapshots_at_or_after_close"] == 1
    assert counts["snapshots_at_or_after_settlement"] == 1
    assert counts["open_meteo_orphan_members"] == 1
    assert counts["open_meteo_missing_or_invalid_timestamps"] == 1
    assert len(audit["unsupported_data_notes"]) >= 6

    # Verify read-only SQLite guarantee (zero mutation) and markdown audit rendering
    s2 = run_stage2_backtest(db)
    sc = run_scaled_portfolio_backtest(db, initial_bankroll=50000.0, precomputed=pre)
    assert "Point-in-Time Data Availability Audit" in format_backtest_markdown(s2)
    assert "Point-in-Time Data Availability Audit" in format_scaled_backtest_markdown(sc)

    digest_after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert digest_after == digest_before

    # Direct verification that _open_readonly_sqlite refuses writes
    ro_conn = _open_readonly_sqlite(db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("DELETE FROM series")
    finally:
        ro_conn.close()


def test_later_listed_bracket_cannot_change_earlier_probability(tmp_path):
    path = tmp_path / "listing.sqlite"
    _build_base_db(path)
    ticker = "KXHIGHNY-26DEC15-T52"
    event = ("KXHIGHNY-26DEC15", "KNYC")
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM market_snapshots WHERE market_ticker=? AND snapshot_ts=?",
                   (ticker, "2026-12-15T14:30:00Z"))
    later = _precompute_portfolio_replay(path)["raw_cache"]
    assert ticker not in later[(event, "2026-12-15T14:30")][0]
    assert ticker in later[(event, "2026-12-15T15:00")][0]
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM settlements WHERE market_ticker=?", (ticker,))
    absent = _precompute_portfolio_replay(path)["raw_cache"]
    assert later[(event, "2026-12-15T14:30")] == absent[(event, "2026-12-15T14:30")]


def test_pilot_never_seeds_forecast_cache_from_rejected_collection(tmp_path):
    path = tmp_path/"pilot.db"
    _build_base_db(path)
    with sqlite3.connect(path) as db:
        db.execute("""INSERT INTO collector_runs(started_at,finished_at,status,markets_logged,mode)
                      VALUES('2026-12-15T15:00:04Z','2026-12-15T15:02:00Z','succeeded',4,'collect')""")
    all_rows = _precompute_portfolio_replay(path)
    verified = _precompute_portfolio_replay(path, pricing_max_age=600)
    assert verified["sweeps_by_ts"] == all_rows["sweeps_by_ts"]
    assert verified["raw_cache"] and set(verified["raw_cache"]) < set(all_rows["raw_cache"])
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM market_snapshots WHERE snapshot_ts='2026-12-15T14:30:00Z'")
    control = _precompute_portfolio_replay(path)
    assert verified["raw_cache"] == control["raw_cache"]
    assert verified["dsm_cache"] == control["dsm_cache"]
