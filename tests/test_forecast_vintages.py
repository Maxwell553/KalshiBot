"""Isolated offline tests for Open-Meteo, MOS, and DSM forecast receipt vintages.

Verifies that:
- Identical repolls (including reordered JSON keys or empty/null partial fields) preserve original `fetched_at`.
- Late additions or revisions to `open_meteo_daily_members` on an existing run and `hourly_json` revisions
  (longer, equal-length, or shorter) conservatively advance `open_meteo_runs.fetched_at` so late changes
  cannot be seen as-of earlier.
- MOS and DSM corrections / late-filled fields preserve newer actual content and advance `fetched_at`
  without falsely backdating the revision.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kalshi_weather.backtest import _AsOfDataIndex, _PointInTimeAudit
from kalshi_weather.storage import WeatherStorage
from kalshi_weather.weather_open_meteo import DailyMemberSummary


def _dt(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(timezone.utc)


def _member(
    *,
    station_icao: str = "KNYC",
    model_id: str = "gfs_hrrr",
    init_time_utc: str = "2026-12-15T10:00:00Z",
    target_date_lst: str = "2026-12-15",
    member_index: int = 0,
    max_temp_f: float | None = 48.0,
    min_temp_f: float | None = 34.0,
    precip_in: float | None = 0.0,
    hours_count: int = 24,
) -> DailyMemberSummary:
    return DailyMemberSummary(
        station_icao=station_icao,
        model_id=model_id,
        init_time_utc=init_time_utc,
        target_date_lst=target_date_lst,
        member_index=member_index,
        max_temp_f=max_temp_f,
        min_temp_f=min_temp_f,
        precip_in=precip_in,
        hours_count=hours_count,
    )


# ---------------------------------------------------------------------------
# 1. Open-Meteo: Identical Repolls vs Late Member Additions & Revisions
# ---------------------------------------------------------------------------


def test_open_meteo_identical_repolls_and_empty_hourly_preserve_original_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1, t2 = "2026-12-15T10:05:00Z", "2026-12-15T10:45:00Z"
    now = t1
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)

    hourly_v1 = {"time": ["2026-12-15T10:00", "2026-12-15T11:00"], "temperature_2m": [46.0, 48.0]}
    hourly_reordered = {"temperature_2m": [46.0, 48.0], "time": ["2026-12-15T10:00", "2026-12-15T11:00"]}
    m0 = _member(max_temp_f=48.0, min_temp_f=34.0, precip_in=0.0)

    with WeatherStorage(tmp_path / "om_identical.sqlite") as db:
        n1 = db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="gfs_hrrr",
            init_time_utc="2026-12-15T10:00:00Z",
            availability_time_utc="2026-12-15T10:00:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=1,
            forecast_days=3,
            hourly_payload=hourly_v1,
            daily_summaries=[m0],
        )
        assert n1 == 1

        now = t2
        # Identical repoll with reordered dict keys -> preserves fetched_at = t1
        n2 = db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="gfs_hrrr",
            init_time_utc="2026-12-15T10:00:00Z",
            availability_time_utc="2026-12-15T10:00:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=1,
            forecast_days=3,
            hourly_payload=hourly_reordered,
            daily_summaries=[m0],
        )
        assert n2 == 0

        # Empty hourly repoll + partial-None member must NOT clobber hourly_json or bump fetched_at
        n3 = db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="gfs_hrrr",
            init_time_utc="2026-12-15T10:00:00Z",
            availability_time_utc=None,
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=1,
            forecast_days=3,
            hourly_payload={},
            daily_summaries=[_member(max_temp_f=48.0, min_temp_f=None, precip_in=None)],
        )
        assert n3 == 0

        row = db.conn.execute(
            "SELECT availability_time_utc, fetched_at, hourly_json FROM open_meteo_runs"
        ).fetchone()
        assert row["fetched_at"] == t1
        assert row["availability_time_utc"] == "2026-12-15T10:00:00Z"
        assert json.loads(row["hourly_json"]) == hourly_v1

        mrow = db.conn.execute(
            "SELECT max_temp_f, min_temp_f, precip_in FROM open_meteo_daily_members"
        ).fetchone()
        assert (mrow["max_temp_f"], mrow["min_temp_f"], mrow["precip_in"]) == (48.0, 34.0, 0.0)


def test_open_meteo_late_daily_member_addition_advances_fetched_at_and_blocks_earlier_asof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1, t_mid, t2 = "2026-12-15T10:05:00Z", "2026-12-15T10:30:00Z", "2026-12-15T11:00:00Z"
    now = t1
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)

    hourly = {"time": ["2026-12-15T10:00"], "temperature_2m": [46.0]}
    m_day1 = _member(
        model_id="ecmwf_aifs025_ensemble",
        init_time_utc="2026-12-15T00:00:00Z",
        target_date_lst="2026-12-15",
        member_index=0,
        max_temp_f=48.0,
    )
    m_late = _member(
        model_id="ecmwf_aifs025_ensemble",
        init_time_utc="2026-12-15T00:00:00Z",
        target_date_lst="2026-12-16",
        member_index=0,
        max_temp_f=62.0,
    )

    with WeatherStorage(tmp_path / "om_late_member.sqlite") as db:
        db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="ecmwf_aifs025_ensemble",
            init_time_utc="2026-12-15T00:00:00Z",
            availability_time_utc="2026-12-15T08:30:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=1,
            forecast_days=2,
            hourly_payload=hourly,
            daily_summaries=[m_day1],
        )
        assert db.conn.execute("SELECT fetched_at FROM open_meteo_runs").fetchone()[0] == t1

        # Late addition of target_date 2026-12-16 on the SAME existing run with identical hourly_json
        now = t2
        updated = db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="ecmwf_aifs025_ensemble",
            init_time_utc="2026-12-15T00:00:00Z",
            availability_time_utc="2026-12-15T08:30:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=1,
            forecast_days=3,
            hourly_payload=hourly,
            daily_summaries=[m_day1, m_late],
        )
        assert updated == 1
        assert db.conn.execute("SELECT fetched_at FROM open_meteo_runs").fetchone()[0] == t2

        # Conservative point-in-time check: at t_mid (between t1 and t2), the late member MUST NOT be visible!
        asof = _AsOfDataIndex(db.conn, _PointInTimeAudit())
        early_view = asof.load_ensemble_members(
            station_icao="KNYC", target_date_lst="2026-12-16", as_of_dt=_dt(t_mid)
        )
        assert early_view["max_temp_f"] == []

        # The stored receipt is truncated to seconds. Only the next second is certain.
        assert asof.load_ensemble_members(
            station_icao="KNYC", target_date_lst="2026-12-16", as_of_dt=_dt(t2)
        )["max_temp_f"] == []
        late_view = asof.load_ensemble_members(
            station_icao="KNYC", target_date_lst="2026-12-16", as_of_dt=_dt(t2) + timedelta(seconds=1)
        )
        assert late_view["max_temp_f"] == [62.0]


def test_open_meteo_member_revision_and_shorter_equal_longer_hourly_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1 = "2026-12-15T10:05:00Z"
    t2 = "2026-12-15T10:20:00Z"
    t3 = "2026-12-15T10:35:00Z"
    t4 = "2026-12-15T10:50:00Z"
    t5 = "2026-12-15T11:05:00Z"
    now = t1
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)

    h_v1 = {"time": ["2026-12-15T15:00"], "temperature_2m": [50.12]}
    h_shorter = {"time": ["2026-12-15T15:00"], "temperature_2m": [65.0]}  # shorter JSON string than 50.12
    h_equal = {"time": ["2026-12-15T15:00"], "temperature_2m": [72.5]}  # equal JSON string length to 65.0
    h_longer = {"time": ["2026-12-15T15:00", "2026-12-15T16:00"], "temperature_2m": [72.5, 74.0]}

    with WeatherStorage(tmp_path / "om_revisions.sqlite") as db:
        db.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="gfs_hrrr",
            init_time_utc="2026-12-15T10:00:00Z",
            availability_time_utc="2026-12-15T10:00:00Z",
            latitude=40.78,
            longitude=-73.97,
            elevation_m=30.0,
            member_count=1,
            forecast_days=3,
            hourly_payload=h_v1,
            daily_summaries=[_member(max_temp_f=50.12)],
        )

        # 1) Shorter hourly_json revision MUST update hourly_json and advance fetched_at to t2
        now = t2
        assert (
            db.insert_open_meteo_run(
                station_icao="KNYC",
                model_id="gfs_hrrr",
                init_time_utc="2026-12-15T10:00:00Z",
                availability_time_utc="2026-12-15T10:00:00Z",
                latitude=40.78,
                longitude=-73.97,
                elevation_m=30.0,
                member_count=1,
                forecast_days=3,
                hourly_payload=h_shorter,
                daily_summaries=[_member(max_temp_f=50.12)],
            )
            == 1
        )
        r = db.conn.execute("SELECT fetched_at, hourly_json FROM open_meteo_runs").fetchone()
        assert r["fetched_at"] == t2
        assert json.loads(r["hourly_json"]) == h_shorter

        # 2) Equal-length hourly_json revision MUST update hourly_json and advance fetched_at to t3
        now = t3
        assert (
            db.insert_open_meteo_run(
                station_icao="KNYC",
                model_id="gfs_hrrr",
                init_time_utc="2026-12-15T10:00:00Z",
                availability_time_utc="2026-12-15T10:00:00Z",
                latitude=40.78,
                longitude=-73.97,
                elevation_m=30.0,
                member_count=1,
                forecast_days=3,
                hourly_payload=h_equal,
                daily_summaries=[_member(max_temp_f=50.12)],
            )
            == 1
        )
        r = db.conn.execute("SELECT fetched_at, hourly_json FROM open_meteo_runs").fetchone()
        assert r["fetched_at"] == t3
        assert json.loads(r["hourly_json"]) == h_equal

        # 3) Longer hourly_json revision MUST update hourly_json and advance fetched_at to t4
        now = t4
        assert (
            db.insert_open_meteo_run(
                station_icao="KNYC",
                model_id="gfs_hrrr",
                init_time_utc="2026-12-15T10:00:00Z",
                availability_time_utc="2026-12-15T10:00:00Z",
                latitude=40.78,
                longitude=-73.97,
                elevation_m=30.0,
                member_count=1,
                forecast_days=3,
                hourly_payload=h_longer,
                daily_summaries=[_member(max_temp_f=50.12)],
            )
            == 1
        )
        r = db.conn.execute("SELECT fetched_at, hourly_json FROM open_meteo_runs").fetchone()
        assert r["fetched_at"] == t4
        assert json.loads(r["hourly_json"]) == h_longer

        # 4) Daily member value revision (with identical hourly_json) MUST update member and advance fetched_at to t5
        now = t5
        assert (
            db.insert_open_meteo_run(
                station_icao="KNYC",
                model_id="gfs_hrrr",
                init_time_utc="2026-12-15T10:00:00Z",
                availability_time_utc="2026-12-15T10:00:00Z",
                latitude=40.78,
                longitude=-73.97,
                elevation_m=30.0,
                member_count=1,
                forecast_days=3,
                hourly_payload=h_longer,
                daily_summaries=[_member(max_temp_f=74.0)],
            )
            == 1
        )
        assert db.conn.execute("SELECT fetched_at FROM open_meteo_runs").fetchone()[0] == t5
        assert db.conn.execute("SELECT max_temp_f FROM open_meteo_daily_members").fetchone()[0] == 74.0

        # Replay strictly before t5 (e.g. t4) MUST NOT see the revised 74.0 run!
        asof = _AsOfDataIndex(db.conn, _PointInTimeAudit())
        before_rev = asof.load_ensemble_members(
            station_icao="KNYC", target_date_lst="2026-12-15", as_of_dt=_dt(t4)
        )
        assert before_rev["highres_max_f"] == {}
        assert asof.load_ensemble_members(
            station_icao="KNYC", target_date_lst="2026-12-15", as_of_dt=_dt(t5)
        )["highres_max_f"] == {}
        at_rev = asof.load_ensemble_members(
            station_icao="KNYC", target_date_lst="2026-12-15", as_of_dt=_dt(t5) + timedelta(seconds=1)
        )
        assert at_rev["highres_max_f"]["gfs_hrrr"] == 74.0


# ---------------------------------------------------------------------------
# 2. MOS Forecasts: Identical Repolls vs Corrections & Late-Filled Fields
# ---------------------------------------------------------------------------


def test_mos_identical_repoll_preserves_receipt_and_correction_advances_without_backdating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1, t2, t3 = "2026-12-15T14:05:00Z", "2026-12-15T14:35:00Z", "2026-12-15T15:10:00Z"
    now = t1
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)

    row_a = {
        "station_icao": "KNYC",
        "model": "NBS",
        "runtime_utc": "2026-12-15T12:00:00Z",
        "available_at_utc": "2026-12-15T14:00:00Z",
        "ftime_utc": "2026-12-15T18:00:00Z",
        "tmp_f": 48.0,
        "txn_f": None,
        "xnd_f": None,
        "p06_pct": 10.0,
        "p12_pct": None,
    }
    row_b = {
        "station_icao": "KNYC",
        "model": "NBS",
        "runtime_utc": "2026-12-15T12:00:00Z",
        "available_at_utc": "2026-12-15T14:00:00Z",
        "ftime_utc": "2026-12-16T00:00:00Z",
        "tmp_f": 45.0,
        "txn_f": 50.0,
        "xnd_f": 2.1,
        "p06_pct": 15.0,
        "p12_pct": 20.0,
    }

    with WeatherStorage(tmp_path / "mos_vintages.sqlite") as db:
        assert db.upsert_mos_forecasts([row_a, row_b]) == 2

        # Identical repoll + partial-NULL repoll at t2 MUST preserve fetched_at = t1 and existing values
        now = t2
        partial_b = dict(row_b, tmp_f=None, txn_f=None, xnd_f=None, p06_pct=None, p12_pct=None)
        assert db.upsert_mos_forecasts([row_a, partial_b]) == 0
        receipts = {
            r["ftime_utc"]: (r["tmp_f"], r["txn_f"], r["fetched_at"])
            for r in db.conn.execute("SELECT ftime_utc, tmp_f, txn_f, fetched_at FROM mos_forecasts").fetchall()
        }
        assert receipts["2026-12-15T18:00:00Z"] == (48.0, None, t1)
        assert receipts["2026-12-16T00:00:00Z"] == (45.0, 50.0, t1)

        # At t3: row_a stays unchanged, row_b receives corrected txn_f=56.0 & tmp_f=52.0
        now = t3
        corrected_b = dict(row_b, tmp_f=52.0, txn_f=56.0)
        assert db.upsert_mos_forecasts([row_a, corrected_b]) == 1

        receipts_after = {
            r["ftime_utc"]: (r["tmp_f"], r["txn_f"], r["fetched_at"])
            for r in db.conn.execute("SELECT ftime_utc, tmp_f, txn_f, fetched_at FROM mos_forecasts").fetchall()
        }
        # Unchanged row preserves t1; corrected row preserves newer values and advances fetched_at to t3!
        assert receipts_after["2026-12-15T18:00:00Z"] == (48.0, None, t1)
        assert receipts_after["2026-12-16T00:00:00Z"] == (52.0, 56.0, t3)

        # Replay at t2 (before t3 correction) MUST NOT see corrected 56.0 txn_f; the next second after t3 can use it.
        asof = _AsOfDataIndex(db.conn, _PointInTimeAudit())
        g_before = asof.load_mos_guidance(
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            metric="high",
            as_of_dt=_dt(t2),
            tz_name="America/New_York",
        )
        assert g_before.nbs_temp_f != 56.0

        assert asof.load_mos_guidance(
            station_icao="KNYC", target_date_lst="2026-12-15", metric="high",
            as_of_dt=_dt(t3), tz_name="America/New_York",
        ).nbs_temp_f != 56.0
        g_after = asof.load_mos_guidance(
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            metric="high",
            as_of_dt=_dt(t3) + timedelta(seconds=1),
            tz_name="America/New_York",
        )
        assert g_after.nbs_temp_f == 56.0


# ---------------------------------------------------------------------------
# 3. NWS DSM Reports: Identical Repolls vs COR / CLI Corrections
# ---------------------------------------------------------------------------


def test_dsm_identical_repoll_preserves_receipt_and_corrections_advance_without_backdating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t1 = "2026-12-15T13:10:00Z"
    t2 = "2026-12-15T13:20:00Z"
    t3 = "2026-12-15T14:00:00Z"
    t4 = "2026-12-15T14:30:00Z"
    now = t1
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)

    dsm_initial = {
        "station_icao": "KNYC",
        "target_date_lst": "2026-12-15",
        "as_of_lst_hhmm": "0800",
        "max_temp_f": 51.0,
        "max_time_lst": "0012",
        "min_temp_f": 43.0,
        "min_time_lst": "0759",
        "raw_text": "KNYC DS 0800 15/12 510012/ 430759//",
    }

    with WeatherStorage(tmp_path / "dsm_vintages.sqlite") as db:
        assert db.upsert_nws_dsm_reports([dsm_initial]) == 1

        # Identical repoll + partial-None / empty-string repoll at t2 MUST keep fetched_at = t1
        now = t2
        assert db.upsert_nws_dsm_reports([dsm_initial]) == 0
        assert (
            db.upsert_nws_dsm_reports(
                [
                    {
                        "station_icao": "KNYC",
                        "target_date_lst": "2026-12-15",
                        "as_of_lst_hhmm": "0800",
                        "max_temp_f": None,
                        "max_time_lst": "",
                        "min_temp_f": None,
                        "min_time_lst": "",
                        "raw_text": "",
                    }
                ]
            )
            == 0
        )
        row = db.conn.execute(
            "SELECT max_temp_f, min_temp_f, max_time_lst, raw_text, fetched_at FROM nws_dsm_reports"
        ).fetchone()
        assert row["fetched_at"] == t1
        assert (row["max_temp_f"], row["min_temp_f"], row["max_time_lst"]) == (51.0, 43.0, "0012")
        assert row["raw_text"] == dsm_initial["raw_text"]

        # At t3: official DS COR revises max_temp_f 51 -> 54 -> updates content & advances fetched_at to t3!
        now = t3
        dsm_cor = dict(
            dsm_initial,
            max_temp_f=54.0,
            raw_text="KNYC DS COR 0800 15/12 540012/ 430759//",
        )
        assert db.upsert_nws_dsm_reports([dsm_cor]) == 1
        row_cor = db.conn.execute(
            "SELECT max_temp_f, min_temp_f, raw_text, fetched_at FROM nws_dsm_reports"
        ).fetchone()
        assert row_cor["max_temp_f"] == 54.0
        assert row_cor["raw_text"] == dsm_cor["raw_text"]
        assert row_cor["fetched_at"] == t3

        # Monotonicity guard: an earlier wall-clock on a subsequent correction cannot move fetched_at backward
        now = t2
        dsm_cor2 = dict(dsm_cor, min_temp_f=42.0)
        assert db.upsert_nws_dsm_reports([dsm_cor2]) == 1
        row_mono = db.conn.execute("SELECT min_temp_f, fetched_at FROM nws_dsm_reports").fetchone()
        assert row_mono["min_temp_f"] == 42.0
        assert row_mono["fetched_at"] == t3

        # Replay strictly before t3 (at t2) MUST NOT see the revised 54.0 / 42.0 DSM!
        asof = _AsOfDataIndex(db.conn, _PointInTimeAudit())
        mx_early, mn_early, *_ = asof.load_intraday_observed_extremes_detailed(
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            tz_name="America/New_York",
            as_of_dt=_dt(t2),
        )
        # Preserve the exact pre-correction values available at t2.
        assert (mx_early, mn_early) == (51.0, 43.0)

        # Replay at t4 (>= t3) DOES see the newer actual content (54.0 / 42.0)
        mx_late, mn_late, _, is_exact, _, dsm_mx, dsm_mn = asof.load_intraday_observed_extremes_detailed(
            station_icao="KNYC",
            target_date_lst="2026-12-15",
            tz_name="America/New_York",
            as_of_dt=_dt(t4),
        )
        assert (mx_late, mn_late, is_exact, dsm_mx, dsm_mn) == (54.0, 42.0, True, True, True)
