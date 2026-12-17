"""Adversarial and end-to-end tests for replay-bound pilot weather freshness."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kalshi_weather import graduation, lockbox, shadow_orders
from kalshi_weather.config import BotSettings, SafetyLimits
from kalshi_weather.pilot100 import forward, freshness, policy
from kalshi_weather.pilot100.signals import empty_state
from kalshi_weather.scaling import MarkoutMonitor
from kalshi_weather.storage import WeatherStorage
from pilot_sweep_fixture import START, make_stale_sweep, start_pilot


LIMITS = forward.FRESHNESS


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    clock = ["2026-12-16T12:00:00Z"]
    monkeypatch.setattr(lockbox, "utc_now_iso", lambda: clock[0])
    with lockbox.LockboxLedger(tmp_path / "paper.sqlite") as db:
        yield db, clock, monkeypatch


def _seed_ensemble(
    conn,
    *,
    station="KAUS",
    day="2026-12-17",
    model_id="ncep_gefs025",
    init_utc="2026-12-17T00:00:00Z",
    avail_utc="2026-12-17T04:00:00Z",
    fetched_utc="2026-12-17T05:00:00Z",
    member_count=31,
    inserted_members=31,
    hours_count=24,
    bad_member_overrides=None,
):
    conn.execute(
        """INSERT INTO open_meteo_runs(
            station_icao, model_id, init_time_utc, availability_time_utc,
            fetched_at, member_count, hourly_json
        ) VALUES (?, ?, ?, ?, ?, ?, '{}')""",
        (station, model_id, init_utc, avail_utc, fetched_utc, member_count),
    )
    overrides = bad_member_overrides or {}
    for idx in range(inserted_members):
        row = dict(min_t=35.0, max_t=55.0, hours=hours_count)
        row.update(overrides.get(idx, {}))
        conn.execute(
            """INSERT INTO open_meteo_daily_members(
                station_icao, model_id, init_time_utc, target_date_lst,
                member_index, min_temp_f, max_temp_f, hours_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (station, model_id, init_utc, day, idx, row["min_t"], row["max_t"], row["hours"]),
        )
    conn.commit()


def _seed_obs(
    conn,
    *,
    station="KAUS",
    obs_utc="2026-12-17T06:53:00Z",
    fetched_utc="2026-12-17T07:05:00Z",
    recorded_utc="2026-12-17T07:05:00Z",
    temp_f=51.98,
    raw_text="KAUS RMK T0111",
):
    conn.execute(
        """INSERT INTO nws_observations(
            station_icao, obs_time_utc, fetched_at, temp_f, precip_last_hour_mm, raw_text
        ) VALUES (?, ?, ?, ?, NULL, ?)""",
        (station, obs_utc, fetched_utc, temp_f, raw_text),
    )
    if recorded_utc is not None:
        conn.execute(
            """INSERT INTO nws_observation_receipts(
                station_icao, obs_time_utc, recorded_at, temp_f, precip_last_hour_mm, raw_text
            ) VALUES (?, ?, ?, ?, NULL, ?)""",
            (station, obs_utc, recorded_utc, temp_f, raw_text),
        )
    conn.commit()


@pytest.mark.parametrize(
    "kind",
    ["stale_observation", "missing_observation", "expiring_before_quote", "stale_ensemble"],
)
def test_forged_2099_valid_until_with_recalculated_decisions_is_rejected(pilot, kind):
    """Exact regression test for forging valid_until=2099 with recalculated decisions on stale quotes."""
    db, clock, patch = pilot
    lid, doc = start_pilot(db, clock, patch)
    make_stale_sweep(doc, kind=kind)

    # Attempt 1: forge only top-level valid_until to 2099 and recalculate decisions.
    forged_top = deepcopy(doc)
    for tk in forged_top["valid_until"]:
        forged_top["valid_until"][tk] = "2099-01-01T00:00:00+00:00"
    forged_top["decisions"] = forward._decisions(
        forged_top["quotes"], empty_state(), forward.stamp(forged_top["ready"]), forged_top["valid_until"]
    )
    assert all(item["accepted"] for item in forged_top["decisions"])
    patch.setattr(forward, "capture", lambda path, account, head: dict(forged_top, previous=head))
    with pytest.raises(ValueError, match="valid_until"):
        db.commit_pilot_sweep(lid, Path("unused.sqlite"))
    assert db.verify_integrity(lid) and db.grade(lid).signal_sweeps == 0

    # Attempt 2: also forge receipt["valid_until"] to 2099 alongside recalculated decisions.
    forged_both = deepcopy(forged_top)
    for tk in forged_both["freshness"]:
        forged_both["freshness"][tk]["valid_until"] = "2099-01-01T00:00:00+00:00"
    patch.setattr(forward, "capture", lambda path, account, head: dict(forged_both, previous=head))
    with pytest.raises(ValueError, match="valid_until"):
        db.commit_pilot_sweep(lid, Path("unused.sqlite"))
    assert db.verify_integrity(lid) and db.grade(lid).signal_sweeps == 0
    assert db.grade(lid).committed_orders == 0


@pytest.mark.parametrize(
    "kind",
    ["stale_observation", "missing_observation", "expiring_before_quote", "stale_ensemble"],
)
def test_truthful_no_order_stale_sweep_is_preserved_and_replays_cleanly(pilot, kind):
    db, clock, patch = pilot
    lid, doc = start_pilot(db, clock, patch)
    make_stale_sweep(doc, kind=kind)
    report = db.commit_pilot_sweep(lid, Path("unused.sqlite"))
    assert not report["order_keys"]
    assert len(report["decisions"]) == 2
    assert all(item["accepted"] is False and item["reason"] == "stale_before_expiry" for item in report["decisions"])
    grade = db.grade(lid)
    assert grade.integrity_valid is True
    assert grade.signal_sweeps == 1
    assert grade.committed_orders == 0
    assert not grade.ready_for_promotion
    with lockbox.LockboxLedger(db.db_path, read_only=True) as reader:
        assert reader.verify_integrity(lid)
        assert reader.grade(lid) == grade


def test_mixed_sweep_funds_only_fresh_station_and_blocks_stale_station(pilot):
    db, clock, patch = pilot
    lid, doc = start_pilot(db, clock, patch)
    stale_tk = "KXLOWTSAN-26DEC17-T44"
    rec = doc["freshness"][stale_tk]
    rec["observation"]["obs_time_utc"] = "2026-12-17T04:50:00+00:00"
    rec["observation"]["fetched_at"] = "2026-12-17T05:05:00+00:00"
    rec["observation"]["recorded_at"] = "2026-12-17T05:05:00+00:00"
    rec["valid_until"] = None
    doc["valid_until"][stale_tk] = None
    doc["decisions"] = forward._decisions(
        doc["quotes"], empty_state(), forward.stamp(doc["ready"]), doc["valid_until"]
    )
    report = db.commit_pilot_sweep(lid, Path("unused.sqlite"))
    assert len(report["order_keys"]) == 1
    by_tk = {d["ticker"]: d for d in report["decisions"]}
    assert by_tk["KXLOWTAUS-26DEC17-B33.5"]["accepted"] is True
    assert by_tk[stale_tk]["accepted"] is False
    assert by_tk[stale_tk]["reason"] == "stale_before_expiry"


@pytest.mark.parametrize(
    "tamper",
    [
        "future_obs_2099",
        "obs_inside_2m_lag",
        "obs_inflight_fetch",
        "obs_fetch_before_obs",
        "obs_unverified_2m",
        "obs_future_recorded",
        "obs_recorded_before_obs",
        "obs_temp_out_of_range",
        "obs_temp_bool",
        "obs_cross_station",
        "receipt_cross_station",
        "receipt_cross_day",
        "receipt_wrong_cutoff",
        "receipt_wrong_schema",
        "receipt_extra_key",
        "ens_cross_station",
        "ens_cross_day",
        "ens_unsupported_model",
        "ens_future_init",
        "ens_future_avail",
        "ens_inflight_fetch",
        "ens_avail_before_init",
        "ens_fetch_before_init",
        "ens_single_member",
        "ens_partial_members",
        "ens_inflated_members",
        "ens_bool_members",
        "ens_low_hours",
        "ens_high_hours",
        "missing_freshness_key",
        "missing_ticker_freshness",
        "extra_ticker_freshness",
        "stale_rules_cross_station",
        "meta_cross_day",
        "weather_ens_mismatch",
    ],
)
def test_replay_rejects_future_partial_forged_and_cross_station_freshness(pilot, tamper):
    db, clock, patch = pilot
    lid, doc = start_pilot(db, clock, patch)
    tk = "KXLOWTAUS-26DEC17-B33.5"
    rec = doc["freshness"][tk]

    if tamper == "future_obs_2099":
        rec["observation"]["obs_time_utc"] = "2099-01-01T00:00:00+00:00"
        rec["observation"]["fetched_at"] = "2099-01-01T00:05:00+00:00"
        rec["observation"]["recorded_at"] = "2099-01-01T00:05:00+00:00"
        rec["valid_until"] = doc["valid_until"][tk] = "2099-01-01T02:00:00+00:00"
    elif tamper == "obs_inside_2m_lag":
        rec["observation"]["obs_time_utc"] = "2026-12-17T07:47:00+00:00"
        rec["observation"]["fetched_at"] = "2026-12-17T07:47:30+00:00"
        rec["observation"]["recorded_at"] = "2026-12-17T07:47:30+00:00"
        rec["valid_until"] = doc["valid_until"][tk] = "2026-12-17T09:47:00+00:00"
    elif tamper == "obs_inflight_fetch":
        rec["observation"]["fetched_at"] = doc["input_cutoff"]
        rec["observation"]["recorded_at"] = doc["input_cutoff"]
    elif tamper == "obs_fetch_before_obs":
        rec["observation"]["fetched_at"] = "2026-12-17T06:52:00+00:00"
    elif tamper == "obs_unverified_2m":
        rec["observation"]["fetched_at"] = "2026-12-17T06:55:00+00:00"
        rec["observation"]["recorded_at"] = None
    elif tamper == "obs_future_recorded":
        rec["observation"]["recorded_at"] = "2026-12-17T07:48:39+00:00"
    elif tamper == "obs_recorded_before_obs":
        rec["observation"]["recorded_at"] = "2026-12-17T06:50:00+00:00"
    elif tamper == "obs_temp_out_of_range":
        rec["observation"]["temp_f"] = 140.0
    elif tamper == "obs_temp_bool":
        rec["observation"]["temp_f"] = True
    elif tamper == "obs_cross_station":
        rec["observation"]["station_icao"] = "KSAN"
    elif tamper == "receipt_cross_station":
        rec["station_icao"] = "KSAN"
    elif tamper == "receipt_cross_day":
        rec["target_date_lst"] = "2026-12-18"
    elif tamper == "receipt_wrong_cutoff":
        rec["cutoff_utc"] = "2026-12-17T07:48:00+00:00"
    elif tamper == "receipt_wrong_schema":
        rec["schema"] = "station_freshness_v0"
    elif tamper == "receipt_extra_key":
        rec["forged"] = True
    elif tamper == "ens_cross_station":
        rec["ensemble"]["station_icao"] = "KSAN"
    elif tamper == "ens_cross_day":
        rec["ensemble"]["target_date_lst"] = "2026-12-18"
    elif tamper == "ens_unsupported_model":
        rec["ensemble"]["model_id"] = "gfs_hrrr"
    elif tamper == "ens_future_init":
        rec["ensemble"]["init_time_utc"] = "2026-12-17T08:00:00+00:00"
        rec["ensemble"]["availability_time_utc"] = "2026-12-17T08:30:00+00:00"
        rec["ensemble"]["fetched_at"] = "2026-12-17T08:35:00+00:00"
    elif tamper == "ens_future_avail":
        rec["ensemble"]["availability_time_utc"] = "2026-12-17T07:49:00+00:00"
    elif tamper == "ens_inflight_fetch":
        rec["ensemble"]["fetched_at"] = doc["input_cutoff"]
    elif tamper == "ens_avail_before_init":
        rec["ensemble"]["availability_time_utc"] = "2026-12-16T23:59:00+00:00"
    elif tamper == "ens_fetch_before_init":
        rec["ensemble"]["fetched_at"] = "2026-12-16T23:59:00+00:00"
    elif tamper == "ens_single_member":
        rec["ensemble"]["member_count"] = 1
        rec["ensemble"]["usable_members"] = 1
    elif tamper == "ens_partial_members":
        rec["ensemble"]["usable_members"] = 50
    elif tamper == "ens_inflated_members":
        rec["ensemble"]["usable_members"] = 52
    elif tamper == "ens_bool_members":
        rec["ensemble"]["member_count"] = True
        rec["ensemble"]["usable_members"] = True
    elif tamper == "ens_low_hours":
        rec["ensemble"]["min_hours_count"] = 21
    elif tamper == "ens_high_hours":
        rec["ensemble"]["min_hours_count"] = 25
    elif tamper == "missing_freshness_key":
        del doc["freshness"]
    elif tamper == "missing_ticker_freshness":
        del doc["freshness"][tk]
    elif tamper == "extra_ticker_freshness":
        doc["freshness"]["KXHIGHNY-26DEC17-T50"] = deepcopy(rec)
    elif tamper == "stale_rules_cross_station":
        make_stale_sweep(doc, kind="stale_observation")
        doc["refreshed_books"][tk]["rules_primary"] = "Settles at Central Park (CLINYC)"
    elif tamper == "meta_cross_day":
        doc["metadata"][tk]["target_date_lst"] = "2026-12-18"
    elif tamper == "weather_ens_mismatch":
        rec["ensemble"]["member_count"] = 50
        rec["ensemble"]["usable_members"] = 50

    with pytest.raises(ValueError):
        db.commit_pilot_sweep(lid, Path("unused.sqlite"))
    assert db.verify_integrity(lid)
    assert db.grade(lid).signal_sweeps == 0
    assert db.grade(lid).committed_orders == 0


def test_sqlite_capture_enforces_usable_member_coverage_and_receipt_rules(tmp_path, monkeypatch):
    cutoff = datetime(2026, 12, 17, 7, 48, 38, tzinfo=timezone.utc)
    with WeatherStorage(tmp_path / "weather.sqlite") as store:
        db = store.conn
        # Unverified 120s legacy observation MUST be ignored.
        _seed_obs(
            db,
            station="KAUS",
            obs_utc="2026-12-17T06:53:00Z",
            fetched_utc="2026-12-17T06:55:00Z",
            recorded_utc=None,
            temp_f=52.0,
        )
        # Complete ensemble run.
        _seed_ensemble(db, station="KAUS", day="2026-12-17", member_count=31, inserted_members=31)

        res = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res.observation is None and res.ensemble is not None
        assert res.valid_until is None and res.reason == "missing_observation"
        assert freshness.station_valid_until(db, "KAUS", "2026-12-17", LIMITS, cutoff) is None
        verified = freshness.verify_station_freshness(
            res.to_receipt(), station_icao="KAUS", target_date_lst="2026-12-17", limits=LIMITS, cutoff=cutoff
        )
        assert verified == res

        # Corroborate the 120s observation with a valid poll receipt before cutoff -> now fresh!
        db.execute(
            """INSERT INTO nws_observation_receipts(
                station_icao, obs_time_utc, recorded_at, temp_f, precip_last_hour_mm, raw_text
            ) VALUES ('KAUS', '2026-12-17T06:53:00Z', '2026-12-17T06:55:00Z', 52.0, NULL, 'KAUS RMK T0111')"""
        )
        db.commit()
        res_ok = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res_ok.is_fresh
        assert res_ok.valid_until == datetime(2026, 12, 17, 8, 53, tzinfo=timezone.utc)
        assert res_ok.observation.recorded_at == "2026-12-17T06:55:00+00:00"
        assert res_ok.ensemble.member_count == 31 and res_ok.ensemble.usable_members == 31
        assert freshness.verify_station_freshness(
            res_ok.to_receipt(), station_icao="KAUS", target_date_lst="2026-12-17", limits=LIMITS, cutoff=cutoff
        ) == res_ok

        # Add a NEWER ensemble init that has only partial coverage (30/31 members) -> MUST be skipped,
        # falling back to the earlier complete 00:00Z run!
        _seed_ensemble(
            db,
            station="KAUS",
            day="2026-12-17",
            model_id="ecmwf_ifs025_ensemble",
            init_utc="2026-12-17T06:00:00Z",
            avail_utc="2026-12-17T06:30:00Z",
            fetched_utc="2026-12-17T07:00:00Z",
            member_count=51,
            inserted_members=50,
        )
        res_fallback = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res_fallback.ensemble.model_id == "ncep_gefs025"
        assert res_fallback.ensemble.init_time_utc == "2026-12-17T00:00:00+00:00"

        # A row count alone cannot prove all declared members were received.
        db.execute("UPDATE open_meteo_daily_members SET member_index=99 WHERE model_id='ncep_gefs025' AND member_index=5")
        assert freshness.station_valid_until(db, "KAUS", "2026-12-17", LIMITS, cutoff) is None
        db.execute("UPDATE open_meteo_daily_members SET member_index=5 WHERE model_id='ncep_gefs025' AND member_index=99")

        # Break 1 member's hours_count on the only complete run -> now ensemble is partial -> None!
        db.execute(
            """UPDATE open_meteo_daily_members SET hours_count=21
               WHERE station_icao='KAUS' AND model_id='ncep_gefs025' AND member_index=5"""
        )
        db.commit()
        res_partial = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res_partial.ensemble is None
        assert res_partial.valid_until is None
        assert res_partial.reason == "missing_ensemble"
        assert freshness.station_valid_until(db, "KAUS", "2026-12-17", LIMITS, cutoff) is None

        # NULL hours_count is unproven and MUST NOT be assumed to be 24 hours.
        db.execute(
            """UPDATE open_meteo_daily_members SET hours_count=NULL
               WHERE station_icao='KAUS' AND model_id='ncep_gefs025' AND member_index=5"""
        )
        db.commit()
        res_null_hours = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res_null_hours.ensemble is None and res_null_hours.valid_until is None

        # Fix hours_count back to 24, then test an extra corrupt member row (32 rows for member_count=31).
        db.execute(
            """UPDATE open_meteo_daily_members SET hours_count=24
               WHERE station_icao='KAUS' AND model_id='ncep_gefs025' AND member_index=5"""
        )
        db.execute(
            """INSERT INTO open_meteo_daily_members(
                station_icao, model_id, init_time_utc, target_date_lst,
                member_index, min_temp_f, max_temp_f, hours_count
            ) VALUES ('KAUS', 'ncep_gefs025', '2026-12-17T00:00:00Z', '2026-12-17', 31, 35.0, 55.0, 24)"""
        )
        db.commit()
        res_extra = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res_extra.ensemble is None and res_extra.valid_until is None


def test_sqlite_capture_respects_revisions_future_repoll_and_ensemble_limited_expiry(tmp_path, monkeypatch):
    now_iso = "2026-12-17T07:05:00Z"
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now_iso)
    cutoff = datetime(2026, 12, 17, 7, 48, 38, tzinfo=timezone.utc)
    with WeatherStorage(tmp_path / "revisions.sqlite") as store:
        db = store.conn
        # Insert real observation at 07:05Z, then revise it AFTER cutoff at 08:00Z with temp=None.
        store.insert_nws_observations([
            dict(station_icao="KAUS", obs_time_utc="2026-12-17T06:53:00Z", temp_f=52.0, raw_text="KAUS RMK T0111")
        ])
        now_iso = "2026-12-17T08:00:00Z"
        store.insert_nws_observations([
            dict(station_icao="KAUS", obs_time_utc="2026-12-17T06:53:00Z", temp_f=None, raw_text="KAUS RMK COR")
        ])
        # Seed ensemble initialized 23h ago -> expires in 1h (before obs's 1h04m expiry!).
        _seed_ensemble(
            db,
            station="KAUS",
            day="2026-12-17",
            init_utc="2026-12-16T08:40:00Z",
            avail_utc="2026-12-16T12:00:00Z",
            fetched_utc="2026-12-16T13:00:00Z",
            member_count=21,
            inserted_members=21,
            model_id="cmc_gem_geps",
        )
        # At cutoff=07:48:38Z, pre-revision observation is visible and ensemble limits expiry to 08:40Z!
        res = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res.is_fresh
        assert res.observation.temp_f == 52.0
        assert res.obs_valid_until == datetime(2026, 12, 17, 8, 53, tzinfo=timezone.utc)
        assert res.ensemble_valid_until == datetime(2026, 12, 17, 8, 40, tzinfo=timezone.utc)
        assert res.valid_until == datetime(2026, 12, 17, 8, 40, tzinfo=timezone.utc)
        assert freshness.verify_station_freshness(
            res.to_receipt(), station_icao="KAUS", target_date_lst="2026-12-17", limits=LIMITS, cutoff=cutoff
        ) == res

        # After the 08:00Z revision takes effect (08:00:01Z), observation is gone!
        later = datetime(2026, 12, 17, 8, 0, 1, tzinfo=timezone.utc)
        res_later = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, later)
        assert res_later.observation is None and res_later.valid_until is None

        # Test non-2-min observation whose recorded_at was added AFTER cutoff: future recorded_at is stripped.
        db.execute("DELETE FROM nws_observations")
        db.execute("DELETE FROM nws_observation_receipts")
        db.execute("DELETE FROM nws_observation_revisions")
        _seed_obs(
            db,
            station="KAUS",
            obs_utc="2026-12-17T06:53:00Z",
            fetched_utc="2026-12-17T07:05:00Z",
            recorded_utc="2026-12-17T08:30:00Z",
            temp_f=52.0,
        )
        res_stripped = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff)
        assert res_stripped.is_fresh
        assert res_stripped.observation.recorded_at is None
        assert freshness.verify_station_freshness(
            res_stripped.to_receipt(), station_icao="KAUS", target_date_lst="2026-12-17", limits=LIMITS, cutoff=cutoff
        ) == res_stripped


def test_cross_candidate_station_conflict_within_sweep_is_rejected():
    cutoff = datetime(2026, 12, 17, 7, 48, 38, tzinfo=timezone.utc)
    meta = {
        "KXLOWTAUS-26DEC17-B33.5": {"station_icao": "KAUS", "target_date_lst": "2026-12-17"},
        "KXLOWTAUS-26DEC17-B35.5": {"station_icao": "KAUS", "target_date_lst": "2026-12-17"},
    }
    candidates = [
        {"ticker": "KXLOWTAUS-26DEC17-B33.5", "day": "2026-12-17"},
        {"ticker": "KXLOWTAUS-26DEC17-B35.5", "day": "2026-12-17"},
    ]
    rec1 = {
        "schema": freshness.SCHEMA,
        "station_icao": "KAUS",
        "target_date_lst": "2026-12-17",
        "cutoff_utc": cutoff.isoformat(),
        "observation": {
            "station_icao": "KAUS",
            "obs_time_utc": "2026-12-17T06:53:00+00:00",
            "fetched_at": "2026-12-17T07:05:00+00:00",
            "recorded_at": "2026-12-17T07:05:00+00:00",
            "temp_f": 52.0,
        },
        "ensemble": {
            "station_icao": "KAUS",
            "target_date_lst": "2026-12-17",
            "model_id": "ncep_gefs025",
            "init_time_utc": "2026-12-17T00:00:00+00:00",
            "availability_time_utc": "2026-12-17T04:00:00+00:00",
            "fetched_at": "2026-12-17T05:00:00+00:00",
            "member_count": 31,
            "usable_members": 31,
            "min_hours_count": 24,
        },
        "valid_until": "2026-12-17T08:53:00+00:00",
    }
    rec2 = deepcopy(rec1)
    rec2["observation"] = None
    rec2["valid_until"] = None

    with pytest.raises(ValueError, match="Conflicting station observation"):
        freshness.verify_sweep_freshness(
            {"KXLOWTAUS-26DEC17-B33.5": rec1, "KXLOWTAUS-26DEC17-B35.5": rec2},
            {"KXLOWTAUS-26DEC17-B33.5": rec1["valid_until"], "KXLOWTAUS-26DEC17-B35.5": None},
            meta=meta,
            candidates=candidates,
            limits=LIMITS,
            cutoff=cutoff,
        )


def test_legacy_unproven_v1_receipts_are_never_grandfathered_for_replay_or_promotion(pilot):
    db, clock, patch = pilot
    lid, doc = start_pilot(db, clock, patch)

    # 1. Legacy v1 sweep doc without freshness evidence must be rejected by derive / commit.
    legacy_doc = deepcopy(doc)
    legacy_doc["protocol"] = "temperature_sweep_v1"
    del legacy_doc["freshness"]
    patch.setattr(forward, "capture", lambda path, account, head: dict(legacy_doc, previous=head))
    with pytest.raises(ValueError, match="Wrong pilot binding"):
        db.commit_pilot_sweep(lid, Path("unused.sqlite"))

    # 2. Even with protocol bumped to v2, omitting freshness evidence is never grandfathered.
    legacy_doc["protocol"] = forward.PROTOCOL
    with pytest.raises(ValueError, match="freshness"):
        db.commit_pilot_sweep(lid, Path("unused.sqlite"))

    # 3. A legacy v1 lockbox run cannot be promoted by graduation even if its stats look positive.
    old_config = dict(
        evidence_scope="production_shadow",
        capital_dollars=policy.LIMITS.bankroll,
        selector="temperature_sweep_v1",
        profile=policy.profile(),
        freshness=vars(LIMITS).copy(),
        execution="public_get_only",
        venue=forward.public_shadow.PUBLIC,
        capture_minutes_utc=[15, 45],
        slot_minutes=5,
        order_protocol=shadow_orders.PROTOCOL,
        sources=lockbox.package_sources(),
    )
    start_day = datetime.now(timezone.utc).date() - timedelta(days=30)
    days = tuple(((start_day + timedelta(days=i)).isoformat(), 3.0) for i in range(30))
    legacy_grade = lockbox.LockboxGrade(
        lockbox_id="legacy-v1",
        strategy_name="temperature_sweep_v1",
        git_commit="legacy",
        config_hash=lockbox.compute_config_hash(old_config),
        freeze_date_utc=(start_day - timedelta(days=1)).isoformat(),
        integrity_valid=True,
        in_sample_trades_excluded=0,
        forward_trades_total=300,
        forward_trades_settled=300,
        signal_sweeps=1440,
        model_selected_orders=600,
        committed_orders=600,
        verified_shadow_fills=300,
        forward_calendar_days=30,
        forward_city_days=300,
        target_forward_days=30,
        target_city_days=200,
        forward_deployed_dollars=180.0,
        forward_net_pnl_dollars=90.0,
        forward_roi_pct=50.0,
        forward_win_rate_pct=90.0,
        city_day_pnl_95pct_ci=(0.1, 0.5),
        benign_fills=300,
        toxic_fills=0,
        series_covered=("KXHIGHNY",),
        ready_for_promotion=True,
        blockers=(),
        evidence_scope="production_shadow",
        capital_dollars=100.0,
        required_cash_dollars=5.0,
        settlement_daily_net=days,
    )
    safety = SafetyLimits(
        _env_file=None,
        max_contracts_per_order=1,
        max_open_exposure_dollars=5,
        max_single_market_exposure_dollars=1,
        max_daily_loss_dollars=5,
        max_orders_per_hour=10,
        min_cash_reserve_dollars=80,
    )
    settings = BotSettings(_env_file=None, safety=safety, strategy=policy.strategy())
    result = graduation.evaluate_graduation_protocol(
        settings=settings,
        lockbox_grade=legacy_grade,
        ws_toxic_guard_verified=True,
        markout_monitor=MarkoutMonitor(),
    )
    assert result.recommended_max_bankroll_dollars == 0
    assert not result.live_authorized
    assert any("Frozen $100 strategy" in b for b in result.gate2.blockers)


def test_demo_path_bound_order_expiry_helper(tmp_path):
    cutoff1 = datetime(2026, 12, 17, 7, 48, 0, tzinfo=timezone.utc)
    cutoff2 = datetime(2026, 12, 17, 7, 50, 0, tzinfo=timezone.utc)
    with WeatherStorage(tmp_path / "demo_helper.sqlite") as store:
        db = store.conn
        _seed_obs(
            db,
            station="KAUS",
            obs_utc="2026-12-17T06:00:00Z",
            fetched_utc="2026-12-17T06:05:00Z",
            recorded_utc="2026-12-17T06:05:00Z",
            temp_f=50.0,
        )
        _seed_ensemble(db, station="KAUS", day="2026-12-17", member_count=31, inserted_members=31)
        captured = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff1)
        assert captured.valid_until == datetime(2026, 12, 17, 8, 0, 0, tzinfo=timezone.utc)

        # A newer observation arrives before dispatch (06:55Z -> valid until 08:55Z).
        _seed_obs(
            db,
            station="KAUS",
            obs_utc="2026-12-17T06:55:00Z",
            fetched_utc="2026-12-17T07:49:00Z",
            recorded_utc="2026-12-17T07:49:00Z",
            temp_f=51.0,
        )
        renewed = freshness.capture_station_freshness(db, "KAUS", "2026-12-17", LIMITS, cutoff2)
        assert renewed.valid_until == datetime(2026, 12, 17, 8, 55, 0, tzinfo=timezone.utc)

        # Later poll MUST NOT extend the already-priced captured deadline (08:00Z)!
        requested = cutoff2 + timedelta(minutes=15)  # 08:05Z
        bounded = freshness.bound_order_expiry(
            captured=captured, renewed=renewed, requested_expiry=requested, now=cutoff2
        )
        assert bounded == datetime(2026, 12, 17, 8, 0, 0, tzinfo=timezone.utc)

        # If captured has already expired by now, return None even if renewed is fresh.
        after_captured = datetime(2026, 12, 17, 8, 0, 1, tzinfo=timezone.utc)
        assert (
            freshness.bound_order_expiry(
                captured=captured,
                renewed=renewed,
                requested_expiry=after_captured + timedelta(minutes=15),
                now=after_captured,
            )
            is None
        )

        # Cross-station or cross-day binding MUST raise ValueError.
        other_day = freshness.capture_station_freshness(db, "KAUS", "2026-12-18", LIMITS, cutoff2)
        with pytest.raises(ValueError, match="same station and target day"):
            freshness.bound_order_expiry(
                captured=captured, renewed=other_day, requested_expiry=requested, now=cutoff2
            )

        # Naive cutoff returns None safely in station_valid_until convenience helper.
        assert freshness.station_valid_until(db, "KAUS", "2026-12-17", LIMITS, datetime(2026, 12, 17, 7, 48)) is None
        assert freshness.station_valid_until(db, "", "2026-12-17", LIMITS, cutoff1) is None


def test_sqlite_expiry_capture_round_trips_through_forward_derive(tmp_path, pilot):
    """End-to-end: SQLite -> forward._expiry -> LockboxLedger.commit_pilot_sweep -> forward.derive."""
    db_ledger, clock, patch = pilot
    lid, base_doc = start_pilot(db_ledger, clock, patch)
    cutoff = forward.stamp(base_doc["input_cutoff"])

    with WeatherStorage(tmp_path / "e2e_weather.sqlite") as store:
        conn = store.conn
        _seed_obs(conn, station="KAUS", obs_utc="2026-12-17T06:53:00Z", fetched_utc="2026-12-17T07:05:00Z",
                  recorded_utc="2026-12-17T07:05:00Z", temp_f=51.98)
        _seed_obs(conn, station="KSAN", obs_utc="2026-12-17T06:51:00Z", fetched_utc="2026-12-17T07:05:00Z",
                  recorded_utc="2026-12-17T07:05:00Z", temp_f=52.0)
        _seed_ensemble(conn, station="KAUS", day="2026-12-17", model_id="ecmwf_ifs025_ensemble",
                       member_count=51, inserted_members=51)
        _seed_ensemble(conn, station="KSAN", day="2026-12-17", model_id="ecmwf_ifs025_ensemble",
                       member_count=51, inserted_members=51)

        fresh_receipts, fresh_deadlines = forward._expiry(conn, base_doc["metadata"], base_doc["screened"], cutoff)
        doc = deepcopy(base_doc)
        doc["freshness"] = fresh_receipts
        doc["valid_until"] = fresh_deadlines
        doc["decisions"] = forward._decisions(
            doc["quotes"], empty_state(), forward.stamp(doc["ready"]), fresh_deadlines
        )
        patch.setattr(forward, "capture", lambda path, account, head: dict(doc, previous=head))
        report = db_ledger.commit_pilot_sweep(lid, Path("unused.sqlite"))
        assert len(report["order_keys"]) == 2
        assert db_ledger.verify_integrity(lid)
