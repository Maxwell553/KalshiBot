"""Receipt-time, settlement-day and execution-window regression tests."""
from contextlib import closing
from datetime import datetime
import sqlite3

import pytest

from kalshi_weather import backtest, model
from kalshi_weather.pilot100.inputs import source_hashes
from research.observation_replay import refresh
from research import rain_depth


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript("""
            CREATE TABLE nws_observations(station_icao, obs_time_utc, fetched_at, temp_f,
                                          precip_last_hour_mm, raw_text);
            CREATE TABLE nws_dsm_reports(station_icao, target_date_lst, as_of_lst_hhmm,
                                         max_temp_f, min_temp_f, fetched_at);
        """)
        yield conn


DAY = "2026-07-08"
ARGS = dict(station_icao="KNYC", target_date_lst=DAY, tz_name="America/New_York")


def observation(db, time, *, received=None, temp=None, mm=None, raw=""):
    stamp = DAY + "T" + time + "Z"
    db.execute("INSERT INTO nws_observations VALUES ('KNYC',?,?,?,?,?)",
               (stamp, stamp if received is None else received, temp, mm, raw))


def read(db, stamp):
    at = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    idx = backtest._AsOfDataIndex(db, backtest._PointInTimeAudit())
    got = idx.load_intraday_observed_extremes_detailed(**ARGS, as_of_dt=at)
    assert model.load_intraday_observed_extremes_detailed(db, **ARGS, as_of_utc=stamp) == got[:4]
    assert model.load_intraday_dsm_confirmed_flags(
        db, **ARGS, as_of_utc=stamp, obs_max_f=got[0], obs_min_f=got[1],
    ) == got[5:]
    assert idx.load_remaining_day_rain_guidance(**ARGS, as_of_dt=at).already_rained == got[2]
    return got


@pytest.mark.parametrize("time,mm,raw,rained", [
    ("05:59:59", .254, "RMK P0001", False),
    ("06:00:00", .254, "", True),
    ("06:00:00", None, "RMK P0001", True),
    ("06:00:00", .253, "RMK P0000", False),
    ("06:00:00", float("inf"), "", False),
    ("10:59:59", None, "RMK 60001", False),
    ("11:00:00", None, "RMK 60001", True),
])
def test_accumulation_must_fit_entire_standard_day_even_in_summer(db, time, mm, raw, rained):
    observation(db, time, mm=mm, raw=raw)
    result = read(db, DAY+"T12:00:00Z")
    assert result[2] is rained
    assert not result[4]  # Rain-only rows cannot establish morning temperature coverage.


@pytest.mark.parametrize("receipt", ["", "invalid", "2026-07-08T06:00:00",
                                     "2026-07-08T08:30:00Z", "2026-07-08T08:30:01Z"])
def test_missing_naive_or_late_rows_never_establish_rain_temperature_or_dsm(db, receipt):
    observation(db, "06:05:00", received=receipt, temp=65, mm=.254)
    db.execute("INSERT INTO nws_dsm_reports VALUES ('KNYC', ?, '0115', 73, 52, ?)", (DAY, receipt))
    assert read(db, DAY+"T08:30:00Z") == (None, None, False, False, False, False, False)


def test_exact_midnight_bounds_and_two_minute_lag(db):
    observation(db, "05:00:00", temp=65)
    assert read(db, DAY+"T05:01:59Z")[0] is None
    assert read(db, DAY+"T05:02:00Z")[:2] == (65, 65)
    db.execute("""INSERT INTO nws_observations VALUES
        ('KNYC', '2026-07-09T05:00:00Z', '2026-07-09T05:00:00Z', 85, 1, 'RMK P0002')""")
    assert read(db, "2026-07-09T05:10:00Z")[:3] == (65, 65, False)


def test_partial_dsm_does_not_erase_other_metric_and_invalid_hhmm_is_ignored(db):
    observation(db, "06:05:00", temp=45)
    db.executemany("INSERT INTO nws_dsm_reports VALUES ('KNYC', ?, ?, ?, NULL, ?)", [
        (DAY, "0200", 70, DAY+"T07:00:01Z"), (DAY, "0160", 91, DAY+"T07:00:01Z")])
    assert read(db, DAY+"T07:00:01Z")[:2] == (45, 45)
    visible = read(db, DAY+"T07:00:02Z")
    assert visible[:2] == (70, 45)
    assert visible[5:] == (True, False)


def test_receipt_on_another_offset_and_invalid_decision(db):
    observation(db, "06:05:00", temp=65, received="2026-07-08T03:00:00-04:00")
    assert read(db, DAY+"T07:00:00Z")[0] is None
    assert read(db, DAY+"T07:00:01Z")[0] == 65
    with pytest.raises(ValueError, match="timezone"):
        model.load_intraday_observed_extremes_detailed(db, **ARGS, as_of_utc=DAY+"T09:00:00")
    assert {"observation_index.py", "weather_mos.py", "weather_nws.py"} <= source_hashes().keys()


def test_replay_rejects_changed_limit_or_label():
    q = dict(ticker="x", limit=.25, fair=.15)
    data = dict(quotes=[dict(q, result="yes")])
    for changed in (dict(q, limit=.24), dict(q, result="no")):
        with pytest.raises(ValueError):
            refresh([q], [changed], data)
    assert refresh([q], [dict(q, fair=.12)], data)[0]["quotes"] == [dict(q, fair=.12, result="yes")]


def test_rain_depth_only_counts_first_available_ask_and_next_observed_size(db, monkeypatch):
    observation(db, "06:05:00", mm=.254)
    meta = {"x":dict(series_ticker="KXRAIN", strike_type="greater", floor_strike=0,
                     cap_strike=None, timezone=ARGS["tz_name"], station_icao="KNYC", target_date_lst=DAY)}
    rows = {DAY+f"T06:{minute:02d}:00Z":[("x", .8, ask, 40, size, 10000)]
            for minute, ask, size in [(6,.85,8), (12,1,0), (15,.94,5.9), (18,.93,2), (21,.88,100)]}
    monkeypatch.setattr(rain_depth, "inventory", lambda *_: (meta, rows, {}))
    result = rain_depth.select(db, [DAY])
    assert result["picks"]["x"]["qty"] == 5
    assert result["picks"]["x"]["persistent_qty"] == 2
    assert rain_depth.summarize(result, {}, "qty")["upper"] == .28


def test_demo_pricing_isolated_from_concurrent_revision_and_releases_on_error(tmp_path):
    from kalshi_weather.demo_trader import _pricing_snapshot
    from kalshi_weather.storage import WeatherStorage
    from kalshi_weather.weather_open_meteo import DailyMemberSummary

    path = tmp_path/"concurrent.sqlite"
    with WeatherStorage(path) as storage, closing(sqlite3.connect(path)) as writer:
        db = storage.conn
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        init = DAY+"T00:00:00Z"
        storage.insert_open_meteo_run(
            station_icao="KNYC", model_id="ncep_gefs025", init_time_utc=init,
            availability_time_utc=init, latitude=40.78, longitude=-73.97, elevation_m=None,
            member_count=1, forecast_days=1, hourly_payload=None,
            daily_summaries=[DailyMemberSummary("KNYC","ncep_gefs025",init,DAY,0,60,45,0,24)],
        )
        db.execute("UPDATE open_meteo_runs SET fetched_at=?", (DAY+"T05:00:00Z",))
        db.commit()
        at = datetime.fromisoformat(DAY+"T06:00:00+00:00")
        args = dict(station_icao="KNYC", target_date_lst=DAY, as_of_dt=at)
        with pytest.raises(RuntimeError, match="sample error"):
            with _pricing_snapshot(db, at) as snap:
                with writer:
                    writer.execute("UPDATE open_meteo_daily_members SET max_temp_f=99")
                    writer.execute("UPDATE open_meteo_runs SET fetched_at=?", (DAY+"T07:00:00Z",))
                # This is the first lazy read of members, after the concurrent commit.
                assert snap.load_ensemble_members(**args)["max_temp_f"] == [60]
                raise RuntimeError("sample error")
        assert not db.in_transaction
        with _pricing_snapshot(db, at) as fresh:
            assert fresh.load_ensemble_members(**args)["max_temp_f"] == []
        assert not db.in_transaction


def test_legacy_two_minute_stamp_quarantined_in_every_reader(db):
    observation(db, "06:05:00", received=DAY+"T02:07:00-04:00", temp=70, mm=1)
    at = datetime.fromisoformat(DAY+"T06:15:00+00:00")
    assert read(db, at.isoformat()) == (None, None, False, False, False, False, False)
    audit = backtest._PointInTimeAudit()
    idx = backtest._AsOfDataIndex(db, audit)
    assert idx.latest_temperature("KNYC", at) is None
    assert audit.to_dict()["counts"]["nws_observations_unverified_receipt"] == 1


def test_receipt_must_match_actual_payload_and_never_rehabilitates_earlier_decision(tmp_path, monkeypatch):
    from kalshi_weather.storage import WeatherStorage
    from kalshi_weather.observation_index import latest_usable_temperature
    payload = dict(station_icao="KNYC", obs_time_utc=DAY+"T06:00:00Z",
                   raw_text="KNYC RMK P0001", temp_f=55, precip_last_hour_mm=.254)
    now = DAY+"T06:15:00Z"
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)
    with WeatherStorage(tmp_path/"verified.sqlite") as store:
        db = store.conn
        db.execute("""INSERT INTO nws_observations
            (station_icao,obs_time_utc,fetched_at,temp_f,precip_last_hour_mm,raw_text)
            VALUES ('KNYC',?, ?,55,.254,'KNYC RMK P0001')""",
            (payload["obs_time_utc"], DAY+"T06:02:00Z"))
        at = datetime.fromisoformat(DAY+"T06:16:00+00:00")
        assert latest_usable_temperature(db, at) is None
        assert store.get_latest_data_freshness(at)["obs_age_minutes"] is None
        store.insert_nws_observations([dict(payload, precip_last_hour_mm=None)])
        assert read(db, at.isoformat())[0] is None
        store.insert_nws_observations([payload])
        assert read(db, now)[0] is None
        assert read(db, at.isoformat())[:3] == (55, 55, True)
        assert store.get_latest_data_freshness(at)["obs_age_minutes"] == 16
        now = DAY+"T07:00:00Z"
        store.insert_nws_observations([payload])
        assert read(db, at.isoformat())[0] == 55
        for col in ("temp_f", "precip_last_hour_mm", "raw_text"):
            db.execute("SAVEPOINT invalidate")
            db.execute(f"UPDATE nws_observations SET {col}=NULL")
            assert read(db, at.isoformat())[0] is None
            db.execute("ROLLBACK TO invalidate")
            db.execute("RELEASE invalidate")


def test_fresh_real_two_minute_poll_and_correction(tmp_path, monkeypatch):
    from kalshi_weather.storage import WeatherStorage
    now = DAY+"T06:02:00Z"
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)
    item = dict(station_icao="KNYC", obs_time_utc=DAY+"T06:00:00Z", temp_f=70, raw_text="KNYC RMK")
    with WeatherStorage(tmp_path/"poll.sqlite") as store:
        assert store.insert_nws_observations([item]) == 1
        assert read(store.conn, now)[0] is None
        assert read(store.conn, DAY+"T06:02:01Z")[0] == 70
        now = DAY+"T06:05:00Z"
        assert store.insert_nws_observations([dict(item, temp_f=72)]) == 1
        # The original matching receipt survives a later correction.
        assert read(store.conn, DAY+"T06:02:01Z")[0] == 70
        assert read(store.conn, DAY+"T06:05:00Z")[0] == 70
        assert read(store.conn, DAY+"T06:05:01Z")[:2] == (72,72)


@pytest.mark.parametrize("censor", ["none", "forward", "historical"])
def test_original_weather_survives_multiple_corrections_and_censoring(tmp_path, monkeypatch, censor):
    from kalshi_weather.observation_index import latest_usable_temperature
    from kalshi_weather.storage import WeatherStorage
    from research import forward_inputs_audit, receipt_causality
    from datetime import timedelta
    now = DAY+"T06:04:00Z"
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)
    row = dict(station_icao="KNYC",obs_time_utc=DAY+"T06:00:00Z",raw_text="KNYC RMK",temp_f=51)
    with WeatherStorage(tmp_path/"versions.sqlite") as store:
        db = store.conn
        store.insert_nws_observations([row])
        now = DAY+"T06:08:00Z"
        store.insert_nws_observations([dict(row,temp_f=61)])
        # Only the final reading in this one-second receipt bucket is visible.
        store.insert_nws_observations([dict(row,temp_f=62)])
        now = DAY+"T06:13:00Z"
        store.insert_nws_observations([dict(row,temp_f=42)])
        now = DAY+"T06:15:00Z"
        store.insert_nws_observations([dict(row,temp_f=None,raw_text="KNYC RMK INVALID")])
        assert db.execute("SELECT COUNT(*) FROM nws_observation_revisions").fetchone()[0]==4
        cutoff = datetime.fromisoformat(DAY+"T06:12:00+00:00")
        if censor=="forward":
            forward_inputs_audit.cutoff_views(db,cutoff)
        elif censor=="historical":
            receipt_causality.truncate(db,int(cutoff.timestamp()))
        if censor!="none":
            assert db.execute("SELECT COUNT(*) FROM nws_observation_revisions WHERE superseded_at IS NULL").fetchone()[0]==1
        idx = backtest._AsOfDataIndex(db,backtest._PointInTimeAudit())
        times = [("06:04:00",None),("06:04:01",51),("06:08:00",51),("06:08:01",62),("06:12:00",62)]
        if censor=="none":
            times += [("06:13:00",62),("06:13:01",42),("06:15:01",None)]
        for clock,temp in reversed(times):
            when = datetime.fromisoformat(DAY+"T"+clock+"+00:00")
            assert idx.latest_temperature("KNYC",when)==temp
            assert read(db,when.isoformat())[:2]==(temp,temp)
            assert latest_usable_temperature(db,when,"KNYC")==(
                cutoff-timedelta(minutes=12) if temp is not None else None)


def test_unverified_archive_does_not_inherit_replacement_receipt(tmp_path, monkeypatch):
    from kalshi_weather.storage import WeatherStorage
    now=DAY+"T06:15:00Z"
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso",lambda:now)
    with WeatherStorage(tmp_path/"invalid.sqlite") as store:
        db=store.conn
        db.execute("""INSERT INTO nws_observations(station_icao,obs_time_utc,fetched_at,temp_f,raw_text)
                    VALUES('KNYC',?,?,70,'KNYC RMK')""",(DAY+"T06:00:00Z",DAY+"T06:02:00Z"))
        row=dict(station_icao="KNYC",obs_time_utc=DAY+"T06:00:00Z",temp_f=55,raw_text="KNYC RMK COR")
        store.insert_nws_observations([row])
        assert read(db,DAY+"T06:14:00Z")[0] is None
        assert read(db,DAY+"T06:15:01Z")[0]==55
        now=DAY+"T06:08:00Z"
        with pytest.raises(sqlite3.IntegrityError,match="backwards"):
            store.insert_nws_observations([dict(row,temp_f=83)])
        assert read(db,DAY+"T06:15:01Z")[0]==55
