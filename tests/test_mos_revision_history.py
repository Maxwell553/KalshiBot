"""Later corrections cannot erase or alter an earlier forecast decision."""
from datetime import datetime
import sqlite3

import pytest

from kalshi_weather import backtest, model
from kalshi_weather.storage import WeatherStorage
from research import forward_inputs_audit, receipt_causality

BASE = dict(station_icao="KATL", target_date_lst="2026-12-17", tz_name="America/New_York")
ROW = dict(station_icao="KATL", model="NBS", runtime_utc="2026-12-17T00:00:00Z",
           available_at_utc="2026-12-17T02:00:00Z", ftime_utc="2026-12-17T12:00:00Z",
           txn_f=40., tmp_f=42., p06_pct=10.)


def ts(hm):
    return f"2026-12-17T{hm}Z"


@pytest.fixture
def bulletin(tmp_path, monkeypatch):
    with WeatherStorage(tmp_path/"weather.sqlite") as store:
        def write(when, **changes):
            monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: ts(when))
            return store.upsert_mos_forecasts([dict(ROW, **changes)])
        assert write("02:10:00") == 1
        yield store, write


def low(db, hm):
    return model.load_latest_mos_guidance(db, **BASE, metric="low", as_of_utc=ts(hm)).nbs_temp_f


def test_multiple_revisions_and_identical_repolls(bulletin):
    store, write = bulletin
    assert write("02:12:00", txn_f=None) == 0
    assert write("03:00:00", txn_f=41., p06_pct=80.) == 1
    assert write("03:00:00", txn_f=39., p06_pct=60.) == 1
    assert write("04:00:00", txn_f=38., p06_pct=40.) == 1
    db = store.conn
    assert db.execute("SELECT count(*) FROM mos_forecast_revisions").fetchone()[0] == 2
    idx = backtest._AsOfDataIndex(db,backtest._PointInTimeAudit())
    for hm, expected, rain in (("04:00:01",38,.4), ("02:10:00",None,None), ("02:10:01",40,.1),
                               ("04:00:00",39,.6), ("03:00:00",40,.1), ("03:00:01",39,.6)):
        at = datetime.fromisoformat(ts(hm))
        assert low(db,hm) == idx.load_mos_guidance(**BASE,metric="low",as_of_dt=at).nbs_temp_f == expected
        assert idx.load_remaining_day_rain_guidance(**BASE,as_of_dt=at).nbs_rem_pop == pytest.approx(rain)
    assert store.get_latest_data_freshness(datetime.fromisoformat(ts("02:30:00")))["mos_age_hours"] == 2.5


@pytest.mark.parametrize("method",["prefix","forward"])
def test_physical_truncation_restores_old_revision_without_future_receipts(bulletin,method):
    store, write = bulletin
    write("03:00:00",txn_f=41.)
    write("04:00:00",txn_f=42.)
    db = store.conn
    cutoff = datetime.fromisoformat(ts("04:00:00"))
    if method=="prefix":
        receipt_causality.truncate(db,int(cutoff.timestamp()))
    else:
        forward_inputs_audit.cutoff_views(db,cutoff)
    assert [tuple(r) for r in db.execute("SELECT txn_f,fetched_at FROM mos_forecasts")] == [(41.,ts("03:00:00"))]
    assert [tuple(r) for r in db.execute("SELECT txn_f,superseded_at FROM mos_forecast_revisions")] == [(40.,ts("03:00:00"))]
    assert low(db,"02:30:00") == 40 and low(db,"04:00:00") == 41


def test_future_release_and_unreceived_row_cannot_jointly_supersede_older_cycle(bulletin):
    store, write = bulletin
    write("08:10:00", runtime_utc=ts("06:00:00"),available_at_utc=ts("09:00:00"),txn_f=20.)
    write("09:05:00", runtime_utc=ts("06:00:00"),available_at_utc=ts("08:00:00"),
          ftime_utc=ts("18:00:00"),tmp_f=70.)
    assert low(store.conn,"08:30:00")==40
    assert low(store.conn,"09:00:00")==20


def test_legacy_reader_and_new_writer_upgrade(bulletin):
    store, _ = bulletin
    db = store.conn
    db.executescript("DROP TRIGGER preserve_mos_forecast_revision; DROP TABLE mos_forecast_revisions;")
    with WeatherStorage(store.db_path,read_only=True) as reader:
        assert low(reader.conn,"02:11:00")==40
        assert not reader.conn.execute("SELECT 1 FROM sqlite_master WHERE name='mos_forecast_revisions'").fetchone()
    with WeatherStorage(store.db_path) as writer:
        # Simulate an older writer on a separate connection.
        db.execute("UPDATE mos_forecasts SET txn_f=29,fetched_at=?", (ts("03:00:00"),))
        db.commit()
        assert low(writer.conn,"02:11:00")==40 and low(writer.conn,"03:00:01")==29


def test_rollback_does_not_publish_revision(bulletin):
    store, _ = bulletin
    db = store.conn
    with pytest.raises(sqlite3.IntegrityError), db:
        db.execute("UPDATE mos_forecasts SET txn_f=20,fetched_at=?", (ts("03:00:00"),))
        db.execute("UPDATE mos_forecasts SET fetched_at=NULL")
    assert not db.execute("SELECT * FROM mos_forecast_revisions").fetchall()
    assert low(db,"03:00:01")==40


def test_corrupt_history_cannot_double_count_rain(bulletin):
    store, write = bulletin
    write("03:00:00",txn_f=41.)
    store.conn.execute("INSERT INTO mos_forecast_revisions SELECT * FROM mos_forecast_revisions")
    with pytest.raises(ValueError, match="Overlapping"):
        low(store.conn,"02:30:00")
