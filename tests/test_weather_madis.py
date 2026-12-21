"""Synthetic NOAA high-frequency NetCDF files, local observations and simulated HTTP."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import gzip
import io
from threading import Event
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from scipy.io import netcdf_file

from kalshi_weather import weather_madis as madis
from kalshi_weather.config import BotSettings
from kalshi_weather.observation_index import ObservationIndex, latest_usable_temperature
from kalshi_weather.storage import WeatherStorage


HOUR = datetime(2026, 12, 10, 16, tzinfo=timezone.utc)
NOW = HOUR + timedelta(minutes=23)
STAMP = HOUR + timedelta(minutes=15)
RAW = b"KDFW,1,26/12/10 16:15:00," + b"0," * 12 + b"10,0"
REPORT = dict(stationId=b"KDFW", providerId=b"KDFW", dataProvider=b"HF-METAR",
              temperature=283.15, temperatureDD=b"V", temperatureStatus=0, temperatureQCR=0,
              observationTime=STAMP.timestamp(), reportTime=STAMP.timestamp()+20,
              receivedTime=STAMP.timestamp()+25, rawMessage=RAW)


def archive(*overrides, unit=b"kelvin"):
    values = [dict(REPORT, **override) for override in overrides]
    out = io.BytesIO()
    with netcdf_file(out, "w") as ds:
        ds.title = b"MADIS - Meteorological Surface - High frequency METAR"
        ds.startTime = b"2026-12-10T16:00:00Z"
        ds.endTime = b"2026-12-10T16:59:59Z"
        ds.createDimension("recNum", None)
        for field, value in REPORT.items():
            if isinstance(value, bytes) and len(value) > 1:
                ds.createDimension(field+"Len", 128)
                a = ds.createVariable(field, "c", ("recNum", field+"Len"))
                for i, row in enumerate(values):
                    a[i, :] = np.frombuffer(row[field].ljust(128, b"\0"), dtype="S1")
            else:
                a = ds.createVariable(field, "c" if isinstance(value, bytes) else "d", ("recNum",))
                a[:] = np.array([r[field] for r in values])
                if field.endswith("Time"):
                    a.units = madis.TIME_UNIT
                if field == "temperature":
                    a.units = unit
        ds.flush()
        return gzip.compress(out.getvalue())


def read(*overrides, now=NOW, stations=("KDFW",)):
    return madis.decode(archive(*overrides), set(stations), HOUR, now)


@pytest.mark.parametrize("change", [
    dict(stationId=b"KDAL"), dict(providerId=b"KDAL"), dict(dataProvider=b"OTHER"),
    dict(temperatureDD=b"Q"), dict(temperatureStatus=1), dict(temperatureQCR=1),
    dict(temperature=float("nan")), dict(temperature=283.9), dict(temperature=284.15),
    dict(receivedTime=NOW.timestamp()+1), dict(reportTime=STAMP.timestamp()-1),
    dict(observationTime=STAMP.timestamp()+1), dict(observationTime=HOUR.timestamp()-300),
    dict(rawMessage=RAW.replace(b"KDFW", b"KDAL")), dict(rawMessage=RAW.replace(b":15:", b":20:")),
])
def test_reject_inconsistent_evidence(change):
    assert read(change) == []


def test_ambiguity_age_and_size(monkeypatch):
    row, = read({}, {})
    assert row["temp_f"] == 50 and row["temp_c"] == 10
    assert not read({}, dict(temperature=284.15, rawMessage=RAW.replace(b",10,", b",11,")), {})
    assert not read({}, dict(temperatureDD=b"Q"))
    assert not read({}, now=STAMP+timedelta(minutes=31))
    assert not read({}, stations=("KDAL",))
    with pytest.raises(ValueError, match="units"):
        madis.decode(archive({}, unit=b"degC"), {"KDFW"}, HOUR, NOW)
    with pytest.raises(ValueError, match="hour"):
        madis.decode(archive({}), {"KDFW"}, HOUR-timedelta(hours=1), NOW)
    monkeypatch.setattr(madis, "MAX_UNPACKED", 16)
    with pytest.raises(ValueError, match="archive"):
        read({})


@pytest.mark.parametrize("bulk", [True, False])
def test_actual_receipt_revision_and_no_false_rain_clear(tmp_path, monkeypatch, bulk):
    clock = ["2026-12-10T16:23:00Z"]
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: clock[0])
    with WeatherStorage(tmp_path / "test.sqlite") as store:
        report, = read({})
        earlier = dict(report, obs_time_utc="2026-12-10T16:05:00Z",
                       raw_text="METAR KDFW 101605Z -RA RMK AO2", temp_c=5, temp_f=41)
        store.insert_nws_observations([earlier])
        assert store.insert_nws_observations([report], new_times_only=True) == 1
        assert latest_usable_temperature(store.conn, NOW, "KDFW") is None
        after = NOW + timedelta(seconds=1)
        assert latest_usable_temperature(store.conn, after, "KDFW") == STAMP
        clock[0] = "2026-12-10T16:25:00Z"
        corrected = dict(report, temp_f=50.9, temp_c=10.5, precip_last_hour_mm=0.254,
                         raw_text="METAR KDFW 101615Z RMK T01050042 P0001")
        assert store.insert_nws_observations([corrected], new_times_only=bulk) == 1
        assert store.insert_nws_observations([report], new_times_only=True) == 0
        idx = ObservationIndex(store.conn)
        assert idx.latest_temperature("KDFW", after) == 50
        assert idx.latest_temperature("KDFW", NOW + timedelta(minutes=3)) == pytest.approx(50.9)
        assert idx.load_intraday_active_liquid_rain(
            station_icao="KDFW", target_date_lst="2026-12-10",
            tz_name="America/Chicago", as_of_dt=after) == (True, True)
        assert store.conn.execute("""SELECT COUNT(*) FROM nws_observation_receipts
            WHERE temp_f=50.9 AND precip_last_hour_mm=.254 AND recorded_at=?""", clock).fetchone()[0] == 1


def test_request_cost_rollover_cache_and_backoff(tmp_path, monkeypatch):
    assert not BotSettings(_env_file=None).madis_observations
    clock = Mock()
    clock.now.return_value = NOW
    monkeypatch.setattr(madis, "datetime", clock)
    clock.fromtimestamp = datetime.fromtimestamp
    stops = Event()
    req = httpx.Request("GET", "https://example.invalid/")
    def reply(status, data=b"", **headers):
        return closing(httpx.Response(status, stream=httpx.ByteStream(data), headers=headers, request=req))
    calls = Mock(side_effect=[reply(200, archive({}), **{"Last-Modified": "Thu, 10 Dec 2026 16:20:00 GMT"}),
                              reply(404), reply(304), reply(429, **{"Retry-After": "180"})])
    monkeypatch.setattr(madis.httpx, "stream", calls)
    feed = madis.MadisFeed()
    budget = Mock()
    with WeatherStorage(tmp_path / "test.sqlite") as store:
        stations = {f"K{i:03d}" for i in range(500)} | {"KDFW"}
        for _ in range(3):
            feed.refresh(store, stations, "test", budget, stops)
        assert store.conn.execute("SELECT COUNT(*) FROM nws_observations").fetchone()[0] == 1
    assert calls.call_count == 4
    assert calls.call_args_list[0].args[1].endswith("20261210_1600.gz")
    assert calls.call_args_list[1].args[1].endswith("20261210_1500.gz")
    assert "If-Modified-Since" in calls.call_args_list[2].kwargs["headers"]
    budget.defer.assert_called_once_with(madis.HOST, 180)


def test_same_temperature_with_direct_rain_is_not_hidden(tmp_path, monkeypatch):
    clock = ["2026-12-10T16:23:00Z"]
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: clock[0])
    row, = read({})
    with WeatherStorage(tmp_path / "test.sqlite") as store:
        store.insert_nws_observations([row], new_times_only=True)
        clock[0] = "2026-12-10T16:24:00Z"
        assert store.insert_nws_observations([dict(row, raw_text="Light Rain")]) == 1
        assert store.insert_nws_observations([row], new_times_only=True) == 0
        idx = ObservationIndex(store.conn)
        def rain(at):
            return idx.load_intraday_active_liquid_rain(station_icao="KDFW", target_date_lst="2026-12-10",
                                                       tz_name="America/Chicago", as_of_dt=at)
        assert rain(NOW+timedelta(seconds=30)) == (False, False)
        assert rain(NOW+timedelta(seconds=90)) == (True, True)


def test_large_padded_archive_keeps_reports_on_both_sides_of_blanks():
    # Real hourly files can have tens of thousands of empty station slots.
    one = gzip.decompress(archive({}))
    two = gzip.decompress(archive({}, {}))
    stride = len(two) - len(one)
    count = 31817
    header = one[:4] + count.to_bytes(4, "big") + one[8:]
    padding = bytes(stride * (count - 2))
    payload = gzip.compress(header + padding + one[-stride:], compresslevel=1)
    assert madis.decode(payload, {"KDFW"}, HOUR, NOW) == read({})
    # A conflicting record after the gap must still disqualify the first.
    bad = gzip.decompress(archive(dict(temperatureDD=b"Q")))
    ambiguous = gzip.compress(header + padding + bad[-stride:], compresslevel=1)
    assert madis.decode(ambiguous, {"KDFW"}, HOUR, NOW) == []


def test_madis_independent_population_record_and_wire_bounds(monkeypatch):
    monkeypatch.setattr(madis, "MAX_REPORTS", 1)
    assert read(dict(stationId=b""), {}) == read({})
    with pytest.raises(ValueError, match="populated"):
        read({}, dict(stationId=b"KORD"))
    with pytest.raises(ValueError, match="archive"):
        madis.decode(gzip.compress(b"CDF\x01" + (madis.MAX_RECORDS + 1).to_bytes(4, "big")),
                     {"KDFW"}, HOUR, NOW)
    monkeypatch.setattr(madis, "MAX_PACKED", 8)
    with pytest.raises(ValueError, match="Oversized"):
        read({})


def test_madis_rejects_bad_checksum_and_truncated_archive():
    damaged = bytearray(archive({}))
    damaged[-8] ^= 1
    with pytest.raises(gzip.BadGzipFile):
        madis.decode(damaged, {"KDFW"}, HOUR, NOW)
    with pytest.raises(EOFError):
        madis.decode(archive({})[:-2], {"KDFW"}, HOUR, NOW)
