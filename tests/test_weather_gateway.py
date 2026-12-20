"""Synthetic NWS station file tests. No network calls."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import storage, weather_gateway as gateway
from kalshi_weather.config import BotSettings
from kalshi_weather.observation_index import ObservationIndex, latest_usable_temperature
from kalshi_weather.storage import WeatherStorage

NOW = datetime(2026, 12, 10, 17, 0, tzinfo=timezone.utc)
DATA = b"2026/12/10 16:53\nKMCO 101653Z 03008KT 10SM BKN150 18/10 A3012 \n"


@pytest.mark.parametrize("old,new", [
    (b"KMCO", b"KORL"), (b"101653Z", b"101651Z"), (b"12/10", b"11/10"),
    (b"18/10", b"//"), (b"18/10", b"15/10 18/10"), (b"18/10", b"99/10"),
    (b"18/10", b"TEST 18/10"), (b"18/10", b"COR 18/10"), (b"A3012", b""),
    (b"A3012", b"A3012 RMK T00950066"), (b"03008KT", b"101653Z"),
    (b"16:53", b"16:80"), (b"BKN150", b"\xff"), (b"A3012", b"A3012\nOTHER"),
])
def test_reject_unusable_gateway_file(old, new):
    assert gateway.gateway_row(DATA.replace(old, new), "KMCO", NOW) is None


def test_gateway_age_and_negative_temperature():
    assert not BotSettings(_env_file=None).gateway_observations
    assert gateway.gateway_row(DATA, "KMCO", NOW - timedelta(minutes=8)) is None
    assert gateway.gateway_row(DATA, "KMCO", NOW + timedelta(minutes=24)) is None
    assert gateway.gateway_row(DATA + b" " * 2100, "KMCO", NOW) is None
    assert gateway.gateway_row(DATA.replace(b"18/10", b"M04/M06"), "KMCO", NOW)["temp_f"] == 24.8


def test_gateway_arrival_and_replacement(monkeypatch, tmp_path):
    row = gateway.gateway_row(DATA, "KMCO", NOW)
    assert row["temp_f"] == 64.4
    with WeatherStorage(tmp_path/"db") as store:
        clock = ["2026-12-10T16:47:00Z"]
        monkeypatch.setattr(storage, "utc_now_iso", lambda: clock[0])
        store.insert_nws_observations([dict(row, obs_time_utc="2026-12-10T16:42:00Z",
                                           raw_text="METAR KMCO 101642Z -RA RMK AO2")])
        clock[0] = "2026-12-10T17:00:00Z"
        assert store.insert_nws_observations([row], new_times_only=True) == 1
        assert latest_usable_temperature(store.conn, NOW, "KMCO").minute == 42
        cutoff = NOW + timedelta(seconds=1)
        assert latest_usable_temperature(store.conn, cutoff, "KMCO").minute == 53
        corrected = dict(row, raw_text="METAR KMCO 101653Z RMK T01820050", temp_c=18.2, temp_f=64.76)
        clock[0] = "2026-12-10T17:01:00Z"
        assert store.insert_nws_observations([corrected], new_times_only=True) == 1
        assert store.insert_nws_observations([row], new_times_only=True) == 0
        idx = ObservationIndex(store.conn)
        assert idx.latest_temperature("KMCO", cutoff) == 64.4
        assert idx.latest_temperature("KMCO", NOW + timedelta(minutes=2)) == 64.76
        assert idx.load_intraday_active_liquid_rain(
            station_icao="KMCO", target_date_lst="2026-12-10", tz_name="America/New_York",
            as_of_dt=cutoff) == (True, True)


@pytest.mark.parametrize("status", [200, 429, 503])
def test_gateway_cap_rotation_and_backoff(monkeypatch, status):
    feed = gateway.GatewayFeed()
    store, budget, stop = Mock(), Mock(), Event()
    calls = []
    clock = [100.]
    monkeypatch.setattr(gateway, "time", Mock(monotonic=lambda: clock[0]))

    @contextmanager
    def stream(method, url, **kwargs):
        calls.append(url)
        yield httpx.Response(status, request=httpx.Request(method, url),
                             headers={"Retry-After": "125"}, stream=httpx.ByteStream(b"bad"))

    monkeypatch.setattr(gateway.httpx, "stream", stream)
    ages = {f"K{i:03d}": 60. for i in range(900)}
    ages.update({"KMCO": 54., "K/XX": 120.})
    for delta in [0, 10, 51]:
        clock[0] += delta
        feed.refresh(store, ages, "test", budget, stop)
    if status == 200:
        assert len(set(calls)) == len(calls) == 4
        assert all("KMCO" not in url and "K/XX" not in url for url in calls)
    else:
        assert len(calls) == 1
        budget.defer.assert_called_once_with(gateway.HOST, 125)
    store.insert_nws_observations.assert_not_called()


def test_valid_stream_is_stored_only_once(monkeypatch, tmp_path):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    @contextmanager
    def stream(method, url, **kwargs):
        assert method == "GET" and url == gateway.ROOT + "/KMCO.TXT"
        yield httpx.Response(200, request=httpx.Request(method, url), stream=httpx.ByteStream(DATA))

    monkeypatch.setattr(gateway.httpx, "stream", stream)
    monkeypatch.setattr(gateway, "datetime", Clock)
    monkeypatch.setattr(storage, "utc_now_iso", lambda: "2026-12-10T17:00:00Z")
    with WeatherStorage(tmp_path/"db") as store:
        for _ in range(2):
            gateway.GatewayFeed().refresh(store, {"KMCO": 62}, "test", Mock(), Event())
        assert store.conn.execute("SELECT COUNT(*) FROM nws_observation_receipts").fetchone()[0] == 1
        assert latest_usable_temperature(store.conn, NOW + timedelta(seconds=1), "KMCO").minute == 53
