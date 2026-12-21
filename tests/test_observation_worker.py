from datetime import datetime, timezone
import gzip
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import observation_worker as worker
from kalshi_weather.observation_index import latest_usable_temperature
from kalshi_weather.storage import WeatherStorage
from kalshi_weather import storage

HEADER = 'station_id,observation_time,raw_text,temp_c,precip_in\n'
LINE = 'KDFW,2026-12-10T10:53:00.000Z,METAR KDFW 101053Z RMK T01220083,12,0.1\n'


def rows(text):
    return worker.cache_rows(gzip.compress((HEADER+text).encode()), {'KDFW'})


def test_archive_station_timestamp_and_ambiguity():
    row, = rows(LINE)
    assert row['temp_f'] == pytest.approx(53.96)
    assert row['precip_last_hour_mm'] == pytest.approx(2.54)
    assert not rows(LINE.replace('METAR KDFW', 'METAR KORD'))
    assert not rows(LINE.replace('101053Z', '101054Z'))
    assert not rows(LINE.replace('2026-', '2999-'))
    assert not rows(LINE+LINE.replace('T0122','T0111'))
    assert not rows(LINE.replace('T01220083,12','NAN,nan'))
    with pytest.raises(gzip.BadGzipFile):
        worker.cache_rows(b'uncompressed', {'KDFW'})


def test_bulk_cannot_undo_correction_or_change_receipt(tmp_path, monkeypatch):
    with WeatherStorage(tmp_path/'weather.sqlite') as store:
        t = ['2026-12-10T11:00:00Z']
        monkeypatch.setattr(storage,'utc_now_iso',lambda:t[0])
        assert store.insert_nws_observations(rows(LINE), new_times_only=True) == 1
        assert latest_usable_temperature(store.conn,datetime.fromisoformat(t[0]),'KDFW') is None
        t[0] = '2026-12-10T11:01:00Z'
        assert store.insert_nws_observations(rows(LINE), new_times_only=True) == 0
        assert store.insert_nws_observations(rows(LINE.replace('T0122','T0111'))) == 1
        t[0] = '2026-12-10T11:02:00Z'
        assert store.insert_nws_observations(rows(LINE), new_times_only=True) == 0
        old, = store.conn.execute('select fetched_at from nws_observation_revisions')
        assert old[0]=='2026-12-10T11:00:00Z'
        new, = store.conn.execute('select fetched_at,temp_f from nws_observations')
        assert new[0]=='2026-12-10T11:01:00Z' and new[1]==pytest.approx(51.98)


def test_rotation_is_bounded_even_when_priority_is_saturated():
    stations = {f'K{i:03}' for i in range(200)}
    priority = {'K198','K199'}
    attempts = {}
    for minute in range(50):
        batch = worker.select_stations(stations,priority,{'K199':26},attempts,60*minute)
        assert len(batch)==len(set(batch))==8
        assert priority <= set(batch)
        attempts.update(dict.fromkeys(batch,60*minute))
    assert set(attempts)==stations


def test_cache_backoff_does_not_stop_other_feed(monkeypatch,tmp_path):
    with WeatherStorage(tmp_path/'weather.sqlite') as store:
        store.get_unique_stations = lambda:[dict(icao_station='KDFW')]
        bulk = Mock(return_value=httpx.Response(
            429, headers={'Retry-After':'150'}, request=httpx.Request('GET',worker.CACHE)))
        monkeypatch.setattr(worker.httpx,'get',bulk)
        direct = Mock(return_value=rows(LINE))
        monkeypatch.setattr(worker,'fetch_live_nws_5min_observations',direct)
        refresh = worker.Refresh()
        settings = SimpleNamespace(nws_user_agent='test',safety=SimpleNamespace(trading_env='demo'))
        for _ in range(2):
            refresh.once(store,settings,threading.Event())
        bulk.assert_called_once()
        assert direct.call_args_list[0].args[0]==['KDFW']
        assert store.conn.execute('select count(*) from nws_observations').fetchone()[0]==1


def test_lifecycle(monkeypatch):
    started = threading.Event()
    done = threading.Event()
    def run(settings, stop, budget):
        started.set()
        if stop.wait(3):
            done.set()
    monkeypatch.setattr(worker,'_run',run)
    with worker.observation_worker(SimpleNamespace(background_observations=False)):
        assert not started.is_set()
    with worker.observation_worker(SimpleNamespace(background_observations=True)):
        assert started.wait(2)
    assert done.is_set()


def test_recent_network_refresh_spares_top_up_budget():
    assert worker.select_stations({'KLAS','KDFW'}, {'KLAS'}, {'KLAS':5, 'KDFW':21}, {},100)==['KDFW']


def test_scoped_priority(tmp_path):
    with WeatherStorage(tmp_path/'weather.sqlite') as store:
        db=store.conn
        with db:
            for k,station in [('KXHIGHX','KORD'),('KXRAIN:ABC','KDFW')]:
                db.execute("""INSERT INTO station_mappings(target_key,series_ticker,icao_station,
                city_name,settlement_source,rules_excerpt,is_non_obvious_station,dst_lst_note,verified_at)
                VALUES(?,?,?,'Test','test','test',0,'test','2026-12-10T00:00:00Z')""",(k,k,station))
            db.execute("""INSERT INTO demo_orders(trading_env, order_id,market_ticker,side,price,
                count,status,created_at,updated_at) VALUES('demo','1','KXHIGHX-TEST','bid',.5,
                1,'resting','2026-12-10T00:00:00Z','2026-12-10T00:00:00Z')""")
            db.execute("""INSERT INTO demo_fills(trading_env,fill_id,market_ticker,count,
                created_time,raw_json) VALUES('demo','1','KXRAIN-TEST-ABC',1,'2026-12-10T00:00:00Z','{}')""")
        assert worker.priority_stations(db,'demo')=={'KORD','KDFW'}
        assert not worker.priority_stations(db,'other')


@pytest.mark.parametrize("failures, expected", [
    (["ReadTimeout"] * 4, [5, 10, 5, 10, 5]),
    (["ReadTimeout"] * 3, [5, 5, 5, 5, 5]),
    (["ConnectTimeout"] * 8, [5, 5, 5, 5, 5]),
    (["ReadTimeout"] * 7 + ["HTTP 429"], [5, 5, 5, 5]),
])
def test_station_latency_budget_is_temporary_without_more_requests(monkeypatch, failures, expected):
    clock = SimpleNamespace(now=1000.)
    monkeypatch.setattr(worker, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: clock.now))
    refresh = worker.Refresh()
    refresh.cache_due = 2000.
    store = Mock()
    stations = [f"K{i:03}" for i in range(16)]
    store.get_unique_stations.return_value = [dict(icao_station=s) for s in stations]
    monkeypatch.setattr(worker, "latest_ages", lambda *_: {})
    monkeypatch.setattr(worker, "priority_stations", lambda *_: set())
    settings = SimpleNamespace(nws_user_agent="test", safety=SimpleNamespace(trading_env="demo"),
                               gateway_observations=True)
    seen = []

    def earlier_feed(*_):
        if clock.now == 1120:
            clock.now += 20

    def direct(batch, **kwargs):
        assert set(batch) <= set(stations) and len(set(batch)) == len(batch) == 8
        assert kwargs["max_retries"] == 0 and kwargs["max_workers"] == 4
        if not seen:
            kwargs["failures_out"].update(zip(batch, failures))
            clock.now += 10
        seen.append(kwargs["timeout_seconds"])
        return []

    monkeypatch.setattr(worker, "fetch_live_nws_5min_observations", direct)
    monkeypatch.setattr(refresh.gateway, "refresh", earlier_feed)
    for start in [1000, 1060, 1120, 1180, 1240]:
        clock.now = start
        refresh.once(store, settings, threading.Event())
    assert seen == expected


@pytest.mark.parametrize("offset", [0, 1800])
def test_slow_windows_keep_batch_size_backoff_and_elapsed_limits(monkeypatch, offset):
    clock = SimpleNamespace(wall=3599, elapsed=100.)
    monkeypatch.setattr(worker, "time", SimpleNamespace(
        monotonic=lambda: clock.elapsed, time=lambda: clock.wall))
    refresh = worker.Refresh()
    refresh.cache_due = float("inf")
    store = Mock()
    store.get_unique_stations.return_value = [dict(icao_station=f"K{i:03}") for i in range(16)]
    settings = SimpleNamespace(nws_user_agent="test", safety=SimpleNamespace(trading_env="demo"),
                               gateway_observations=True)
    monkeypatch.setattr(worker, "latest_ages", lambda *_: {})
    monkeypatch.setattr(worker, "priority_stations", lambda *_: set())
    samples = []

    def earlier(*_):
        if clock.wall == 7201 + offset:
            clock.elapsed += 20

    def fetch(batch, **kw):
        assert len(set(batch)) == len(batch) == 8
        assert kw["max_workers"] == 4 and kw["max_retries"] == 0
        samples.append((clock.wall - offset, kw["timeout_seconds"]))
        if clock.wall == 10800 + offset:
            kw["failures_out"][batch[0]] = "HTTP 429"
        return []

    monkeypatch.setattr(refresh.gateway, "refresh", earlier)
    monkeypatch.setattr(worker, "fetch_live_nws_5min_observations", fetch)
    for wall in [3599, 3600, 3719, 3720, 7201, 10800, 10860, 10920]:
        clock.wall = wall + offset
        clock.elapsed += 60
        refresh.once(store, settings, threading.Event())
    assert samples == [(3599, 5), (3600, 10), (3719, 10), (3720, 5),
                       (7201, 5), (10800, 10), (10920, 5)]


@pytest.mark.parametrize("duration, failures, earlier, hourly, half_hour", [
    (10, [], 0, [10, 10, 5, 5], [10, 5, 5, 5]),
    (15, ["ReadTimeout"], 0, [10, 10, 5, 5], [10, 5, 5, 5]),
    (4.99, [], 0, [10, 5, 5, 5], [10, 5, 5, 5]),
    (5, [], 20, [10, 5, 5, 5], [10, 5, 5, 5]),
    (10, ["HTTP 429"], 0, [10, 5], [10, 5]),
    (10, ["ReadTimeout"] * 4, 0, [10, 10, 10, 10], [10, 10, 10, 10]),
])
@pytest.mark.parametrize("offset", [0, 1800])
def test_only_slow_hourly_batch_carries_one_extra_poll(
    monkeypatch, duration, failures, earlier, hourly, half_hour, offset,
):
    expected = half_hour if offset else hourly
    clock = SimpleNamespace(now=73.)
    monkeypatch.setattr(worker, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: clock.now + offset))
    refresh = worker.Refresh()
    refresh.cache_due = float("inf")
    store = Mock()
    store.get_unique_stations.return_value = [dict(icao_station=f"K{i:03}") for i in range(16)]
    settings = SimpleNamespace(nws_user_agent="test", safety=SimpleNamespace(trading_env="demo"),
                               gateway_observations=True)
    monkeypatch.setattr(worker, "latest_ages", lambda *_: {})
    monkeypatch.setattr(worker, "priority_stations", lambda *_: set())
    samples = []

    def gateway(*_):
        if clock.now == 133:
            clock.now += earlier

    def fetch(batch, **kw):
        assert len(set(batch)) == len(batch) == 8
        assert kw["max_workers"] == 4 and kw["max_retries"] == 0
        if not samples:
            kw["failures_out"].update(zip(batch, failures))
        samples.append(kw["timeout_seconds"])
        clock.now += duration
        return []

    monkeypatch.setattr(refresh.gateway, "refresh", gateway)
    monkeypatch.setattr(worker, "fetch_live_nws_5min_observations", fetch)
    for start in (73, 133, 193, 253):
        clock.now = start
        refresh.once(store, settings, threading.Event())
    assert samples == expected
