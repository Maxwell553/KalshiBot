"""Synthetic forecast runs, no service requests or live database."""
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import collector
from kalshi_weather.config import BotSettings
from kalshi_weather.weather_open_meteo import OpenMeteoEnsembleClient


def quota(delay):
    req = httpx.Request("GET", "https://example.invalid/forecast")
    res = httpx.Response(429, headers={"Retry-After": str(delay)}, request=req)
    return httpx.HTTPStatusError("limited", request=req, response=res)


def meta(run="2026-12-20T18:00:00Z"):
    return SimpleNamespace(init_time_utc=run, availability_time_utc=run)


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    settings = BotSettings(_env_file=None, db_path=tmp_path/"weather.sqlite", open_meteo_models_raw="model")
    with collector.Stage1Collector(settings) as c:
        clock = SimpleNamespace(now=1000.)
        def sleep(seconds):
            clock.now += seconds
        monkeypatch.setattr(collector, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
        stations = [dict(icao_station=f"K{i:03}", latitude=53., longitude=-102., timezone="UTC")
                    for i in range(40)]
        monkeypatch.setattr(c.storage, "get_unique_stations", lambda: stations)
        api = Mock()
        api.get_model_meta.return_value = meta()
        monkeypatch.setattr(c, "open_meteo", api)
        yield c, clock, api


def forecast(stations):
    hourly = dict(time=[f"2026-12-21T{h:02}:00" for h in range(24)], temperature_2m=[30.]*24)
    return [(st, dict(hourly=hourly)) for st in stations]


def test_quota_resumes_same_run_without_repeating_completed_stations(sweep):
    c, clock, api = sweep
    batches = []
    def fetch(*, stations, **kwargs):
        batches.append(stations[0]["icao_station"])
        if len(batches) == 4:
            raise quota(36)
        return forecast(stations)
    api.fetch_ensemble_batch.side_effect = fetch
    assert c.collect_open_meteo_ensembles() == 40
    assert clock.now == 1036 and api.get_model_meta.call_count == 2
    assert batches == ["K000", "K008", "K016", "K024", "K024", "K032"]
    assert not c._ensemble_pending
    assert c.collect_open_meteo_ensembles(retry_only=True) == 0
    assert api.get_model_meta.call_count == 2


@pytest.mark.parametrize("delay", [36, 1200])
def test_repeated_or_long_limit_defers_without_relabeling(sweep, delay):
    c, clock, api = sweep
    api.fetch_ensemble_batch.side_effect = quota(delay)
    assert c.collect_open_meteo_ensembles() == 0
    assert c._ensemble_pending == {"model"}
    assert clock.now == (1036 if delay == 36 else 1000)
    before = api.get_model_meta.call_count
    assert c.collect_open_meteo_ensembles(retry_only=True) == 0
    assert api.get_model_meta.call_count == before
    clock.now += delay
    api.get_model_meta.return_value = meta("2026-12-21T00:00:00Z")
    api.fetch_ensemble_batch.side_effect = lambda stations, **kw: forecast(stations)
    assert c.collect_open_meteo_ensembles(retry_only=True) == 40
    assert not c._ensemble_pending
    api.fetch_highres_conus_batch.assert_not_called()
    assert not c.storage.conn.execute(
        "SELECT 1 FROM open_meteo_runs WHERE init_time_utc=?", (meta().init_time_utc,)).fetchone()


def test_missing_model_metadata_cannot_be_fabricated(sweep):
    c, clock, api = sweep
    api.get_model_meta.return_value = None
    assert c.collect_open_meteo_ensembles() == 0
    assert c._ensemble_pending == {"model"}
    api.fetch_ensemble_batch.assert_not_called()


def test_stop_interrupts_quota_wait(sweep, monkeypatch):
    c, clock, api = sweep
    api.fetch_ensemble_batch.side_effect = quota(36)
    monkeypatch.setattr(collector.time, "sleep", lambda _: setattr(c, "_stop_requested", True))
    assert c.collect_open_meteo_ensembles() == 0
    assert api.fetch_ensemble_batch.call_count == 1


def test_missing_middle_forecast_never_shifts_station_assignments():
    client = Mock()
    client.get_json.return_value = [{"hourly": {}}, {"hourly": {}}]
    stations = [dict(latitude=32., longitude=-101. + i) for i in range(3)]
    with pytest.raises(ValueError, match="Incomplete ensemble"):
        OpenMeteoEnsembleClient(http_client=client).fetch_ensemble_batch(
            stations=stations, model_id="model", forecast_days=4)
