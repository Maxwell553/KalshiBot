"""A slow optional forecast feed must not schedule sleeps inside account checks."""
from email.utils import formatdate
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from kalshi_weather import demo_trader, http_client
from kalshi_weather.weather_open_meteo import OpenMeteoEnsembleClient


@pytest.fixture
def cycle(monkeypatch):
    clock = [100., 1800000000.]
    naps, calls, replies = [], [], []
    fake_time = SimpleNamespace(monotonic=lambda:clock[0], time=lambda:clock[1], sleep=naps.append)
    monkeypatch.setattr(demo_trader,"time",fake_time)
    monkeypatch.setattr(http_client,"time",fake_time)
    def serve(request):
        calls.append(request)
        result = replies.pop(0)
        if isinstance(result,Exception):
            raise result
        return result
    transport = httpx.MockTransport(serve)
    monkeypatch.setattr(httpx.Client,"_transport_for_url",lambda self,url:transport)
    bot = demo_trader.DemoTrader.__new__(demo_trader.DemoTrader)
    bot._highres_failures=0
    bot._highres_retry_at=0.
    bot.storage=MagicMock()
    bot.storage.conn.execute.return_value.fetchall.return_value=[
        dict(icao_station="KNYC",latitude=40.,longitude=-74.,timezone="America/New_York")]
    return bot, clock, calls, replies, naps


@pytest.mark.parametrize("value,delay", [
    ("1200",1200), (formatdate(1800000900,usegmt=True),900), ("1",300),
    ("-9",300), ("NaN",300), ("junk",300), ("",300)])
def test_retry_after_never_sleeps_or_advances_forecast_receipt(cycle,value,delay):
    bot,clock,calls,replies,naps=cycle
    replies.append(httpx.Response(429,headers={"Retry-After":value}))
    assert bot._refresh_highres_conus_forecasts()==0
    assert bot._highres_retry_at==clock[0]+delay
    assert len(calls)==1 and calls[0].extensions["timeout"]["read"]==3
    clock[0]+=delay-.1
    assert bot._refresh_highres_conus_forecasts()==0
    assert not naps and len(calls)==1
    bot.storage.insert_open_meteo_run.assert_not_called()


def test_success_after_outage_resets_backoff_and_stores_only_real_batch(cycle):
    bot,clock,calls,replies,naps=cycle
    replies.extend([httpx.ReadTimeout("unavailable"),httpx.Response(503),httpx.Response(200,json=[]),
                    httpx.Response(200,json=dict(hourly={
                        "time":[f"2026-12-{day}T{hr:02}:00" for day in (17,18) for hr in range(24)],
                        "temperature_2m_gfs_hrrr":[55.]*48}))])
    for delay in (300,600,1200):
        assert bot._refresh_highres_conus_forecasts()==0
        assert bot._highres_retry_at==clock[0]+delay
        clock[0]+=delay
    bot.storage.insert_open_meteo_run.assert_not_called()
    assert bot._refresh_highres_conus_forecasts()>0
    assert bot._highres_failures==0 and bot._highres_retry_at==0
    assert not naps and len(calls)==4
    assert bot.storage.insert_open_meteo_run.call_count==1
    assert bot.storage.insert_open_meteo_run.call_args.kwargs["model_id"]=="gfs_hrrr"


def test_collector_retry_policy_is_independent(cycle):
    _,_,calls,replies,naps=cycle
    replies.extend([httpx.Response(429,headers={"Retry-After":"1"}),httpx.Response(200,json=[])])
    with OpenMeteoEnsembleClient() as om:
        om.fetch_highres_conus_batch(stations=[dict(icao_station="KNYC",latitude=40,longitude=-74)])
    assert len(calls)==2 and naps[0]==1
