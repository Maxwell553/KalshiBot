"""Synthetic publication, generation and local receipt times are independent."""
from contextlib import closing
import sqlite3

import pytest

from kalshi_weather import model, backtest
from kalshi_weather.storage import WeatherStorage

BASE=dict(station_icao="KATL",target_date_lst="2026-12-17",tz_name="America/New_York")


@pytest.fixture
def archive(tmp_path):
    with closing(WeatherStorage(tmp_path/"clock.sqlite")) as storage:
        yield storage.conn


def test_earlier_mos_survives_published_but_unreceived_replacement(archive):
    archive.executemany("""INSERT INTO mos_forecasts(station_icao,model,runtime_utc,available_at_utc,
         ftime_utc,txn_f,xnd_f,p06_pct,fetched_at) VALUES('KATL','NBS',?,?,'2026-12-17T12:00:00Z',?,3,?,?)""",[
        ("2026-12-16T18:00:00Z","2026-12-16T20:00:00Z",40,10,"2026-12-16T23:00:00Z"),
        ("2026-12-17T00:00:00Z","2026-12-17T02:00:00Z",31,90,"2026-12-17T04:25:58Z")])
    archive.row_factory=None
    for clock,low,pop in [("2026-12-17T03:00:00Z",40,.1),("2026-12-16T23:25:58-05:00",40,.1),
                          ("2026-12-17T04:25:59+00:00",31,.9)]:
        info=model.load_latest_mos_guidance(archive,**BASE,metric="low",as_of_utc=clock)
        rain=model.load_remaining_day_rain_guidance(archive,**BASE,as_of_utc=clock)
        assert info.nbs_temp_f==low
        assert rain.nbs_rem_pop==pytest.approx(pop)
    assert archive.row_factory is None


def test_mixed_mos_run_does_not_pull_future_rows(archive):
    archive.executemany("""INSERT INTO mos_forecasts(station_icao,model,runtime_utc,available_at_utc,
       ftime_utc,tmp_f,p06_pct,fetched_at) VALUES('KATL','NBS','2026-12-17T00:00:00Z',
       '2026-12-17T02:00:00Z',?,?,?,?)""",[
       ("2026-12-17T12:00:00Z",40,10,"2026-12-17T02:40:00Z"),
       ("2026-12-17T18:00:00Z",95,99,"2026-12-17T04:00:00Z")])
    early=model.load_latest_mos_guidance(archive,**BASE,metric="high",as_of_utc="2026-12-17T03:00:00Z")
    assert early.nbs_rem_extreme_f==40
    assert model.load_remaining_day_rain_guidance(archive,**BASE,as_of_utc="2026-12-17T03:00:00Z").nbs_rem_pop==pytest.approx(.1)


@pytest.mark.parametrize("field",["generated_at","fetched_at"])
def test_nws_issuance_alone_is_insufficient(archive,field):
    for issued,when,value in [("08","10",60),("12","18",95)]:
        clocks=dict(fetched_at="2026-12-17T12:30:00Z",generated_at="2026-12-17T12:00:00Z")
        clocks[field]=f"2026-12-17T{when}:00:00Z"
        for kind in ("daily","hourly"):
            archive.execute("""INSERT INTO nws_forecasts(station_icao,forecast_type,issued_at,generated_at,
                fetched_at,valid_start,valid_end,is_daytime,temp_f,precip_prob_pct,short_forecast)
                VALUES('KATL',?,?,?,?,'2026-12-17T20:00:00Z','2026-12-17T21:00:00Z',1,?,?,'Test')""",
                (kind,"2026-12-17T"+issued+":00:00Z",clocks["generated_at"],clocks["fetched_at"],value,value))
    for when,value in [("17:59:59",60),("18:00:01",95)]:
        kw=dict(BASE,as_of_utc="2026-12-17T"+when+"Z")
        assert model.load_latest_nws_point_forecast(archive,**kw,metric="high")== (value,value)
        assert model.load_remaining_day_nws_extreme(archive,**kw,metric="high")[0]==value
        assert model.load_remaining_day_rain_guidance(archive,**kw).nws_rem_pop_pct==value


def test_naive_asof_rejected(archive):
    with pytest.raises(ValueError,match="timezone"):
        model.load_latest_mos_guidance(archive,**BASE,metric="low",as_of_utc="2026-12-17T03:00:00")
    with pytest.raises(ValueError,match="timezone"):
        model.load_empirical_calibrations(archive,as_of_utc="2026-12-17T03:00:00")


def test_cached_bias_distinguishes_shrinkage_and_clip(archive):
    reader=backtest._AsOfDataIndex(archive,backtest._PointInTimeAudit())
    ts=model.decision_time("2026-12-15T16:00:00Z")
    reader._hist_bias_rows=[("KATL","model",f"2026-12-0{d}",4,None,ts,ts,ts) for d in (1,2,3,4)]
    reader._hist_bias_avail_dts=[ts]*4
    def bias(n,cap):
        return reader.load_rolling_model_station_biases(ts,target_date_lst="2026-12-17",
             shrinkage_n=n,max_abs_bias_f=cap)[("KATL","high")]["model"]
    assert bias(4,10)==2 and bias(12,10)==1 and bias(4,.5)==.5
