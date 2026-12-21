"""Synthetic NOAA station data. Never contact NOAA or open a trading database."""
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
import time

import httpx
import pytest

from kalshi_weather import nomads
from kalshi_weather.storage import WeatherStorage

RUN = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
NOW = RUN + timedelta(hours=4, minutes=20)


def bulletin(model, leads, *, run=RUN):
    def field(tag, numbers):
        return f" {tag:4}" + "".join(f"{x:3}" if x is not None else "   " for x in numbers)

    edition = run.replace(minute=30 if model == "LAV" else 0)
    lines = [f" KATL    {nomads.LABELS[model]} GUIDANCE  {edition:%m/%d/%Y  %H%M} UTC "]
    lines.append(field("HR" if model == "GFS" else "UTC", [(run.hour + h) % 24 for h in leads]))
    if model == "NBS":
        lines.extend([field("FHR", leads), field("XND", [1] * len(leads))])
    if model == "LAV" and leads[0] == 26:
        lines.append(field("HR", leads))
    lines.append(field("TMP", [-1, 100] + [53] * (len(leads) - 2)))
    lines.append(field("P06", [100 if h % 6 == 0 else None for h in leads]))
    if model != "LAV":
        lines.append(field("P12", [0 if h % 12 == 0 else None for h in leads]))
        lines.append(field("TXN" if model == "NBS" else "N/X", [59 if h % 12 == 0 else None for h in leads]))
    return ("\n".join(lines) + "\n\n").encode("ascii")


GFS = bulletin("GFS", [*range(6, 61, 3), 66, 72])
NBS = bulletin("NBS", range(6, 73, 3))
LAV = [bulletin("LAV", range(1, 26)), bulletin("LAV", range(26, 39))]


@pytest.mark.parametrize("model,files,size,latency", [("GFS",[GFS],21,4), ("NBS",[NBS],23,2), ("LAV",LAV,38,1)])
def test_valid_files_keep_clocks_and_blank_fields(model, files, size, latency):
    rows = nomads.parse_files(model, RUN, {"KATL"}, files)
    assert len(rows) == size
    assert rows[0]["tmp_f"] == -1 and rows[1]["tmp_f"] == 100
    assert rows[1]["p06_pct"] is None
    assert rows[-1]["ftime_utc"] == (RUN + timedelta(hours=38 if model == "LAV" else 72)).strftime(nomads.ISO)
    assert rows[-1]["available_at_utc"] == (RUN + timedelta(hours=latency)).strftime(nomads.ISO)
    if model != "LAV":
        assert rows[2]["txn_f"] == 59 and rows[2]["p12_pct"] == 0
        assert rows[2]["p06_pct"] == 100
    else:
        assert rows[25]["ftime_utc"] == "2026-12-22T14:00:00Z"


@pytest.mark.parametrize("files", [
    LAV[:1], LAV[::-1], [LAV[0], LAV[1].replace(b"1230", b"1200")],
    [LAV[0] + LAV[0], LAV[1]], [LAV[0].replace(b"100", b"999"), LAV[1]],
    [LAV[0], LAV[1].replace(b"KATL", b"KDFW")],
    [LAV[0].replace(b"LAMP", b"MOS"), LAV[1]], [LAV[0], LAV[1][:-12]],
])
def test_wrong_or_incomplete_lamp_input_rejected(files):
    with pytest.raises((KeyError, ValueError)):
        nomads.parse_files("LAV", RUN, {"KATL"}, files)


@pytest.fixture
def store(tmp_path):
    with WeatherStorage(tmp_path / "weather.sqlite") as db:
        with db.conn:
            db.conn.execute("""
                INSERT INTO station_mappings(target_key,series_ticker,city_name,icao_station,
                    settlement_source,rules_excerpt,is_non_obvious_station,dst_lst_note,verified_at)
                VALUES ('test','series','Atlanta','KATL','CLI','test',0,'lst','2026-12-19T00:00:00Z')
            """)
        db.upsert_mos_forecasts([dict(station_icao="KATL", model="GFS",
            runtime_utc="2026-12-21T06:00:00Z", available_at_utc="2026-12-21T10:00:00Z",
            ftime_utc="2026-12-21T15:00:00Z", tmp_f=40)])
        yield db


def recover(store, now=NOW):
    return nomads.recover(store, Mock(), user_agent="test", now=now,
                          deadline=time.monotonic()+10, stopped=lambda: False)


def test_no_early_read_and_no_second_write(store, monkeypatch):
    download = Mock(return_value=GFS)
    monkeypatch.setattr(nomads, "_download", download)
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: "2026-12-21T16:20:02Z")
    assert recover(store, NOW-timedelta(minutes=6)) == 0
    download.assert_not_called()
    assert recover(store) == 21
    assert recover(store) == 0
    download.assert_called_once()
    assert download.call_args.args[2] == "gfs_mos/prod/gfs_mos.20261221/mdl_gfsmav.t12z"
    assert store.conn.execute("select min(fetched_at) from mos_forecasts where tmp_f!=40").fetchone()[0] == "2026-12-21T16:20:02Z"
    assert store.conn.execute("select count(*) from mos_forecast_revisions").fetchone()[0] == 0


def test_archive_wins_race_even_for_partial_run(store, monkeypatch):
    def download(*args):
        assert not store.conn.in_transaction
        store.upsert_mos_forecasts([dict(station_icao="KATL", model="GFS",
            runtime_utc="2026-12-21T12:00:00Z", available_at_utc="2026-12-21T16:00:00Z",
            ftime_utc="2026-12-21T18:00:00Z", tmp_f=42)])
        return GFS
    monkeypatch.setattr(nomads, "_download", download)
    assert recover(store) == 0
    assert store.conn.execute("select count(*) from mos_forecasts").fetchone()[0] == 2
    assert store.conn.execute("select max(tmp_f) from mos_forecasts").fetchone()[0] == 42


@pytest.mark.parametrize("status", [429, 503])
def test_nomads_respects_host_budget(status):
    budget = Mock()
    transport = httpx.MockTransport(lambda req: httpx.Response(status, headers={"Retry-After":"1800"}))
    with httpx.Client(transport=transport) as client, pytest.raises(httpx.HTTPStatusError):
        nomads._download(client, budget, "file", time.monotonic()+10)
    assert budget.acquire.call_args.args == (nomads.HOST, 10.)
    budget.defer.assert_called_once_with(nomads.HOST, 1800)
