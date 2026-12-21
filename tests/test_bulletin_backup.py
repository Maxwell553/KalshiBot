"""Official daily bulletin failover with synthetic NWS products and isolated pacing."""
from contextlib import nullcontext
from datetime import datetime, timezone
import sqlite3
from unittest.mock import Mock
from uuid import UUID

import httpx
import pytest

from kalshi_weather import bulletin_backup as backup, weather_nws
from kalshi_weather.read_budget import ReadBudget

NOW = datetime(2026, 12, 21, 14, 20, tzinfo=timezone.utc)
STATIONS = {"KSAT": "America/Chicago"}
DSM = "DSMSAT\nKSAT DS 0800 21/12 620725/ 390320//"
CLI = """CLISAT
CLIMATE SUMMARY FOR DECEMBER 21 2026
VALID AS OF 8:00 AM
TEMPERATURE (F)
 MAXIMUM 62 7:25 AM
 MINIMUM 39 3:20 AM
"""


def report(n=1, text=DSM):
    return dict(id=str(UUID(int=n)), productCode=text[:3], issuingOffice="KEWX",
                issuanceTime="2026-12-21T14:14:00+00:00", productText=text)


def service(*products):
    def get(url, **kwargs):
        if url == backup.PRODUCTS:
            return httpx.Response(200, json={"@graph": list(products)}, request=httpx.Request("GET", url))
        row = next(p for p in products if url == backup.PRODUCTS + "/" + p["id"])
        return httpx.Response(200, json=row, request=httpx.Request("GET", url))
    client = Mock()
    client.stream.side_effect = lambda method, url, **kw: nullcontext(get(url, **kw))
    return client


@pytest.mark.parametrize("text", [CLI, DSM])
def test_verified_report_from_fixed_nws_host(text):
    client = service(report(text=text))
    budget = Mock()
    rows = backup.BulletinBackup()._recent(client, STATIONS, budget, NOW)
    row = rows["KSAT", "2026-12-21", "0800"]
    assert (row["max_temp_f"], row["min_temp_f"]) == (62, 39)
    assert client.stream.call_count == budget.acquire.call_count == 2
    assert client.stream.call_args_list[0].kwargs["params"]["location"] == "SAT"


@pytest.mark.parametrize("text", [
    DSM.replace("KSAT", "KDFW"), DSM.replace("0800", "0900"), DSM.replace("0800", "0760"),
    DSM.replace("620725", "M"), DSM.replace("620725", "380725"), DSM.replace("21/12", "19/12"),
    CLI.replace("CLISAT", "CLIDFW"), CLI.replace("VALID AS OF", "MISSING"), CLI + DSM,
])
def test_reject_ambiguous_or_incomplete_evidence(text):
    assert backup._parse(report(text=text), STATIONS, NOW) is None


@pytest.mark.parametrize("bad", [
    {"issuanceTime": "2026-12-21T15:02:00Z"}, {"issuanceTime": "2026-12-21T14:00:00"},
    {"issuanceTime": "2026-12-21T12:00:00Z"}, {"id": "https://example.invalid"},
])
def test_invalid_listing_stops_before_detail(bad):
    client = service({**report(), **bad})
    with pytest.raises(ValueError):
        backup.BulletinBackup()._recent(client, STATIONS, Mock(), NOW)
    assert client.stream.call_count == 1


def test_conflict_blocks_entire_batch():
    client = service(report(), report(2, DSM.replace("620725", "640725")))
    with pytest.raises(ValueError, match="Conflicting"):
        backup.BulletinBackup()._recent(client, STATIONS, Mock(), NOW)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("compact", "clock"), [
    ("0725", "725 AM"), ("0725", "07:25am"), ("0000", "1200 AM"),
    ("1200", "12:00 PM"), ("1447", "247 PM"),
])
def test_matching_dsm_cli_times_keep_official_cli(reverse, compact, clock):
    dsm = DSM.replace("0800", "1600").replace("0725", compact)
    cli = CLI.replace("8:00 AM", "4:00 PM").replace("7:25 AM", clock)
    products = [dict(report(n, text), issuanceTime="2026-12-21T22:14:00Z")
                for n, text in enumerate([dsm, cli], 1)]
    if reverse:
        products.reverse()
    rows = backup.BulletinBackup()._recent(service(*products), STATIONS, Mock(), NOW.replace(hour=22))
    assert list(rows) == [("KSAT", "2026-12-21", "1600")]
    assert rows["KSAT", "2026-12-21", "1600"]["raw_text"].startswith("CLI:")


@pytest.mark.parametrize("cli", [
    CLI.replace("62", "63"), CLI.replace("39", "38"),
    CLI.replace("7:25", "7:26"), CLI.replace("3:20 AM", "3:20 PM"),
    CLI.replace("7:25 AM", "MM"), CLI.replace("3:20 AM", "MM"),
    CLI.replace("7:25", "19:25"), CLI.replace("8:00 AM", "20:00 AM"),
])
def test_different_or_unverifiable_extremes_still_block_mixed_batch(cli):
    client = service(report(), report(2, cli))
    with pytest.raises(ValueError, match="Conflicting|Invalid"):
        backup.BulletinBackup()._recent(client, STATIONS, Mock(), NOW)


def test_mixed_agreement_cannot_hide_a_differing_dsm():
    client = service(report(), report(2, CLI), report(3, DSM.replace("DS ", "DS COR ")))
    with pytest.raises(ValueError, match="Conflicting"):
        backup.BulletinBackup()._recent(client, STATIONS, Mock(), NOW)


def test_bound_detail_requests_across_scans():
    client = service(*(report(n) for n in range(7)))
    reader = backup.BulletinBackup()
    assert not reader._recent(client, STATIONS, Mock(), NOW)
    assert client.stream.call_count == 6
    assert len(reader._recent(client, STATIONS, Mock(), NOW)) == 1
    assert client.stream.call_count == 9


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("archive", [True, False])
def test_shared_cooldown_blocks_repeated_reads(tmp_path, monkeypatch, status, archive):
    budget = ReadBudget(tmp_path / "demo.sqlite", role="trader")
    handler = Mock(return_value=httpx.Response(status, headers={"Retry-After": "123"}))
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        if archive:
            factory = httpx.Client
            monkeypatch.setattr(httpx, "Client", lambda **kwargs: factory(transport=httpx.MockTransport(handler)))
            assert not weather_nws.fetch_live_nws_cli_reports(["KSAT"], budget=budget)
            assert not weather_nws.fetch_live_nws_dsm_reports(["KSAT"], budget=budget)
        else:
            reader = backup.BulletinBackup()
            with pytest.raises(httpx.HTTPStatusError):
                reader._recent(client, STATIONS, budget, NOW)
            with pytest.raises(TimeoutError):
                reader._recent(client, STATIONS, budget, NOW)
        assert handler.call_count == 1
    with sqlite3.connect(budget.path) as db:
        assert db.execute('select earliest-unixepoch() from slots').fetchone()[0] > 120


def test_excludes_existing_dates_and_throttles_repoll(monkeypatch):
    reader = backup.BulletinBackup()
    row = backup._parse(report(), STATIONS, NOW)
    key = ("KSAT", "2026-12-21", "0800")
    recent = Mock(return_value={key: row})
    monkeypatch.setattr(reader, "_recent", recent)
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
          CREATE TABLE station_mappings(icao_station,cli_code,timezone,latitude);
          INSERT INTO station_mappings VALUES ('KSAT','SAT','America/Chicago',29);
          INSERT INTO station_mappings VALUES ('KDFW','SAT','America/Chicago',32);
          CREATE TABLE nws_dsm_reports(station_icao,target_date_lst,as_of_lst_hhmm);
        """)
        assert reader.missing(db, Mock(), "test") == [row]
        assert recent.call_args.args[1] == STATIONS
        assert reader.missing(db, Mock(), "test") == []
        assert recent.call_count == 1
        reader.next_poll = 0.
        db.execute('INSERT INTO nws_dsm_reports VALUES (?,?,?)', key)
        assert reader.missing(db, Mock(), "test") == []
        assert recent.call_count == 2


@pytest.mark.parametrize("pending, archive, expected", [(True, False, 0), (False, False, 1), (False, True, 0)])
def test_backup_on_dual_failure_only(monkeypatch, pending, archive, expected):
    from kalshi_weather import demo_trader as trader

    obj = object.__new__(trader.DemoTrader)
    obj.settings = Mock(nws_user_agent='test')
    obj.storage = Mock()
    obj.storage.conn.execute.return_value.fetchall.return_value = [{"icao_station": "KSAT"}]
    obj.read_budget = Mock()
    obj._fill_wakeup = Mock(pending=pending)
    obj._bulletin_backup = Mock()
    row = backup._parse(report(), STATIONS, NOW)
    obj._bulletin_backup.missing.return_value = [row]
    obj.storage.insert_nws_observations.return_value = 0
    obj.storage.upsert_nws_dsm_reports.return_value = 1
    monkeypatch.setattr(trader, "fetch_live_asos_metars", Mock(return_value=[{"station_icao": "KSAT"}]))
    monkeypatch.setattr(trader, "fetch_live_nws_dsm_reports", Mock(return_value=[row] if archive else []))
    monkeypatch.setattr(trader, "fetch_live_nws_cli_reports", Mock(return_value=[]))
    monkeypatch.setattr(trader, "fetch_live_nws_5min_observations", Mock(return_value=[]))
    monkeypatch.setattr(trader.time, "sleep", Mock())
    obj._refresh_live_asos_metars()
    assert trader.fetch_live_nws_dsm_reports.call_count == (1 if archive else 2)
    assert trader.fetch_live_nws_cli_reports.call_count == 2
    assert obj._bulletin_backup.missing.call_count == expected
    if expected or archive:
        obj.storage.upsert_nws_dsm_reports.assert_called_once_with([row])
    else:
        obj.storage.upsert_nws_dsm_reports.assert_not_called()
    assert trader.fetch_live_nws_5min_observations.call_count == 1

@pytest.mark.parametrize("oversized", [False, True])
def test_abort_partial_response(monkeypatch, oversized):
    client = Mock()
    response = Mock(status_code=200)
    client.stream.return_value = nullcontext(response)
    clock = [0.]

    def chunks():
        yield b"{"
        if not oversized:
            clock[0] += 4
        yield b" " * (512_000 if oversized else 1)
        pytest.fail("Should stop reading before the final chunk")

    response.iter_bytes.return_value = chunks()
    monkeypatch.setattr(backup.time, "monotonic", lambda: clock[0])
    with pytest.raises(ValueError if oversized else TimeoutError):
        backup._get(client, "", Mock(), 3)


@pytest.mark.parametrize("event", ["429", "503", "fill", "stop"])
def test_station_poll_precedes_optional_shared_host_backup(tmp_path, monkeypatch, event):
    from kalshi_weather import demo_trader as trader

    obj = object.__new__(trader.DemoTrader)
    obj.settings = Mock(nws_user_agent="test")
    obj.storage = Mock()
    obj.storage.conn.execute.return_value.fetchall.return_value = [{"icao_station": "KSAT"}]
    obj.storage.insert_nws_observations.return_value = 1
    obj.read_budget = ReadBudget(tmp_path / "demo.sqlite", role="trader")
    obj._fill_wakeup = Mock(pending=False)
    obj._stop_requested = False
    obj._bulletin_backup = Mock()
    obs = [{"station_icao": "KSAT", "temp_f": 54}]
    events = []

    def stations(*args, budget, **kwargs):
        budget.acquire(backup.HOST, 0, max_wait=.5)
        events.append("station")
        obj._fill_wakeup.pending = event == "fill"
        obj._stop_requested = event == "stop"
        return obs

    def missing(db, budget, agent):
        events.append("backup")
        if event in ("429", "503"):
            reply = Mock(return_value=httpx.Response(int(event), headers={"Retry-After": "120"}))
            with httpx.Client(transport=httpx.MockTransport(reply)) as client:
                with pytest.raises(httpx.HTTPStatusError):
                    backup._get(client, "", budget, backup.time.monotonic() + 3)
        return []

    monkeypatch.setattr(trader, "fetch_live_asos_metars", Mock(return_value=[{"station_icao": "KSAT"}]))
    monkeypatch.setattr(trader, "fetch_live_nws_dsm_reports", Mock(return_value=[]))
    monkeypatch.setattr(trader, "fetch_live_nws_cli_reports", Mock(return_value=[]))
    monkeypatch.setattr(trader, "fetch_live_nws_5min_observations", stations)
    monkeypatch.setattr(trader.time, "sleep", Mock())
    obj._bulletin_backup.missing.side_effect = missing
    obj._refresh_live_asos_metars()
    obj.storage.insert_nws_observations.assert_called_with(obs)
    if event in ("429", "503"):
        assert events == ["station", "backup"]
        with pytest.raises(TimeoutError):
            obj.read_budget.acquire(backup.HOST, 0, max_wait=.5)
    else:
        assert events == ["station"]
