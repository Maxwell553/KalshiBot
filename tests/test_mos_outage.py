"""Bound the impact of a slow MOS source on scan and fill reconciliation."""
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import weather_mos as mos


def simulate(monkeypatch, handler, **kwargs):
    transport = httpx.MockTransport(handler)
    factory = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: factory(transport=transport, **kw))
    monkeypatch.setattr(mos, "parse_mos_api_rows", lambda **kw: [kw])
    return mos.fetch_live_mos_bulletins([f"KA{n:02}" for n in range(40)], **kwargs)


def test_archive_down_does_not_launch_all_120(monkeypatch):
    handler = Mock(side_effect=httpx.ConnectTimeout("offline"))
    assert simulate(monkeypatch, handler, timeout_seconds=12) == []
    assert 3 <= handler.call_count <= 12
    assert handler.call_args.args[0].extensions["timeout"]["connect"] == 4


def test_successful_mos_coverage_and_scheduling(monkeypatch):
    budget = Mock()
    rows = simulate(monkeypatch, lambda req: httpx.Response(200, json={"data": [1]}), budget=budget)
    assert len({(r["station_icao"], r["model"]) for r in rows}) == 120
    assert budget.acquire.call_count == 120
    assert len({k.kwargs["deadline"] for k in budget.acquire.call_args_list}) == 1
    budget.defer.assert_not_called()


@pytest.mark.parametrize("code", [429, 503])
def test_pacing_keeps_prior_rows(monkeypatch, code):
    budget = Mock()
    handler = Mock(side_effect=[httpx.Response(200, json={"data": [1]}),
                                httpx.Response(code, headers={"Retry-After": "111"})])
    assert len(simulate(monkeypatch, handler, budget=budget, max_workers=1)) == 1
    assert handler.call_count == 2
    budget.defer.assert_called_once_with("mesonet.agron.iastate.edu", 111)


def test_batch_deadline_discards_late_row(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(mos.time, "monotonic", lambda: clock[0])

    def slow(req):
        clock[0] += 7
        return httpx.Response(200, json={"data": [1]})

    rows = simulate(monkeypatch, slow, max_workers=1)
    assert clock[0] == 21
    assert len(rows) == 2


def test_an_isolated_failure_does_not_starve_other_stations(monkeypatch):
    def serve(req):
        if req.url.params["model"] == "GFS":
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"data": [1]})
    assert len(simulate(monkeypatch, serve, max_workers=1)) == 80
