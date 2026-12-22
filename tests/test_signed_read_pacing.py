"""Exercise the shared reader schedule without network access or credentials."""
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import kalshi_demo, read_budget
from kalshi_weather.read_budget import ReadBudget, YieldRead


@pytest.fixture
def readers(tmp_path, monkeypatch):
    elapsed = [0.]

    def advance(seconds):
        elapsed[0] += seconds

    clock = SimpleNamespace(time=lambda: 1_800_000_000 + elapsed[0],
                            monotonic=lambda: elapsed[0], sleep=advance)
    monkeypatch.setattr(kalshi_demo, "time", clock)
    monkeypatch.setattr(read_budget, "time", clock)

    def reader(role):
        client = object.__new__(kalshi_demo.KalshiDemoClient)
        client.base_url = "https://example.test"
        client._auth_headers = Mock(return_value={})
        client._pace = Mock()
        client.safety_guard = Mock(spec=["assert_venue"])
        client.budget = ReadBudget(tmp_path / "ledger.sqlite", role=role)
        client._client = Mock()
        client._client.request.return_value = response()
        return client

    return reader("trader"), reader("chart"), clock


def response(status=200, **headers):
    return httpx.Response(status, headers=headers, json={},
                          request=httpx.Request("GET", "https://example.test"))


@pytest.mark.parametrize("latency,expected", [(.03, 1.1), (.39, 1.39)])
def test_balance_grants_full_second_after_slow_receipt(readers, latency, expected):
    trader, chart, clock = readers
    def send(*args, **kwargs):
        clock.sleep(latency)
        return response()
    chart._client.request.side_effect = send
    chart._request_json("GET", "/portfolio/balance")
    trader._client.request.return_value = response()
    trader._request_json("GET", "/portfolio/balance")
    assert clock.monotonic() == pytest.approx(expected)
    assert trader._client.request.call_count == 1


def test_chart_yields_after_slow_trader_without_delaying_fills(readers):
    trader, chart, clock = readers
    def send(*args, **kwargs):
        clock.sleep(.35)
        return response()
    trader._client.request.side_effect = send
    trader._request_json("GET", "/portfolio/balance")
    clock.sleep(.8)
    with pytest.raises(YieldRead):
        chart._request_json("GET", "/portfolio/balance")
    chart._auth_headers.assert_not_called()
    trader.budget.acquire("fills", .2)
    assert clock.monotonic() == pytest.approx(1.15)


def test_late_receipt_never_shortens_competing_hold(readers):
    trader, chart, clock = readers
    def send(*args, **kwargs):
        clock.sleep(.4)
        trader.budget.defer("balance", 20)
        return response()
    chart._client.request.side_effect = send
    chart._request_json("GET", "/portfolio/balance")
    with pytest.raises(TimeoutError):
        trader._request_json("GET", "/portfolio/balance")
    trader._client.request.assert_not_called()


@pytest.mark.parametrize("path", ["/markets", "/portfolio/balance", "/portfolio/fills"])
def test_signed_reads_respect_reset_and_grow_backoff(readers, path):
    trader, _, clock = readers
    trader._client.request.side_effect = [
        response(429, **{"X-RateLimit-Reset": "2.65"}), response(429), response()]
    trader._request_json("GET", path)
    assert clock.monotonic() == pytest.approx(5.65)
    assert trader._auth_headers.call_count == 3


@pytest.mark.parametrize("reset", ["bad", "-1", "nan", "inf", "0.1", "1800000000"])
def test_invalid_or_short_hint_still_backs_off(readers, reset):
    trader, _, clock = readers
    trader._client.request.side_effect = [response(429, **{"X-RateLimit-Reset": reset}),
                                          response(429), response(429), response()]
    trader._request_json("GET", "/portfolio/balance")
    assert clock.monotonic() == pytest.approx(1.5 + 3 + 6)


def test_chart_shares_reset_and_does_not_retry(readers):
    trader, chart, clock = readers
    chart._client.request.return_value = response(429, **{"X-RateLimit-Reset": "2.8"})
    with pytest.raises(YieldRead):
        chart._request_json("GET", "/portfolio/balance")
    chart._client.request.assert_called_once()
    assert clock.monotonic() == 0
    trader.budget.acquire("balance", 1.1)
    assert clock.monotonic() == pytest.approx(2.8)


def test_server_hold_outlasts_request_budget(readers):
    trader, _, clock = readers
    trader._client.request.return_value = response(
        429, **{"X-RateLimit-Reset": "2.8", "Retry-After": "90"})
    with pytest.raises(httpx.HTTPStatusError):
        trader._request_json("GET", "/portfolio/fills")
    trader._client.request.assert_called_once()
    with pytest.raises(TimeoutError):
        trader.budget.acquire("fills", .2, max_wait=80)
    assert clock.monotonic() == 0


def test_final_market_retry_within_wait_limit(readers):
    trader, _, clock = readers
    trader._client.request.side_effect = [response(429)] * 3 + [response()]
    trader._request_json("GET", "/markets")
    assert clock.monotonic() == pytest.approx(1.5 + 3 + 5)
    assert trader._client.request.call_count == 4


def test_hold_on_final_attempt_applies_to_other_reader(readers):
    trader, chart, clock = readers
    trader._client.request.side_effect = [response(429)] * 3 + [
        response(429, **{"Retry-After": "60"})]
    with pytest.raises(httpx.HTTPStatusError):
        trader._request_json("GET", "/portfolio/balance")
    clock.sleep(59.)
    with pytest.raises(YieldRead):
        chart._request_json("GET", "/portfolio/balance")
    assert trader._client.request.call_count == 4
    chart._client.request.assert_not_called()


def test_receipt_during_wait_preserves_trader_priority(readers):
    trader, chart, clock = readers
    chart.budget.acquire("balance", 1.1)
    advance = clock.sleep
    def contend(delay):
        if clock.monotonic() == 0:
            advance(.4)
            chart.budget.balance_received()
            delay -= .4
        advance(delay)
        with pytest.raises(YieldRead):
            chart.budget.acquire("balance", 1.1)
    clock.sleep = contend
    trader.budget.acquire("balance", 1.1)
    assert clock.monotonic() == pytest.approx(1.4)


def test_busy_extension_keeps_valid_response_and_initial_reservation(readers):
    trader, chart, clock = readers
    trader.budget.balance_received = Mock(side_effect=sqlite3.OperationalError("busy"))
    def send(*args, **kwargs):
        clock.sleep(.3)
        return response()
    trader._client.request.side_effect = send
    assert trader._request_json("GET", "/portfolio/balance") == {}
    trader.budget.balance_received.assert_called_once()
    with pytest.raises(YieldRead):
        chart._request_json("GET", "/portfolio/balance")
