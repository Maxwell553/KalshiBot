"""Exercise real SQLite contention without touching the exchange or private ledger."""
from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import read_budget as rb
from kalshi_weather.config import BotSettings
from kalshi_weather.http_client import RateLimitedHttpClient
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.read_budget import ReadBudget, YieldRead
from kalshi_weather import weather_nws


@pytest.fixture
def clock(monkeypatch):
    state = [1_800_000_000.]
    mono = lambda: state[0] - 1_800_000_000.
    def sleep(delay):
        state[0] += delay
    fake = SimpleNamespace(time=lambda: state[0], monotonic=mono, sleep=sleep)
    monkeypatch.setattr(rb, "time", fake)
    return fake


def test_defaults(tmp_path):
    settings = BotSettings(_env_file=None, db_path=tmp_path/'test.sqlite')
    assert not settings.coordinated_reads and not settings.background_observations


def test_chart_collisions_are_non_blocking(tmp_path):
    path = tmp_path/'test.sqlite'
    chart = ReadBudget(path, role='chart')
    def contend(_):
        try:
            chart.acquire('balance', 20)
            return 1
        except YieldRead:
            return 0
    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(contend, range(30))) == 1
    assert not path.exists()


def test_priority_and_deadlines(tmp_path, clock):
    path = tmp_path/'test.sqlite'
    trader = ReadBudget(path, role='trader')
    collector = ReadBudget(path, role='collector')
    chart = ReadBudget(path, role='chart')
    chart.acquire('balance', 1.1)
    original = clock.sleep
    def race(delay):
        original(delay)
        with pytest.raises(YieldRead):
            chart.acquire('balance', 1.1)
    clock.sleep = race
    trader.acquire('balance', 1.1)
    assert clock.monotonic() == pytest.approx(1.1)
    collector.defer('markets', 4)
    with pytest.raises(TimeoutError):
        trader.acquire('markets', .42, deadline=clock.monotonic()+3)
    assert clock.monotonic() == pytest.approx(1.1)
    trader.acquire('weather', .25)
    clock.sleep = original
    collector.acquire('markets', .42)
    assert clock.monotonic() == pytest.approx(5.1)
    trader.acquire('markets', .42)
    assert clock.monotonic() == pytest.approx(5.625)


def test_quota_shared_even_on_last_attempt(tmp_path, clock):
    path = tmp_path/'test.sqlite'
    budget = ReadBudget(path, role='collector')
    url = 'https://example.test/markets'
    with RateLimitedHttpClient(user_agent='test', budget=budget, max_retries=0) as http:
        http._client.get = Mock(return_value=httpx.Response(
            429, request=httpx.Request('GET', url),
            headers={'Retry-After':formatdate(clock.time()+90, usegmt=True)}))
        with pytest.raises(httpx.HTTPStatusError):
            http.get_json(url)
    other = ReadBudget(path, role='trader')
    clock.sleep(45)
    with pytest.raises(TimeoutError):
        other.acquire('example.test', .42)
    other.acquire('other.test', .42)


def test_chart_yields_before_signing_and_after_429(tmp_path, clock):
    path = tmp_path/'test.sqlite'
    client = KalshiDemoClient.__new__(KalshiDemoClient)
    client.base_url = 'https://example.test'
    client._pace = Mock()
    client._auth_headers = Mock(return_value={})
    client.safety_guard = Mock(spec=['assert_venue'])
    client.budget = ReadBudget(path, role='chart')
    client._client = Mock()
    client._client.request.return_value = httpx.Response(429, headers={'Retry-After':'10'})
    trader = ReadBudget(path, role='trader')
    trader.acquire('balance', 1.1)
    with pytest.raises(YieldRead):
        client.get_balance()
    client._auth_headers.assert_not_called()
    clock.sleep(2)
    with pytest.raises(YieldRead):
        client.get_balance()
    client._client.request.assert_called_once()
    with pytest.raises(TimeoutError):
        trader.acquire('balance', 1.1, max_wait=3)


def test_throttled_station_stops_queued_reads(tmp_path, monkeypatch):
    budget = ReadBudget(tmp_path/'x', role='collector')
    send = Mock(return_value=httpx.Response(429, headers={'Retry-After':'120'}))
    monkeypatch.setattr(httpx.Client, 'get', send)
    failures = {}
    assert not weather_nws.fetch_live_nws_5min_observations(
        ['KDFW','KLAS'], max_workers=1, budget=budget, failures_out=failures)
    assert set(failures.values()) == {'HTTP 429','read budget deferred'}
    send.assert_called_once()


def test_chart_uses_only_recent_matching_ledger_snapshot(tmp_path, monkeypatch):
    import sqlite3
    from live_chart import server
    chart = server.KalshiLivePoller(tmp_path/'absent', state_dir=tmp_path)
    path = tmp_path/'sample.sqlite'
    chart._snapshot_path = path
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE demo_account_snapshots(
          trading_env, snapshot_ts, balance_dollars, portfolio_value_dollars)""")
        db.execute("INSERT INTO demo_account_snapshots VALUES('demo','2026-12-20T10:00:01Z',5,5)")
    from datetime import datetime
    stamp = datetime.fromisoformat('2026-12-20T10:00:01Z').timestamp()
    monkeypatch.setattr(server,'time',SimpleNamespace(time=lambda:stamp+1))
    assert not chart._recent_snapshot()
    chart._trading_env='demo'
    assert chart._recent_snapshot()
    for delta in (-1,6):
        monkeypatch.setattr(server,'time',SimpleNamespace(time=lambda:stamp+delta))
        assert not chart._recent_snapshot()


def test_public_collector_and_signed_pages_are_independent(clock, tmp_path):
    from kalshi_weather.kalshi_public import KalshiPublicClient
    path = tmp_path / 'ledger.sqlite'
    public = ReadBudget(path, role='collector')
    signed = ReadBudget(path, role='trader')
    with KalshiPublicClient(base_url="https://example.test", budget=public) as client:
        public.acquire("example.test", client._http._min_interval)
        public.acquire("example.test", client._http._min_interval)
        assert clock.monotonic() == pytest.approx(.65)
        public.defer("example.test", 30)
        signed.acquire("signed-markets", .30)
        signed.acquire("signed-markets", .30)
        assert clock.monotonic() == pytest.approx(.95)
        signed.defer("signed-markets", 30)
        with pytest.raises(TimeoutError):
            signed.acquire("signed-markets", .30, max_wait=5)
        signed.acquire("balance", 1.1)
        assert clock.monotonic() == pytest.approx(.95)


@pytest.fixture
def background(tmp_path, clock, monkeypatch):
    from kalshi_weather import http_client
    from kalshi_weather.kalshi_public import KalshiPublicClient

    monkeypatch.setattr(http_client, "time", clock)
    path = tmp_path / "isolated.sqlite"
    public = ReadBudget(path, role="collector")
    trader = ReadBudget(path, role="trader")
    with KalshiPublicClient(base_url="https://example.test", budget=public) as api:
        api._http._client.get = Mock()
        yield api._http, trader


def market_page(code=200, **headers):
    return httpx.Response(code, headers=headers, json={"markets": [], "cursor": ""},
                          request=httpx.Request("GET", "https://example.test/markets"))


def test_background_yields_through_burst_and_does_not_delay_private_reads(background, clock):
    http, trader = background
    trader.acquire("signed-markets", .30)
    send = http._client.get
    send.return_value = market_page()
    sleep = clock.sleep
    times = []

    def overlap(delay):
        # Actual separate SQLite connection. A lock held across sleep would fail.
        sleep(delay)
        if len(times) < 6:
            before = clock.monotonic()
            trader.acquire("signed-markets", .3)
            trader.acquire("balance", 1.1)
            http.budget.acquire("api.weather.gov", .2)
            assert clock.monotonic() == before
            times.append(before)

    clock.sleep = overlap
    http.get_json("https://example.test/markets")
    assert clock.monotonic() == pytest.approx(times[-1] + 3.30)
    send.assert_called_once()


def test_traffic_grace_does_not_extend_deadline_or_stick_after_long_defer(background, clock):
    http, trader = background
    trader.acquire("signed-markets", .30)
    with pytest.raises(TimeoutError):
        http.get_json("https://example.test/markets", deadline=clock.monotonic()+2)
    http._client.get.assert_not_called()
    trader.defer("signed-markets", 120)
    http._client.get.return_value = market_page()
    http.get_json("https://example.test/markets")
    # The preceding attempt reserved the local 650 ms slot before its deadline check.
    assert clock.monotonic() == pytest.approx(.65)


def test_collector_cannot_starve_on_continuous_signed_activity(background, clock):
    http, trader = background
    sleep = clock.sleep

    def traffic(delay):
        sleep(delay)
        trader.acquire("signed-markets", .30)

    trader.acquire("signed-markets", .30)
    clock.sleep = traffic
    http._client.get.return_value = market_page()
    http.get_json("https://example.test/markets")
    assert 60 <= clock.monotonic() < 64
    http._client.get.assert_called_once()


@pytest.mark.parametrize("remaining, cost, reset, expected", [
    ("19", "10", "2.35", 2.35), ("20", "10", "2.35", .65),
    ("0", "10", "NaN", .65), ("bad", "10", "3", .65),
    ("4", "0", "5", .65), ("1", "10", "inf", .65),
    ("0", "10", "0.01", .65), ("0", "10", "3000", 30),
])
def test_low_public_balance_is_local_only(background, clock, remaining, cost, reset, expected):
    http, trader = background
    http._client.get.side_effect = [market_page(**{
        "X-RateLimit-Remaining": remaining, "X-RateLimit-Cost": cost,
        "X-RateLimit-Reset": reset}), market_page()]
    http.get_json("https://example.test/markets")
    trader.acquire("balance", 1.1)
    assert clock.monotonic() == 0
    http.get_json("https://example.test/series")
    assert clock.monotonic() == pytest.approx(expected)


def test_repeated_429_adapts_to_bursts_then_resets(background, clock):
    http, trader = background
    url = "https://example.test/markets"
    limited = market_page(429, **{"X-RateLimit-Reset": "0.1"})
    http._client.get.side_effect = [limited] * 3 + [market_page()] * 4
    http.get_json(url)
    assert clock.monotonic() == pytest.approx(7.)
    http.get_json(url)
    assert clock.monotonic() == pytest.approx(8.3)
    clock.sleep(121)
    http.get_json(url)
    before = clock.monotonic()
    http.get_json(url)
    assert clock.monotonic() - before == pytest.approx(.65)


@pytest.mark.parametrize("header", ["X-RateLimit-Reset", "Retry-After"])
def test_falling_reset_does_not_shorten_repeated_collector_backoff(background, clock, header):
    http, _ = background
    url = "https://example.test/markets"
    times = []
    responses = iter([market_page(429, **{header: t}) for t in ("2.75", "2.50", "2.60")]
                     + [market_page(), market_page(429, **{header: "2.50"}), market_page()])

    def send(*args, **kwargs):
        times.append(clock.monotonic())
        return next(responses)

    http._client.get.side_effect = send
    http.get_json(url)
    assert times == pytest.approx([0, 2.75, 8.25, 19.25])
    http.get_json(url)
    assert times[-1] - times[-2] == pytest.approx(2.5)


def test_extra_backoff_is_collector_local_and_respects_deadline(background, clock):
    http, trader = background
    url = "https://example.test/markets"
    http._client.get.side_effect = [
        market_page(429, **{"Retry-After": "3"}),
        market_page(429, **{"Retry-After": "2.5"}),
        market_page(),
    ]
    with pytest.raises(httpx.HTTPStatusError):
        http.get_json(url, deadline=7)
    assert http._client.get.call_count == 2
    assert clock.monotonic() == pytest.approx(3)
    trader.acquire("balance", 1.1)
    assert clock.monotonic() == pytest.approx(3)
    # The trader still honors the shared server hold. Only the collector
    # waits the additional time even when its original request timed out.
    trader.acquire("example.test", .42)
    assert clock.monotonic() == pytest.approx(5.5)
    http.get_json(url)
    assert clock.monotonic() == pytest.approx(9)


def test_growing_collector_delay_is_bounded_without_truncating_server_holds(background, clock):
    http, trader = background
    http._client.get.side_effect = [
        market_page(429, **{"Retry-After": wait}) for wait in ("20", "2", "48")
    ]
    with pytest.raises(httpx.HTTPStatusError):
        http.get_json("https://example.test/markets")
    assert clock.monotonic() == pytest.approx(50)
    with pytest.raises(TimeoutError):
        trader.acquire("example.test", .42, max_wait=47)
