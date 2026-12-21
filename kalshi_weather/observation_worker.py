"""Optional collector-owned observation refresh, independent of market sweeps."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import gzip
import io
import logging
import re
import threading
import time

import httpx

from kalshi_weather.read_budget import retry_delay
from kalshi_weather.stations import build_target_key
from kalshi_weather.weather_gateway import GatewayFeed
from kalshi_weather.weather_madis import MadisFeed
from kalshi_weather.storage import WeatherStorage
from kalshi_weather.weather_nws import _metar_rows, fetch_live_nws_5min_observations

logger = logging.getLogger(__name__)
CACHE = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"


def cache_rows(content, stations):
    """Accept exact station/time matches only. Reject ambiguous duplicate reports."""
    with gzip.GzipFile(fileobj=io.BytesIO(content)) as archive:
        data = archive.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError("Oversized METAR archive")
    payload = []
    for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        station = row.get('station_id')
        raw = row.get('raw_text') or ''
        stamp = row.get('observation_time') or ''
        if (station not in stations or not stamp.endswith('Z')
                or not re.match(r'^(?:METAR|SPECI) ' + re.escape(station) + r' \d{6}Z\b', raw)):
            continue
        payload.append(dict(icaoId=station, rawOb=raw, obsTime=stamp, temp=row.get('temp_c'),
                            dewp=row.get('dewpoint_c'), precip=row.get('precip_in'),
                            pcp6hr=row.get('pcp6hr_in'), maxT=row.get('maxT_c'), minT=row.get('minT_c')))
    reports = {}
    for report in _metar_rows(payload, stations):
        if report['temp_f'] is None or not -55 <= report['temp_f'] <= 135:
            continue
        key = report['station_icao'], report['obs_time_utc']
        if key in reports and reports[key] != report:
            reports[key] = None
        else:
            reports[key] = report
    return [row for row in reports.values() if row is not None]


def priority_stations(db, env):
    """Open quotes and unsettled fills are scheduling hints only."""
    targets = dict(db.execute('SELECT target_key,icao_station FROM station_mappings'))
    rows = db.execute("""
        SELECT market_ticker FROM demo_orders WHERE trading_env=? AND status='resting'
        UNION
        SELECT DISTINCT f.market_ticker FROM demo_fills f
        WHERE f.trading_env=? AND NOT EXISTS (
          SELECT 1 FROM demo_settlements s WHERE s.trading_env=f.trading_env
            AND s.market_ticker=f.market_ticker)
    """, (env, env))
    return {targets.get(build_target_key(tk.split('-')[0], {'ticker': tk})) for tk, in rows} - {None}


def select_stations(stations, priority, ages, attempts, now, limit=8):
    """Reserve half the requests for oldest attempts so busy markets cannot starve others."""
    due = [s for s in stations if ages.get(s, float('inf')) >= 8
           and now - attempts.get(s, -float('inf')) >= 59]
    oldest = sorted(due, key=lambda s: (attempts.get(s, -float('inf')), s))
    rotate = oldest[:limit // 2]

    def urgency(s):
        age = ages.get(s, float('inf'))
        return (s not in priority, not 20 <= age <= 35, -age, attempts.get(s, 0), s)

    return (rotate + sorted(oldest[len(rotate):], key=urgency))[:limit]


def latest_ages(db, now):
    # Only a scheduling hint. Trading eligibility always uses the full version/receipt index.
    return {st: (now - stamp) / 60 for st, stamp in db.execute("""
        SELECT s.icao_station, (SELECT unixepoch(obs_time_utc) FROM nws_observations o
        WHERE o.station_icao=s.icao_station AND o.temp_f BETWEEN -55 AND 135
        AND unixepoch(obs_time_utc)<=? ORDER BY obs_time_utc DESC LIMIT 1)
        FROM (SELECT DISTINCT icao_station FROM station_mappings) s
    """, (now,)) if stamp is not None}


class Refresh:
    def __init__(self, budget=None):
        self.budget = budget
        self.attempts = {}
        self.madis = MadisFeed()
        self.gateway = GatewayFeed()
        self.cache_due = self.nws_due = self.slow_nws_until = 0.

    def once(self, store, settings, stop):
        started = time.monotonic()
        stations = {s['icao_station'] for s in store.get_unique_stations()
                    if re.fullmatch(r'K[A-Z0-9]{3}', s['icao_station'] or '')}
        if not stations:
            return
        if time.monotonic() >= self.cache_due:
            try:
                if self.budget:
                    self.budget.acquire("aviationweather.gov", .65, max_wait=2)
                response = httpx.get(CACHE, headers={'User-Agent': settings.nws_user_agent}, timeout=6)
                if response.status_code == 429:
                    delay = retry_delay(response.headers, 120)
                    self.cache_due = time.monotonic() + delay
                    if self.budget:
                        self.budget.defer("aviationweather.gov", delay)
                response.raise_for_status()
                rows = cache_rows(response.content, stations)
                store.insert_nws_observations(rows, new_times_only=True)
                logger.info("Bulk METAR station coverage %d/%d", len({r['station_icao'] for r in rows}),
                            len(stations))
            except Exception as exc:
                logger.warning("Bulk METAR unavailable (%s). Retaining direct feeds.", type(exc).__name__)
        if getattr(settings, "madis_observations", False):
            self.madis.refresh(store, stations, settings.nws_user_agent, self.budget, stop)
        ages = latest_ages(store.conn, time.time())
        if getattr(settings, "gateway_observations", False):
            self.gateway.refresh(store, {s: a for s, a in ages.items() if s in stations},
                                 settings.nws_user_agent, self.budget, stop)
        if stop.is_set() or time.monotonic() < self.nws_due:
            return
        priority = priority_stations(store.conn, settings.safety.trading_env)
        now = time.monotonic()
        batch = select_stations(stations, priority, ages, self.attempts, now)
        if not batch:
            return
        self.attempts.update(dict.fromkeys(batch, now))
        failures = {}
        # Give slow station responses two waves of up to 10s when earlier
        # feeds left room in this minute. Never add requests or retry a 429.
        # NWS latency spikes recur at both :00 and :30, especially at :31.
        # UTC selects the expected windows. Elapsed limits stay monotonic.
        second = time.time() % 3600
        hourly = second < 120
        slow = hourly or 1800 <= second < 1920 or now < self.slow_nws_until
        timeout = 10 if slow and now - started < 20 else 5
        rows = fetch_live_nws_5min_observations(
            batch, limit=12, timeout_seconds=timeout, max_workers=4, max_retries=0,
            user_agent=settings.nws_user_agent, failures_out=failures, budget=self.budget)
        finished = time.monotonic()
        if 'HTTP 429' in failures.values():
            self.nws_due = finished + 120
        elif 2 * sum(reason == "ReadTimeout" for reason in failures.values()) >= len(batch):
            self.slow_nws_until = finished + 180
        elif hourly and timeout == 10 and finished - now >= 5:
            # Slow but successful hourly batches can precede a wave of timeouts at :02.
            # Carry the longer timeout into the next poll without extending it recursively.
            self.slow_nws_until = max(self.slow_nws_until, finished + 60)
        store.insert_nws_observations(rows)
        logger.info("Background NWS checked %d stations, %d failures, %d priority",
                    len(batch), len(failures), len(priority.intersection(batch)))


def _run(settings, stop, budget):
    refresh = Refresh(budget)
    try:
        with WeatherStorage(settings.db_path) as store:
            while not stop.is_set():
                start = time.monotonic()
                try:
                    refresh.once(store, settings, stop)
                except Exception:
                    logger.exception("Background observations failed. Direct refresh remains active.")
                stop.wait(max(1., 60 - (time.monotonic() - start)))
    except Exception:
        logger.exception("Background observations stopped. Direct refresh remains active.")


@contextmanager
def observation_worker(settings, budget=None):
    if not settings.background_observations:
        yield
        return
    stop = threading.Event()
    worker = threading.Thread(target=_run, args=(settings, stop, budget), name='station-refresh', daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
