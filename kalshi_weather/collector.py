"""Stage 1 read-only data collector orchestrating Kalshi, NWS, and Open-Meteo ingestion."""

from __future__ import annotations

from collections import deque
import json
import logging
import re
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from kalshi_weather.read_budget import ReadBudget, retry_delay
from kalshi_weather.config import BotSettings
from kalshi_weather.observation_worker import observation_worker
from kalshi_weather.kalshi_public import KalshiPublicClient, parse_float
from kalshi_weather.safety import ProcessLock
from kalshi_weather import nomads, settlement_queue
from kalshi_weather.market_receipts import MarketPass
from kalshi_weather.stations import (
    build_target_key,
    make_station_mapping,
    parse_station_from_rules,
)
from kalshi_weather.storage import WeatherStorage, utc_now_iso
from kalshi_weather.weather_mos import (
    fetch_historical_cli_daily,
    fetch_live_mos_bulletins,
    fetch_previous_runs_daily,
)
from kalshi_weather.weather_nws import NWSClient, fetch_live_asos_metars
from kalshi_weather.weather_open_meteo import (
    OpenMeteoEnsembleClient,
    aggregate_hourly_members_to_lst_days,
)

logger = logging.getLogger(__name__)

EVENT_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})(?:-|$)")
SHORT_MONTHS: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


def parse_event_target_date(event_ticker: str) -> str | None:
    """Parse Kalshi event date code like `KXHIGHNY-26DEC08` -> `2026-12-08`."""
    m = EVENT_DATE_RE.search(event_ticker)
    if not m:
        return None
    year = 2000 + int(m.group(1))
    month = SHORT_MONTHS.get(m.group(2).upper())
    day = int(m.group(3))
    if not month:
        return None
    try:
        return f"{year:04d}-{month:02d}-{day:02d}"
    except ValueError:
        return None


@dataclass
class CycleStats:
    """Counters summarizing one Stage 1 collection pass."""

    series_discovered: int = 0
    stations_mapped: int = 0
    markets_logged: int = 0
    orderbooks_logged: int = 0
    nws_forecasts_logged: int = 0
    open_meteo_runs_logged: int = 0
    nws_observations_logged: int = 0
    nws_cli_reports_logged: int = 0
    settlements_logged: int = 0


class Stage1Collector:
    """Idempotent Stage 1 read-only collector for Kalshi weather markets & weather data."""

    def __init__(self, settings: BotSettings) -> None:
        self.settings = settings
        self.storage = WeatherStorage(settings.db_path)
        budget = ReadBudget(settings.db_path, role="collector") if settings.coordinated_reads else None
        self.read_budget = budget
        self.kalshi = KalshiPublicClient(base_url=settings.market_data_base_url, budget=budget)
        self.nws = NWSClient(user_agent=settings.nws_user_agent, budget=budget)
        self.open_meteo = OpenMeteoEnsembleClient(budget=budget)
        self._stop_requested = False
        self._ensemble_pending: set[str] = set()
        self._ensemble_due = 0.0

    def close(self) -> None:
        self.kalshi.close()
        self.nws.close()
        self.open_meteo.close()
        self.storage.close()

    def __enter__(self) -> Stage1Collector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Discovery & Station Mapping
    # ------------------------------------------------------------------
    def discover_and_map_stations(
        self,
        *,
        include_single_date_rain: bool = False,
        refresh_nws_metadata: bool = True,
    ) -> tuple[list[tuple[dict[str, Any], list[dict[str, Any]]]], int]:
        """Discover open daily weather series and build verified ticker -> station mappings."""
        discovered = self.kalshi.discover_open_daily_weather_series(
            include_single_date_rain=include_single_date_rain
        )
        self.storage.upsert_series([s for s, _ in discovered])

        # Cache station metadata lookups by ICAO to avoid redundant NWS calls
        station_meta_cache: dict[str, dict[str, Any] | None] = {}
        point_meta_cache: dict[str, dict[str, Any] | None] = {}
        mapped_count = 0

        for series_obj, markets in discovered:
            series_ticker = str(series_obj["ticker"])
            self.storage.upsert_markets(series_ticker, markets)
            sources = series_obj.get("settlement_sources") or []

            # Pick one representative market per target_key (1 per series, or 1 per city for KXRAIN)
            reps: dict[str, dict[str, Any]] = {}
            for m in markets:
                tkey = build_target_key(series_ticker, m)
                if tkey not in reps:
                    reps[tkey] = m

            for target_key, sample_mkt in reps.items():
                fallback_city = (
                    str(sample_mkt.get("yes_sub_title") or "")
                    if series_ticker == "KXRAIN"
                    else str(series_obj.get("title") or "")
                )
                parsed = parse_station_from_rules(
                    rules_primary=str(sample_mkt.get("rules_primary") or ""),
                    rules_secondary=str(sample_mkt.get("rules_secondary") or ""),
                    settlement_sources=sources,
                    fallback_city_label=fallback_city,
                )
                if parsed is None:
                    logger.warning(
                        "Could not parse station from rules for %s (%s)",
                        target_key,
                        sample_mkt.get("ticker"),
                    )
                    continue

                icao = parsed.icao_station
                existing = self.storage.get_station_mapping_by_target(target_key)
                needs_meta = (
                    refresh_nws_metadata
                    or existing is None
                    or existing.get("latitude") is None
                    or existing.get("nws_forecast_url") is None
                )

                station_meta: dict[str, Any] | None = None
                point_meta: dict[str, Any] | None = None
                if needs_meta and icao.startswith("K"):
                    if icao not in station_meta_cache:
                        station_meta_cache[icao] = self.nws.get_station_metadata(icao)
                    station_meta = station_meta_cache[icao]
                    if (
                        station_meta
                        and station_meta.get("latitude") is not None
                        and station_meta.get("longitude") is not None
                    ):
                        if icao not in point_meta_cache:
                            try:
                                point_meta_cache[icao] = self.nws.get_point_metadata(
                                    float(station_meta["latitude"]),
                                    float(station_meta["longitude"]),
                                )
                            except Exception as exc:
                                logger.warning(
                                    "Failed NWS /points lookup for %s: %s", icao, exc
                                )
                                point_meta_cache[icao] = None
                        point_meta = point_meta_cache[icao]

                mapping = make_station_mapping(
                    target_key=target_key,
                    series_ticker=series_ticker,
                    parsed=parsed,
                    station_meta=station_meta,
                )
                self.storage.upsert_station_mapping(mapping, nws_point=point_meta)
                mapped_count += 1

        logger.info(
            "Discovery complete: %d open daily weather series, %d target station mappings",
            len(discovered),
            mapped_count,
        )
        return discovered, mapped_count

    # ------------------------------------------------------------------
    # Market & Orderbook Snapshot Pass
    # ------------------------------------------------------------------
    def collect_market_snapshots(
        self,
        *,
        series_tickers: list[str] | None = None,
        fetch_orderbooks: bool | None = None,
        orderbook_depth: int | None = None,
        snapshot_ts: str | None = None,
    ) -> tuple[int, int]:
        """Log top-of-book market snapshots (and optional orderbook depth) for all open markets."""
        tickers = series_tickers or self.storage.get_active_series_tickers()
        if not tickers:
            discovered, _ = self.discover_and_map_stations(refresh_nws_metadata=False)
            tickers = [str(s["ticker"]) for s, _ in discovered]

        do_ob = (
            self.settings.fetch_orderbooks
            if fetch_orderbooks is None
            else fetch_orderbooks
        )
        depth = (
            self.settings.orderbook_depth
            if orderbook_depth is None
            else orderbook_depth
        )
        # Round snapshot timestamp to the minute for clean N-minute bucketing + idempotency
        ts = snapshot_ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:00Z")

        total_markets = 0
        total_obs = 0
        receipts = MarketPass(self.storage.conn, ts)

        for series_ticker in tickers:
            try:
                requested_at = datetime.now(timezone.utc).isoformat()
                markets = self.kalshi.list_markets(
                    series_ticker=series_ticker,
                    status="open",
                    limit=200,
                )
                received_at = datetime.now(timezone.utc).isoformat()
                receipts.received(series_ticker, markets, requested_at, received_at)
            except Exception as exc:
                logger.error("Failed fetching open markets for %s: %s", series_ticker, exc)
                continue

            if not markets:
                continue

            self.storage.upsert_markets(series_ticker, markets)
            snapshot_rows: list[dict[str, Any]] = []

            for m in markets:
                mticker = str(m["ticker"])
                yes_bid = parse_float(m.get("yes_bid_dollars"))
                yes_ask = parse_float(m.get("yes_ask_dollars"))
                spread = (
                    round(yes_ask - yes_bid, 4)
                    if yes_bid is not None and yes_ask is not None
                    else None
                )

                ob_best_bid = None
                ob_best_bid_size = None
                ob_best_ask = None
                ob_best_ask_size = None
                ob_bid_depth_5 = None
                ob_ask_depth_5 = None
                ob_json = None

                if do_ob:
                    try:
                        ob = self.kalshi.get_orderbook(mticker, depth=depth)
                        ob_best_bid = ob.best_yes_bid
                        ob_best_bid_size = ob.best_yes_bid_size
                        ob_best_ask = ob.best_yes_ask
                        ob_best_ask_size = ob.best_yes_ask_size
                        ob_bid_depth_5 = ob.yes_bid_depth_5
                        ob_ask_depth_5 = ob.yes_ask_depth_5
                        ob_json = json.dumps(ob.raw_orderbook, separators=(",", ":"))
                        total_obs += 1
                    except Exception as exc:
                        logger.warning("Orderbook fetch failed for %s: %s", mticker, exc)

                snapshot_rows.append(
                    {
                        "snapshot_ts": ts,
                        "market_ticker": mticker,
                        "series_ticker": series_ticker,
                        "event_ticker": str(m.get("event_ticker") or ""),
                        "status": m.get("status"),
                        "yes_bid_dollars": yes_bid,
                        "yes_bid_size_fp": parse_float(m.get("yes_bid_size_fp")),
                        "yes_ask_dollars": yes_ask,
                        "yes_ask_size_fp": parse_float(m.get("yes_ask_size_fp")),
                        "no_bid_dollars": parse_float(m.get("no_bid_dollars")),
                        "no_ask_dollars": parse_float(m.get("no_ask_dollars")),
                        "spread_dollars": spread,
                        "last_price_dollars": parse_float(m.get("last_price_dollars")),
                        "volume_fp": parse_float(m.get("volume_fp")),
                        "volume_24h_fp": parse_float(m.get("volume_24h_fp")),
                        "open_interest_fp": parse_float(m.get("open_interest_fp")),
                        "close_time": m.get("close_time"),
                        "ob_best_yes_bid": ob_best_bid,
                        "ob_best_yes_bid_size": ob_best_bid_size,
                        "ob_best_yes_ask": ob_best_ask,
                        "ob_best_yes_ask_size": ob_best_ask_size,
                        "ob_bid_depth_5": ob_bid_depth_5,
                        "ob_ask_depth_5": ob_ask_depth_5,
                        "orderbook_json": ob_json,
                    }
                )

            inserted = self.storage.insert_market_snapshots(snapshot_rows)
            total_markets += inserted

        receipts.finish(len(tickers), total_markets)
        logger.info(
            "Market snapshot pass complete: %d snapshots inserted, %d orderbooks fetched",
            total_markets,
            total_obs,
        )
        return total_markets, total_obs

    # ------------------------------------------------------------------
    # Forecasts: NWS + Open-Meteo Ensemble
    # ------------------------------------------------------------------
    def collect_nws_forecasts(self) -> int:
        """Fetch daily and hourly NWS forecasts for every verified US station."""
        stations = self.storage.get_unique_stations()
        inserted_total = 0

        for st in stations:
            icao = st["icao_station"]
            if not str(icao).startswith("K"):
                continue
            daily_url = st.get("nws_forecast_url")
            hourly_url = st.get("nws_forecast_hourly_url")
            if not daily_url and st.get("latitude") is not None:
                try:
                    pt = self.nws.get_point_metadata(
                        float(st["latitude"]), float(st["longitude"])
                    )
                    daily_url = pt.get("forecast_url")
                    hourly_url = pt.get("forecast_hourly_url")
                except Exception as exc:
                    logger.warning("NWS /points failed for %s: %s", icao, exc)
                    continue

            for ftype, url in (("daily", daily_url), ("hourly", hourly_url)):
                if not url:
                    continue
                try:
                    fc = self.nws.get_forecast_periods(url, forecast_type=ftype)
                    inserted_total += self.storage.insert_nws_forecasts(
                        station_icao=icao,
                        grid_id=st.get("nws_grid_id"),
                        grid_x=st.get("nws_grid_x"),
                        grid_y=st.get("nws_grid_y"),
                        forecast_payload=fc,
                    )
                except Exception as exc:
                    logger.warning(
                        "NWS %s forecast fetch failed for %s: %s", ftype, icao, exc
                    )

        logger.info("NWS forecast pass complete: %d new period rows", inserted_total)
        return inserted_total

    def collect_open_meteo_ensembles(
        self,
        *,
        forecast_days: int = 4,
        batch_size: int = 8,
        retry_only: bool = False,
    ) -> int:
        """Fetch Open-Meteo ensemble runs for configured models, skipping already-stored runs."""
        stations = [
            s
            for s in self.storage.get_unique_stations()
            if s.get("latitude") is not None and s.get("longitude") is not None
        ]
        if not stations:
            return 0

        runs_inserted = 0
        queue = deque(m for m in self.settings.open_meteo_models
                      if not retry_only or m in self._ensemble_pending)
        waited = False
        while queue and not self._stop_requested:
            if self._ensemble_due > time.monotonic():
                self._ensemble_pending.update(queue)
                break
            model_id = queue.popleft()
            self._ensemble_pending.discard(model_id)
            meta = self.open_meteo.get_model_meta(model_id)
            if meta is None:
                # A wall-clock guess can mislabel an old forecast as a new run.
                self._ensemble_pending.add(model_id)
                logger.warning("Deferring %s until model metadata is available", model_id)
                continue
            init_time_utc = meta.init_time_utc
            avail_time_utc = meta.availability_time_utc

            # Only fetch stations that do not yet have this exact model run stored
            pending = [
                s
                for s in stations
                if not self.storage.has_open_meteo_run(
                    station_icao=s["icao_station"],
                    model_id=model_id,
                    init_time_utc=init_time_utc,
                )
            ]
            if not pending:
                logger.info(
                    "Open-Meteo %s run %s already stored for all %d stations; skipping",
                    model_id,
                    init_time_utc,
                    len(stations),
                )
                continue

            for i in range(0, len(pending), batch_size):
                batch = pending[i : i + batch_size]
                try:
                    pairs = self.open_meteo.fetch_ensemble_batch(
                        stations=batch,
                        model_id=model_id,
                        forecast_days=forecast_days,
                    )
                except Exception as exc:
                    self._ensemble_pending.add(model_id)
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                        # Short retries already belong to the HTTP client. A longer
                        # provider delay can exceed its cap and drop a whole batch.
                        delay = retry_delay(exc.response.headers, 0.)
                        self._ensemble_due = time.monotonic() + delay
                        logger.warning("Ensemble quota for %s, deferring unfinished batches (%.1fs)",
                                       model_id, delay)
                        if not waited and 30 < delay <= 65:
                            waited = True
                            while not self._stop_requested:
                                remaining = self._ensemble_due - time.monotonic()
                                if remaining <= 0:
                                    break
                                time.sleep(min(1., remaining))
                            # Recheck run identity and discard already stored stations.
                            queue.appendleft(model_id)
                        else:
                            self._ensemble_pending.update(queue)
                            queue.clear()
                        break
                    logger.error("Open-Meteo batch fetch failed for %s (%s)", model_id, type(exc).__name__)
                    continue

                for st, payload in pairs:
                    hourly = payload.get("hourly") or {}
                    tz_name = st.get("timezone") or "UTC"
                    member_count, summaries = aggregate_hourly_members_to_lst_days(
                        station_icao=st["icao_station"],
                        model_id=model_id,
                        init_time_utc=init_time_utc,
                        tz_name=tz_name,
                        hourly=hourly,
                    )
                    runs_inserted += self.storage.insert_open_meteo_run(
                        station_icao=st["icao_station"],
                        model_id=model_id,
                        init_time_utc=init_time_utc,
                        availability_time_utc=avail_time_utc,
                        latitude=payload.get("latitude"),
                        longitude=payload.get("longitude"),
                        elevation_m=payload.get("elevation"),
                        member_count=member_count,
                        forecast_days=forecast_days,
                        hourly_payload=hourly,
                        daily_summaries=summaries,
                    )

        if retry_only or self._stop_requested:
            return runs_inserted

        # Also collect hourly high-res CONUS models (NOAA NBM 2.5km + HRRR 3km) in 1 batched call
        conus = [
            s
            for s in stations
            if s.get("latitude") is not None
            and s.get("longitude") is not None
            and 24.0 <= float(s["latitude"]) <= 50.0
            and -126.0 <= float(s["longitude"]) <= -66.0
        ]
        if conus:
            skip_highres_http = False
            try:
                hr_row = self.storage.conn.execute(
                    """
                    SELECT MAX(fetched_at) AS latest_fetch
                    FROM open_meteo_runs
                    WHERE model_id IN ('gfs_hrrr', 'ncep_nbm_conus')
                    """
                ).fetchone()
                latest_fetch_raw = str(hr_row["latest_fetch"] or "") if hr_row else ""
                if latest_fetch_raw:
                    latest_dt = datetime.fromisoformat(latest_fetch_raw.replace("Z", "+00:00"))
                    if latest_dt.tzinfo is None:
                        latest_dt = latest_dt.replace(tzinfo=timezone.utc)
                    age_min = (datetime.now(timezone.utc) - latest_dt).total_seconds() / 60.0
                    if age_min < 45.0:
                        logger.info(
                            "Open-Meteo high-res CONUS models fresh in SQLite (%.1fm < 45m); skipping redundant HTTP batch",
                            age_min,
                        )
                        skip_highres_http = True
            except Exception:
                skip_highres_http = False
            if not skip_highres_http:
                try:
                    hr_batch = self.open_meteo.fetch_highres_conus_batch(
                        stations=conus, forecast_days=3, include_hourly=True
                    )
                    for mid, items in hr_batch.items():
                        for st, summaries, init_iso, compact_hourly in items:
                            runs_inserted += self.storage.insert_open_meteo_run(
                                station_icao=str(st["icao_station"]),
                                model_id=mid,
                                init_time_utc=init_iso,
                                availability_time_utc=init_iso,
                                latitude=float(st["latitude"]),
                                longitude=float(st["longitude"]),
                                elevation_m=None,
                                member_count=1,
                                forecast_days=3,
                                hourly_payload=compact_hourly,
                                daily_summaries=summaries,
                            )
                except Exception as exc:
                    logger.warning("Open-Meteo high-res CONUS batch failed: %s", exc)

        logger.info("Open-Meteo pass complete: %d new model-run rows", runs_inserted)
        return runs_inserted

    # ------------------------------------------------------------------
    # NOAA MOS (NBS / GFS / LAV) & Calibration History
    # ------------------------------------------------------------------
    def collect_mos_forecasts(self) -> int:
        """Fetch latest NOAA NBS, GFS MAV MOS, and hourly LAMP (LAV) bulletins for all stations."""
        stations = self.storage.get_unique_stations()
        icaos = [str(s["icao_station"]) for s in stations if str(s.get("icao_station") or "").startswith("K")]
        if not icaos:
            return 0
        try:
            mos_rows = fetch_live_mos_bulletins(
                icaos, models=("NBS", "GFS", "LAV"),
                budget=getattr(self, "read_budget", None),
            )
            inserted = self.storage.upsert_mos_forecasts(mos_rows)
            logger.info("MOS pass complete: %d NBS/GFS/LAV rows upserted", inserted)
            return inserted
        except Exception as exc:
            logger.warning("NOAA MOS fetch pass failed: %s", exc)
            return 0

    def backfill_calibration_history(self, *, lookback_days: int = 35) -> tuple[int, int]:
        """Populate 30+ day official NWS CLI & Open-Meteo previous_day1 history for zero-lookahead debiasing."""
        stations = [
            s
            for s in self.storage.get_unique_stations()
            if s.get("latitude") is not None and s.get("longitude") is not None
        ]
        if not stations:
            return 0, 0
        icaos = [str(s["icao_station"]) for s in stations if str(s.get("icao_station") or "").startswith("K")]
        today = datetime.now(timezone.utc).date()
        start_d = (today - timedelta(days=lookback_days)).isoformat()
        end_d = today.isoformat()
        cli_rows = fetch_historical_cli_daily(
            icaos, year=today.year, start_date=start_d, end_date=end_d
        )
        n_cli = self.storage.upsert_historical_cli_daily(cli_rows)
        prev_rows = fetch_previous_runs_daily(
            stations, start_date=start_d, end_date=end_d
        )
        n_prev = self.storage.upsert_historical_model_daily(prev_rows)
        logger.info("Calibration history backfill complete: %d CLI days, %d model-days", n_cli, n_prev)
        return n_cli, n_prev

    # ------------------------------------------------------------------
    # Observations (Intraday + NWS CLI) & Settlements
    # ------------------------------------------------------------------
    def collect_observations(self, *, obs_limit: int = 24, cli_limit: int = 3) -> tuple[int, int]:
        """Collect full 24h exact 0.1°C ASOS METARs + NWS observations and official NWS CLI reports."""
        stations = self.storage.get_unique_stations()
        obs_inserted = 0
        cli_inserted = 0

        # 1) Single fast batched AviationWeather call gets full 24h exact 0.1°C ASOS METARs
        #    (fixes NWS API limit=24 only covering 2 hours of 5-minute observations!).
        icaos = [str(s["icao_station"]) for s in stations if str(s.get("icao_station") or "").startswith("K")]
        if icaos:
            try:
                asos_rows = fetch_live_asos_metars(icaos, hours=24, timeout_seconds=12.0,
                                                   budget=self.read_budget)
                obs_inserted += self.storage.insert_nws_observations(asos_rows)
            except Exception as exc:
                logger.warning("AviationWeather 24h ASOS batch failed: %s", exc)

        for st in stations:
            icao = str(st["icao_station"])
            if not icao.startswith("K"):
                continue
            try:
                obs = self.nws.get_recent_observations(icao, limit=obs_limit)
                obs_inserted += self.storage.insert_nws_observations(obs)
            except Exception as exc:
                logger.warning("NWS observations failed for %s: %s", icao, exc)

            cli_code = st.get("cli_code")
            if cli_code:
                try:
                    reports = self.nws.get_cli_reports(str(cli_code), limit=cli_limit)
                    cli_inserted += self.storage.insert_nws_cli_reports(icao, reports)
                except Exception as exc:
                    logger.warning("NWS CLI fetch failed for %s: %s", cli_code, exc)

        logger.info(
            "Observations pass complete: %d intraday obs, %d CLI reports inserted",
            obs_inserted,
            cli_inserted,
        )
        return obs_inserted, cli_inserted

    def collect_settlements(
        self,
        *,
        series_tickers: list[str] | None = None,
        limit_per_series: int = 50,
    ) -> int:
        """Fetch recently settled Kalshi markets and record official expiration values."""
        pending = settlement_queue.by_series(self.storage.conn)
        tickers = series_tickers or list(dict.fromkeys([*self.storage.get_active_series_tickers(), *pending]))
        total_upserted = 0

        for series_ticker in tickers:
            try:
                settled = self.kalshi.list_markets(
                    series_ticker=series_ticker,
                    status="settled",
                    limit=limit_per_series,
                    max_pages=1,
                )
            except Exception as exc:
                logger.warning("Settled markets fetch failed for %s: %s", series_ticker, exc)
                settled = []

            if pending.get(series_ticker):
                settled = settlement_queue.recover(self.kalshi, self.storage, series_ticker,
                                                    pending[series_ticker], settled)
            if not settled:
                continue

            self.storage.upsert_markets(series_ticker, settled)
            rows: list[dict[str, Any]] = []
            for m in settled:
                tkey = build_target_key(series_ticker, m)
                st_map = self.storage.get_station_mapping_by_target(tkey)
                rows.append(
                    {
                        "market_ticker": m["ticker"],
                        "series_ticker": series_ticker,
                        "event_ticker": m.get("event_ticker") or "",
                        "target_date": parse_event_target_date(
                            str(m.get("event_ticker") or "")
                        ),
                        "station_icao": st_map["icao_station"] if st_map else None,
                        "cli_code": st_map["cli_code"] if st_map else None,
                        "strike_type": m.get("strike_type"),
                        "floor_strike": m.get("floor_strike"),
                        "cap_strike": m.get("cap_strike"),
                        "result": m.get("result"),
                        "expiration_value": m.get("expiration_value"),
                        "settlement_value_dollars": m.get("settlement_value_dollars"),
                        "settlement_ts": m.get("settlement_ts"),
                        "close_time": m.get("close_time"),
                    }
                )
            total_upserted += self.storage.upsert_settlements(rows)

        logger.info("Settlements pass complete: %d settled markets recorded", total_upserted)
        return total_upserted

    # ------------------------------------------------------------------
    # Full Cycle & Loop Runner
    # ------------------------------------------------------------------
    def run_once(
        self,
        *,
        discover: bool = True,
        fetch_orderbooks: bool | None = None,
        collect_forecasts: bool = True,
        collect_observations: bool = True,
        collect_settlements: bool = True,
    ) -> CycleStats:
        """Execute one complete, idempotent Stage 1 collection cycle."""
        run_id = self.storage.start_collector_run(mode="once")
        stats = CycleStats()
        try:
            if discover:
                discovered, mapped = self.discover_and_map_stations(
                    refresh_nws_metadata=False
                )
                stats.series_discovered = len(discovered)
                stats.stations_mapped = mapped

            mkts, obs_cnt = self.collect_market_snapshots(
                fetch_orderbooks=fetch_orderbooks
            )
            stats.markets_logged = mkts
            stats.orderbooks_logged = obs_cnt

            if collect_forecasts:
                stats.nws_forecasts_logged = self.collect_nws_forecasts()
                stats.open_meteo_runs_logged = self.collect_open_meteo_ensembles()
                stats.open_meteo_runs_logged += self.collect_mos_forecasts()
            elif self._ensemble_pending and time.monotonic() >= self._ensemble_due:
                stats.open_meteo_runs_logged = self.collect_open_meteo_ensembles(retry_only=True)

            if collect_observations:
                n_obs, n_cli = self.collect_observations()
                stats.nws_observations_logged = n_obs
                stats.nws_cli_reports_logged = n_cli

            if collect_settlements:
                stats.settlements_logged = self.collect_settlements()

            self.storage.finish_collector_run(
                run_id,
                status="succeeded",
                markets_logged=stats.markets_logged,
                orderbooks_logged=stats.orderbooks_logged,
                forecasts_logged=stats.nws_forecasts_logged
                + stats.open_meteo_runs_logged,
                observations_logged=stats.nws_observations_logged
                + stats.nws_cli_reports_logged,
                settlements_logged=stats.settlements_logged,
            )
            return stats
        except Exception as exc:
            self.storage.finish_collector_run(
                run_id,
                status="failed",
                markets_logged=stats.markets_logged,
                orderbooks_logged=stats.orderbooks_logged,
                forecasts_logged=stats.nws_forecasts_logged
                + stats.open_meteo_runs_logged,
                observations_logged=stats.nws_observations_logged
                + stats.nws_cli_reports_logged,
                settlements_logged=stats.settlements_logged,
                error_message=str(exc),
            )
            raise

    def run_loop(
        self,
        *,
        interval_minutes: int | None = None,
        fetch_orderbooks: bool | None = None,
        forecast_every_n_cycles: int = 6,
        settlement_every_n_cycles: int = 12,
        discovery_every_n_cycles: int = 24,
        max_cycles: int | None = None,
    ) -> None:
        """Continuously poll markets every N minutes with graceful shutdown on SIGINT/SIGTERM."""
        interval_sec = (
            interval_minutes or self.settings.poll_interval_minutes
        ) * 60

        def _handle_signal(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d; finishing current cycle and exiting.", signum)
            self._stop_requested = True

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        lock_path = self.settings.db_path.parent / ".collector.lock"
        with ProcessLock(lock_path), observation_worker(self.settings, self.read_budget):
            cycle = 0
            while not self._stop_requested:
                cycle_start = time.monotonic()
                logger.info("Starting collection cycle %d at %s", cycle + 1, utc_now_iso())
                try:
                    self.run_once(
                        discover=(cycle % discovery_every_n_cycles == 0),
                        fetch_orderbooks=fetch_orderbooks,
                        collect_forecasts=(cycle % forecast_every_n_cycles == 0),
                        collect_observations=(cycle % 2 == 0),
                        collect_settlements=(cycle % settlement_every_n_cycles == 0),
                    )
                    if cycle % discovery_every_n_cycles == 12:
                        try:
                            self.backfill_calibration_history(lookback_days=7)
                        except Exception as exc:
                            logger.warning("Periodic calibration history refresh failed: %s", exc)
                    if self.read_budget and self.settings.background_observations:
                        try:
                            nomads.recover(
                                self.storage, self.read_budget, user_agent=self.settings.nws_user_agent,
                                now=datetime.now(timezone.utc),
                                deadline=min(cycle_start + interval_sec - 30, time.monotonic() + 70),
                                stopped=lambda: self._stop_requested,
                            )
                        except Exception as exc:
                            logger.warning("MOS recovery unavailable (%s)", type(exc).__name__)
                except Exception:
                    logger.exception("Collection cycle %d failed; will retry next interval", cycle + 1)

                cycle += 1
                if max_cycles is not None and cycle >= max_cycles:
                    break
                if self._stop_requested:
                    break

                elapsed = time.monotonic() - cycle_start
                sleep_for = max(1.0, interval_sec - elapsed)
                logger.info("Sleeping %.1fs until next cycle...", sleep_for)
                # Sleep in 1s chunks so SIGINT/SIGTERM exits promptly
                deadline = time.monotonic() + sleep_for
                while not self._stop_requested and time.monotonic() < deadline:
                    time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
