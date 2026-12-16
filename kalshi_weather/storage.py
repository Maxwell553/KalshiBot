"""Idempotent SQLite storage layer for Stage 1 market, forecast, observation, and settlement data."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kalshi_weather.stations import StationMapping
from kalshi_weather.weather_nws import ParsedCliReport
from kalshi_weather.weather_open_meteo import DailyMemberSummary

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 10000;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS series (
    ticker TEXT PRIMARY KEY,
    title TEXT,
    category TEXT,
    frequency TEXT,
    fee_type TEXT,
    fee_multiplier REAL,
    settlement_sources_json TEXT,
    contract_terms_url TEXT,
    volume_fp REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS station_mappings (
    target_key TEXT PRIMARY KEY,
    series_ticker TEXT NOT NULL,
    city_name TEXT NOT NULL,
    cli_code TEXT,
    icao_station TEXT NOT NULL,
    station_name TEXT,
    latitude REAL,
    longitude REAL,
    timezone TEXT,
    settlement_source TEXT NOT NULL,
    rules_excerpt TEXT NOT NULL,
    is_non_obvious_station INTEGER NOT NULL,
    non_obvious_reason TEXT,
    dst_lst_note TEXT NOT NULL,
    nws_grid_id TEXT,
    nws_grid_x INTEGER,
    nws_grid_y INTEGER,
    nws_forecast_url TEXT,
    nws_forecast_hourly_url TEXT,
    verified_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_station_mappings_icao ON station_mappings(icao_station);
CREATE INDEX IF NOT EXISTS idx_station_mappings_series ON station_mappings(series_ticker);

CREATE TABLE IF NOT EXISTS markets (
    ticker TEXT PRIMARY KEY,
    series_ticker TEXT NOT NULL,
    event_ticker TEXT NOT NULL,
    title TEXT,
    yes_sub_title TEXT,
    strike_type TEXT,
    floor_strike REAL,
    cap_strike REAL,
    status TEXT,
    open_time TEXT,
    close_time TEXT,
    expected_expiration_time TEXT,
    rules_primary TEXT,
    rules_secondary TEXT,
    result TEXT,
    expiration_value TEXT,
    settlement_value_dollars REAL,
    settlement_ts TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_markets_series_event ON markets(series_ticker, event_ticker);
CREATE INDEX IF NOT EXISTS idx_markets_status ON markets(status);

CREATE TABLE IF NOT EXISTS market_snapshots (
    snapshot_ts TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    series_ticker TEXT NOT NULL,
    event_ticker TEXT NOT NULL,
    status TEXT,
    yes_bid_dollars REAL,
    yes_bid_size_fp REAL,
    yes_ask_dollars REAL,
    yes_ask_size_fp REAL,
    no_bid_dollars REAL,
    no_ask_dollars REAL,
    spread_dollars REAL,
    last_price_dollars REAL,
    volume_fp REAL,
    volume_24h_fp REAL,
    open_interest_fp REAL,
    close_time TEXT,
    ob_best_yes_bid REAL,
    ob_best_yes_bid_size REAL,
    ob_best_yes_ask REAL,
    ob_best_yes_ask_size REAL,
    ob_bid_depth_5 REAL,
    ob_ask_depth_5 REAL,
    orderbook_json TEXT,
    PRIMARY KEY (snapshot_ts, market_ticker)
);

CREATE INDEX IF NOT EXISTS idx_snapshots_series_ts ON market_snapshots(series_ticker, snapshot_ts);
CREATE INDEX IF NOT EXISTS idx_snapshots_ticker_ts ON market_snapshots(market_ticker, snapshot_ts);

CREATE TABLE IF NOT EXISTS nws_forecasts (
    station_icao TEXT NOT NULL,
    grid_id TEXT,
    grid_x INTEGER,
    grid_y INTEGER,
    forecast_type TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    generated_at TEXT,
    fetched_at TEXT NOT NULL,
    valid_start TEXT NOT NULL,
    valid_end TEXT,
    period_name TEXT,
    is_daytime INTEGER,
    temp_f REAL,
    precip_prob_pct REAL,
    short_forecast TEXT,
    PRIMARY KEY (station_icao, forecast_type, issued_at, valid_start)
);

CREATE INDEX IF NOT EXISTS idx_nws_fc_station_issued ON nws_forecasts(station_icao, issued_at);

CREATE TABLE IF NOT EXISTS open_meteo_runs (
    station_icao TEXT NOT NULL,
    model_id TEXT NOT NULL,
    init_time_utc TEXT NOT NULL,
    availability_time_utc TEXT,
    fetched_at TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    elevation_m REAL,
    member_count INTEGER,
    forecast_days INTEGER,
    hourly_json TEXT NOT NULL,
    PRIMARY KEY (station_icao, model_id, init_time_utc)
);

CREATE TABLE IF NOT EXISTS open_meteo_daily_members (
    station_icao TEXT NOT NULL,
    model_id TEXT NOT NULL,
    init_time_utc TEXT NOT NULL,
    target_date_lst TEXT NOT NULL,
    member_index INTEGER NOT NULL,
    max_temp_f REAL,
    min_temp_f REAL,
    precip_in REAL,
    hours_count INTEGER,
    PRIMARY KEY (station_icao, model_id, init_time_utc, target_date_lst, member_index)
);

CREATE INDEX IF NOT EXISTS idx_om_daily_lookup
    ON open_meteo_daily_members(station_icao, target_date_lst, model_id);

CREATE TABLE IF NOT EXISTS nws_observations (
    station_icao TEXT NOT NULL,
    obs_time_utc TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    temp_c REAL,
    temp_f REAL,
    dewpoint_c REAL,
    precip_last_hour_mm REAL,
    precip_6h_mm REAL,
    wind_speed_kmh REAL,
    raw_text TEXT,
    PRIMARY KEY (station_icao, obs_time_utc)
);

CREATE INDEX IF NOT EXISTS idx_nws_obs_station_time ON nws_observations(station_icao, obs_time_utc);

CREATE TABLE IF NOT EXISTS nws_cli_reports (
    cli_code TEXT NOT NULL,
    station_icao TEXT NOT NULL,
    product_id TEXT NOT NULL,
    report_date TEXT,
    issuance_time_utc TEXT NOT NULL,
    max_temp_f INTEGER,
    min_temp_f INTEGER,
    precip_in REAL,
    precip_is_trace INTEGER NOT NULL,
    raw_text TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (cli_code, product_id)
);

CREATE INDEX IF NOT EXISTS idx_nws_cli_station_date ON nws_cli_reports(station_icao, report_date);

CREATE TABLE IF NOT EXISTS settlements (
    market_ticker TEXT PRIMARY KEY,
    series_ticker TEXT NOT NULL,
    event_ticker TEXT NOT NULL,
    target_date TEXT,
    station_icao TEXT,
    cli_code TEXT,
    strike_type TEXT,
    floor_strike REAL,
    cap_strike REAL,
    result TEXT,
    expiration_value TEXT,
    settlement_value_dollars REAL,
    settlement_ts TEXT,
    close_time TEXT,
    fetched_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_settlements_series_date ON settlements(series_ticker, target_date);

CREATE TABLE IF NOT EXISTS collector_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    markets_logged INTEGER NOT NULL DEFAULT 0,
    orderbooks_logged INTEGER NOT NULL DEFAULT 0,
    forecasts_logged INTEGER NOT NULL DEFAULT 0,
    observations_logged INTEGER NOT NULL DEFAULT 0,
    settlements_logged INTEGER NOT NULL DEFAULT 0,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS trade_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_ts TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    series_ticker TEXT NOT NULL,
    event_ticker TEXT,
    station_icao TEXT,
    region TEXT,
    target_date_lst TEXT,
    model_prob REAL,
    yes_bid REAL,
    yes_ask REAL,
    fair_edge REAL,
    fee_estimate REAL,
    net_ev_per_contract REAL,
    action TEXT NOT NULL,
    side TEXT,
    is_maker INTEGER,
    limit_price REAL,
    contracts INTEGER,
    max_loss_dollars REAL,
    reason TEXT NOT NULL,
    order_id TEXT,
    dry_run INTEGER NOT NULL DEFAULT 1,
    inputs_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_trade_decisions_ts ON trade_decisions(decision_ts);
CREATE INDEX IF NOT EXISTS idx_trade_decisions_ticker ON trade_decisions(market_ticker);

CREATE TABLE IF NOT EXISTS demo_orders (
    order_id TEXT PRIMARY KEY,
    client_order_id TEXT,
    market_ticker TEXT NOT NULL,
    series_ticker TEXT,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    count REAL NOT NULL,
    fill_count REAL NOT NULL DEFAULT 0,
    remaining_count REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    post_only INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    canceled_reason TEXT
);

CREATE TABLE IF NOT EXISTS demo_fills (
    fill_id TEXT PRIMARY KEY,
    order_id TEXT,
    market_ticker TEXT NOT NULL,
    side TEXT,
    action TEXT,
    count REAL,
    yes_price REAL,
    no_price REAL,
    fee_dollars REAL,
    is_taker INTEGER,
    created_time TEXT,
    raw_json TEXT
);

CREATE TABLE IF NOT EXISTS demo_settlements (
    market_ticker TEXT PRIMARY KEY,
    event_ticker TEXT,
    market_result TEXT,
    yes_count REAL,
    no_count REAL,
    yes_total_cost_dollars REAL,
    no_total_cost_dollars REAL,
    revenue_dollars REAL,
    fee_cost_dollars REAL,
    net_pnl_dollars REAL,
    settled_time TEXT,
    raw_json TEXT
);

CREATE TABLE IF NOT EXISTS demo_account_snapshots (
    snapshot_ts TEXT PRIMARY KEY,
    balance_dollars REAL,
    portfolio_value_dollars REAL,
    open_positions_count INTEGER,
    resting_orders_count INTEGER,
    estimated_open_exposure_dollars REAL,
    realized_daily_loss_dollars REAL
);

CREATE TABLE IF NOT EXISTS mos_forecasts (
    station_icao TEXT NOT NULL,
    model TEXT NOT NULL,
    runtime_utc TEXT NOT NULL,
    available_at_utc TEXT NOT NULL,
    ftime_utc TEXT NOT NULL,
    tmp_f REAL,
    txn_f REAL,
    xnd_f REAL,
    p06_pct REAL,
    p12_pct REAL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (station_icao, model, runtime_utc, ftime_utc)
);

CREATE INDEX IF NOT EXISTS idx_mos_lookup
    ON mos_forecasts(station_icao, model, available_at_utc);

CREATE TABLE IF NOT EXISTS historical_cli_daily (
    station_icao TEXT NOT NULL,
    target_date_lst TEXT NOT NULL,
    high_temp_f REAL,
    low_temp_f REAL,
    precip_in REAL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (station_icao, target_date_lst)
);

CREATE TABLE IF NOT EXISTS historical_model_daily (
    station_icao TEXT NOT NULL,
    model_id TEXT NOT NULL,
    target_date_lst TEXT NOT NULL,
    max_temp_f REAL,
    min_temp_f REAL,
    source TEXT NOT NULL DEFAULT 'previous_day1',
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (station_icao, model_id, target_date_lst)
);

CREATE INDEX IF NOT EXISTS idx_hist_model_lookup
    ON historical_model_daily(station_icao, target_date_lst, model_id);

CREATE TABLE IF NOT EXISTS nws_dsm_reports (
    station_icao TEXT NOT NULL,
    target_date_lst TEXT NOT NULL,
    as_of_lst_hhmm TEXT NOT NULL,
    max_temp_f REAL,
    max_time_lst TEXT,
    min_temp_f REAL,
    min_time_lst TEXT,
    fetched_at TEXT NOT NULL,
    raw_text TEXT,
    PRIMARY KEY (station_icao, target_date_lst, as_of_lst_hhmm)
);

CREATE INDEX IF NOT EXISTS idx_dsm_lookup
    ON nws_dsm_reports(station_icao, target_date_lst);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class WeatherStorage:
    """SQLite storage manager with idempotent upserts for Stage 1 collection."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self._ensure_migrations()
        self.conn.commit()

    def _ensure_migrations(self) -> None:
        """Idempotently migrate existing SQLite schemas for Demo vs Production ledger isolation."""
        for tbl in ("demo_orders", "demo_fills", "demo_settlements", "demo_account_snapshots"):
            cols = {
                str(r["name"])
                for r in self.conn.execute(f"PRAGMA table_info({tbl})").fetchall()
            }
            if "trading_env" not in cols:
                self.conn.execute(
                    f"ALTER TABLE {tbl} ADD COLUMN trading_env TEXT NOT NULL DEFAULT 'demo'"
                )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> WeatherStorage:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Series & Station Mappings
    # ------------------------------------------------------------------
    def upsert_series(self, series_list: list[dict[str, Any]]) -> int:
        now = utc_now_iso()
        rows = [
            (
                s["ticker"],
                s.get("title"),
                s.get("category"),
                s.get("frequency"),
                s.get("fee_type"),
                _to_float(s.get("fee_multiplier")),
                json.dumps(s.get("settlement_sources") or []),
                s.get("contract_terms_url"),
                _to_float(s.get("volume_fp")),
                now,
            )
            for s in series_list
        ]
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO series (
                    ticker, title, category, frequency, fee_type, fee_multiplier,
                    settlement_sources_json, contract_terms_url, volume_fp, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    title=excluded.title,
                    category=excluded.category,
                    frequency=excluded.frequency,
                    fee_type=excluded.fee_type,
                    fee_multiplier=excluded.fee_multiplier,
                    settlement_sources_json=excluded.settlement_sources_json,
                    contract_terms_url=excluded.contract_terms_url,
                    volume_fp=excluded.volume_fp,
                    updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def upsert_station_mapping(
        self,
        mapping: StationMapping,
        *,
        nws_point: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO station_mappings (
                    target_key, series_ticker, city_name, cli_code, icao_station,
                    station_name, latitude, longitude, timezone, settlement_source,
                    rules_excerpt, is_non_obvious_station, non_obvious_reason,
                    dst_lst_note, nws_grid_id, nws_grid_x, nws_grid_y,
                    nws_forecast_url, nws_forecast_hourly_url, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(target_key) DO UPDATE SET
                    city_name=excluded.city_name,
                    cli_code=excluded.cli_code,
                    icao_station=excluded.icao_station,
                    station_name=COALESCE(excluded.station_name, station_mappings.station_name),
                    latitude=COALESCE(excluded.latitude, station_mappings.latitude),
                    longitude=COALESCE(excluded.longitude, station_mappings.longitude),
                    timezone=COALESCE(excluded.timezone, station_mappings.timezone),
                    settlement_source=excluded.settlement_source,
                    rules_excerpt=excluded.rules_excerpt,
                    is_non_obvious_station=excluded.is_non_obvious_station,
                    non_obvious_reason=excluded.non_obvious_reason,
                    dst_lst_note=excluded.dst_lst_note,
                    nws_grid_id=COALESCE(excluded.nws_grid_id, station_mappings.nws_grid_id),
                    nws_grid_x=COALESCE(excluded.nws_grid_x, station_mappings.nws_grid_x),
                    nws_grid_y=COALESCE(excluded.nws_grid_y, station_mappings.nws_grid_y),
                    nws_forecast_url=COALESCE(excluded.nws_forecast_url, station_mappings.nws_forecast_url),
                    nws_forecast_hourly_url=COALESCE(excluded.nws_forecast_hourly_url, station_mappings.nws_forecast_hourly_url),
                    verified_at=excluded.verified_at
                """,
                (
                    mapping.target_key,
                    mapping.series_ticker,
                    mapping.city_name,
                    mapping.cli_code,
                    mapping.icao_station,
                    mapping.station_name,
                    mapping.latitude,
                    mapping.longitude,
                    mapping.timezone,
                    mapping.settlement_source,
                    mapping.rules_excerpt,
                    1 if mapping.is_non_obvious_station else 0,
                    mapping.non_obvious_reason,
                    mapping.dst_lst_note,
                    nws_point.get("grid_id") if nws_point else None,
                    nws_point.get("grid_x") if nws_point else None,
                    nws_point.get("grid_y") if nws_point else None,
                    nws_point.get("forecast_url") if nws_point else None,
                    nws_point.get("forecast_hourly_url") if nws_point else None,
                    now,
                ),
            )

    def get_unique_stations(self) -> list[dict[str, Any]]:
        """Return deduplicated verified stations for forecast/observation polling."""
        rows = self.conn.execute(
            """
            SELECT
                icao_station,
                MAX(cli_code) AS cli_code,
                MAX(station_name) AS station_name,
                MAX(latitude) AS latitude,
                MAX(longitude) AS longitude,
                MAX(timezone) AS timezone,
                MAX(nws_grid_id) AS nws_grid_id,
                MAX(nws_grid_x) AS nws_grid_x,
                MAX(nws_grid_y) AS nws_grid_y,
                MAX(nws_forecast_url) AS nws_forecast_url,
                MAX(nws_forecast_hourly_url) AS nws_forecast_hourly_url
            FROM station_mappings
            GROUP BY icao_station
            ORDER BY icao_station
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_station_mapping_by_target(self, target_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM station_mappings WHERE target_key = ?",
            (target_key,),
        ).fetchone()
        return dict(row) if row else None

    def get_active_series_tickers(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT series_ticker FROM station_mappings ORDER BY series_ticker"
        ).fetchall()
        return [str(r["series_ticker"]) for r in rows]

    # ------------------------------------------------------------------
    # Markets & Market Snapshots
    # ------------------------------------------------------------------
    def upsert_markets(
        self, series_ticker: str, markets: list[dict[str, Any]]
    ) -> int:
        now = utc_now_iso()
        rows = [
            (
                m["ticker"],
                series_ticker,
                m.get("event_ticker") or "",
                m.get("title"),
                m.get("yes_sub_title"),
                m.get("strike_type"),
                _to_float(m.get("floor_strike")),
                _to_float(m.get("cap_strike")),
                m.get("status"),
                m.get("open_time"),
                m.get("close_time"),
                m.get("expected_expiration_time"),
                m.get("rules_primary"),
                m.get("rules_secondary"),
                m.get("result"),
                m.get("expiration_value"),
                _to_float(m.get("settlement_value_dollars")),
                m.get("settlement_ts"),
                now,
            )
            for m in markets
            if m.get("ticker")
        ]
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO markets (
                    ticker, series_ticker, event_ticker, title, yes_sub_title,
                    strike_type, floor_strike, cap_strike, status, open_time,
                    close_time, expected_expiration_time, rules_primary, rules_secondary,
                    result, expiration_value, settlement_value_dollars, settlement_ts,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    status=excluded.status,
                    close_time=excluded.close_time,
                    expected_expiration_time=excluded.expected_expiration_time,
                    result=COALESCE(NULLIF(excluded.result, ''), markets.result),
                    expiration_value=COALESCE(NULLIF(excluded.expiration_value, ''), markets.expiration_value),
                    settlement_value_dollars=COALESCE(excluded.settlement_value_dollars, markets.settlement_value_dollars),
                    settlement_ts=COALESCE(excluded.settlement_ts, markets.settlement_ts),
                    updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def insert_market_snapshots(self, snapshot_rows: list[dict[str, Any]]) -> int:
        if not snapshot_rows:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO market_snapshots (
                    snapshot_ts, market_ticker, series_ticker, event_ticker, status,
                    yes_bid_dollars, yes_bid_size_fp, yes_ask_dollars, yes_ask_size_fp,
                    no_bid_dollars, no_ask_dollars, spread_dollars, last_price_dollars,
                    volume_fp, volume_24h_fp, open_interest_fp, close_time,
                    ob_best_yes_bid, ob_best_yes_bid_size, ob_best_yes_ask,
                    ob_best_yes_ask_size, ob_bid_depth_5, ob_ask_depth_5, orderbook_json
                ) VALUES (
                    :snapshot_ts, :market_ticker, :series_ticker, :event_ticker, :status,
                    :yes_bid_dollars, :yes_bid_size_fp, :yes_ask_dollars, :yes_ask_size_fp,
                    :no_bid_dollars, :no_ask_dollars, :spread_dollars, :last_price_dollars,
                    :volume_fp, :volume_24h_fp, :open_interest_fp, :close_time,
                    :ob_best_yes_bid, :ob_best_yes_bid_size, :ob_best_yes_ask,
                    :ob_best_yes_ask_size, :ob_bid_depth_5, :ob_ask_depth_5, :orderbook_json
                )
                """,
                snapshot_rows,
            )
        return cur.rowcount

    # ------------------------------------------------------------------
    # NWS Forecasts, Observations & CLI Reports
    # ------------------------------------------------------------------
    def insert_nws_forecasts(
        self,
        *,
        station_icao: str,
        grid_id: str | None,
        grid_x: int | None,
        grid_y: int | None,
        forecast_payload: dict[str, Any],
    ) -> int:
        now = utc_now_iso()
        issued_at = str(forecast_payload.get("issued_at") or now)
        generated_at = forecast_payload.get("generated_at")
        ftype = str(forecast_payload.get("forecast_type") or "daily")
        rows = [
            (
                station_icao,
                grid_id,
                grid_x,
                grid_y,
                ftype,
                issued_at,
                generated_at,
                now,
                p["valid_start"],
                p.get("valid_end"),
                p.get("period_name"),
                1 if p.get("is_daytime") else 0,
                p.get("temp_f"),
                p.get("precip_prob_pct"),
                p.get("short_forecast"),
            )
            for p in forecast_payload.get("periods") or []
            if p.get("valid_start")
        ]
        if not rows:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO nws_forecasts (
                    station_icao, grid_id, grid_x, grid_y, forecast_type,
                    issued_at, generated_at, fetched_at, valid_start, valid_end,
                    period_name, is_daytime, temp_f, precip_prob_pct, short_forecast
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return cur.rowcount

    def insert_nws_observations(self, observations: list[dict[str, Any]]) -> int:
        if not observations:
            return 0
        now = utc_now_iso()

        def _norm_utc_z(ts_val: Any) -> str:
            s = str(ts_val or "").strip()
            if s.endswith("+00:00"):
                return s[:-6] + "Z"
            return s

        rows = [
            (
                o["station_icao"],
                _norm_utc_z(o["obs_time_utc"]),
                now,
                o.get("temp_c"),
                o.get("temp_f"),
                o.get("dewpoint_c"),
                o.get("precip_last_hour_mm"),
                o.get("precip_6h_mm"),
                o.get("wind_speed_kmh"),
                o.get("raw_text"),
            )
            for o in observations
        ]
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO nws_observations (
                    station_icao, obs_time_utc, fetched_at, temp_c, temp_f,
                    dewpoint_c, precip_last_hour_mm, precip_6h_mm, wind_speed_kmh, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, obs_time_utc) DO UPDATE SET
                    fetched_at = excluded.fetched_at,
                    temp_c = excluded.temp_c,
                    temp_f = excluded.temp_f,
                    raw_text = excluded.raw_text
                WHERE excluded.raw_text LIKE '%RMK%'
                """,
                rows,
            )
        return cur.rowcount

    def insert_nws_cli_reports(
        self, station_icao: str, reports: list[ParsedCliReport]
    ) -> int:
        if not reports:
            return 0
        now = utc_now_iso()
        rows = [
            (
                r.cli_code,
                station_icao,
                r.product_id,
                r.report_date.isoformat() if r.report_date else None,
                r.issuance_time_utc,
                r.max_temp_f,
                r.min_temp_f,
                r.precip_in,
                1 if r.precip_is_trace else 0,
                r.raw_text,
                now,
            )
            for r in reports
        ]
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO nws_cli_reports (
                    cli_code, station_icao, product_id, report_date,
                    issuance_time_utc, max_temp_f, min_temp_f, precip_in,
                    precip_is_trace, raw_text, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return cur.rowcount

    # ------------------------------------------------------------------
    # Open-Meteo Ensemble Runs
    # ------------------------------------------------------------------
    def has_open_meteo_run(
        self, *, station_icao: str, model_id: str, init_time_utc: str
    ) -> bool:
        row = self.conn.execute(
            """
            SELECT 1 FROM open_meteo_runs
            WHERE station_icao = ? AND model_id = ? AND init_time_utc = ?
            """,
            (station_icao, model_id, init_time_utc),
        ).fetchone()
        return row is not None

    def insert_open_meteo_run(
        self,
        *,
        station_icao: str,
        model_id: str,
        init_time_utc: str,
        availability_time_utc: str | None,
        latitude: float | None,
        longitude: float | None,
        elevation_m: float | None,
        member_count: int,
        forecast_days: int,
        hourly_payload: dict[str, Any],
        daily_summaries: list[DailyMemberSummary],
    ) -> int:
        now = utc_now_iso()
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO open_meteo_runs (
                    station_icao, model_id, init_time_utc, availability_time_utc,
                    fetched_at, latitude, longitude, elevation_m, member_count,
                    forecast_days, hourly_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, model_id, init_time_utc) DO UPDATE SET
                    hourly_json = excluded.hourly_json,
                    fetched_at = excluded.fetched_at
                WHERE length(excluded.hourly_json) > length(COALESCE(open_meteo_runs.hourly_json, ''))
                """,
                (
                    station_icao,
                    model_id,
                    init_time_utc,
                    availability_time_utc,
                    now,
                    latitude,
                    longitude,
                    elevation_m,
                    member_count,
                    forecast_days,
                    json.dumps(hourly_payload, separators=(",", ":")),
                ),
            )
            if daily_summaries:
                self.conn.executemany(
                    """
                    INSERT OR IGNORE INTO open_meteo_daily_members (
                        station_icao, model_id, init_time_utc, target_date_lst,
                        member_index, max_temp_f, min_temp_f, precip_in, hours_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            s.station_icao,
                            s.model_id,
                            s.init_time_utc,
                            s.target_date_lst,
                            s.member_index,
                            s.max_temp_f,
                            s.min_temp_f,
                            s.precip_in,
                            s.hours_count,
                        )
                        for s in daily_summaries
                    ],
                )
        return cur.rowcount

    # ------------------------------------------------------------------
    # Settlements & Collector Run Audit Log
    # ------------------------------------------------------------------
    def upsert_settlements(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        now = utc_now_iso()
        tuples = [
            (
                r["market_ticker"],
                r["series_ticker"],
                r["event_ticker"],
                r.get("target_date"),
                r.get("station_icao"),
                r.get("cli_code"),
                r.get("strike_type"),
                _to_float(r.get("floor_strike")),
                _to_float(r.get("cap_strike")),
                r.get("result"),
                r.get("expiration_value"),
                _to_float(r.get("settlement_value_dollars")),
                r.get("settlement_ts"),
                r.get("close_time"),
                now,
            )
            for r in rows
        ]
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO settlements (
                    market_ticker, series_ticker, event_ticker, target_date,
                    station_icao, cli_code, strike_type, floor_strike, cap_strike,
                    result, expiration_value, settlement_value_dollars,
                    settlement_ts, close_time, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(market_ticker) DO UPDATE SET
                    result=COALESCE(NULLIF(excluded.result, ''), settlements.result),
                    expiration_value=COALESCE(NULLIF(excluded.expiration_value, ''), settlements.expiration_value),
                    settlement_value_dollars=COALESCE(excluded.settlement_value_dollars, settlements.settlement_value_dollars),
                    settlement_ts=COALESCE(excluded.settlement_ts, settlements.settlement_ts),
                    fetched_at=excluded.fetched_at
                """,
                tuples,
            )
        return cur.rowcount

    def start_collector_run(self, mode: str) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO collector_runs (started_at, mode, status) VALUES (?, ?, ?)",
                (utc_now_iso(), mode, "running"),
            )
            return int(cur.lastrowid)

    def finish_collector_run(
        self,
        run_id: int,
        *,
        status: str,
        markets_logged: int = 0,
        orderbooks_logged: int = 0,
        forecasts_logged: int = 0,
        observations_logged: int = 0,
        settlements_logged: int = 0,
        error_message: str | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE collector_runs SET
                    finished_at = ?,
                    status = ?,
                    markets_logged = ?,
                    orderbooks_logged = ?,
                    forecasts_logged = ?,
                    observations_logged = ?,
                    settlements_logged = ?,
                    error_message = ?
                WHERE run_id = ?
                """,
                (
                    utc_now_iso(),
                    status,
                    markets_logged,
                    orderbooks_logged,
                    forecasts_logged,
                    observations_logged,
                    settlements_logged,
                    error_message,
                    run_id,
                ),
            )

    # ------------------------------------------------------------------
    # Stage 3: Decision Audit Log, Demo Orders, Fills, Settlements
    # ------------------------------------------------------------------
    def insert_trade_decision(self, row: dict[str, Any]) -> int:
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO trade_decisions (
                    decision_ts, market_ticker, series_ticker, event_ticker,
                    station_icao, region, target_date_lst, model_prob, yes_bid, yes_ask,
                    fair_edge, fee_estimate, net_ev_per_contract, action, side,
                    is_maker, limit_price, contracts, max_loss_dollars, reason,
                    order_id, dry_run, inputs_json
                ) VALUES (
                    :decision_ts, :market_ticker, :series_ticker, :event_ticker,
                    :station_icao, :region, :target_date_lst, :model_prob, :yes_bid, :yes_ask,
                    :fair_edge, :fee_estimate, :net_ev_per_contract, :action, :side,
                    :is_maker, :limit_price, :contracts, :max_loss_dollars, :reason,
                    :order_id, :dry_run, :inputs_json
                )
                """,
                row,
            )
            return int(cur.lastrowid)

    def upsert_demo_order(self, order: dict[str, Any], *, trading_env: str = "demo") -> None:
        now = utc_now_iso()
        env = str(order.get("trading_env") or trading_env or "demo").strip().lower()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO demo_orders (
                    order_id, client_order_id, market_ticker, series_ticker, side,
                    price, count, fill_count, remaining_count, status, post_only,
                    created_at, updated_at, canceled_reason, trading_env
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    fill_count=excluded.fill_count,
                    remaining_count=excluded.remaining_count,
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    canceled_reason=COALESCE(excluded.canceled_reason, demo_orders.canceled_reason),
                    trading_env=excluded.trading_env
                """,
                (
                    order["order_id"],
                    order.get("client_order_id"),
                    order["market_ticker"],
                    order.get("series_ticker"),
                    order["side"],
                    float(order["price"]),
                    float(order["count"]),
                    float(order.get("fill_count") or 0.0),
                    float(order.get("remaining_count") or 0.0),
                    order["status"],
                    1 if order.get("post_only", True) else 0,
                    order.get("created_at") or now,
                    now,
                    order.get("canceled_reason"),
                    env,
                ),
            )

    def upsert_demo_fills(self, fills: list[dict[str, Any]], *, trading_env: str = "demo") -> int:
        if not fills:
            return 0
        env = str(trading_env or "demo").strip().lower()
        rows = [
            (
                str(f["fill_id"]),
                f.get("order_id"),
                str(f["market_ticker"]),
                f.get("side"),
                f.get("action"),
                _to_float(f.get("count")),
                _to_float(f.get("yes_price")),
                _to_float(f.get("no_price")),
                _to_float(f.get("fee_dollars")),
                1 if f.get("is_taker") else 0,
                f.get("created_time"),
                json.dumps(f.get("raw") or f, separators=(",", ":")),
                str(f.get("trading_env") or env).strip().lower(),
            )
            for f in fills
            if f.get("fill_id")
        ]
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO demo_fills (
                    fill_id, order_id, market_ticker, side, action, count,
                    yes_price, no_price, fee_dollars, is_taker, created_time, raw_json, trading_env
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return cur.rowcount

    def upsert_demo_settlements(self, settlements: list[dict[str, Any]], *, trading_env: str = "demo") -> int:
        if not settlements:
            return 0
        env = str(trading_env or "demo").strip().lower()
        rows = [
            (
                str(s["market_ticker"]),
                s.get("event_ticker"),
                s.get("market_result"),
                _to_float(s.get("yes_count")),
                _to_float(s.get("no_count")),
                _to_float(s.get("yes_total_cost_dollars")),
                _to_float(s.get("no_total_cost_dollars")),
                _to_float(s.get("revenue_dollars")),
                _to_float(s.get("fee_cost_dollars")),
                _to_float(s.get("net_pnl_dollars")),
                s.get("settled_time"),
                json.dumps(s.get("raw") or s, separators=(",", ":")),
                str(s.get("trading_env") or env).strip().lower(),
            )
            for s in settlements
            if s.get("market_ticker")
        ]
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO demo_settlements (
                    market_ticker, event_ticker, market_result, yes_count, no_count,
                    yes_total_cost_dollars, no_total_cost_dollars, revenue_dollars,
                    fee_cost_dollars, net_pnl_dollars, settled_time, raw_json, trading_env
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(market_ticker) DO UPDATE SET
                    market_result=excluded.market_result,
                    revenue_dollars=excluded.revenue_dollars,
                    fee_cost_dollars=excluded.fee_cost_dollars,
                    net_pnl_dollars=excluded.net_pnl_dollars,
                    settled_time=excluded.settled_time,
                    raw_json=excluded.raw_json,
                    trading_env=excluded.trading_env
                """,
                rows,
            )
        return cur.rowcount

    def insert_demo_account_snapshot(self, snap: dict[str, Any], *, trading_env: str = "demo") -> None:
        env = str(snap.get("trading_env") or trading_env or "demo").strip().lower()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO demo_account_snapshots (
                    snapshot_ts, balance_dollars, portfolio_value_dollars,
                    open_positions_count, resting_orders_count,
                    estimated_open_exposure_dollars, realized_daily_loss_dollars,
                    trading_env
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.get("snapshot_ts") or utc_now_iso(),
                    snap.get("balance_dollars"),
                    snap.get("portfolio_value_dollars"),
                    snap.get("open_positions_count"),
                    snap.get("resting_orders_count"),
                    snap.get("estimated_open_exposure_dollars"),
                    snap.get("realized_daily_loss_dollars"),
                    env,
                ),
            )

    def count_demo_orders_last_hour(self, *, trading_env: str = "demo") -> int:
        env = str(trading_env or "demo").strip().lower()
        row = self.conn.execute(
            """
            SELECT COUNT(*) FROM demo_orders
            WHERE trading_env = ?
              AND created_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-1 hour')
            """,
            (env,),
        ).fetchone()
        return int(row[0]) if row else 0

    def realized_demo_loss_today_dollars(self, *, trading_env: str = "demo") -> float:
        """Return positive dollar loss realized today across settled positions for `trading_env`."""
        env = str(trading_env or "demo").strip().lower()
        row = self.conn.execute(
            """
            SELECT COALESCE(SUM(net_pnl_dollars), 0.0)
            FROM demo_settlements
            WHERE trading_env = ?
              AND substr(settled_time, 1, 10) = strftime('%Y-%m-%d', 'now')
            """,
            (env,),
        ).fetchone()
        net = float(row[0]) if row and row[0] is not None else 0.0
        return max(0.0, -net)

    def upsert_mos_forecasts(self, rows: list[dict[str, Any]]) -> int:
        """Idempotently store NOAA station MOS bulletins (NBS / GFS / LAV)."""
        if not rows:
            return 0
        now = utc_now_iso()
        tuples = [
            (
                str(r["station_icao"]).upper(),
                str(r["model"]).upper(),
                str(r["runtime_utc"]),
                str(r["available_at_utc"]),
                str(r["ftime_utc"]),
                _to_float(r.get("tmp_f")),
                _to_float(r.get("txn_f")),
                _to_float(r.get("xnd_f")),
                _to_float(r.get("p06_pct")),
                _to_float(r.get("p12_pct")),
                now,
            )
            for r in rows
            if r.get("station_icao") and r.get("model") and r.get("runtime_utc") and r.get("ftime_utc")
        ]
        if not tuples:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO mos_forecasts (
                    station_icao, model, runtime_utc, available_at_utc, ftime_utc,
                    tmp_f, txn_f, xnd_f, p06_pct, p12_pct, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, model, runtime_utc, ftime_utc) DO UPDATE SET
                    tmp_f=COALESCE(excluded.tmp_f, mos_forecasts.tmp_f),
                    txn_f=COALESCE(excluded.txn_f, mos_forecasts.txn_f),
                    xnd_f=COALESCE(excluded.xnd_f, mos_forecasts.xnd_f),
                    p06_pct=COALESCE(excluded.p06_pct, mos_forecasts.p06_pct),
                    p12_pct=COALESCE(excluded.p12_pct, mos_forecasts.p12_pct),
                    fetched_at=excluded.fetched_at
                """,
                tuples,
            )
        return cur.rowcount

    def upsert_historical_cli_daily(self, rows: list[dict[str, Any]]) -> int:
        """Idempotently store official daily NWS CLI highs, lows, and precip."""
        if not rows:
            return 0
        now = utc_now_iso()
        tuples = [
            (
                str(r["station_icao"]).upper(),
                str(r["target_date_lst"]),
                _to_float(r.get("high_temp_f")),
                _to_float(r.get("low_temp_f")),
                _to_float(r.get("precip_in")),
                now,
            )
            for r in rows
            if r.get("station_icao") and r.get("target_date_lst")
        ]
        if not tuples:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO historical_cli_daily (
                    station_icao, target_date_lst, high_temp_f, low_temp_f, precip_in, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, target_date_lst) DO UPDATE SET
                    high_temp_f=COALESCE(excluded.high_temp_f, historical_cli_daily.high_temp_f),
                    low_temp_f=COALESCE(excluded.low_temp_f, historical_cli_daily.low_temp_f),
                    precip_in=COALESCE(excluded.precip_in, historical_cli_daily.precip_in),
                    fetched_at=excluded.fetched_at
                """,
                tuples,
            )
        return cur.rowcount

    def upsert_historical_model_daily(self, rows: list[dict[str, Any]]) -> int:
        """Idempotently store prior-day deterministic model daily max/min for rolling station debiasing."""
        if not rows:
            return 0
        now = utc_now_iso()
        tuples = [
            (
                str(r["station_icao"]).upper(),
                str(r["model_id"]),
                str(r["target_date_lst"]),
                _to_float(r.get("max_temp_f")),
                _to_float(r.get("min_temp_f")),
                str(r.get("source") or "previous_day1"),
                now,
            )
            for r in rows
            if r.get("station_icao") and r.get("model_id") and r.get("target_date_lst")
        ]
        if not tuples:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO historical_model_daily (
                    station_icao, model_id, target_date_lst, max_temp_f, min_temp_f, source, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, model_id, target_date_lst) DO UPDATE SET
                    max_temp_f=COALESCE(excluded.max_temp_f, historical_model_daily.max_temp_f),
                    min_temp_f=COALESCE(excluded.min_temp_f, historical_model_daily.min_temp_f),
                    fetched_at=excluded.fetched_at
                """,
                tuples,
            )
        return cur.rowcount

    def upsert_nws_dsm_reports(self, rows: list[dict[str, Any]]) -> int:
        """Idempotently store official NWS ASOS Daily Summary Messages (DSM) for exact intraday highs/lows."""
        if not rows:
            return 0
        now = utc_now_iso()
        tuples = [
            (
                str(r["station_icao"]).upper(),
                str(r["target_date_lst"]),
                str(r.get("as_of_lst_hhmm") or "2400"),
                _to_float(r.get("max_temp_f")),
                r.get("max_time_lst"),
                _to_float(r.get("min_temp_f")),
                r.get("min_time_lst"),
                now,
                r.get("raw_text"),
            )
            for r in rows
            if r.get("station_icao") and r.get("target_date_lst")
        ]
        if not tuples:
            return 0
        with self.conn:
            cur = self.conn.executemany(
                """
                INSERT INTO nws_dsm_reports (
                    station_icao, target_date_lst, as_of_lst_hhmm,
                    max_temp_f, max_time_lst, min_temp_f, min_time_lst,
                    fetched_at, raw_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, target_date_lst, as_of_lst_hhmm) DO UPDATE SET
                    max_temp_f=COALESCE(excluded.max_temp_f, nws_dsm_reports.max_temp_f),
                    max_time_lst=COALESCE(excluded.max_time_lst, nws_dsm_reports.max_time_lst),
                    min_temp_f=COALESCE(excluded.min_temp_f, nws_dsm_reports.min_temp_f),
                    min_time_lst=COALESCE(excluded.min_time_lst, nws_dsm_reports.min_time_lst),
                    fetched_at=excluded.fetched_at,
                    raw_text=COALESCE(excluded.raw_text, nws_dsm_reports.raw_text)
                """,
                tuples,
            )
        return cur.rowcount

    def get_latest_data_freshness(
        self, now: datetime | None = None
    ) -> dict[str, float | None]:
        """Return ages of latest ASOS observation (minutes) and Open-Meteo ensemble run (hours)."""
        ref = now or datetime.now(timezone.utc)

        def _parse_iso(val: Any) -> datetime | None:
            if not val:
                return None
            try:
                return datetime.fromisoformat(str(val).replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                return None

        obs_row = self.conn.execute(
            "SELECT MAX(obs_time_utc) FROM nws_observations"
        ).fetchone()
        ens_row = self.conn.execute(
            """
            SELECT MAX(COALESCE(availability_time_utc, fetched_at, init_time_utc))
            FROM open_meteo_runs
            WHERE model_id IN (
                'ecmwf_aifs025_ensemble',
                'ecmwf_ifs025_ensemble',
                'ncep_gefs025',
                'cmc_gem_geps'
            )
            """
        ).fetchone()
        mos_row = self.conn.execute(
            "SELECT MAX(COALESCE(available_at_utc, fetched_at)) FROM mos_forecasts"
        ).fetchone()

        obs_dt = _parse_iso(obs_row[0] if obs_row else None)
        ens_dt = _parse_iso(ens_row[0] if ens_row else None)
        mos_dt = _parse_iso(mos_row[0] if mos_row else None)
        return {
            "obs_age_minutes": (
                round(max(0.0, (ref - obs_dt).total_seconds() / 60.0), 1)
                if obs_dt is not None
                else None
            ),
            "forecast_age_hours": (
                round(max(0.0, (ref - ens_dt).total_seconds() / 3600.0), 2)
                if ens_dt is not None
                else None
            ),
            "mos_age_hours": (
                round(max(0.0, (ref - mos_dt).total_seconds() / 3600.0), 2)
                if mos_dt is not None
                else None
            ),
        }
