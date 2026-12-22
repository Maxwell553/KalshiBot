"""Idempotent SQLite storage layer for Stage 1 market, forecast, observation, and settlement data."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from kalshi_weather import realized_lots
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

CREATE TABLE IF NOT EXISTS market_receipts (
    snapshot_ts TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    batches_json TEXT,
    contract_count INTEGER
);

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

-- No migration from fetched_at. This must reflect a new observation poll.
CREATE TABLE IF NOT EXISTS nws_observation_receipts (
    station_icao TEXT NOT NULL,
    obs_time_utc TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    temp_f REAL,
    precip_last_hour_mm REAL,
    raw_text TEXT,
    PRIMARY KEY (station_icao, obs_time_utc)
) WITHOUT ROWID;

-- An update must not erase the payload an earlier decision actually saw.
-- Preserve its own matching poll evidence before updating the receipt table.
CREATE TABLE IF NOT EXISTS nws_observation_revisions (
    revision_id INTEGER PRIMARY KEY,
    station_icao TEXT NOT NULL,
    obs_time_utc TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    temp_f REAL,
    precip_last_hour_mm REAL,
    raw_text TEXT,
    recorded_at TEXT,
    superseded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_revision_station_time
    ON nws_observation_revisions(station_icao, obs_time_utc);

CREATE TRIGGER IF NOT EXISTS preserve_observation_revision
BEFORE UPDATE OF fetched_at, temp_f, precip_last_hour_mm, raw_text ON nws_observations
WHEN OLD.fetched_at IS NOT NEW.fetched_at OR
     (OLD.temp_f, OLD.precip_last_hour_mm, OLD.raw_text)
     IS NOT (NEW.temp_f, NEW.precip_last_hour_mm, NEW.raw_text)
BEGIN
    SELECT CASE WHEN unixepoch(NEW.fetched_at) < unixepoch(OLD.fetched_at)
        THEN RAISE(ABORT, 'Observation receipt moved backwards') END;
    INSERT INTO nws_observation_revisions (
        station_icao, obs_time_utc, fetched_at, temp_f, precip_last_hour_mm,
        raw_text, recorded_at, superseded_at
    ) VALUES (
        OLD.station_icao, OLD.obs_time_utc, OLD.fetched_at, OLD.temp_f, OLD.precip_last_hour_mm,
        OLD.raw_text, (SELECT recorded_at FROM nws_observation_receipts
            WHERE station_icao=OLD.station_icao AND obs_time_utc=OLD.obs_time_utc
              AND temp_f IS OLD.temp_f AND precip_last_hour_mm IS OLD.precip_last_hour_mm
              AND raw_text IS OLD.raw_text), NEW.fetched_at
    );
END;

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
    market_ticker TEXT NOT NULL,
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
    raw_json TEXT,
    trading_env TEXT NOT NULL DEFAULT 'demo',
    PRIMARY KEY (trading_env, market_ticker)
);

CREATE TABLE IF NOT EXISTS demo_account_snapshots (
    snapshot_ts TEXT NOT NULL,
    balance_dollars REAL,
    portfolio_value_dollars REAL,
    open_positions_count INTEGER,
    resting_orders_count INTEGER,
    estimated_open_exposure_dollars REAL,
    realized_daily_loss_dollars REAL,
    trading_env TEXT NOT NULL DEFAULT 'demo',
    PRIMARY KEY (trading_env, snapshot_ts)
);

CREATE TABLE IF NOT EXISTS shadow_account_snapshots (
    snapshot_ts TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'dry_run',
    trading_env TEXT NOT NULL DEFAULT 'demo',
    balance_dollars REAL,
    portfolio_value_dollars REAL,
    open_positions_count INTEGER,
    resting_orders_count INTEGER,
    estimated_open_exposure_dollars REAL,
    realized_daily_loss_dollars REAL,
    PRIMARY KEY (snapshot_ts, mode, trading_env)
);

CREATE TABLE IF NOT EXISTS order_intents (
    client_order_id TEXT PRIMARY KEY,
    trading_env TEXT NOT NULL DEFAULT 'demo',
    market_ticker TEXT NOT NULL,
    series_ticker TEXT,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    count REAL NOT NULL,
    post_only INTEGER NOT NULL DEFAULT 1,
    reduce_only INTEGER NOT NULL DEFAULT 0,
    intent_key TEXT NOT NULL,
    model_prob REAL,
    state TEXT NOT NULL,
    order_id TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_order_intents_env_state
    ON order_intents(trading_env, state);

-- The cooldown lookup runs for every evaluated market, including skips.
CREATE INDEX IF NOT EXISTS idx_recent_reduce_intents
    ON order_intents(trading_env, market_ticker, created_at DESC)
    WHERE reduce_only = 1 AND state != 'FAILED';

CREATE TABLE IF NOT EXISTS maker_loss_bounds (
    trading_env TEXT NOT NULL,
    fill_id TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    minutes INTEGER NOT NULL CHECK (minutes IN (1,5,30)),
    started TEXT NOT NULL,
    observed TEXT NOT NULL,
    bid REAL NOT NULL,
    ask REAL NOT NULL,
    PRIMARY KEY (trading_env,fill_id,minutes)
);

CREATE TABLE IF NOT EXISTS live_fill_markouts (
    fill_id TEXT PRIMARY KEY,
    trading_env TEXT NOT NULL DEFAULT 'demo',
    market_ticker TEXT NOT NULL,
    station_icao TEXT,
    segment TEXT NOT NULL,
    side TEXT NOT NULL,
    fill_price REAL NOT NULL,
    contracts REAL NOT NULL,
    model_prob REAL,
    fill_ts TEXT NOT NULL,
    markout_1m REAL,
    markout_5m REAL,
    markout_5m_started_at TEXT,
    markout_5m_observed_at TEXT,
    markout_30m REAL,
    settlement_pnl_pc REAL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_live_fill_markouts_env_seg
    ON live_fill_markouts(trading_env, segment);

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

-- The current row is still the collector's upsert target. Preserve its prior
-- value in the same transaction, including corrections from older clients.
CREATE TABLE IF NOT EXISTS mos_forecast_revisions (
    station_icao TEXT NOT NULL, model TEXT NOT NULL, runtime_utc TEXT NOT NULL,
    available_at_utc TEXT NOT NULL, ftime_utc TEXT NOT NULL,
    tmp_f REAL, txn_f REAL, xnd_f REAL, p06_pct REAL, p12_pct REAL,
    fetched_at TEXT NOT NULL, superseded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mos_revision_lookup
    ON mos_forecast_revisions(station_icao, model, runtime_utc, ftime_utc);

CREATE TRIGGER IF NOT EXISTS preserve_mos_forecast_revision
AFTER UPDATE ON mos_forecasts
WHEN OLD.fetched_at IS NOT NEW.fetched_at
BEGIN
    INSERT INTO mos_forecast_revisions (
        station_icao, model, runtime_utc, available_at_utc, ftime_utc,
        tmp_f, txn_f, xnd_f, p06_pct, p12_pct, fetched_at, superseded_at
    ) VALUES (
        OLD.station_icao, OLD.model, OLD.runtime_utc, OLD.available_at_utc, OLD.ftime_utc,
        OLD.tmp_f, OLD.txn_f, OLD.xnd_f, OLD.p06_pct, OLD.p12_pct, OLD.fetched_at, NEW.fetched_at
    );
END;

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

-- Save the actual row displaced by an update, including merged partial reports.
-- The trigger and the replacement commit or roll back in the same transaction.
CREATE TABLE IF NOT EXISTS nws_dsm_revisions (
    revision_id INTEGER PRIMARY KEY,
    station_icao TEXT NOT NULL,
    target_date_lst TEXT NOT NULL,
    as_of_lst_hhmm TEXT NOT NULL,
    max_temp_f REAL,
    max_time_lst TEXT,
    min_temp_f REAL,
    min_time_lst TEXT,
    fetched_at TEXT NOT NULL,
    raw_text TEXT,
    superseded_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS preserve_dsm_revision
BEFORE UPDATE OF max_temp_f, max_time_lst, min_temp_f, min_time_lst, raw_text ON nws_dsm_reports
WHEN (OLD.max_temp_f, OLD.max_time_lst, OLD.min_temp_f, OLD.min_time_lst, OLD.raw_text)
  IS NOT (NEW.max_temp_f, NEW.max_time_lst, NEW.min_temp_f, NEW.min_time_lst, NEW.raw_text)
BEGIN
    INSERT INTO nws_dsm_revisions (
        station_icao, target_date_lst, as_of_lst_hhmm, max_temp_f, max_time_lst,
        min_temp_f, min_time_lst, fetched_at, raw_text, superseded_at
    ) VALUES (
        OLD.station_icao, OLD.target_date_lst, OLD.as_of_lst_hhmm, OLD.max_temp_f, OLD.max_time_lst,
        OLD.min_temp_f, OLD.min_time_lst, OLD.fetched_at, OLD.raw_text, NEW.fetched_at
    );
END;
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def readonly_snapshot(path: Path) -> sqlite3.Connection:
    """Inspect an existing database without running schema creation or migrations."""
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("BEGIN")
    return conn


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class _QuantitySum:
    """Sum the decimal receipt quantities before converting once to SQLite REAL."""

    def __init__(self):
        self.total = Decimal(0)

    def step(self, quantity):
        self.total += Decimal(str(quantity))

    def finalize(self):
        return float(self.total)


class WeatherStorage:
    """SQLite storage manager with idempotent upserts for Stage 1 collection."""

    def __init__(self, db_path: Path | str, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        if read_only:
            self.conn = readonly_snapshot(self.db_path)
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.create_aggregate("quantity_sum", 1, _QuantitySum)
        self.conn.executescript(SCHEMA_SQL)
        self._ensure_migrations()
        self._guard_ledger_keys()
        self.conn.commit()

    def _guard_ledger_keys(self) -> None:
        """Protect globally keyed records and older single-key schemas.

        Connection-local guards also cover INSERT OR REPLACE and IGNORE. Do
        not rebuild tables underneath another process running an older client.
        """
        for table, key in (
            ("demo_settlements", "market_ticker"), ("demo_account_snapshots", "snapshot_ts"),
            ("demo_orders", "order_id"), ("demo_fills", "fill_id"),
            ("order_intents", "client_order_id"), ("live_fill_markouts", "fill_id"),
        ):
            pk = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})") if r["pk"]}
            if pk == {"trading_env", key}:
                continue
            self.conn.execute(f"""
                CREATE TEMP TRIGGER guard_{table}_environment BEFORE INSERT ON main.{table}
                WHEN EXISTS (SELECT 1 FROM {table} WHERE {key}=NEW.{key}
                             AND trading_env IS NOT NEW.trading_env)
                BEGIN
                    SELECT RAISE(ABORT, 'Cross-environment ledger key collision in {table}');
                END
            """)

    def _ensure_migrations(self) -> None:
        """Idempotently migrate existing SQLite schemas for Demo vs Production ledger isolation & exact fill reconciliation."""
        # A historical fill price cannot reconstruct an opening forecast.
        if "model_prob" not in {r["name"] for r in self.conn.execute("PRAGMA table_info(order_intents)")}:
            self.conn.execute("ALTER TABLE order_intents ADD COLUMN model_prob REAL")
        # Legacy marks have no receipt clock. Never infer it from updated_at.
        marks = {r["name"] for r in self.conn.execute("PRAGMA table_info(live_fill_markouts)")}
        for column in ("markout_5m_started_at", "markout_5m_observed_at"):
            if column not in marks:
                self.conn.execute(f"ALTER TABLE live_fill_markouts ADD COLUMN {column} TEXT")
        for tbl in ("demo_orders", "demo_fills", "demo_settlements", "demo_account_snapshots"):
            cols = {
                str(r["name"])
                for r in self.conn.execute(f"PRAGMA table_info({tbl})").fetchall()
            }
            if "trading_env" not in cols:
                self.conn.execute(
                    f"ALTER TABLE {tbl} ADD COLUMN trading_env TEXT NOT NULL DEFAULT 'demo'"
                )
        order_cols = {
            str(r["name"])
            for r in self.conn.execute("PRAGMA table_info(demo_orders)").fetchall()
        }
        if "avg_fill_price" not in order_cols:
            self.conn.execute("ALTER TABLE demo_orders ADD COLUMN avg_fill_price REAL")
        if "fee_dollars" not in order_cols:
            self.conn.execute(
                "ALTER TABLE demo_orders ADD COLUMN fee_dollars REAL NOT NULL DEFAULT 0.0"
            )
        snap_cols = {
            str(r["name"])
            for r in self.conn.execute("PRAGMA table_info(demo_account_snapshots)").fetchall()
        }
        if "intraday_drawdown_dollars" not in snap_cols:
            self.conn.execute(
                "ALTER TABLE demo_account_snapshots ADD COLUMN intraday_drawdown_dollars REAL NOT NULL DEFAULT 0.0"
            )
        if "high_water_equity_dollars" not in snap_cols:
            self.conn.execute(
                "ALTER TABLE demo_account_snapshots ADD COLUMN high_water_equity_dollars REAL"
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

    def insert_nws_observations(
        self, observations: list[dict[str, Any]], *, new_times_only: bool = False
    ) -> int:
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
                    dewpoint_c = excluded.dewpoint_c,
                    precip_last_hour_mm = excluded.precip_last_hour_mm,
                    precip_6h_mm = excluded.precip_6h_mm,
                    wind_speed_kmh = excluded.wind_speed_kmh,
                    raw_text = excluded.raw_text
                -- Repeat polls must not erase when these values became known.
                -- A correction, including a revised remark, gets its own later time.
                -- A bulk cache must never roll back a correction from a direct source.
                -- A whole-degree fallback yields to a precise aviation remark,
                -- or valid direct weather evidence. Replace the whole payload
                -- so retained rain cannot invalidate the new temperature receipt.
                WHERE (nws_observations.raw_text = 'NWS TG TEMP'
                    AND excluded.temp_f BETWEEN -55 AND 135
                    AND (excluded.raw_text LIKE 'METAR %' OR excluded.raw_text LIKE 'SPECI %'))
                OR (nws_observations.raw_text IN ('MADIS ASOS TEMP', 'NWS TG TEMP')
                    AND excluded.temp_f BETWEEN -55 AND 135
                    AND (excluded.raw_text LIKE '%RMK%' OR (? = 0 AND (
                        excluded.temp_f IS NOT nws_observations.temp_f
                        OR excluded.precip_last_hour_mm IS NOT NULL
                        OR (length(trim(excluded.raw_text)) > 0
                            AND excluded.raw_text IS NOT nws_observations.raw_text)))))
                OR (? = 0 AND (
                    (excluded.raw_text LIKE '%RMK%' AND (
                        excluded.raw_text IS NOT nws_observations.raw_text OR
                        (excluded.temp_c IS NOT NULL AND excluded.temp_c IS NOT nws_observations.temp_c) OR
                        (excluded.temp_f IS NOT NULL AND excluded.temp_f IS NOT nws_observations.temp_f)
                    )) OR (
                        -- A five-minute report may gain a temperature after initial
                        -- publication without gaining a METAR remark. Only complete
                        -- the matching report, at the time of the new receipt.
                        nws_observations.temp_f IS NULL AND excluded.temp_f IS NOT NULL
                        AND excluded.raw_text IS nws_observations.raw_text
                        AND excluded.precip_last_hour_mm IS nws_observations.precip_last_hour_mm
                    )
                ))
                """,
                (row + (int(new_times_only),) * 2 for row in rows),
            )
            # A matching new poll can corroborate a legacy value only from now on.
            # Do not certify a retained field absent from the incoming payload.
            self.conn.executemany(
                """
                INSERT INTO nws_observation_receipts
                    (station_icao, obs_time_utc, recorded_at, temp_f, precip_last_hour_mm, raw_text)
                SELECT station_icao, obs_time_utc, ?, temp_f, precip_last_hour_mm, raw_text
                FROM nws_observations
                WHERE station_icao=? AND obs_time_utc=? AND temp_f IS ?
                    AND precip_last_hour_mm IS ? AND raw_text IS ?
                ON CONFLICT(station_icao, obs_time_utc) DO UPDATE SET
                    recorded_at=excluded.recorded_at, temp_f=excluded.temp_f,
                    precip_last_hour_mm=excluded.precip_last_hour_mm, raw_text=excluded.raw_text
                WHERE excluded.temp_f IS NOT nws_observation_receipts.temp_f
                   OR excluded.precip_last_hour_mm IS NOT nws_observation_receipts.precip_last_hour_mm
                   OR excluded.raw_text IS NOT nws_observation_receipts.raw_text
                """,
                [(now, r[0], r[1], r[4], r[6], r[9]) for r in rows],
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

    @staticmethod
    def _is_nonempty_hourly_payload(payload: Any) -> bool:
        if not isinstance(payload, dict) or not payload:
            return False
        for val in payload.values():
            if isinstance(val, (list, tuple, dict, str)):
                if len(val) > 0:
                    return True
            elif val is not None:
                return True
        return False

    @staticmethod
    def _hourly_payloads_equal(existing_json: str | None, new_payload: Any, new_json: str) -> bool:
        if existing_json == new_json:
            return True
        if not existing_json:
            return False
        try:
            return json.loads(existing_json) == new_payload
        except Exception:
            return False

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
        new_hourly_json = json.dumps(hourly_payload, separators=(",", ":"), sort_keys=True)
        new_has_hourly = self._is_nonempty_hourly_payload(hourly_payload)
        run_key = (station_icao, model_id, init_time_utc)

        def _upsert_daily_members() -> set[tuple[str, str, str]]:
            changed_runs: set[tuple[str, str, str]] = set()
            for s in daily_summaries:
                m_cur = self.conn.execute(
                    """
                    INSERT INTO open_meteo_daily_members (
                        station_icao, model_id, init_time_utc, target_date_lst,
                        member_index, max_temp_f, min_temp_f, precip_in, hours_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(station_icao, model_id, init_time_utc, target_date_lst, member_index)
                    DO UPDATE SET
                        max_temp_f = COALESCE(excluded.max_temp_f, open_meteo_daily_members.max_temp_f),
                        min_temp_f = COALESCE(excluded.min_temp_f, open_meteo_daily_members.min_temp_f),
                        precip_in = COALESCE(excluded.precip_in, open_meteo_daily_members.precip_in),
                        hours_count = COALESCE(excluded.hours_count, open_meteo_daily_members.hours_count)
                    WHERE (
                        COALESCE(excluded.max_temp_f, open_meteo_daily_members.max_temp_f),
                        COALESCE(excluded.min_temp_f, open_meteo_daily_members.min_temp_f),
                        COALESCE(excluded.precip_in, open_meteo_daily_members.precip_in),
                        COALESCE(excluded.hours_count, open_meteo_daily_members.hours_count)
                    ) IS NOT (
                        open_meteo_daily_members.max_temp_f,
                        open_meteo_daily_members.min_temp_f,
                        open_meteo_daily_members.precip_in,
                        open_meteo_daily_members.hours_count
                    )
                    """,
                    (
                        s.station_icao,
                        s.model_id,
                        s.init_time_utc,
                        s.target_date_lst,
                        s.member_index,
                        _to_float(s.max_temp_f),
                        _to_float(s.min_temp_f),
                        _to_float(s.precip_in),
                        s.hours_count,
                    ),
                )
                if m_cur.rowcount > 0:
                    changed_runs.add((s.station_icao, s.model_id, s.init_time_utc))
            return changed_runs

        with self.conn:
            existing = self.conn.execute(
                """
                SELECT availability_time_utc, fetched_at, hourly_json
                FROM open_meteo_runs
                WHERE station_icao = ? AND model_id = ? AND init_time_utc = ?
                """,
                run_key,
            ).fetchone()

            if existing is None:
                cur = self.conn.execute(
                    """
                    INSERT INTO open_meteo_runs (
                        station_icao, model_id, init_time_utc, availability_time_utc,
                        fetched_at, latitude, longitude, elevation_m, member_count,
                        forecast_days, hourly_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        new_hourly_json,
                    ),
                )
                changed_runs = _upsert_daily_members() if daily_summaries else set()
                # If summaries touched any OTHER pre-existing run key, advance its fetched_at too
                for other_key in changed_runs:
                    if other_key != run_key:
                        self.conn.execute(
                            """
                            UPDATE open_meteo_runs
                            SET fetched_at = CASE WHEN fetched_at > ? THEN fetched_at ELSE ? END
                            WHERE station_icao = ? AND model_id = ? AND init_time_utc = ?
                            """,
                            (now, now, other_key[0], other_key[1], other_key[2]),
                        )
                return cur.rowcount

            # Existing run: preserve original fetched_at on identical repolls, but conservatively
            # advance fetched_at whenever hourly_json, availability_time_utc, or any daily member
            # is newly added or revised so late content cannot be seen as-of earlier.
            existing_hourly_raw = existing["hourly_json"]
            try:
                existing_parsed = json.loads(existing_hourly_raw) if existing_hourly_raw else None
            except Exception:
                existing_parsed = existing_hourly_raw
            existing_has_hourly = (
                self._is_nonempty_hourly_payload(existing_parsed)
                if isinstance(existing_parsed, dict)
                else bool(existing_hourly_raw and existing_hourly_raw not in ("null", "{}"))
            )

            hourly_changed = False
            effective_hourly_json = existing_hourly_raw
            if new_has_hourly and (
                not existing_has_hourly
                or not self._hourly_payloads_equal(existing_hourly_raw, hourly_payload, new_hourly_json)
            ):
                hourly_changed = True
                effective_hourly_json = new_hourly_json

            new_avail = (
                availability_time_utc
                if (availability_time_utc is not None and str(availability_time_utc).strip() != "")
                else None
            )
            effective_avail = new_avail if new_avail is not None else existing["availability_time_utc"]
            avail_changed = effective_avail != existing["availability_time_utc"]

            changed_runs = _upsert_daily_members() if daily_summaries else set()
            members_changed = run_key in changed_runs

            for other_key in changed_runs:
                if other_key != run_key:
                    self.conn.execute(
                        """
                        UPDATE open_meteo_runs
                        SET fetched_at = CASE WHEN fetched_at > ? THEN fetched_at ELSE ? END
                        WHERE station_icao = ? AND model_id = ? AND init_time_utc = ?
                        """,
                        (now, now, other_key[0], other_key[1], other_key[2]),
                    )

            if hourly_changed or avail_changed or members_changed:
                existing_fetched = str(existing["fetched_at"] or "")
                eff_fetched = existing_fetched if existing_fetched > now else now
                cur = self.conn.execute(
                    """
                    UPDATE open_meteo_runs SET
                        availability_time_utc = ?,
                        fetched_at = ?,
                        member_count = COALESCE(?, member_count),
                        forecast_days = COALESCE(?, forecast_days),
                        hourly_json = ?
                    WHERE station_icao = ? AND model_id = ? AND init_time_utc = ?
                    """,
                    (
                        effective_avail,
                        eff_fetched,
                        member_count,
                        forecast_days,
                        effective_hourly_json,
                        station_icao,
                        model_id,
                        init_time_utc,
                    ),
                )
                return cur.rowcount

            return 0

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
                WHERE (COALESCE(NULLIF(excluded.result, ''), settlements.result),
                       COALESCE(NULLIF(excluded.expiration_value, ''), settlements.expiration_value),
                       COALESCE(excluded.settlement_value_dollars, settlements.settlement_value_dollars),
                       COALESCE(excluded.settlement_ts, settlements.settlement_ts))
                   IS NOT (settlements.result, settlements.expiration_value,
                           settlements.settlement_value_dollars, settlements.settlement_ts)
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
                    created_at, updated_at, canceled_reason, trading_env,
                    avg_fill_price, fee_dollars
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    fill_count=excluded.fill_count,
                    remaining_count=excluded.remaining_count,
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    canceled_reason=COALESCE(excluded.canceled_reason, demo_orders.canceled_reason),
                    trading_env=excluded.trading_env,
                    avg_fill_price=COALESCE(excluded.avg_fill_price, demo_orders.avg_fill_price),
                    fee_dollars=CASE
                        WHEN excluded.fee_dollars > 0 THEN excluded.fee_dollars
                        ELSE demo_orders.fee_dollars
                    END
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
                    _to_float(order.get("avg_fill_price")),
                    float(_to_float(order.get("fee_dollars")) or 0.0),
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
                ON CONFLICT DO UPDATE SET
                    event_ticker=excluded.event_ticker,
                    market_result=excluded.market_result,
                    yes_count=excluded.yes_count,
                    no_count=excluded.no_count,
                    yes_total_cost_dollars=excluded.yes_total_cost_dollars,
                    no_total_cost_dollars=excluded.no_total_cost_dollars,
                    revenue_dollars=excluded.revenue_dollars,
                    fee_cost_dollars=excluded.fee_cost_dollars,
                    net_pnl_dollars=excluded.net_pnl_dollars,
                    settled_time=excluded.settled_time,
                    raw_json=excluded.raw_json
                WHERE demo_settlements.trading_env=excluded.trading_env
                """,
                rows,
            )
        return cur.rowcount

    def insert_demo_account_snapshot(self, snap: dict[str, Any], *, trading_env: str = "demo") -> None:
        env = str(snap.get("trading_env") or trading_env or "demo").strip().lower()
        bal = _to_float(snap.get("balance_dollars"))
        pv = _to_float(snap.get("portfolio_value_dollars"))
        hw = _to_float(snap.get("high_water_equity_dollars"))
        if hw is None and bal is not None:
            hw = round(bal + (pv or 0.0), 4)
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO demo_account_snapshots (
                    snapshot_ts, balance_dollars, portfolio_value_dollars,
                    open_positions_count, resting_orders_count,
                    estimated_open_exposure_dollars, realized_daily_loss_dollars,
                    trading_env, intraday_drawdown_dollars, high_water_equity_dollars
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.get("snapshot_ts") or utc_now_iso(),
                    bal,
                    pv,
                    snap.get("open_positions_count"),
                    snap.get("resting_orders_count"),
                    snap.get("estimated_open_exposure_dollars"),
                    snap.get("realized_daily_loss_dollars"),
                    env,
                    float(_to_float(snap.get("intraday_drawdown_dollars")) or 0.0),
                    hw,
                ),
            )

    def insert_shadow_account_snapshot(
        self,
        snap: dict[str, Any],
        *,
        mode: str = "dry_run",
        trading_env: str = "demo",
    ) -> None:
        """Persist dry-run / lockbox shadow equity snapshots strictly isolated from live account tables."""
        env = str(snap.get("trading_env") or trading_env or "demo").strip().lower()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO shadow_account_snapshots (
                    snapshot_ts, mode, trading_env, balance_dollars, portfolio_value_dollars,
                    open_positions_count, resting_orders_count,
                    estimated_open_exposure_dollars, realized_daily_loss_dollars
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.get("snapshot_ts") or utc_now_iso(),
                    str(mode or "dry_run"),
                    env,
                    _to_float(snap.get("balance_dollars")),
                    _to_float(snap.get("portfolio_value_dollars")),
                    snap.get("open_positions_count"),
                    snap.get("resting_orders_count"),
                    snap.get("estimated_open_exposure_dollars"),
                    snap.get("realized_daily_loss_dollars"),
                ),
            )

    # ------------------------------------------------------------------
    # Crash-Safe Order Intents (Deterministic client_order_id Idempotency)
    # ------------------------------------------------------------------
    @staticmethod
    def make_deterministic_client_order_id(
        *,
        trading_env: str,
        market_ticker: str,
        side: str,
        price: float,
        contracts: int,
        cycle_bucket: str,
        reduce_only: bool = False,
        level_index: int = 1,
    ) -> str:
        """Generate a deterministic, Kalshi-safe client_order_id (<= 36 chars) for an order intent."""
        raw = (
            f"{trading_env.strip().lower()}|{market_ticker.strip().upper()}|"
            f"{side.strip().lower()}|{price:.4f}|{int(contracts)}|"
            f"{'R' if reduce_only else 'O'}|L{int(level_index)}|{cycle_bucket}"
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"kwb-{digest}"

    def create_order_intent(
        self,
        *,
        client_order_id: str,
        trading_env: str,
        market_ticker: str,
        series_ticker: str | None,
        side: str,
        price: float,
        count: float,
        post_only: bool,
        reduce_only: bool,
        intent_key: str,
        model_prob: float | None = None,
        mirror_inputs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Persist a PENDING order intent before calling POST /portfolio/events/orders.

        Returns `(intent_row, created_new)`. Only the creator may submit. A subsequent
        attempt needs a fresh decision and ID, even after a definitive rejection.
        Check unresolved exposure in the same write as the reservation.
        """
        if model_prob is not None and (type(model_prob) not in (int, float) or not 0 <= model_prob <= 1):
            raise ValueError("Invalid model probability")
        now = datetime.now(timezone.utc).isoformat() if mirror_inputs is not None else utc_now_iso()
        env = str(trading_env or "demo").strip().lower()
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO order_intents (
                    client_order_id, trading_env, market_ticker, series_ticker,
                    side, price, count, post_only, reduce_only, intent_key,
                    model_prob, state, created_at, updated_at
                ) SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?
                  WHERE ? OR NOT EXISTS (
                      SELECT 1 FROM order_intents WHERE trading_env=?
                      AND (state='PENDING' OR (state='SUBMITTED' AND post_only=0))
                  )
                """,
                (
                    client_order_id,
                    env,
                    market_ticker,
                    series_ticker,
                    side,
                    float(price),
                    float(count),
                    1 if post_only else 0,
                    1 if reduce_only else 0,
                    intent_key,
                    model_prob,
                    now,
                    now,
                    int(bool(reduce_only)),
                    env,
                ),
            )
            created = cur.rowcount > 0
            row = self.conn.execute(
                "SELECT * FROM order_intents WHERE client_order_id = ?",
                (client_order_id,),
            ).fetchone()
            if created and mirror_inputs is not None:
                from . import mirror_evidence
                mirror_evidence.store(self.conn, mirror_inputs, row)
        if row is None:
            raise RuntimeError("Unresolved order intent. Reconcile before opening more exposure.")
        return dict(row), created

    def commit_order_receipt(self, order: dict[str, Any], *, trading_env: str) -> None:
        """Insert a new order and finish its matching pending intent in one transaction.

        A reused exchange ID must never update a different order, even across
        environments. A late acknowledgement cannot revive a reconciled intent.
        """
        from kalshi_weather.order_receipts import UncertainOrder

        args = dict(order, trading_env=trading_env, updated_at=utc_now_iso())
        with self.conn:
            inserted = self.conn.execute(
                """
                INSERT INTO demo_orders (
                    order_id, client_order_id, trading_env, market_ticker, series_ticker, side,
                    price, count, post_only, fill_count, remaining_count, status, created_at, updated_at
                )
                SELECT :order_id, client_order_id, trading_env, market_ticker, series_ticker, side,
                       price, count, post_only, :fill_count, :remaining_count, :status, :created_at, :updated_at
                FROM order_intents
                WHERE client_order_id=:client_order_id AND trading_env=:trading_env
                  AND market_ticker=:market_ticker AND series_ticker IS :series_ticker
                  AND side=:side AND price=:price AND count=:count AND post_only=:post_only
                  AND state='PENDING' AND order_id IS NULL
                  AND NOT EXISTS (SELECT 1 FROM order_intents WHERE order_id=:order_id)
                  AND NOT EXISTS (SELECT 1 FROM demo_orders WHERE order_id=:order_id)
                  AND NOT EXISTS (SELECT 1 FROM demo_orders WHERE client_order_id=:client_order_id)
                ON CONFLICT(order_id) DO NOTHING
                """, args,
            )
            if inserted.rowcount != 1:
                raise UncertainOrder("Conflicting order identity or intent. Reconcile before retrying.")
            updated = self.conn.execute(
                """
                UPDATE order_intents SET state='SUBMITTED', order_id=:order_id, updated_at=:updated_at
                WHERE client_order_id=:client_order_id AND trading_env=:trading_env
                  AND state='PENDING' AND order_id IS NULL
                """, args,
            )
            if updated.rowcount != 1:
                raise UncertainOrder("Intent changed during acknowledgement")

    def mark_order_intent_submitted(self, client_order_id: str, order_id: str | None) -> None:
        if not isinstance(order_id, str) or not order_id.strip():
            raise RuntimeError("Order acknowledgement missing ID. Intent left pending.")
        with self.conn:
            self.conn.execute(
                """
                UPDATE order_intents
                SET state = 'SUBMITTED', order_id = COALESCE(?, order_id), updated_at = ?
                WHERE client_order_id = ?
                """,
                (order_id, utc_now_iso(), client_order_id),
            )

    def mark_order_intent_reconciled(
        self, client_order_id: str, order_id: str | None, *, state: str = "RECONCILED"
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE order_intents
                SET state = ?, order_id = COALESCE(?, order_id), updated_at = ?
                WHERE client_order_id = ?
                """,
                (state, order_id, utc_now_iso(), client_order_id),
            )

    def mark_order_intent_failed(self, client_order_id: str, error_message: str) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE order_intents
                SET state = 'FAILED', error_message = ?, updated_at = ?
                WHERE client_order_id = ?
                """,
                (error_message[:500], utc_now_iso(), client_order_id),
            )

    def get_pending_order_intents(self, *, trading_env: str = "demo") -> list[dict[str, Any]]:
        env = str(trading_env or "demo").strip().lower()
        rows = self.conn.execute(
            """
            SELECT * FROM order_intents
            WHERE trading_env = ? AND state = 'PENDING'
            ORDER BY created_at ASC
            """,
            (env,),
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_live_fill_markout(
        self,
        rec: dict[str, Any],
        *,
        trading_env: str = "demo",
    ) -> None:
        env = str(rec.get("trading_env") or trading_env or "demo").strip().lower()
        with self.conn:
            self._write_fill_markout(rec, env)

    def sync_fill_markouts(self, records, *, trading_env: str) -> None:
        """Merge a poll atomically, retaining the first recorded price and its own clock.

        Read the stored measurements once per poll so another writer's earlier
        receipt also wins in memory. A failed commit must leave this retryable.
        """
        env = trading_env.strip().lower()
        fields = ("markout_1m", "markout_5m", "markout_30m", "settlement_pnl_pc")
        clocks = ("markout_5m_started_at", "markout_5m_observed_at")
        restore = []
        with self.conn:
            if not self.conn.in_transaction:
                self.conn.execute("BEGIN")
            # Private fill wakeups normally add just one receipt. Use the
            # fill_id index instead of loading the full account on each event.
            sql = "SELECT * FROM live_fill_markouts WHERE trading_env=?"
            params = [env]
            if isinstance(records, (list, tuple)) and 0 < len(records) <= 100:
                sql += " AND fill_id IN (" + ",".join("?" for _ in records) + ")"
                params.extend(record.fill_id for record in records)
            saved = {r["fill_id"]: r for r in self.conn.execute(sql, params)}
            for record in records:
                if not record.fill_id:
                    continue
                values = vars(record)
                row = saved.get(record.fill_id)
                if row is not None:
                    if (any(row[k] != values[k] for k in
                            ("market_ticker", "segment", "side", "fill_price", "contracts"))
                            or datetime.fromisoformat(row["fill_ts"]) != record.execution_time()):
                        raise ValueError("Stored markout differs from execution")
                    if (row["settlement_pnl_pc"] is not None and record.settlement_pnl_pc is not None
                            and row["settlement_pnl_pc"] != record.settlement_pnl_pc):
                        raise ValueError("Conflicting settlement requires reconciliation")
                    for k in fields:
                        if row[k] is not None and row[k] != values[k]:
                            restore.append((record, k, row[k]))
                    if row["markout_5m"] is not None:
                        restore.extend((record, k, row[k]) for k in clocks if row[k] != values[k])
                    if not any(row[k] is None and values[k] is not None for k in fields):
                        continue
                self._write_fill_markout(values, env)
        for record, field, value in restore:
            setattr(record, field, value)

    def _write_fill_markout(self, rec: dict[str, Any], env: str) -> None:
        self.conn.execute(
            """
            INSERT INTO live_fill_markouts (
                fill_id, trading_env, market_ticker, station_icao, segment, side,
                fill_price, contracts, model_prob, fill_ts,
                markout_1m, markout_5m, markout_5m_started_at, markout_5m_observed_at,
                markout_30m, settlement_pnl_pc, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fill_id) DO UPDATE SET
                markout_1m=COALESCE(live_fill_markouts.markout_1m, excluded.markout_1m),
                markout_5m=COALESCE(live_fill_markouts.markout_5m, excluded.markout_5m),
                markout_5m_started_at=CASE WHEN live_fill_markouts.markout_5m IS NULL
                    THEN excluded.markout_5m_started_at ELSE live_fill_markouts.markout_5m_started_at END,
                markout_5m_observed_at=CASE WHEN live_fill_markouts.markout_5m IS NULL
                    THEN excluded.markout_5m_observed_at ELSE live_fill_markouts.markout_5m_observed_at END,
                markout_30m=COALESCE(live_fill_markouts.markout_30m, excluded.markout_30m),
                settlement_pnl_pc=COALESCE(excluded.settlement_pnl_pc, live_fill_markouts.settlement_pnl_pc),
                updated_at=excluded.updated_at
            """,
            (
                str(rec["fill_id"]),
                env,
                str(rec["market_ticker"]),
                rec.get("station_icao"),
                str(rec["segment"]),
                str(rec["side"]),
                float(rec["fill_price"]),
                float(rec["contracts"]),
                _to_float(rec.get("model_prob")),
                str(rec.get("fill_ts") or utc_now_iso()),
                _to_float(rec.get("markout_1m")),
                _to_float(rec.get("markout_5m")),
                rec.get("markout_5m_started_at"),
                rec.get("markout_5m_observed_at"),
                _to_float(rec.get("markout_30m")),
                _to_float(rec.get("settlement_pnl_pc")),
                utc_now_iso(),
            ),
        )

    def fill_forecasts(self, *, trading_env: str) -> dict[str, float]:
        """Bind a fill only to the matching, pre-dispatch opening intent."""
        from .order_changes import effective
        amendments = effective(self.conn, trading_env)
        if "model_prob" not in {r["name"] for r in self.conn.execute("PRAGMA table_info(order_intents)")}:
            return {}  # Unmigrated read-only archive.
        rows = self.conn.execute("""
            SELECT f.fill_id, f.order_id, f.created_time, i.created_at, i.model_prob, i.side, f.raw_json,
                   f.side AS legacy_side, f.action
            FROM demo_fills f
            JOIN demo_orders o USING (trading_env,order_id,market_ticker)
            JOIN order_intents i USING (trading_env,order_id,client_order_id,market_ticker)
            WHERE f.trading_env=? AND i.state IN ('SUBMITTED','RECONCILED')
              AND i.model_prob IS NOT NULL AND i.reduce_only=0
              AND o.side=i.side AND o.post_only=i.post_only AND o.count=i.count
              AND o.price=i.price
        """, (trading_env,))
        result = {}
        for row in rows:
            if row["order_id"] in amendments:
                # The forecast on the original creation is not a new price decision.
                continue
            side = realized_lots.direction(dict(raw_json=row["raw_json"],side=row["legacy_side"],
                                                action=row["action"]))
            if (side != row["side"] or not 0 <= row["model_prob"] <= 1
                    or realized_lots.utc(row["created_at"]) > realized_lots.utc(row["created_time"])
                    or row["fill_id"] in result):
                raise ValueError("Unverified fill forecast")
            result[row["fill_id"]] = row["model_prob"]
        return result

    def load_live_fill_markouts(
        self,
        *,
        trading_env: str = "demo",
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        env = str(trading_env or "demo").strip().lower()
        rows = self.conn.execute(
            """
            SELECT recent.*, f.fee_dollars
            FROM (
                SELECT * FROM live_fill_markouts
                WHERE trading_env = ?
                ORDER BY julianday(fill_ts) DESC, fill_id DESC
                LIMIT ?
            ) AS recent
            LEFT JOIN demo_fills f
              ON f.trading_env=recent.trading_env AND f.fill_id=recent.fill_id
             AND f.market_ticker=recent.market_ticker AND f.count=recent.contracts
             AND f.yes_price=recent.fill_price
            ORDER BY julianday(recent.fill_ts), recent.fill_id
            """,
            (env, int(limit)),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Exact Fill-Level Order Reconciliation
    # ------------------------------------------------------------------
    def reconcile_orders_from_fills(
        self,
        *,
        trading_env: str = "demo",
        live_resting_orders: list[dict[str, Any]] | None = None,
        verified_expiry_counts: dict[str, float] | None = None,
    ) -> int:
        """Reconcile exact `fill_count`, weighted `avg_fill_price`, and `fee_dollars` on `demo_orders` from `demo_fills`.

        Fixes the bug where resting maker orders that execute off the book show `fill_count = 0.0`.
        Returns the number of local order rows updated.
        """
        env = str(trading_env or "demo").strip().lower()
        live_by_id: dict[str, dict[str, Any]] = {
            str(o.get("order_id") or ""): o
            for o in (live_resting_orders or [])
            if o.get("order_id")
        }

        # Aggregate exact fills from demo_fills grouped by order_id
        fill_agg_rows = self.conn.execute(
            """
            SELECT
                order_id,
                quantity_sum(COALESCE(count, 0.0)) AS total_fill_count,
                SUM(COALESCE(count, 0.0) * COALESCE(yes_price, 1.0 - no_price, 0.0)) AS weighted_yes_sum,
                SUM(COALESCE(fee_dollars, 0.0)) AS total_fees
            FROM demo_fills
            WHERE trading_env = ? AND order_id IS NOT NULL AND order_id != ''
            GROUP BY order_id
            """,
            (env,),
        ).fetchall()
        fills_by_oid: dict[str, tuple[float, float | None, float]] = {}
        for r in fill_agg_rows:
            oid = str(r["order_id"])
            tot_cnt = float(r["total_fill_count"] or 0.0)
            avg_px = (
                round(float(r["weighted_yes_sum"]) / tot_cnt, 5)
                if tot_cnt > 1e-9 and r["weighted_yes_sum"] is not None
                else None
            )
            tot_fee = round(float(r["total_fees"] or 0.0), 5)
            fills_by_oid[oid] = (tot_cnt, avg_px, tot_fee)

        local_rows = self.conn.execute(
            """
            SELECT order_id, count, fill_count, remaining_count, status, avg_fill_price, fee_dollars
            FROM demo_orders
            WHERE trading_env = ?
              AND (status = 'resting' OR order_id IN (
                  SELECT DISTINCT order_id FROM demo_fills
                  WHERE trading_env = ? AND order_id IS NOT NULL AND order_id != ''
              ))
            """,
            (env, env),
        ).fetchall()

        now_sync = utc_now_iso()
        updated = 0
        with self.conn:
            for r in local_rows:
                oid = str(r["order_id"])
                orig_cnt = float(r["count"] or 0.0)
                cur_status = str(r["status"] or "")
                f_cnt, f_avg_px, f_fee = fills_by_oid.get(oid, (float(r["fill_count"] or 0.0), r["avg_fill_price"], float(r["fee_dollars"] or 0.0)))

                if oid in live_by_id:
                    live_o = live_by_id[oid]
                    live_rem = _to_float(live_o.get("remaining_count_fp") or live_o.get("remaining_count"))
                    live_fill = _to_float(live_o.get("fill_count_fp") or live_o.get("fill_count"))
                    eff_fill = max(f_cnt, live_fill or 0.0)
                    eff_rem = live_rem if live_rem is not None else max(0.0, orig_cnt - eff_fill)
                    new_status = "resting"
                elif cur_status == "resting":
                    eff_fill = f_cnt
                    eff_rem = 0.0
                    new_status = "executed" if orig_cnt > 0 and eff_fill >= orig_cnt - 1e-9 else "canceled"
                else:
                    # Already executed/canceled, but backfill exact fill_count/avg_fill_price/fee_dollars if fills arrived
                    eff_fill = max(f_cnt, float(r["fill_count"] or 0.0))
                    eff_rem = 0.0 if cur_status in ("executed", "canceled") else float(r["remaining_count"] or 0.0)
                    new_status = "executed" if (cur_status == "canceled" and orig_cnt > 0
                                                and eff_fill >= orig_cnt - 1e-9) else cur_status

                changed = (
                    new_status != cur_status
                    or abs(eff_fill - float(r["fill_count"] or 0.0)) > 1e-6
                    or abs(eff_rem - float(r["remaining_count"] or 0.0)) > 1e-6
                    or abs(f_fee - float(r["fee_dollars"] or 0.0)) > 1e-6
                    or (f_avg_px is not None and (r["avg_fill_price"] is None
                        or abs(f_avg_px - float(r["avg_fill_price"])) > 1e-6))
                )
                if changed:
                    reason = None
                    if (env == "production" and cur_status == "resting" and new_status == "canceled"
                            and verified_expiry_counts and oid in verified_expiry_counts
                            and abs(verified_expiry_counts[oid] - eff_fill) <= 1e-9
                            and (eff_fill == 0 or oid in fills_by_oid)):
                        reason = "Exchange terminal update within 1 ms of expiry"
                    self.conn.execute(
                        """
                        UPDATE demo_orders
                        SET status = ?,
                            fill_count = ?,
                            remaining_count = ?,
                            avg_fill_price = COALESCE(?, avg_fill_price),
                            fee_dollars = ?,
                            updated_at = ?,
                            canceled_reason = COALESCE(canceled_reason, ?)
                        WHERE order_id = ? AND trading_env = ?
                        """,
                        (new_status, eff_fill, eff_rem, f_avg_px, f_fee, now_sync, reason, oid, env),
                    )
                    updated += 1
        return updated

    def count_demo_orders_last_hour(self, *, trading_env: str = "demo") -> int:
        from .order_changes import exists
        env = str(trading_env or "demo").strip().lower()
        row = self.conn.execute(
            """
            SELECT COUNT(*) FROM demo_orders
            WHERE trading_env = ?
              AND (julianday(created_at) IS NULL OR julianday(created_at) >= julianday('now','-1 hour'))
            """,
            (env,),
        ).fetchone()
        changes = self.conn.execute("""SELECT COUNT(*) FROM order_price_changes
            WHERE trading_env=? AND ts_ms >= unixepoch('now','-1 hour')*1000""",
            (env,)).fetchone()[0] if exists(self.conn) else 0
        return int(row[0])+changes

    def realized_fill_pnl_today_dollars(
        self,
        *,
        trading_env: str = "demo",
        today_utc: str | None = None,
        exclude_tickers: set[str] | None = None,
    ) -> float:
        """Compute FIFO realized fill-to-fill PnL (signed: negative = loss) for intraday exits closed today.

        Normalizes Kalshi fills into signed YES contract lots (`+qty` long YES at `yes_price`,
        `-qty` short YES / long NO at `yes_price`), matching closing fills against prior open lots
        FIFO and attributing realized PnL + fees to the closing fill's UTC calendar date.
        """
        env = str(trading_env or "demo").strip().lower()
        day = today_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return float(round(realized_lots.closed_today(self.conn, env, day, exclude_tickers or set()), 4))

    def intraday_equity_drawdown_today_dollars(
        self,
        *,
        current_equity_dollars: float | None = None,
        trading_env: str = "demo",
        today_utc: str | None = None,
    ) -> dict[str, float]:
        """Compute today's live high-water equity (cash + MTM portfolio value) and drawdown."""
        env = str(trading_env or "demo").strip().lower()
        day = today_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rows = self.conn.execute(
            """
            SELECT balance_dollars, portfolio_value_dollars, high_water_equity_dollars
            FROM demo_account_snapshots
            WHERE trading_env = ?
              AND substr(snapshot_ts, 1, 10) = ?
            ORDER BY snapshot_ts ASC
            """,
            (env, day),
        ).fetchall()

        equities: list[float] = []
        hw_vals: list[float] = []
        for r in rows:
            bal = _to_float(r["balance_dollars"])
            pv = _to_float(r["portfolio_value_dollars"]) or 0.0
            if bal is not None:
                eq = bal + pv
                equities.append(eq)
                hw_vals.append(eq)
            hw_c = _to_float(r["high_water_equity_dollars"])
            if hw_c is not None:
                hw_vals.append(hw_c)

        if current_equity_dollars is not None:
            cur_eq = float(current_equity_dollars)
            hw_vals.append(cur_eq)
        elif equities:
            cur_eq = equities[-1]
        else:
            return {
                "high_water_equity_dollars": 0.0,
                "current_equity_dollars": 0.0,
                "intraday_mtm_drawdown_dollars": 0.0,
            }

        high_water = max(hw_vals) if hw_vals else cur_eq
        dd = max(0.0, high_water - cur_eq)
        return {
            "high_water_equity_dollars": round(high_water, 4),
            "current_equity_dollars": round(cur_eq, 4),
            "intraday_mtm_drawdown_dollars": round(dd, 4),
        }

    def effective_daily_loss_today_dollars(
        self,
        *,
        current_equity_dollars: float | None = None,
        trading_env: str = "demo",
        today_utc: str | None = None,
    ) -> dict[str, float]:
        """Compute true daily loss = max(settled + intraday fill-to-fill realized loss, intraday MTM drawdown)."""
        env = str(trading_env or "demo").strip().lower()
        day = today_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        settled_pnl, fill_pnl, prior = realized_lots.daily(self.conn, env, day)
        settled_loss = max(0.0, -float(settled_pnl))
        fill_loss = max(0.0, -float(fill_pnl))
        combined_realized_loss = max(0.0, -float(settled_pnl + fill_pnl))

        dd_info = self.intraday_equity_drawdown_today_dollars(
            current_equity_dollars=current_equity_dollars,
            trading_env=env,
            today_utc=day,
        )
        mtm_dd = dd_info["intraday_mtm_drawdown_dollars"]
        effective = max(combined_realized_loss, mtm_dd)
        return {
            "prior_exit_net_dollars": float(round(prior, 4)),
            "realized_net_dollars": float(round(settled_pnl + fill_pnl, 4)),
            "settled_loss_dollars": round(settled_loss, 4),
            "realized_fill_loss_dollars": round(fill_loss, 4),
            "combined_realized_loss_dollars": round(combined_realized_loss, 4),
            "high_water_equity_dollars": dd_info["high_water_equity_dollars"],
            "current_equity_dollars": dd_info["current_equity_dollars"],
            "intraday_mtm_drawdown_dollars": round(mtm_dd, 4),
            "effective_daily_loss_dollars": round(effective, 4),
        }

    def realized_demo_loss_today_dollars(
        self,
        *,
        trading_env: str = "demo",
        current_equity_dollars: float | None = None,
    ) -> float:
        """Return positive dollar loss today (max of realized settlements+fills loss and intraday MTM drawdown)."""
        info = self.effective_daily_loss_today_dollars(
            current_equity_dollars=current_equity_dollars,
            trading_env=trading_env,
        )
        return float(info["effective_daily_loss_dollars"])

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
                    available_at_utc=COALESCE(NULLIF(excluded.available_at_utc, ''), mos_forecasts.available_at_utc),
                    tmp_f=COALESCE(excluded.tmp_f, mos_forecasts.tmp_f),
                    txn_f=COALESCE(excluded.txn_f, mos_forecasts.txn_f),
                    xnd_f=COALESCE(excluded.xnd_f, mos_forecasts.xnd_f),
                    p06_pct=COALESCE(excluded.p06_pct, mos_forecasts.p06_pct),
                    p12_pct=COALESCE(excluded.p12_pct, mos_forecasts.p12_pct),
                    fetched_at=CASE
                        WHEN mos_forecasts.fetched_at > excluded.fetched_at THEN mos_forecasts.fetched_at
                        ELSE excluded.fetched_at
                    END
                -- Identical repolls preserve original receipt time; genuine corrections or late-filled
                -- fields update the stored content and advance fetched_at without backdating.
                WHERE (
                    COALESCE(NULLIF(excluded.available_at_utc, ''), mos_forecasts.available_at_utc),
                    COALESCE(excluded.tmp_f, mos_forecasts.tmp_f),
                    COALESCE(excluded.txn_f, mos_forecasts.txn_f),
                    COALESCE(excluded.xnd_f, mos_forecasts.xnd_f),
                    COALESCE(excluded.p06_pct, mos_forecasts.p06_pct),
                    COALESCE(excluded.p12_pct, mos_forecasts.p12_pct)
                ) IS NOT (
                    mos_forecasts.available_at_utc,
                    mos_forecasts.tmp_f,
                    mos_forecasts.txn_f,
                    mos_forecasts.xnd_f,
                    mos_forecasts.p06_pct,
                    mos_forecasts.p12_pct
                )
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
                    max_time_lst=COALESCE(NULLIF(excluded.max_time_lst, ''), nws_dsm_reports.max_time_lst),
                    min_temp_f=COALESCE(excluded.min_temp_f, nws_dsm_reports.min_temp_f),
                    min_time_lst=COALESCE(NULLIF(excluded.min_time_lst, ''), nws_dsm_reports.min_time_lst),
                    fetched_at=CASE
                        WHEN nws_dsm_reports.fetched_at > excluded.fetched_at THEN nws_dsm_reports.fetched_at
                        ELSE excluded.fetched_at
                    END,
                    raw_text=COALESCE(NULLIF(excluded.raw_text, ''), nws_dsm_reports.raw_text)
                -- Identical repolls preserve original receipt time; genuine DSM corrections (e.g. COR
                -- or CLI superseding 2400) preserve newer actual content and advance fetched_at.
                WHERE (
                    COALESCE(excluded.max_temp_f, nws_dsm_reports.max_temp_f),
                    COALESCE(NULLIF(excluded.max_time_lst, ''), nws_dsm_reports.max_time_lst),
                    COALESCE(excluded.min_temp_f, nws_dsm_reports.min_temp_f),
                    COALESCE(NULLIF(excluded.min_time_lst, ''), nws_dsm_reports.min_time_lst),
                    COALESCE(NULLIF(excluded.raw_text, ''), nws_dsm_reports.raw_text)
                ) IS NOT (
                    nws_dsm_reports.max_temp_f,
                    nws_dsm_reports.max_time_lst,
                    nws_dsm_reports.min_temp_f,
                    nws_dsm_reports.min_time_lst,
                    nws_dsm_reports.raw_text
                )
                AND NOT (
                    COALESCE(nws_dsm_reports.raw_text, '') LIKE 'CLI:%'
                    AND COALESCE(excluded.raw_text, '') NOT LIKE 'CLI:%'
                )
                """,
                tuples,
            )
        return cur.rowcount

    def get_latest_data_freshness(
        self, now: datetime | None = None
    ) -> dict[str, float | None]:
        """Age from observation or model initialization. Only released, received data count."""
        ref = now or datetime.now(timezone.utc)
        if ref.tzinfo is None or ref.utcoffset() is None:
            raise ValueError("Freshness requires an explicit timezone")
        ref = ref.astimezone(timezone.utc)
        from kalshi_weather.observation_index import _parse_utc_dt, _receipt_bound, latest_usable_temperature

        def latest_run(rows: sqlite3.Cursor) -> datetime | None:
            latest = None
            for init, published, fetched, *until in rows:
                run = _parse_utc_dt(init)
                issued = _parse_utc_dt(published)
                seen = _receipt_bound(fetched)
                if until and until[0] is not None:
                    end = _receipt_bound(until[0])
                    if end is None or ref >= end:
                        continue
                if (run is None or issued is None or seen is None or run > issued or run >= seen
                        or max(issued, seen) > ref):
                    continue
                if latest is None or latest < run:
                    latest = run
            return latest

        obs_dt = latest_usable_temperature(self.conn, ref)
        ens_dt = latest_run(self.conn.execute(
            """
            SELECT DISTINCT init_time_utc, availability_time_utc, fetched_at
            FROM open_meteo_runs r
            WHERE member_count > 1 AND model_id IN (
                'ecmwf_aifs025_ensemble',
                'ecmwf_ifs025_ensemble',
                'ncep_gefs025',
                'cmc_gem_geps'
            ) AND EXISTS (
                SELECT 1 FROM open_meteo_daily_members m
                WHERE m.station_icao=r.station_icao AND m.model_id=r.model_id
                  AND m.init_time_utc=r.init_time_utc AND COALESCE(m.hours_count,24)>=22
                  AND m.min_temp_f BETWEEN -55 AND 135 AND m.max_temp_f BETWEEN m.min_temp_f AND 135
            )
            """
        ))
        mos_filter = "WHERE COALESCE(tmp_f, txn_f, p06_pct, p12_pct) IS NOT NULL"
        mos_sql = f"SELECT DISTINCT runtime_utc, available_at_utc, fetched_at, NULL FROM mos_forecasts {mos_filter}"
        if self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='mos_forecast_revisions'").fetchone():
            mos_sql += f""" UNION ALL SELECT DISTINCT runtime_utc, available_at_utc, fetched_at, superseded_at
                            FROM mos_forecast_revisions {mos_filter}"""
        mos_dt = latest_run(self.conn.execute(mos_sql))
        return {
            "obs_age_minutes": (ref - obs_dt).total_seconds() / 60 if obs_dt else None,
            "forecast_age_hours": (ref - ens_dt).total_seconds() / 3600 if ens_dt else None,
            "mos_age_hours": (ref - mos_dt).total_seconds() / 3600 if mos_dt else None,
        }
