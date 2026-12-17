"""Hot Operational State vs. Historical Research Archive Storage Split.

Prevents SQLite WAL contention and multi-GB bloat as orderbook snapshots, ensemble grids,
and continuous WebSocket tape accumulate (~65 MB/day -> GBs/month):
- `OperationalStore`: small, fast SQLite DB storing strictly live trading state
  (order_intents, orders, fills, settlements, account_snapshots, live_fill_markouts,
  risk_counters, quarantined_stations).
- `ResearchArchive`: exports heavy historical tables into daily-partitioned Parquet files
  (`archive_dir/<table>/date=YYYY-MM-DD/part.parquet`) when DuckDB/PyArrow are available
  (falling back cleanly to daily-partitioned gzip NDJSON `part.ndjson.gz` with zero extra
  dependencies), and exposes DuckDB SQL querying across all partitions.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from kalshi_weather.storage import utc_now_iso

OPS_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
PRAGMA busy_timeout = 10000;

CREATE TABLE IF NOT EXISTS ops_orders (
    order_id TEXT PRIMARY KEY,
    client_order_id TEXT,
    trading_env TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    series_ticker TEXT,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    count REAL NOT NULL,
    fill_count REAL NOT NULL DEFAULT 0.0,
    remaining_count REAL NOT NULL DEFAULT 0.0,
    avg_fill_price REAL,
    fee_dollars REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL,
    post_only INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    canceled_reason TEXT
);

CREATE TABLE IF NOT EXISTS ops_fills (
    fill_id TEXT PRIMARY KEY,
    order_id TEXT,
    trading_env TEXT NOT NULL,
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

CREATE TABLE IF NOT EXISTS ops_order_intents (
    client_order_id TEXT PRIMARY KEY,
    trading_env TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    series_ticker TEXT,
    side TEXT NOT NULL,
    price REAL NOT NULL,
    count REAL NOT NULL,
    post_only INTEGER NOT NULL DEFAULT 1,
    reduce_only INTEGER NOT NULL DEFAULT 0,
    intent_key TEXT NOT NULL,
    state TEXT NOT NULL,
    order_id TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ops_risk_counters (
    trading_env TEXT NOT NULL,
    day_utc TEXT NOT NULL,
    high_water_equity_dollars REAL NOT NULL DEFAULT 0.0,
    realized_pnl_dollars REAL NOT NULL DEFAULT 0.0,
    intraday_max_drawdown_dollars REAL NOT NULL DEFAULT 0.0,
    orders_submitted_today INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (trading_env, day_utc)
);
"""


class OperationalStore:
    """Lean, isolated hot operational DB for live trading state (orders, fills, intents, risk counters)."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(OPS_SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> OperationalStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def update_risk_counter(
        self,
        *,
        trading_env: str,
        day_utc: str,
        equity_dollars: float,
        realized_pnl_dollars: float = 0.0,
        orders_delta: int = 0,
    ) -> dict[str, Any]:
        env = trading_env.strip().lower()
        row = self.conn.execute(
            "SELECT * FROM ops_risk_counters WHERE trading_env = ? AND day_utc = ?",
            (env, day_utc),
        ).fetchone()
        prev_hw = float(row["high_water_equity_dollars"]) if row else float(equity_dollars)
        prev_dd = float(row["intraday_max_drawdown_dollars"]) if row else 0.0
        prev_ord = int(row["orders_submitted_today"]) if row else 0
        new_hw = max(prev_hw, float(equity_dollars))
        cur_dd = max(0.0, new_hw - float(equity_dollars))
        new_max_dd = max(prev_dd, cur_dd)
        new_ord = prev_ord + int(orders_delta)
        now = utc_now_iso()
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO ops_risk_counters (
                    trading_env, day_utc, high_water_equity_dollars,
                    realized_pnl_dollars, intraday_max_drawdown_dollars,
                    orders_submitted_today, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trading_env, day_utc) DO UPDATE SET
                    high_water_equity_dollars=excluded.high_water_equity_dollars,
                    realized_pnl_dollars=excluded.realized_pnl_dollars,
                    intraday_max_drawdown_dollars=excluded.intraday_max_drawdown_dollars,
                    orders_submitted_today=excluded.orders_submitted_today,
                    updated_at=excluded.updated_at
                """,
                (env, day_utc, new_hw, float(realized_pnl_dollars), new_max_dd, new_ord, now),
            )
        return {
            "trading_env": env,
            "day_utc": day_utc,
            "high_water_equity_dollars": round(new_hw, 4),
            "intraday_drawdown_dollars": round(cur_dd, 4),
            "intraday_max_drawdown_dollars": round(new_max_dd, 4),
            "orders_submitted_today": new_ord,
        }

    def migrate_from_monolith(self, monolith_db_path: Path | str) -> dict[str, int]:
        """Copy live operational tables (`demo_orders`, `demo_fills`, `order_intents`) out of the monolith DB."""
        src = sqlite3.connect(str(monolith_db_path))
        src.row_factory = sqlite3.Row
        copied = {"orders": 0, "fills": 0, "intents": 0}
        try:
            if src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='demo_orders'").fetchone():
                rows = src.execute("SELECT * FROM demo_orders").fetchall()
                with self.conn:
                    for r in rows:
                        d = dict(r)
                        self.conn.execute(
                            """
                            INSERT OR REPLACE INTO ops_orders (
                                order_id, client_order_id, trading_env, market_ticker, series_ticker,
                                side, price, count, fill_count, remaining_count, avg_fill_price,
                                fee_dollars, status, post_only, created_at, updated_at, canceled_reason
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                d["order_id"],
                                d.get("client_order_id"),
                                d.get("trading_env") or "demo",
                                d["market_ticker"],
                                d.get("series_ticker"),
                                d["side"],
                                d["price"],
                                d["count"],
                                d.get("fill_count") or 0.0,
                                d.get("remaining_count") or 0.0,
                                d.get("avg_fill_price"),
                                d.get("fee_dollars") or 0.0,
                                d["status"],
                                d.get("post_only", 1),
                                d["created_at"],
                                d["updated_at"],
                                d.get("canceled_reason"),
                            ),
                        )
                        copied["orders"] += 1

            if src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='demo_fills'").fetchone():
                rows = src.execute("SELECT * FROM demo_fills").fetchall()
                with self.conn:
                    for r in rows:
                        d = dict(r)
                        self.conn.execute(
                            """
                            INSERT OR IGNORE INTO ops_fills (
                                fill_id, order_id, trading_env, market_ticker, side, action,
                                count, yes_price, no_price, fee_dollars, is_taker, created_time, raw_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                d["fill_id"],
                                d.get("order_id"),
                                d.get("trading_env") or "demo",
                                d["market_ticker"],
                                d.get("side"),
                                d.get("action"),
                                d.get("count"),
                                d.get("yes_price"),
                                d.get("no_price"),
                                d.get("fee_dollars"),
                                d.get("is_taker"),
                                d.get("created_time"),
                                d.get("raw_json"),
                            ),
                        )
                        copied["fills"] += 1

            if src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='order_intents'").fetchone():
                rows = src.execute("SELECT * FROM order_intents").fetchall()
                with self.conn:
                    for r in rows:
                        d = dict(r)
                        self.conn.execute(
                            """
                            INSERT OR REPLACE INTO ops_order_intents (
                                client_order_id, trading_env, market_ticker, series_ticker,
                                side, price, count, post_only, reduce_only, intent_key,
                                state, order_id, error_message, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                d["client_order_id"],
                                d.get("trading_env") or "demo",
                                d["market_ticker"],
                                d.get("series_ticker"),
                                d["side"],
                                d["price"],
                                d["count"],
                                d.get("post_only", 1),
                                d.get("reduce_only", 0),
                                d["intent_key"],
                                d["state"],
                                d.get("order_id"),
                                d.get("error_message"),
                                d["created_at"],
                                d["updated_at"],
                            ),
                        )
                        copied["intents"] += 1
        finally:
            src.close()
        return copied


# ----------------------------------------------------------------------
# Daily-Partitioned Historical Research Archive (Parquet / DuckDB / gzip NDJSON)
# ----------------------------------------------------------------------
ARCHIVE_TABLE_DATE_COLS: dict[str, str] = {
    "market_snapshots": "snapshot_ts",
    "open_meteo_daily_members": "target_date_lst",
    "nws_observations": "obs_time_utc",
    "nws_forecasts": "issued_at",
}


class ResearchArchive:
    """Exports heavy historical SQLite research tables into daily partitions queried via DuckDB/Parquet."""

    def __init__(self, archive_dir: Path | str = Path("./data/archive")) -> None:
        self.archive_dir = Path(archive_dir)
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _has_duckdb() -> bool:
        try:
            import duckdb  # noqa: F401
            return True
        except ImportError:
            return False

    @staticmethod
    def _has_pyarrow() -> bool:
        try:
            import pyarrow  # noqa: F401
            return True
        except ImportError:
            return False

    def export_table_daily_partitions(
        self,
        *,
        db_path: Path | str,
        table_name: str,
        date_column: str | None = None,
    ) -> dict[str, Any]:
        """Partition a SQLite research table by `date=YYYY-MM-DD` into Parquet (if available) or gzip NDJSON."""
        dcol = date_column or ARCHIVE_TABLE_DATE_COLS.get(table_name)
        if not dcol:
            raise ValueError(f"Unknown date column for archive table {table_name!r}")

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,)
            ).fetchone()
            if not exists:
                return {"table": table_name, "partitions_written": 0, "rows_exported": 0, "format": "none"}

            rows = conn.execute(f"SELECT * FROM {table_name}").fetchall()
        finally:
            conn.close()

        by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            d = dict(r)
            day = str(d.get(dcol) or "unknown")[:10]
            by_day[day].append(d)

        use_parquet = self._has_pyarrow() or self._has_duckdb()
        fmt = "parquet" if use_parquet else "ndjson.gz"
        total_rows = 0
        partitions = 0

        for day, day_rows in sorted(by_day.items()):
            part_dir = self.archive_dir / table_name / f"date={day}"
            part_dir.mkdir(parents=True, exist_ok=True)
            if self._has_pyarrow():
                import pyarrow as pa
                import pyarrow.parquet as pq

                tbl = pa.Table.from_pylist(day_rows)
                pq.write_table(tbl, part_dir / "part.parquet", compression="zstd")
            elif self._has_duckdb():
                import duckdb

                tmp_json = part_dir / "_tmp.ndjson"
                with tmp_json.open("w", encoding="utf-8") as fh:
                    for item in day_rows:
                        fh.write(json.dumps(item, separators=(",", ":")) + "\n")
                con = duckdb.connect(":memory:")
                try:
                    con.execute(
                        f"COPY (SELECT * FROM read_json_auto('{tmp_json.as_posix()}')) "
                        f"TO '{(part_dir / 'part.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
                    )
                finally:
                    con.close()
                    tmp_json.unlink(missing_ok=True)
            else:
                out_path = part_dir / "part.ndjson.gz"
                with gzip.open(out_path, "wt", encoding="utf-8") as fh:
                    for item in day_rows:
                        fh.write(json.dumps(item, separators=(",", ":")) + "\n")
            total_rows += len(day_rows)
            partitions += 1

        return {
            "table": table_name,
            "partitions_written": partitions,
            "rows_exported": total_rows,
            "format": fmt,
            "archive_path": str(self.archive_dir / table_name),
        }

    def read_partition(self, *, table_name: str, day_utc: str) -> list[dict[str, Any]]:
        """Read back a single daily partition transparently (supports Parquet via DuckDB/PyArrow or gzip NDJSON)."""
        part_dir = self.archive_dir / table_name / f"date={day_utc}"
        pq_path = part_dir / "part.parquet"
        gz_path = part_dir / "part.ndjson.gz"
        if pq_path.exists():
            if self._has_duckdb():
                import duckdb

                con = duckdb.connect(":memory:")
                try:
                    rel = con.execute(f"SELECT * FROM read_parquet('{pq_path.as_posix()}')")
                    cols = [c[0] for c in rel.description]
                    return [dict(zip(cols, row)) for row in rel.fetchall()]
                finally:
                    con.close()
            if self._has_pyarrow():
                import pyarrow.parquet as pq

                return pq.read_table(pq_path).to_pylist()
        if gz_path.exists():
            out: list[dict[str, Any]] = []
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        out.append(json.loads(line))
            return out
        return []

    def query_duckdb(self, sql: str) -> list[dict[str, Any]]:
        """Execute analytical SQL over daily-partitioned Parquet/JSONL archive files via DuckDB."""
        if not self._has_duckdb():
            raise RuntimeError("duckdb package is not installed; install duckdb for SQL analytics over Parquet partitions.")
        import duckdb

        con = duckdb.connect(":memory:")
        try:
            rel = con.execute(sql)
            cols = [c[0] for c in rel.description]
            return [dict(zip(cols, row)) for row in rel.fetchall()]
        finally:
            con.close()
