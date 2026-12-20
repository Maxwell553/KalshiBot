"""Read-only SQLite + real-time Kalshi GET poller + SSE/HTTP live chart server.

Architecture:
- Reads historical account snapshots, fills, orders, markets, and settlements
  from SQLite in strict read-only URI mode (`mode=ro`, `PRAGMA query_only=ON`).
- Optionally polls Kalshi read-only GET endpoints (`/portfolio/balance`,
  `/portfolio/fills`, `/portfolio/positions`, `/portfolio/orders`) every few
  seconds so the live balance curve and trade markers update in true real time
  between bot trading cycles without ever writing to the canonical ledger or
  submitting/modifying any orders.
- Persists high-frequency live ticks into a separate local JSONL cache inside
  `live_chart/state/` so browser refreshes and restarts retain intraday detail.
- Pushes updates instantaneously to connected browsers via Server-Sent Events
  (`/api/stream`), with `/api/data` and `/api/health` JSON endpoints.
"""

from __future__ import annotations

from contextlib import closing
import json
import logging
import os
import sqlite3
import threading
import time
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from kalshi_weather.execution_health import read_execution, status_path

logger = logging.getLogger(__name__)

LIVE_CHART_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = LIVE_CHART_DIR / "index.html"
DEFAULT_STATE_DIR = LIVE_CHART_DIR / "state"


def _parse_iso_to_ms(ts: str | None) -> int | None:
    if not ts:
        return None
    raw = str(ts).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(round(dt.timestamp() * 1000))


def _ms_to_iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        out = float(val)
        return out if out == out else default
    except (TypeError, ValueError):
        return default


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    resolved = db_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _detect_trading_env(conn: sqlite3.Connection, preferred: str | None = None) -> str:
    if preferred and preferred.strip():
        return preferred.strip().lower()
    if _table_exists(conn, "demo_account_snapshots"):
        row = conn.execute(
            """
            SELECT trading_env
            FROM demo_account_snapshots
            WHERE trading_env IS NOT NULL
            ORDER BY snapshot_ts DESC
            LIMIT 1
            """
        ).fetchone()
        if row and row["trading_env"]:
            return str(row["trading_env"]).strip().lower()
    return "production"


def _interpolate_series(
    points: list[dict[str, Any]],
    ts_ms: int,
    fallback_equity: float,
) -> tuple[float, float, float]:
    """Linearly interpolate (equity, cash, portfolio) at ts_ms across sorted points."""
    if not points:
        return fallback_equity, fallback_equity, 0.0
    if ts_ms <= points[0]["ts_ms"]:
        p = points[0]
        return float(p["equity"]), float(p["cash"]), float(p["portfolio"])
    if ts_ms >= points[-1]["ts_ms"]:
        p = points[-1]
        return float(p["equity"]), float(p["cash"]), float(p["portfolio"])

    lo, hi = 0, len(points) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if points[mid]["ts_ms"] <= ts_ms:
            lo = mid
        else:
            hi = mid

    p0 = points[lo]
    p1 = points[hi]
    span = p1["ts_ms"] - p0["ts_ms"]
    if span <= 0:
        return float(p1["equity"]), float(p1["cash"]), float(p1["portfolio"])
    ratio = (ts_ms - p0["ts_ms"]) / span
    eq = p0["equity"] + ratio * (p1["equity"] - p0["equity"])
    cash = p0["cash"] + ratio * (p1["cash"] - p0["cash"])
    port = p0["portfolio"] + ratio * (p1["portfolio"] - p0["portfolio"])
    return round(eq, 4), round(cash, 4), round(port, 4)


def _infer_book_side(
    raw_json_str: str | None,
    order_side: str | None,
    fill_side: str | None,
    fill_action: str | None,
) -> str:
    if raw_json_str:
        try:
            raw = json.loads(raw_json_str) if isinstance(raw_json_str, str) else raw_json_str
            bs = str(raw.get("book_side") or "").strip().lower()
            if bs in ("bid", "ask"):
                return bs
        except Exception:
            pass
    os_norm = (order_side or "").strip().lower()
    if os_norm in ("bid", "ask"):
        return os_norm
    side_norm = (fill_side or "").strip().lower()
    act_norm = (fill_action or "").strip().lower()
    return "bid" if (side_norm == "yes") == (act_norm == "buy") else "ask"


def _assign_clusters(items: list[dict[str, Any]], *, window_ms: int) -> None:
    if not items:
        return
    cluster_id = 0
    cluster: list[dict[str, Any]] = [items[0]]

    def _flush(buf: list[dict[str, Any]], cid: int) -> None:
        size = len(buf)
        for i, item in enumerate(buf):
            item["cluster_id"] = cid
            item["stack_index"] = i
            item["stack_size"] = size

    for item in items[1:]:
        if item["ts_ms"] - cluster[-1]["ts_ms"] <= window_ms:
            cluster.append(item)
        else:
            _flush(cluster, cluster_id)
            cluster_id += 1
            cluster = [item]
    _flush(cluster, cluster_id)


def _group_fills_by_order(fills: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_order: dict[str, list[dict[str, Any]]] = {}
    order_seq: list[str] = []
    for f in fills:
        key = f["order_id"] or f["fill_id"]
        if key not in by_order:
            by_order[key] = []
            order_seq.append(key)
        by_order[key].append(f)

    grouped: list[dict[str, Any]] = []
    for idx, oid in enumerate(order_seq, start=1):
        chunk = by_order[oid]
        first = chunk[0]
        total_cnt = sum(c["count"] for c in chunk)
        total_fee = sum(c["fee_dollars"] for c in chunk)
        total_notional = sum(c["notional_dollars"] for c in chunk)
        w_yes = (
            sum(c["yes_price"] * c["count"] for c in chunk) / total_cnt
            if total_cnt > 0
            else first["yes_price"]
        )
        w_no = (
            sum(c["no_price"] * c["count"] for c in chunk) / total_cnt
            if total_cnt > 0
            else first["no_price"]
        )
        w_exec = (
            sum(c["exec_price"] * c["count"] for c in chunk) / total_cnt
            if total_cnt > 0
            else first["exec_price"]
        )
        is_taker = any(c["is_taker"] for c in chunk)
        grouped.append(
            {
                "index": idx,
                "fill_id": oid,
                "order_id": oid,
                "fill_count_in_order": len(chunk),
                "market_ticker": first["market_ticker"],
                "series_ticker": first["series_ticker"],
                "market_title": first["market_title"],
                "yes_sub_title": first["yes_sub_title"],
                "book_side": first["book_side"],
                "display_action": first["display_action"],
                "raw_side": first["raw_side"],
                "raw_action": first["raw_action"],
                "count": round(total_cnt, 4),
                "yes_price": round(w_yes, 4),
                "no_price": round(w_no, 4),
                "exec_price": round(w_exec, 4),
                "notional_dollars": round(total_notional, 4),
                "fee_dollars": round(total_fee, 4),
                "is_taker": is_taker,
                "liquidity": "TAKER" if is_taker else "MAKER",
                "ts_ms": chunk[-1]["ts_ms"],
                "ts_iso": chunk[-1]["ts_iso"],
            }
        )
    grouped.sort(key=lambda x: x["ts_ms"])
    for idx, g in enumerate(grouped, start=1):
        g["index"] = idx
    return grouped


def _normalize_live_api_fill(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a raw Kalshi GET /portfolio/fills row into chart fill shape."""
    fill_id = str(raw.get("fill_id") or raw.get("trade_id") or "").strip()
    ticker = str(raw.get("ticker") or raw.get("market_ticker") or "").strip()
    if not fill_id or not ticker:
        return None
    created = raw.get("created_time")
    ts_ms = _parse_iso_to_ms(created)
    if ts_ms is None and raw.get("ts") is not None:
        ts_val = _safe_float(raw.get("ts"))
        ts_ms = int(ts_val * 1000) if ts_val < 1e12 else int(ts_val)
        created = _ms_to_iso(ts_ms)
    if ts_ms is None:
        return None

    count = _safe_float(raw.get("count_fp") if raw.get("count_fp") is not None else raw.get("count"))
    yes_p = raw.get("yes_price_dollars")
    if yes_p is None and raw.get("yes_price") is not None:
        yp = _safe_float(raw.get("yes_price"))
        yes_p = yp / 100.0 if yp > 1.0 else yp
    yes_p_f = round(_safe_float(yes_p), 4)

    no_p = raw.get("no_price_dollars")
    if no_p is None and raw.get("no_price") is not None:
        np_ = _safe_float(raw.get("no_price"))
        no_p = np_ / 100.0 if np_ > 1.0 else np_
    no_p_f = round(_safe_float(no_p, max(0.0, 1.0 - yes_p_f)), 4)

    fee = round(
        _safe_float(raw.get("fee_cost") if raw.get("fee_cost") is not None else raw.get("fee_dollars")),
        4,
    )
    side = str(raw.get("side") or "")
    action = str(raw.get("action") or "")
    book_side = _infer_book_side(raw, None, side, action)
    is_taker = bool(raw.get("is_taker"))
    exec_price = yes_p_f if book_side == "bid" else no_p_f
    return {
        "fill_id": fill_id,
        "order_id": str(raw.get("order_id") or ""),
        "market_ticker": ticker,
        "series_ticker": "",
        "market_title": "",
        "yes_sub_title": "",
        "book_side": book_side,
        "display_action": "BUY YES" if book_side == "bid" else "SELL YES",
        "raw_side": side,
        "raw_action": action,
        "count": round(count, 4),
        "yes_price": yes_p_f,
        "no_price": no_p_f,
        "exec_price": exec_price,
        "notional_dollars": round(count * exec_price, 4),
        "fee_dollars": fee,
        "is_taker": is_taker,
        "liquidity": "TAKER" if is_taker else "MAKER",
        "ts_ms": ts_ms,
        "ts_iso": str(created or _ms_to_iso(ts_ms)),
        "source": "kalshi_live_api",
    }


class KalshiLivePoller:
    """Strictly read-only Kalshi GET poller for true real-time balance & fills.

    Uses only authenticated GET requests (`/portfolio/balance`, `/portfolio/fills`,
    `/portfolio/positions`, `/portfolio/orders`). Never places or cancels orders,
    and never writes to `ledger.sqlite`.
    """

    def __init__(
        self,
        env_file: Path,
        *,
        state_dir: Path = DEFAULT_STATE_DIR,
        balance_interval_sec: float = 5.0,
        fills_interval_sec: float = 10.0,
        on_update: Any = None,
    ) -> None:
        self.env_file = env_file.expanduser().resolve()
        self.state_dir = state_dir.expanduser().resolve()
        self.ticks_path = self.state_dir / "live_ticks.jsonl"
        self.balance_interval_sec = max(2.0, float(balance_interval_sec))
        self.fills_interval_sec = max(4.0, float(fills_interval_sec))
        self._on_update = on_update

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ticks: list[dict[str, Any]] = []
        self._live_fills: dict[str, dict[str, Any]] = {}
        self._open_positions: int | None = None
        self._resting_orders: int | None = None
        self._last_poll_ms: int | None = None
        self._last_error: str | None = None
        self._snapshot_path: Path | None = None
        self._active: bool = False
        self._trading_env: str = "production"

        self._load_cached_ticks()

    def _load_cached_ticks(self) -> None:
        if not self.ticks_path.is_file():
            return
        loaded: list[dict[str, Any]] = []
        try:
            with self.ticks_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if "ts_ms" in rec and "equity" in rec:
                            loaded.append(rec)
                    except json.JSONDecodeError:
                        continue
            loaded.sort(key=lambda r: r["ts_ms"])
            # Keep last 20,000 ticks in memory (more than enough for days of 5s ticks)
            self._ticks = loaded[-20_000:]
        except OSError as exc:
            logger.debug("Could not read cached live ticks: %s", exc)

    def _append_tick(self, tick: dict[str, Any]) -> bool:
        """Append a live tick if balance/equity changed or >=30s elapsed since last tick."""
        with self._lock:
            if self._ticks:
                prev = self._ticks[-1]
                same_vals = (
                    abs(prev["cash"] - tick["cash"]) < 1e-4
                    and abs(prev["portfolio"] - tick["portfolio"]) < 1e-4
                )
                if same_vals and (tick["ts_ms"] - prev["ts_ms"] < 30_000):
                    return False
            self._ticks.append(tick)
            if len(self._ticks) > 20_000:
                self._ticks = self._ticks[-20_000:]
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with self.ticks_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(tick, separators=(",", ":")) + "\n")
        except OSError as exc:
            logger.debug("Could not persist live tick: %s", exc)
        return True

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="kalshi-live-poller",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def get_overlay(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "last_poll_ms": self._last_poll_ms,
                "last_error": self._last_error,
                "open_positions": self._open_positions,
                "resting_orders": self._resting_orders,
                "ticks": list(self._ticks),
                "fills": list(self._live_fills.values()),
            }

    def _build_readonly_client(self) -> Any:
        from kalshi_weather.read_budget import ReadBudget
        from kalshi_weather.config import load_settings
        from kalshi_weather.kalshi_demo import KalshiDemoClient
        from kalshi_weather.safety import SafetyGuard

        settings = load_settings(self.env_file)
        self._trading_env = settings.safety.trading_env.strip().lower()
        self._snapshot_path = settings.db_path if settings.coordinated_reads else None
        api_key = settings.api_key_id.get_secret_value().strip() if settings.api_key_id else ""
        if not api_key or settings.private_key_path is None or not settings.private_key_path.is_file():
            raise RuntimeError("Missing Kalshi API credentials in env file for live polling")
        guard = SafetyGuard(settings.trading_base_url, settings.safety)
        return KalshiDemoClient(
            trading_base_url=settings.trading_base_url,
            api_key_id=api_key,
            private_key_path=settings.private_key_path,
            safety_guard=guard,
            timeout_seconds=10.0,
            min_request_interval_seconds=0.25,
            budget=ReadBudget(settings.db_path, role="chart") if settings.coordinated_reads else None,
        )

    def _recent_snapshot(self) -> bool:
        """The SQLite overlay already has this tick. Only defer for a real, recent receipt."""
        if self._snapshot_path is None:
            return False
        try:
            with closing(_open_readonly(self._snapshot_path)) as db:
                row = db.execute("""
                    SELECT snapshot_ts FROM demo_account_snapshots
                    WHERE trading_env=? AND balance_dollars IS NOT NULL
                      AND portfolio_value_dollars IS NOT NULL
                    ORDER BY snapshot_ts DESC LIMIT 1""", (self._trading_env,)).fetchone()
            if row:
                stamp = datetime.fromisoformat(row[0])
                return stamp.tzinfo is not None and 0 <= time.time()-stamp.timestamp() < self.balance_interval_sec
        except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError):
            pass
        return False

    def _run_loop(self) -> None:
        from kalshi_weather.read_budget import YieldRead

        client = None
        last_fills_mono = 0.0
        last_cash: float | None = None
        # Fetch fills since 24h ago initially so nothing recent is missed
        min_fill_ts = int(time.time()) - 86_400

        while not self._stop.is_set():
            try:
                if client is None:
                    client = self._build_readonly_client()
                if self._recent_snapshot():
                    raise YieldRead("Using recent timestamped snapshot")
                bal = client.get_balance()
                now_ms = int(time.time() * 1000)
                cash = round(float(bal.balance_dollars), 4)
                port = round(float(bal.portfolio_value_dollars), 4)
                eq = round(cash + port, 4)

                cash_changed = last_cash is not None and abs(cash - last_cash) >= 1e-4
                last_cash = cash

                now_mono = time.monotonic()
                fills_added = False
                if cash_changed or (now_mono - last_fills_mono >= self.fills_interval_sec):
                    last_fills_mono = now_mono
                    try:
                        raw_fills = client.get_fills(limit=100, min_ts=min_fill_ts, max_pages=3)
                        with self._lock:
                            for rf in raw_fills:
                                norm = _normalize_live_api_fill(rf)
                                if norm is None:
                                    continue
                                if norm["fill_id"] not in self._live_fills:
                                    self._live_fills[norm["fill_id"]] = norm
                                    fills_added = True
                                ts_sec = int(norm["ts_ms"] // 1000)
                                if ts_sec - 120 > min_fill_ts:
                                    min_fill_ts = ts_sec - 120
                    except Exception as exc:
                        logger.debug("Live fills poll error: %s", exc)

                    try:
                        positions = client.get_positions(limit=200, max_pages=2)
                        open_pos = sum(
                            1
                            for p in positions
                            if abs(_safe_float(p.get("position_fp", p.get("position")))) > 1e-6
                        )
                        orders = client.list_orders(status="resting", limit=200, max_pages=2)
                        with self._lock:
                            self._open_positions = open_pos
                            self._resting_orders = len(orders)
                    except Exception as exc:
                        logger.debug("Live positions/orders poll error: %s", exc)

                with self._lock:
                    op_cnt = self._open_positions or 0
                    ro_cnt = self._resting_orders or 0
                    self._last_poll_ms = now_ms
                    self._last_error = None
                    self._active = True

                tick = {
                    "ts_ms": now_ms,
                    "ts_iso": _ms_to_iso(now_ms),
                    "cash": cash,
                    "portfolio": port,
                    "equity": eq,
                    "open_positions": op_cnt,
                    "resting_orders": ro_cnt,
                    "exposure": port,
                    "high_water": eq,
                    "synthetic": False,
                    "source": "kalshi_live_api",
                }
                tick_added = self._append_tick(tick)
                if (tick_added or fills_added) and self._on_update is not None:
                    self._on_update()
            except YieldRead:
                # The ledger overlay already carries the trader's timestamped snapshot.
                # Never advance the tick clock with cached values.
                with self._lock:
                    self._active = False
                    self._open_positions = self._resting_orders = None
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                    self._active = False
                logger.warning("Kalshi read-only live poll error: %s", exc)
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass
                    client = None

            self._stop.wait(self.balance_interval_sec)

        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def load_live_chart_payload(
    db_path: Path,
    *,
    trading_env: str | None = None,
    start_balance: float = 100.0,
    live_overlay: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load snapshots, fills, settlements, and summary metrics read-only from SQLite + optional live overlay."""
    now_ms = int(time.time() * 1000)
    conn = _open_readonly(db_path)
    try:
        env = _detect_trading_env(conn, trading_env)
        snapshots: list[dict[str, Any]] = []
        if _table_exists(conn, "demo_account_snapshots"):
            rows = conn.execute(
                """
                SELECT snapshot_ts,
                       balance_dollars,
                       portfolio_value_dollars,
                       open_positions_count,
                       resting_orders_count,
                       estimated_open_exposure_dollars,
                       realized_daily_loss_dollars,
                       intraday_drawdown_dollars,
                       high_water_equity_dollars
                FROM demo_account_snapshots
                WHERE trading_env = ?
                ORDER BY snapshot_ts ASC
                """,
                (env,),
            ).fetchall()
            for r in rows:
                ts_ms = _parse_iso_to_ms(r["snapshot_ts"])
                if ts_ms is None:
                    continue
                cash = round(_safe_float(r["balance_dollars"]), 4)
                port = round(_safe_float(r["portfolio_value_dollars"]), 4)
                eq = round(cash + port, 4)
                snapshots.append(
                    {
                        "ts_ms": ts_ms,
                        "ts_iso": str(r["snapshot_ts"]),
                        "cash": cash,
                        "portfolio": port,
                        "equity": eq,
                        "open_positions": int(r["open_positions_count"] or 0),
                        "resting_orders": int(r["resting_orders_count"] or 0),
                        "exposure": round(_safe_float(r["estimated_open_exposure_dollars"]), 4),
                        "high_water": round(
                            _safe_float(r["high_water_equity_dollars"], eq), 4
                        ),
                        "synthetic": False,
                        "source": "sqlite",
                    }
                )

        # Merge high-frequency live Kalshi API ticks (without duplicating timestamps)
        if live_overlay and live_overlay.get("ticks"):
            first_db_ts = snapshots[0]["ts_ms"] if snapshots else 0
            existing_ts = {s["ts_ms"] for s in snapshots}
            for tk in live_overlay["ticks"]:
                ts_ms = int(tk["ts_ms"])
                if first_db_ts and ts_ms < first_db_ts:
                    continue
                if ts_ms in existing_ts:
                    continue
                snapshots.append(dict(tk))
                existing_ts.add(ts_ms)
            snapshots.sort(key=lambda s: s["ts_ms"])

        # Market metadata map so live API fills also get human-readable titles
        market_meta: dict[str, tuple[str, str, str]] = {}
        if _table_exists(conn, "markets"):
            for r in conn.execute(
                "SELECT ticker, title, yes_sub_title, series_ticker FROM markets"
            ).fetchall():
                market_meta[str(r["ticker"])] = (
                    str(r["title"] or ""),
                    str(r["yes_sub_title"] or ""),
                    str(r["series_ticker"] or ""),
                )

        raw_fills: list[dict[str, Any]] = []
        seen_fill_ids: set[str] = set()
        if _table_exists(conn, "demo_fills"):
            has_markets = _table_exists(conn, "markets")
            has_orders = _table_exists(conn, "demo_orders")
            market_join = (
                "LEFT JOIN markets m ON m.ticker = f.market_ticker"
                if has_markets
                else ""
            )
            order_join = (
                "LEFT JOIN demo_orders o ON o.order_id = f.order_id AND o.trading_env = f.trading_env"
                if has_orders
                else ""
            )
            market_cols = (
                "m.title AS market_title, m.yes_sub_title AS yes_sub_title, m.series_ticker AS series_ticker"
                if has_markets
                else "NULL AS market_title, NULL AS yes_sub_title, NULL AS series_ticker"
            )
            order_cols = (
                "o.side AS order_side, o.post_only AS order_post_only"
                if has_orders
                else "NULL AS order_side, NULL AS order_post_only"
            )
            f_rows = conn.execute(
                f"""
                SELECT f.fill_id,
                       f.order_id,
                       f.market_ticker,
                       f.side,
                       f.action,
                       f.count,
                       f.yes_price,
                       f.no_price,
                       f.fee_dollars,
                       f.is_taker,
                       f.created_time,
                       f.raw_json,
                       {market_cols},
                       {order_cols}
                FROM demo_fills f
                {market_join}
                {order_join}
                WHERE f.trading_env = ?
                ORDER BY f.created_time ASC, f.rowid ASC
                """,
                (env,),
            ).fetchall()
            for r in f_rows:
                ts_ms = _parse_iso_to_ms(r["created_time"])
                if ts_ms is None:
                    continue
                fid = str(r["fill_id"])
                seen_fill_ids.add(fid)
                book_side = _infer_book_side(
                    r["raw_json"], r["order_side"], r["side"], r["action"]
                )
                count = round(_safe_float(r["count"]), 4)
                yes_p = round(_safe_float(r["yes_price"]), 4)
                no_p = round(_safe_float(r["no_price"], max(0.0, 1.0 - yes_p)), 4)
                fee = round(_safe_float(r["fee_dollars"]), 4)
                is_taker = bool(r["is_taker"])
                exec_price = yes_p if book_side == "bid" else no_p
                notional = round(count * exec_price, 4)
                raw_fills.append(
                    {
                        "fill_id": fid,
                        "order_id": str(r["order_id"] or ""),
                        "market_ticker": str(r["market_ticker"]),
                        "series_ticker": str(r["series_ticker"] or ""),
                        "market_title": str(r["market_title"] or ""),
                        "yes_sub_title": str(r["yes_sub_title"] or ""),
                        "book_side": book_side,
                        "display_action": "BUY YES" if book_side == "bid" else "SELL YES",
                        "raw_side": str(r["side"] or ""),
                        "raw_action": str(r["action"] or ""),
                        "count": count,
                        "yes_price": yes_p,
                        "no_price": no_p,
                        "exec_price": exec_price,
                        "notional_dollars": notional,
                        "fee_dollars": fee,
                        "is_taker": is_taker,
                        "liquidity": "TAKER" if is_taker else "MAKER",
                        "ts_ms": ts_ms,
                        "ts_iso": str(r["created_time"]),
                        "source": "sqlite",
                    }
                )

        # Merge brand-new live fills polled from Kalshi before SQLite reconciliation
        if live_overlay and live_overlay.get("fills"):
            min_session_ts = snapshots[0]["ts_ms"] if snapshots else 0
            for lf in live_overlay["fills"]:
                fid = lf["fill_id"]
                if fid in seen_fill_ids:
                    continue
                if min_session_ts and lf["ts_ms"] < min_session_ts - 60_000:
                    continue
                entry = dict(lf)
                meta = market_meta.get(entry["market_ticker"])
                if meta:
                    entry["market_title"], entry["yes_sub_title"], entry["series_ticker"] = meta
                raw_fills.append(entry)
                seen_fill_ids.add(fid)

        raw_fills.sort(key=lambda f: (f["ts_ms"], f["fill_id"]))
        for idx, f in enumerate(raw_fills, start=1):
            f["index"] = idx

        # Ensure the curve cleanly starts at start_balance ($100.00)
        start_bal = round(float(start_balance), 4)
        earliest_ts: int | None = None
        if snapshots:
            earliest_ts = snapshots[0]["ts_ms"]
        if raw_fills:
            earliest_ts = (
                min(earliest_ts, raw_fills[0]["ts_ms"])
                if earliest_ts is not None
                else raw_fills[0]["ts_ms"]
            )

        if not snapshots:
            anchor_ts = (earliest_ts - 60_000) if earliest_ts is not None else now_ms
            snapshots.append(
                {
                    "ts_ms": anchor_ts,
                    "ts_iso": _ms_to_iso(anchor_ts),
                    "cash": start_bal,
                    "portfolio": 0.0,
                    "equity": start_bal,
                    "open_positions": 0,
                    "resting_orders": 0,
                    "exposure": 0.0,
                    "high_water": start_bal,
                    "synthetic": True,
                    "source": "anchor",
                }
            )
        else:
            first_snap = snapshots[0]
            first_fill_before_snap = bool(
                raw_fills and raw_fills[0]["ts_ms"] < first_snap["ts_ms"]
            )
            if abs(first_snap["equity"] - start_bal) > 0.01 or first_fill_before_snap:
                anchor_ts = (
                    min(first_snap["ts_ms"], raw_fills[0]["ts_ms"]) - 60_000
                    if raw_fills
                    else first_snap["ts_ms"] - 60_000
                )
                snapshots.insert(
                    0,
                    {
                        "ts_ms": anchor_ts,
                        "ts_iso": _ms_to_iso(anchor_ts),
                        "cash": start_bal,
                        "portfolio": 0.0,
                        "equity": start_bal,
                        "open_positions": 0,
                        "resting_orders": 0,
                        "exposure": 0.0,
                        "high_water": start_bal,
                        "synthetic": True,
                        "source": "anchor",
                    },
                )

        # Interpolate each fill onto the equity/cash curve
        for fill in raw_fills:
            eq_at, cash_at, port_at = _interpolate_series(
                snapshots, fill["ts_ms"], start_bal
            )
            fill["equity_at_trade"] = eq_at
            fill["cash_at_trade"] = cash_at
            fill["portfolio_at_trade"] = port_at
            fill["pnl_at_trade"] = round(eq_at - start_bal, 4)

        _assign_clusters(raw_fills, window_ms=5_000)

        grouped_orders = _group_fills_by_order(raw_fills)
        for grp in grouped_orders:
            eq_at, cash_at, port_at = _interpolate_series(
                snapshots, grp["ts_ms"], start_bal
            )
            grp["equity_at_trade"] = eq_at
            grp["cash_at_trade"] = cash_at
            grp["portfolio_at_trade"] = port_at
            grp["pnl_at_trade"] = round(eq_at - start_bal, 4)
        _assign_clusters(grouped_orders, window_ms=5_000)

        settlements: list[dict[str, Any]] = []
        if _table_exists(conn, "demo_settlements"):
            s_rows = conn.execute(
                """
                SELECT market_ticker,
                       event_ticker,
                       market_result,
                       yes_count,
                       no_count,
                       revenue_dollars,
                       fee_cost_dollars,
                       net_pnl_dollars,
                       settled_time
                FROM demo_settlements
                WHERE trading_env = ?
                ORDER BY settled_time ASC
                """,
                (env,),
            ).fetchall()
            for r in s_rows:
                ts_ms = _parse_iso_to_ms(r["settled_time"])
                if ts_ms is None:
                    continue
                eq_at, cash_at, port_at = _interpolate_series(snapshots, ts_ms, start_bal)
                settlements.append(
                    {
                        "market_ticker": str(r["market_ticker"]),
                        "event_ticker": str(r["event_ticker"] or ""),
                        "market_result": str(r["market_result"] or ""),
                        "yes_count": round(_safe_float(r["yes_count"]), 4),
                        "no_count": round(_safe_float(r["no_count"]), 4),
                        "revenue_dollars": round(_safe_float(r["revenue_dollars"]), 4),
                        "fee_cost_dollars": round(_safe_float(r["fee_cost_dollars"]), 4),
                        "net_pnl_dollars": round(_safe_float(r["net_pnl_dollars"]), 4),
                        "ts_ms": ts_ms,
                        "ts_iso": str(r["settled_time"]),
                        "equity_at_settlement": eq_at,
                        "cash_at_settlement": cash_at,
                        "portfolio_at_settlement": port_at,
                    }
                )

        latest = snapshots[-1]
        equities = [s["equity"] for s in snapshots]
        peak = start_bal
        max_dd = 0.0
        for e in equities:
            if e > peak:
                peak = e
            dd = peak - e
            if dd > max_dd:
                max_dd = dd

        maker_fills = sum(1 for f in raw_fills if not f["is_taker"])
        taker_fills = len(raw_fills) - maker_fills
        total_contracts = round(sum(f["count"] for f in raw_fills), 4)
        total_fees = round(sum(f["fee_dollars"] for f in raw_fills), 4)
        pnl_dollars = round(latest["equity"] - start_bal, 4)
        pnl_pct = round((pnl_dollars / start_bal * 100.0) if start_bal > 0 else 0.0, 2)
        settled_pnl = round(sum(s["net_pnl_dollars"] for s in settlements), 4)

        live_api_active = bool(live_overlay and live_overlay.get("active"))
        open_pos = (
            live_overlay["open_positions"]
            if (live_overlay and live_overlay.get("open_positions") is not None)
            else latest["open_positions"]
        )
        rest_ords = (
            live_overlay["resting_orders"]
            if (live_overlay and live_overlay.get("resting_orders") is not None)
            else latest["resting_orders"]
        )

        summary = {
            "trading_env": env,
            "db_name": db_path.name,
            "live_api_active": live_api_active,
            "live_api_last_poll_ms": live_overlay.get("last_poll_ms") if live_overlay else None,
            "live_api_error": live_overlay.get("last_error") if live_overlay else None,
            "start_balance": start_bal,
            "current_equity": latest["equity"],
            "current_cash": latest["cash"],
            "current_portfolio": latest["portfolio"],
            "pnl_dollars": pnl_dollars,
            "pnl_pct": pnl_pct,
            "high_water_equity": round(max(equities + [start_bal]), 4),
            "low_water_equity": round(min(equities + [start_bal]), 4),
            "max_drawdown_dollars": round(max_dd, 4),
            "max_drawdown_pct": round((max_dd / peak * 100.0) if peak > 0 else 0.0, 2),
            "open_positions": int(open_pos),
            "resting_orders": int(rest_ords),
            "estimated_exposure": latest["exposure"],
            "snapshot_count": len(snapshots),
            "real_snapshot_count": sum(1 for s in snapshots if not s["synthetic"]),
            "total_fills": len(raw_fills),
            "total_orders": len(grouped_orders),
            "maker_fills": maker_fills,
            "taker_fills": taker_fills,
            "total_contracts": total_contracts,
            "total_fees": total_fees,
            "settlements_count": len(settlements),
            "settled_net_pnl": settled_pnl,
            "first_ts_ms": snapshots[0]["ts_ms"],
            "latest_ts_ms": latest["ts_ms"],
            "latest_ts_iso": latest["ts_iso"],
            "server_now_ms": now_ms,
        }

        return {
            "summary": summary,
            "snapshots": snapshots,
            "fills": raw_fills,
            "orders": grouped_orders,
            "settlements": settlements,
        }
    finally:
        conn.close()


def render_live_chart_html(*, poll_seconds: float = 3.0) -> str:
    """Load `live_chart/index.html` and inject configured fallback poll interval."""
    poll_ms = max(1000, int(round(poll_seconds * 1000)))
    raw_html = INDEX_HTML_PATH.read_text(encoding="utf-8")
    return raw_html.replace("__POLL_MS__", str(poll_ms))


class LiveChartServer:
    """Localhost-only HTTP + SSE server exposing real-time read-only balance & trades."""

    def __init__(
        self,
        db_path: Path,
        *,
        trading_env: str | None = None,
        start_balance: float = 100.0,
        host: str = "127.0.0.1",
        port: int = 8765,
        poll_seconds: float = 3.0,
        env_file: Path | None = None,
        enable_live_api: bool = False,
        kalshi_poll_seconds: float = 5.0,
        state_dir: Path = DEFAULT_STATE_DIR,
    ) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(
                f"Refusing to bind live chart server to non-loopback host {host!r}; use 127.0.0.1"
            )
        self.db_path = db_path.expanduser().resolve()
        self.trading_env = trading_env
        self.start_balance = float(start_balance)
        self.host = host
        self.poll_seconds = max(1.0, float(poll_seconds))
        self._html_bytes = render_live_chart_html(
            poll_seconds=self.poll_seconds
        ).encode("utf-8")

        self._cond = threading.Condition()
        self._version = 0
        self._closing = False
        self._watch_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None

        self._poller: KalshiLivePoller | None = None
        if enable_live_api and env_file is not None:
            self._poller = KalshiLivePoller(
                env_file,
                state_dir=state_dir,
                balance_interval_sec=kalshi_poll_seconds,
                fills_interval_sec=max(8.0, kalshi_poll_seconds * 2.0),
                on_update=self._notify_subscribers,
            )

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("live-chart HTTP: " + format, *args)

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = parsed.path
                if path in ("/", "/index.html"):
                    self._send(
                        HTTPStatus.OK,
                        parent._html_bytes,
                        "text/html; charset=utf-8",
                    )
                    return

                if path == "/api/data":
                    qs = parse_qs(parsed.query)
                    start_override = parent.start_balance
                    if "start_balance" in qs:
                        try:
                            start_override = float(qs["start_balance"][0])
                        except (TypeError, ValueError):
                            pass
                    try:
                        payload = parent._build_payload(start_balance=start_override)
                        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                        self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")
                    except Exception as exc:
                        err = json.dumps({"error": str(exc)}).encode("utf-8")
                        self._send(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            err,
                            "application/json; charset=utf-8",
                        )
                    return

                if path == "/api/stream":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    last_ver = -1
                    try:
                        while not parent._closing:
                            payload = parent._build_payload()
                            data_str = json.dumps(payload, separators=(",", ":"))
                            chunk = f"event: update\ndata: {data_str}\n\n".encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            with parent._cond:
                                last_ver = parent._version
                                parent._cond.wait_for(
                                    lambda: parent._closing or parent._version != last_ver,
                                    timeout=15.0,
                                )
                            if parent._closing:
                                break
                            # Send heartbeat comment if woke up on timeout without version bump
                            with parent._cond:
                                changed = parent._version != last_ver
                            if not changed:
                                self.wfile.write(b": heartbeat\n\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                if path == "/api/health":
                    try:
                        payload = parent._build_payload()
                        s = payload["summary"]
                        body = json.dumps(
                            {
                                "ok": True,
                                "execution": s.get("execution"),
                                "trading_env": s["trading_env"],
                                "live_api_active": s["live_api_active"],
                                "live_api_last_poll_ms": s["live_api_last_poll_ms"],
                                "snapshots": s["snapshot_count"],
                                "fills": s["total_fills"],
                                "current_equity": s["current_equity"],
                                "latest_ts_iso": s["latest_ts_iso"],
                            }
                        ).encode("utf-8")
                        self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")
                    except Exception as exc:
                        err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                        self._send(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            err,
                            "application/json; charset=utf-8",
                        )
                    return

                self._send(
                    HTTPStatus.NOT_FOUND,
                    b'{"error":"not found"}',
                    "application/json; charset=utf-8",
                )

        self._httpd = ThreadingHTTPServer((self.host, int(port)), _Handler)
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    def _notify_subscribers(self) -> None:
        with self._cond:
            self._version += 1
            self._cond.notify_all()

    def _build_payload(self, *, start_balance: float | None = None) -> dict[str, Any]:
        overlay = self._poller.get_overlay() if self._poller is not None else None
        payload = load_live_chart_payload(
            self.db_path,
            trading_env=self.trading_env,
            start_balance=self.start_balance if start_balance is None else start_balance,
            live_overlay=overlay,
        )
        summary = payload["summary"]
        if summary["trading_env"] == "production":
            summary["execution"] = read_execution(self.db_path)
        return payload

    def _start_watchers(self) -> None:
        if self._poller is not None:
            self._poller.start()
        if self._watch_thread is None:
            self._watch_stop.clear()
            self._watch_thread = threading.Thread(
                target=self._watch_db_loop,
                daemon=True,
                name="kalshi-live-chart-db-watch",
            )
            self._watch_thread.start()

    def _watch_db_loop(self) -> None:
        """Detect SQLite / WAL file changes within 1s and push immediately to SSE clients."""
        wal_path = Path(str(self.db_path) + "-wal")
        health = status_path(self.db_path)
        last_sig: tuple[int, ...] | None = None
        while not self._watch_stop.is_set():
            try:
                st_db = os.stat(self.db_path)
                st_wal = os.stat(wal_path) if wal_path.exists() else None
                sig = (
                    health.stat().st_mtime_ns if health.exists() else 0,
                    st_db.st_mtime_ns,
                    st_db.st_size,
                    st_wal.st_mtime_ns if st_wal else 0,
                    st_wal.st_size if st_wal else 0,
                )
                if last_sig is not None and sig != last_sig:
                    self._notify_subscribers()
                last_sig = sig
            except OSError:
                pass
            self._watch_stop.wait(1.0)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start_in_background(self) -> None:
        self._start_watchers()
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.25},
            daemon=True,
            name="kalshi-live-chart",
        )
        self._thread.start()

    def serve_forever(self, *, open_browser: bool = False) -> None:
        self._start_watchers()
        if open_browser:
            threading.Timer(0.4, lambda: webbrowser.open(self.url)).start()
        try:
            self._httpd.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        self._watch_stop.set()
        if self._poller is not None:
            self._poller.stop()
        self._httpd.shutdown()
        self._httpd.server_close()
