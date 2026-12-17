"""Tamper-evident forward shadow ledger for strategy validation.

Whenever a candidate strategy is frozen, records its exact git commit, canonical SHA-256 config
hash, and UTC freeze date. All shadow trades are linked via a tamper-evident SHA-256 hash chain,
and grading evaluates performance EXCLUSIVELY on calendar days strictly after `freeze_date_utc`,
tracking progress toward the 30-60+ forward day and 1,068 city-day statistical power target.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from kalshi_weather.backtest import bootstrap_ci
from kalshi_weather import shadow_orders
from kalshi_weather.storage import readonly_snapshot


def utc_now_iso():
    # Preserve subsecond ordering between public responses and durable decisions.
    return datetime.now(timezone.utc).isoformat()


LOCKBOX_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lockbox_runs (
    lockbox_id TEXT PRIMARY KEY,
    strategy_name TEXT NOT NULL,
    git_commit TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    config_json TEXT NOT NULL,
    freeze_date_utc TEXT NOT NULL,
    target_forward_days INTEGER NOT NULL DEFAULT 30,
    target_city_days INTEGER NOT NULL DEFAULT 1068,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lockbox_shadow_trades (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    lockbox_id TEXT NOT NULL,
    trade_ts_utc TEXT NOT NULL,
    target_date_lst TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    series_ticker TEXT NOT NULL,
    station_icao TEXT NOT NULL,
    segment TEXT NOT NULL,
    side TEXT NOT NULL,
    limit_price REAL NOT NULL,
    contracts REAL NOT NULL,
    model_prob REAL NOT NULL,
    yes_bid REAL,
    yes_ask REAL,
    is_maker INTEGER NOT NULL DEFAULT 1,
    fee_dollars REAL NOT NULL DEFAULT 0.0,
    fill_quality TEXT DEFAULT 'BENIGN',
    prev_hash TEXT NOT NULL,
    record_hash TEXT NOT NULL,
    FOREIGN KEY (lockbox_id) REFERENCES lockbox_runs(lockbox_id)
);

CREATE INDEX IF NOT EXISTS idx_lockbox_trades_run_date
    ON lockbox_shadow_trades(lockbox_id, target_date_lst);

CREATE TABLE IF NOT EXISTS lockbox_seals (
    lockbox_id TEXT PRIMARY KEY,
    manifest_hash TEXT NOT NULL,
    head_hash TEXT NOT NULL,
    records INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS lockbox_receipts (
    record_hash TEXT PRIMARY KEY,
    recorded_at TEXT NOT NULL
);
"""


def _utc(ts: str) -> datetime:
    instant = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if instant.tzinfo is None:
        raise ValueError("A timestamp with timezone is required")
    return instant.astimezone(timezone.utc)


def _manifest(run: sqlite3.Row) -> str:
    return compute_config_hash({key: run[key] for key in (
        "lockbox_id", "strategy_name", "git_commit", "config_hash", "freeze_date_utc",
        "target_forward_days", "target_city_days", "created_at_utc")})


def compute_config_hash(config_dict: dict[str, Any]) -> str:
    """Compute canonical deterministic SHA-256 hash of a strategy configuration dict."""
    canonical = json.dumps(config_dict, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def package_sources() -> dict[str, str]:
    """Bind dirty and untracked strategy code as well as committed files."""
    root = Path(__file__).resolve().parent
    files = sorted(root.rglob("*.py"))
    if not files or any(p.is_symlink() for p in files):
        raise ValueError("Cannot verify package source files")
    return {p.relative_to(root.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


def _sources_match(config: dict[str, Any]) -> bool:
    # Never open a path read from a ledger. Enumerate the current package.
    try:
        return isinstance(config, dict) and config.get("sources") == package_sources()
    except (ValueError, OSError):
        return False


def current_git_commit(repo_dir: Path | str | None = None) -> str:
    """Return current HEAD git SHA (or 'unknown' if outside a git worktree)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir) if repo_dir else None,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def _compute_trade_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LockboxGrade:
    lockbox_id: str
    strategy_name: str
    git_commit: str
    config_hash: str
    freeze_date_utc: str
    integrity_valid: bool
    in_sample_trades_excluded: int
    forward_trades_total: int
    forward_trades_settled: int
    forward_calendar_days: int
    forward_city_days: int
    target_forward_days: int
    target_city_days: int
    forward_deployed_dollars: float
    forward_net_pnl_dollars: float
    forward_roi_pct: float
    forward_win_rate_pct: float
    city_day_pnl_95pct_ci: tuple[float, float]
    benign_fills: int
    toxic_fills: int
    series_covered: tuple[str, ...]
    ready_for_promotion: bool
    blockers: tuple[str, ...]
    evidence_scope: str = ""
    capital_dollars: float | None = None
    required_cash_dollars: float | None = None
    settlement_daily_net: tuple[tuple[str, float], ...] = ()
    partial_day_net: float = 0.0
    committed_orders: int = 0
    pending_confirmations: int = 0
    verified_shadow_fills: int = 0
    manual_fills: int = 0
    signal_sweeps: int = 0
    missed_signal_slots: int = 0
    model_selected_orders: int = 0
    order_history_head: str = ""
    settled_scope: tuple[tuple[str, str, str], ...] = ()  # series, segment, book side


class LockboxLedger:
    """Append-only, hash-chained forward shadow validation ledger backed by SQLite."""

    def __init__(self, db_path: Path | str, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        if read_only:
            self.conn = readonly_snapshot(self.db_path)
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(LOCKBOX_SCHEMA_SQL + shadow_orders.SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> LockboxLedger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def freeze_candidate(
        self,
        *,
        strategy_name: str,
        config_dict: dict[str, Any],
        freeze_date_utc: str | None = None,
        git_commit: str | None = None,
        target_forward_days: int = 30,
        target_city_days: int = 1068,
    ) -> dict[str, Any]:
        """Freeze an immutable strategy snapshot with git commit + config hash."""
        now_iso = utc_now_iso()
        fdate = freeze_date_utc or now_iso[:10]
        if date.fromisoformat(fdate).isoformat() != now_iso[:10]:
            raise ValueError("A forward experiment must be frozen today in UTC")
        if any(type(x) is not int or x < 1 for x in (target_forward_days, target_city_days)):
            raise ValueError("Positive validation targets required")
        if config_dict.get("evidence_scope") in ("production_shadow", "production"):
            capital = config_dict.get("capital_dollars")
            if type(capital) not in (float, int) or not math.isfinite(capital) or capital <= 0:
                raise ValueError("Explicit positive starting capital required for capacity validation")
        if "selector" in config_dict:
            from kalshi_weather.pilot100 import forward
            if shadow_orders.encode(config_dict) != shadow_orders.encode(forward.config()):
                raise ValueError("Unrecognized pilot configuration")
        if config_dict.get("evidence_scope") == "production_shadow":
            config_dict = dict(config_dict, order_protocol=shadow_orders.PROTOCOL)
        sources = package_sources()
        if "sources" in config_dict and config_dict["sources"] != sources:
            raise ValueError("Candidate sources differ from the current package")
        config_dict = dict(config_dict, sources=sources)
        gcommit = git_commit or current_git_commit()
        chash = compute_config_hash(config_dict)
        cjson = json.dumps(config_dict, sort_keys=True, separators=(",", ":"), default=str)
        lid = f"lb2-{fdate.replace('-', '')}-{gcommit[:8]}-{chash[:16]}"

        with self.conn:
            created = self.conn.execute(
                """
                INSERT OR IGNORE INTO lockbox_runs (
                    lockbox_id, strategy_name, git_commit, config_hash, config_json,
                    freeze_date_utc, target_forward_days, target_city_days, status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
                """,
                (
                    lid,
                    strategy_name,
                    gcommit,
                    chash,
                    cjson,
                    fdate,
                    int(target_forward_days),
                    int(target_city_days),
                    now_iso,
                ),
            )
            row = self.conn.execute(
                "SELECT * FROM lockbox_runs WHERE lockbox_id = ?", (lid,)
            ).fetchone()
            if created.rowcount:
                digest = _manifest(row)
                if config_dict.get("order_protocol") == shadow_orders.PROTOCOL:
                    self.conn.execute("INSERT INTO lockbox_order_heads VALUES (?,?,0)",
                                      (lid, "ORDERS:" + digest))
                self.conn.execute("INSERT INTO lockbox_seals VALUES (?,?,?,0)",
                                  (lid, digest, "GENESIS:" + digest))
            elif (row["target_city_days"] != target_city_days or row["target_forward_days"] != target_forward_days
                  or row["strategy_name"] != strategy_name or row["config_hash"] != chash
                  or row["git_commit"] != gcommit or not self.verify_integrity(lid)):
                raise ValueError("Existing freeze differs or has invalid integrity")
        return dict(row)

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM lockbox_runs ORDER BY created_at_utc DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def _order_state(self, lockbox_id):
        run = self.conn.execute("SELECT * FROM lockbox_runs WHERE lockbox_id=?", (lockbox_id,)).fetchone()
        if run is None or run["status"] != "ACTIVE" or not self._verify_records(lockbox_id):
            raise ValueError("Missing, inactive or damaged forward experiment")
        cfg = json.loads(run["config_json"])
        if (cfg.get("evidence_scope") != "production_shadow"
                or cfg.get("order_protocol") != shadow_orders.PROTOCOL or not _sources_match(cfg)):
            raise ValueError("Wrong shadow scope, protocol or package sources")
        try:
            return shadow_orders.replay(self.conn, run, _manifest(run), _utc(utc_now_iso()))
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, sqlite3.Error, AttributeError) as exc:
            raise ValueError("Damaged forward experiment") from exc

    def freeze_pilot(self) -> dict:
        """Pin the public-data-only $100 temperature model. Never start a daemon."""
        from kalshi_weather.pilot100 import forward
        return self.freeze_candidate(strategy_name=forward.PROTOCOL, config_dict=forward.config())

    def commit_pilot_sweep(self, lockbox_id: str, weather_db: Path) -> dict:
        """Atomically record the public screen, refreshed books, model and all decisions."""
        from kalshi_weather.pilot100 import forward
        state = self._order_state(lockbox_id)
        if (state.account is None or state.pending or _utc(utc_now_iso()).date()<=state.freeze
                or weather_db.resolve()==self.db_path.resolve()):
            raise ValueError("Need an isolated post-freeze pilot with no outstanding confirmations")
        capture = forward.capture(weather_db,state.account,state.head)
        event = dict(kind="sweep", time=utc_now_iso(), capture=capture)
        key = shadow_orders.append(self.conn, lockbox_id, state, event, clock=utc_now_iso)
        return dict(sweep=key, observed_books=capture["observed_books"],
                    decisions=capture["decisions"], order_keys=list(state.pending),
                    actual_fills=False, live_authorized=False)

    def observe_pilot_settlement(self, lockbox_id: str, ticker: str) -> str | None:
        """Release matched collateral only on a verified final exchange receipt."""
        from kalshi_weather.pilot100 import forward
        state = self._order_state(lockbox_id)
        trades = [tr for tr in state.trades if tr["market_ticker"]==ticker]
        if (state.account is None or len(trades)!=1 or ticker in state.settlements
                or _utc(utc_now_iso())<_utc(trades[0]["close_time"])):
            raise ValueError("No outstanding closed pilot position for this ticker")
        receipt = forward.fetch_settlement(trades[0])
        if receipt is None:
            return None
        event = dict(kind="settle", time=utc_now_iso(), receipt=receipt)
        return shadow_orders.append(self.conn, lockbox_id, state, event, clock=utc_now_iso)

    def commit_shadow_order(self, lockbox_id: str, **order) -> str:
        """Seal an observed maker quote locally. No exchange order is submitted."""
        state = self._order_state(lockbox_id)
        if state.account is not None:
            raise ValueError("Pilot requires the complete strategy sweep")
        requested = utc_now_iso()
        market = shadow_orders.quote(order)
        order = dict(order, market=market, book_requested=requested, book_received=utc_now_iso(),
                     close_time=market["close_time"], yes_bid=float(market["yes_bid_dollars"]),
                     yes_ask=float(market["yes_ask_dollars"]))
        event = dict(kind="commit", time=utc_now_iso(), order=order)
        return shadow_orders.append(self.conn, lockbox_id, state, event, clock=utc_now_iso)

    def pending_shadow_orders(self, lockbox_id: str) -> dict[str, dict[str, str]]:
        """Recover open confirmations after restart, including missed deadlines."""
        state = self._order_state(lockbox_id)
        return {key: dict(market_ticker=q["market_ticker"],
                          confirm_from=(_utc(q["expires"])+timedelta(seconds=30)).isoformat(),
                          confirm_before=q["close_time"])
                for key, (q, *_) in state.pending.items()}

    def confirm_shadow_order(self, lockbox_id: str, key: str) -> str:
        """Fetch the entire expired window twice, including misses and partial fills."""
        state = self._order_state(lockbox_id)
        if key not in state.pending:
            raise ValueError("Unknown or already confirmed order")
        order = state.pending[key][0]
        requested = utc_now_iso()
        if not _utc(order["expires"])+timedelta(seconds=30) <= _utc(requested) < _utc(order["close_time"]):
            raise ValueError("Outside confirmation window")
        rows = shadow_orders.query(order)
        repeated = shadow_orders.query(order)
        event = dict(kind="confirm", key=key, requested=requested, time=utc_now_iso(), rows=rows,
                     repeat=hashlib.sha256(shadow_orders.encode(repeated).encode()).hexdigest())
        return shadow_orders.append(self.conn, lockbox_id, state, event, clock=utc_now_iso)

    def record_shadow_trade(
        self,
        *,
        lockbox_id: str,
        target_date_lst: str,
        market_ticker: str,
        series_ticker: str,
        station_icao: str,
        segment: str,
        side: str,
        limit_price: float,
        contracts: float,
        model_prob: float,
        yes_bid: float | None = None,
        yes_ask: float | None = None,
        is_maker: bool = True,
        fee_dollars: float = 0.0,
        fill_quality: str = "BENIGN",
        trade_ts_utc: str | None = None,
    ) -> str:
        """Record a manual diagnostic. This cannot establish execution for graduation."""
        received = utc_now_iso()
        ts = trade_ts_utc or received
        if (_utc(ts) > _utc(received) or date.fromisoformat(target_date_lst).isoformat() != target_date_lst
                or side not in ("bid", "ask") or not 0 < round(limit_price, 4) < 1
                or any(x is not None and not 0 <= x <= 1 for x in (yes_bid, yes_ask))
                or not 0 <= model_prob <= 1 or not math.isfinite(contracts) or round(contracts, 4) <= 0
                or not math.isfinite(fee_dollars) or fee_dollars < 0 or not station_icao.strip()
                or not market_ticker.strip()):
            raise ValueError("Invalid or future-dated shadow fill")
        run = self.conn.execute(
            "SELECT * FROM lockbox_runs WHERE lockbox_id = ?", (lockbox_id,)
        ).fetchone()
        if run is None:
            raise KeyError(f"Unknown lockbox_id: {lockbox_id}")

        seal = self.conn.execute("SELECT * FROM lockbox_seals WHERE lockbox_id=?", (lockbox_id,)).fetchone()
        if seal is None or seal["manifest_hash"] != _manifest(run) or run["status"] != "ACTIVE":
            raise ValueError("Missing or changed freeze. Create a fresh forward experiment.")
        if (hashlib.sha256(run["config_json"].encode()).hexdigest() != run["config_hash"]
                or not _sources_match(json.loads(run["config_json"]))):
            raise ValueError("Strategy sources or config changed since freeze")
        if json.loads(run["config_json"]).get("selector"):
            raise ValueError("Manual fills cannot enter a frozen pilot")
        prev_hash = seal["head_hash"]

        payload = {
            "recorded_at": received,
            "lockbox_id": lockbox_id,
            "trade_ts_utc": ts,
            "target_date_lst": target_date_lst,
            "market_ticker": market_ticker,
            "series_ticker": series_ticker,
            "station_icao": station_icao.upper(),
            "segment": segment,
            "side": side,
            "limit_price": round(float(limit_price), 4),
            "contracts": round(float(contracts), 4),
            "model_prob": round(float(model_prob), 5),
            "yes_bid": round(float(yes_bid), 4) if yes_bid is not None else None,
            "yes_ask": round(float(yes_ask), 4) if yes_ask is not None else None,
            "is_maker": 1 if is_maker else 0,
            "fee_dollars": round(float(fee_dollars), 5),
            "fill_quality": str(fill_quality).upper(),
        }
        rec_hash = _compute_trade_hash(prev_hash, payload)
        with self.conn:
            updated = self.conn.execute(
                "UPDATE lockbox_seals SET head_hash=?, records=records+1 WHERE lockbox_id=? AND head_hash=?",
                (rec_hash, lockbox_id, prev_hash))
            if updated.rowcount != 1:
                raise RuntimeError("Concurrent shadow append, retry against the latest head")
            self.conn.execute("INSERT INTO lockbox_receipts VALUES (?,?)", (rec_hash, received))
            self.conn.execute(
                """
                INSERT INTO lockbox_shadow_trades (
                    lockbox_id, trade_ts_utc, target_date_lst, market_ticker, series_ticker,
                    station_icao, segment, side, limit_price, contracts, model_prob,
                    yes_bid, yes_ask, is_maker, fee_dollars, fill_quality, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lockbox_id,
                    ts,
                    target_date_lst,
                    market_ticker,
                    series_ticker,
                    station_icao.upper(),
                    segment,
                    side,
                    payload["limit_price"],
                    payload["contracts"],
                    payload["model_prob"],
                    payload["yes_bid"],
                    payload["yes_ask"],
                    payload["is_maker"],
                    payload["fee_dollars"],
                    payload["fill_quality"],
                    prev_hash,
                    rec_hash,
                ),
            )
        return rec_hash

    def verify_integrity(self, lockbox_id: str) -> bool:
        """Check local consistency, including tail truncation. This is not an external signature."""
        if not self._verify_records(lockbox_id):
            return False
        run = self.conn.execute(
            "SELECT * FROM lockbox_runs WHERE lockbox_id = ?", (lockbox_id,)
        ).fetchone()
        try:
            if json.loads(run["config_json"]).get("order_protocol") == shadow_orders.PROTOCOL:
                shadow_orders.replay(self.conn, run, _manifest(run), _utc(utc_now_iso()))
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, sqlite3.Error, AttributeError):
            return False
        return True

    def _verify_records(self, lockbox_id: str) -> bool:
        run = self.conn.execute(
            "SELECT * FROM lockbox_runs WHERE lockbox_id = ?", (lockbox_id,)
        ).fetchone()
        if run is None:
            return False
        seal = self.conn.execute("SELECT * FROM lockbox_seals WHERE lockbox_id=?", (lockbox_id,)).fetchone()
        if (seal is None or seal["manifest_hash"] != _manifest(run)
                or hashlib.sha256(run["config_json"].encode()).hexdigest() != run["config_hash"]):
            return False
        expected_prev = "GENESIS:" + seal["manifest_hash"]
        rows = self.conn.execute(
            """SELECT * FROM lockbox_shadow_trades LEFT JOIN lockbox_receipts USING(record_hash)
               WHERE lockbox_id = ? ORDER BY seq_id ASC""",
            (lockbox_id,),
        ).fetchall()
        for r in rows:
            if str(r["prev_hash"]) != expected_prev:
                return False
            payload = {
                "recorded_at": r["recorded_at"],
                "lockbox_id": str(r["lockbox_id"]),
                "trade_ts_utc": str(r["trade_ts_utc"]),
                "target_date_lst": str(r["target_date_lst"]),
                "market_ticker": str(r["market_ticker"]),
                "series_ticker": str(r["series_ticker"]),
                "station_icao": str(r["station_icao"]),
                "segment": str(r["segment"]),
                "side": str(r["side"]),
                # Hash the exact values grading will consume. Re-rounding here
                # would conceal edits below the original input precision.
                "limit_price": r["limit_price"],
                "contracts": r["contracts"],
                "model_prob": r["model_prob"],
                "yes_bid": r["yes_bid"],
                "yes_ask": r["yes_ask"],
                "is_maker": r["is_maker"],
                "fee_dollars": r["fee_dollars"],
                "fill_quality": str(r["fill_quality"]),
            }
            recomputed = _compute_trade_hash(expected_prev, payload)
            if recomputed != str(r["record_hash"]):
                return False
            expected_prev = recomputed
        if len(rows) != seal["records"] or expected_prev != seal["head_hash"]:
            return False
        return True

    def grade(
        self,
        lockbox_id: str,
        *,
        outcomes_by_ticker: dict[str, str] | None = None,
    ) -> LockboxGrade:
        """Verify and grade orders and settlements from a single consistent snapshot."""
        own_snapshot = not self.conn.in_transaction
        if own_snapshot:
            self.conn.execute("BEGIN")
        try:
            return self._grade(lockbox_id, outcomes_by_ticker)
        finally:
            if own_snapshot:
                self.conn.rollback()

    def _grade(self, lockbox_id: str, outcomes_by_ticker: dict[str, str] | None) -> LockboxGrade:
        run_row = self.conn.execute(
            "SELECT * FROM lockbox_runs WHERE lockbox_id = ?", (lockbox_id,)
        ).fetchone()
        if run_row is None:
            raise KeyError(f"Unknown lockbox_id: {lockbox_id}")
        run = dict(run_row)
        freeze_date = str(run["freeze_date_utc"])
        integrity_ok = self._verify_records(lockbox_id)
        now = _utc(utc_now_iso())
        config = json.loads(run["config_json"]) if integrity_ok else {}
        state = None
        if config.get("order_protocol") == shadow_orders.PROTOCOL:
            try:
                state = shadow_orders.replay(self.conn, run, _manifest(run), now)
            except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, sqlite3.Error, AttributeError):
                integrity_ok = False
        official: dict[str, sqlite3.Row] = {}
        ambiguous = set()

        outcomes: dict[str, str] = {}
        if outcomes_by_ticker is not None:
            outcomes = {k: str(v).lower() for k, v in outcomes_by_ticker.items()}
        elif state and state.account is not None:
            # Only receipts sealed into this run may pay its positions. Shared
            # historical tables may contain settlements learned much later.
            official = state.settlements
            outcomes = {tk:row["result"] for tk,row in official.items()}
        else:
            # Pull official settled outcomes from `settlements` table if present in same DB
            tbl = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='settlements'"
            ).fetchone()
            if tbl is not None:
                for sr in self.conn.execute(
                    """SELECT * FROM settlements WHERE result IN ('yes', 'no')"""
                ).fetchall():
                    if str(sr["market_ticker"]) in official:
                        ambiguous.add(str(sr["market_ticker"]))
                    outcomes[str(sr["market_ticker"])] = str(sr["result"]).lower()
                    official[str(sr["market_ticker"])] = sr

        trades = self.conn.execute(
            """SELECT * FROM lockbox_shadow_trades LEFT JOIN lockbox_receipts USING(record_hash)
               WHERE lockbox_id = ? ORDER BY seq_id ASC""",
            (lockbox_id,),
        ).fetchall()

        manual_count = len(trades)
        if state:
            trades.extend(state.trades)
        in_sample_excluded = 0
        forward_total = 0
        forward_settled = 0
        wins = 0
        deployed = 0.0
        net_pnl = 0.0
        benign = 0
        toxic = 0
        forward_days: set[str] = set()
        pnl_by_city_day: dict[tuple[str, str], float] = defaultdict(float)
        by_settlement = defaultdict(Decimal)
        cash_events = list(state.reservations) if state else []
        series_set: set[str] = set()
        settled_scope: set[tuple[str, str, str]] = set()

        for tr in trades:
            tdate = str(tr["target_date_lst"])
            if not tr["recorded_at"]:
                in_sample_excluded += 1
                continue
            trade_time = _utc(tr["trade_ts_utc"])
            receipt = _utc(tr["recorded_at"])
            if (tdate <= freeze_date or trade_time.date().isoformat() <= freeze_date
                    or not _utc(run["created_at_utc"]) <= trade_time <= receipt <= now):
                in_sample_excluded += 1
                continue
            forward_total += 1
            if str(tr["fill_quality"]).upper() == "TOXIC":
                toxic += 1
            elif str(tr["fill_quality"]).upper() == "BENIGN":
                benign += 1

            tk = str(tr["market_ticker"])
            res = outcomes.get(tk)
            if res not in ("yes", "no") or tk in ambiguous:
                continue
            if outcomes_by_ticker is None:
                row = official[tk]
                if "order_key" in tr.keys() and not shadow_orders.valid_settlement(tr, row):
                    continue
                if (row["target_date"] != tdate or row["station_icao"] != tr["station_icao"]
                        or not all(row[k] for k in ("close_time", "settlement_ts", "fetched_at"))
                        or not receipt < _utc(row["close_time"]) <= _utc(row["settlement_ts"])
                        <= _utc(row["fetched_at"]) <= now):
                    continue

            forward_settled += 1
            forward_days.add(trade_time.date().isoformat())
            series_set.add(str(tr["series_ticker"]))
            side = str(tr["side"]).lower()
            if outcomes_by_ticker is None and "order_key" in tr.keys():
                settled_scope.add((tr["series_ticker"], tr["segment"], side))
            px = float(tr["limit_price"])
            qty = float(tr["contracts"])
            fee = float(tr["fee_dollars"])
            cost_pc = px if side == "bid" else (1.0 - px)
            cost = qty * cost_pc + fee
            won = (res == "yes" and side == "bid") or (res == "no" and side == "ask")
            payout = qty if won else 0.0
            pnl = payout - cost
            if won:
                wins += 1
            deployed += cost
            net_pnl += pnl
            pnl_by_city_day[(str(tr["station_icao"]), tdate)] += pnl
            if outcomes_by_ticker is None:
                units, price = Decimal(str(qty)), Decimal(str(px))
                debit = units * (price if side == "bid" else 1-price) + Decimal(str(fee))
                credit = units if won else Decimal(0)
                # Attribute P&L to the official UTC settlement date. Enforce a
                # separate cash clock so proceeds cannot finance earlier orders.
                by_settlement[_utc(row["settlement_ts"]).date()] += credit-debit
                if "order_key" not in tr.keys():
                    cash_events.append((trade_time, 0, debit))
                cash_events.append((_utc(row["fetched_at"])+timedelta(seconds=1), 1, -credit))

        ci = bootstrap_ci(list(pnl_by_city_day.values())) if len(pnl_by_city_day) >= 2 else (0.0, 0.0)
        roi_pct = (net_pnl / deployed * 100.0) if deployed > 0 else 0.0
        win_rate_pct = (wins / forward_settled * 100.0) if forward_settled > 0 else 0.0

        blockers: list[str] = []
        scope = config.get("evidence_scope", "") if isinstance(config, dict) else ""
        missed_slots = 0
        if state and state.account is not None:
            from kalshi_weather.pilot100 import forward
            missed_slots = forward.coverage(state,now)["missed_slots"]
            if missed_slots:
                blockers.append(f"Missing {missed_slots} scheduled model sweeps.")
        if scope == "production_shadow":
            if state is None or not state.orders or manual_count:
                blockers.append("Production shadow requires precommitted orders with confirmed public trades. Manual fills are diagnostic only.")
            if not state or not state.sweeps or state.account is None:
                blockers.append("No complete model sweep. Caller-selected orders are diagnostic only.")
            if state and state.pending:
                blockers.append("Every shadow order requires confirmation, including unfilled orders.")
        if scope == "production":
            blockers.append("Shadow records cannot certify actual production executions.")
        capital = config.get("capital_dollars") if isinstance(config, dict) else None
        if type(capital) not in (int, float) or not math.isfinite(capital) or capital <= 0:
            capital = None
        daily = ()
        required = None
        if integrity_ok and outcomes_by_ticker is None and forward_settled == forward_total:
            drawn = peak = Decimal(0)
            for _, _, delta in sorted(cash_events):
                drawn += delta
                peak = max(peak, drawn)
            required = float(peak)
            first = date.fromisoformat(freeze_date) + timedelta(days=1)
            daily = tuple((day.isoformat(), float(by_settlement[day]))
                          for day in (first + timedelta(days=i) for i in range((now.date()-first).days)))
            if capital is not None and peak > Decimal(str(capital)):
                blockers.append("Orders required more cash than the frozen starting capital.")
        if state and state.account is not None and outcomes_by_ticker is None:
            if (abs(float(state.account["equity"]) - 100 - net_pnl) > 1e-7
                    or len(state.settlements) != forward_settled):
                blockers.append("Replayed pilot equity and official settlements disagree.")
        if not _sources_match(config):
            blockers.append("Missing or changed frozen package sources.")
        if isinstance(config, dict) and (config.get("evidence_scope") == "isolated_demo"
                                        or config.get("live_authorized") is False):
            blockers.append("Demo or research evidence cannot authorize production.")
        if len(pnl_by_city_day) < 2:
            blockers.append("Too few city-days to estimate a confidence interval.")
        if outcomes_by_ticker is not None:
            blockers.append("Supplied outcomes are diagnostic only. Official settlement timestamps required.")
        if forward_settled != forward_total:
            blockers.append("Unresolved trades or missing evidence of pre-close recording.")
        if run["status"] != "ACTIVE":
            blockers.append("Inactive experiment")
        if not integrity_ok:
            blockers.append("Unsealed legacy run or inconsistent manifest, receipts, or trade chain")
        if len(forward_days) < int(run["target_forward_days"]):
            blockers.append(
                f"Forward calendar days {len(forward_days)} < required {int(run['target_forward_days'])}"
            )
        if len(pnl_by_city_day) < int(run["target_city_days"]):
            blockers.append(
                f"Forward city-days {len(pnl_by_city_day)} < statistical power target {int(run['target_city_days'])}"
            )
        if ci[0] <= 0.0:
            blockers.append(
                f"Forward city-day 95% CI lower bound ({ci[0]:+.4f}) is not strictly positive"
            )
        if net_pnl <= 0.0:
            blockers.append(f"Forward net PnL (${net_pnl:+.2f}) is not positive")

        return LockboxGrade(
            lockbox_id=lockbox_id,
            strategy_name=str(run["strategy_name"]),
            git_commit=str(run["git_commit"]),
            config_hash=str(run["config_hash"]),
            freeze_date_utc=freeze_date,
            integrity_valid=integrity_ok,
            in_sample_trades_excluded=in_sample_excluded,
            forward_trades_total=forward_total,
            forward_trades_settled=forward_settled,
            forward_calendar_days=len(forward_days),
            forward_city_days=len(pnl_by_city_day),
            target_forward_days=int(run["target_forward_days"]),
            target_city_days=int(run["target_city_days"]),
            forward_deployed_dollars=round(deployed, 2),
            forward_net_pnl_dollars=round(net_pnl, 2),
            forward_roi_pct=round(roi_pct, 2),
            forward_win_rate_pct=round(win_rate_pct, 2),
            city_day_pnl_95pct_ci=(round(ci[0], 4), round(ci[1], 4)),
            benign_fills=benign,
            toxic_fills=toxic,
            series_covered=tuple(sorted(series_set)),
            ready_for_promotion=len(blockers) == 0,
            blockers=tuple(blockers),
            evidence_scope=scope,
            capital_dollars=capital,
            required_cash_dollars=required,
            settlement_daily_net=daily,
            partial_day_net=float(by_settlement[now.date()]),
            committed_orders=state.orders if state else 0,
            pending_confirmations=len(state.pending) if state else 0,
            verified_shadow_fills=len(state.trades) if state else 0,
            manual_fills=manual_count,
            signal_sweeps=state.sweeps if state else 0,
            missed_signal_slots=missed_slots,
            model_selected_orders=state.orders if state and state.account is not None else 0,
            order_history_head=state.head if state and integrity_ok else "",
            settled_scope=tuple(sorted(settled_scope)) if integrity_ok else (),
        )
