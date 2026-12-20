"""Build a longer full-universe public trade tape for scaled-capacity research.

Read-only. Copies the live ledger into a research snapshot, then fetches
credential-free public trades for settled weather markets. Does not trade.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from kalshi_weather.pilot100.inputs import epoch
from kalshi_weather.pilot100.tape import fetch, write_json
from kalshi_weather.config import DEFAULT_PUBLIC_MARKET_DATA_BASE_URL as PUBLIC
from kalshi_weather.http_client import RateLimitedHttpClient
from kalshi_weather.tape_backtest import load_local_public_tape

LIVE_LEDGER = Path("data/live_prod/ledger.sqlite")
SNAPSHOT = Path("data/research/live_snapshot_long.sqlite")
CACHE_DIR = Path("data/research/long_tape_cache")
TAPE_OUT = Path("data/research/long_public_tape.json")
START_DATE = "2026-12-08"
END_DATE = "2026-12-18"


def backup_snapshot(src: Path = LIVE_LEDGER, dst: Path = SNAPSHOT) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        dest = sqlite3.connect(dst)
        try:
            source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()
    return dst


def settled_windows(db_path: Path) -> list[tuple[str, int, int, str]]:
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT s.market_ticker, m.open_time, m.close_time, s.target_date
            FROM settlements s
            JOIN markets m ON m.ticker = s.market_ticker
            WHERE s.target_date BETWEEN ? AND ?
              AND (
                    s.series_ticker LIKE 'KXHIGH%'
                 OR s.series_ticker LIKE 'KXLOWT%'
                 OR s.series_ticker = 'KXRAIN'
              )
            ORDER BY s.market_ticker
            """,
            (START_DATE, END_DATE),
        ).fetchall()
    finally:
        conn.close()
    out: list[tuple[str, int, int, str]] = []
    for ticker, open_time, close_time, target_date in rows:
        start = int(epoch(open_time))
        end = int(epoch(close_time))
        if end < start:
            raise ValueError(f"Invalid market window for {ticker}")
        out.append((str(ticker), start, end, str(target_date)))
    return out


def fetch_tape(*, min_interval_seconds: float = 0.45, limit: int | None = None) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    windows = settled_windows(SNAPSHOT)
    if limit is not None:
        windows = windows[:limit]
    tape: dict[str, list[list[Any]]] = {}
    fetched = 0
    cached = 0
    t0 = time.time()
    with RateLimitedHttpClient(user_agent="weather-scale-research/1", min_interval_seconds=min_interval_seconds) as client:
        cutoff = epoch(client.get_json(PUBLIC + "/historical/cutoff")["trades_created_ts"])
        for i, (ticker, start, end, target_date) in enumerate(windows, start=1):
            path = CACHE_DIR / f"{ticker}.json"
            if path.exists():
                doc = json.loads(path.read_text(encoding="utf-8"))
                if [doc.get("ticker"), doc.get("start"), doc.get("end")] != [ticker, start, end]:
                    raise ValueError(f"Cache window mismatch for {ticker}")
                rows = doc["trades"]
                cached += 1
            else:
                rows = fetch(client, ticker, start, end, cutoff)
                write_json(path, {"ticker": ticker, "start": start, "end": end, "target_date": target_date, "trades": rows})
                fetched += 1
            tape[ticker] = rows
            if i % 50 == 0 or i == len(windows):
                prints = sum(len(v) for v in tape.values())
                print(
                    f"{i}/{len(windows)} cached={cached} fetched={fetched} "
                    f"prints={prints} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    local = load_local_public_tape()
    merged = {tk: list(rows) for tk, rows in tape.items()}
    for ticker, rows in local.items():
        if ticker not in merged:
            continue
        seen = {str(row[4]) for row in merged[ticker]}
        extra = [row for row in rows if str(row[4]) not in seen]
        if extra:
            merged[ticker] = sorted(merged[ticker] + extra)
    payload = {
        "start_date": START_DATE,
        "end_date": END_DATE,
        "tickers": len(merged),
        "prints": sum(len(v) for v in merged.values()),
        "trades": merged,
    }
    TAPE_OUT.write_text(json.dumps(payload), encoding="utf-8")
    print(f"wrote {TAPE_OUT} tickers={payload['tickers']} prints={payload['prints']}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-only", action="store_true")
    parser.add_argument("--skip-backup", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-interval", type=float, default=0.45)
    args = parser.parse_args()
    if not args.skip_backup:
        print(f"backing up {LIVE_LEDGER} -> {SNAPSHOT}", flush=True)
        backup_snapshot()
        print(f"snapshot bytes={SNAPSHOT.stat().st_size}", flush=True)
    if args.backup_only:
        return
    fetch_tape(min_interval_seconds=args.min_interval, limit=args.limit)


if __name__ == "__main__":
    main()
