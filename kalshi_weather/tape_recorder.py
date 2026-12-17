"""Continuous read-only public WebSocket orderbook & trade tape recorder and reader.

Captures real-time top-N orderbook snapshots/deltas, ticker updates, and trade prints for all
active Kalshi weather markets into daily-partitioned JSONL files (`YYYY-MM-DD/tape.jsonl`),
unlocking honest FIFO queue-position microstructure backtesting without touching trading APIs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from kalshi_weather.config import DEFAULT_PUBLIC_MARKET_DATA_BASE_URL
from kalshi_weather.kalshi_public import KalshiPublicClient
from kalshi_weather.kalshi_ws import (
    KalshiWebSocketClient,
    LiveOrderbookState,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TapeEvent:
    """Single normalized microstructure event stored on the market tape."""

    ts_ms: int
    ts_utc: str
    event_type: str  # "orderbook_snapshot", "orderbook_delta", "ticker", "trade"
    market_ticker: str
    payload: dict[str, Any]
    top_yes_bids: list[list[float]] | None = None
    top_yes_asks: list[list[float]] | None = None
    best_yes_bid: float | None = None
    best_yes_ask: float | None = None
    connection_id: str | None = None
    sid: int | None = None
    seq: int | None = None
    sending_ts_ms: int | None = None

    def to_json_line(self) -> str:
        return json.dumps(
            {
                "ts_ms": self.ts_ms,
                "ts_utc": self.ts_utc,
                "event_type": self.event_type,
                "market_ticker": self.market_ticker,
                "best_yes_bid": self.best_yes_bid,
                "best_yes_ask": self.best_yes_ask,
                "top_yes_bids": self.top_yes_bids,
                "top_yes_asks": self.top_yes_asks,
                "payload": self.payload,
                "connection_id": self.connection_id,
                "sid": self.sid,
                "seq": self.seq,
                "sending_ts_ms": self.sending_ts_ms,
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> TapeEvent:
        if (not isinstance(row, dict) or type(row.get("ts_ms")) is not int
                or row["ts_ms"] < 0 or not isinstance(row.get("payload"), dict)
                or not isinstance(row.get("market_ticker"), str) or not row["market_ticker"]
                or row.get("event_type") not in ("orderbook_snapshot","orderbook_delta","ticker","trade")):
            raise ValueError("Invalid tape record")
        return cls(
            ts_ms=row["ts_ms"],
            connection_id=row.get("connection_id"),
            sid=row.get("sid"),
            seq=row.get("seq"),
            sending_ts_ms=row.get("sending_ts_ms"),
            ts_utc=str(row.get("ts_utc") or ""),
            event_type=str(row["event_type"]),
            market_ticker=str(row["market_ticker"]),
            payload=dict(row.get("payload") or {}),
            top_yes_bids=row.get("top_yes_bids"),
            top_yes_asks=row.get("top_yes_asks"),
            best_yes_bid=row.get("best_yes_bid"),
            best_yes_ask=row.get("best_yes_ask"),
        )


class PublicTapeRecorder:
    """Lightweight read-only WebSocket tape recorder for public Kalshi weather orderbooks & trades."""

    def __init__(
        self,
        *,
        output_dir: Path | str = Path("./data/tape"),
        market_data_base_url: str = DEFAULT_PUBLIC_MARKET_DATA_BASE_URL,
        depth: int = 5,
        ws_url_override: str | None = None,
        api_key_id: str | None = None,
        private_key_path: Path | str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.market_data_base_url = market_data_base_url
        self.depth = max(1, int(depth))
        self.events_written = 0
        self._current_day: str | None = None
        self._fp: Any = None

        self.ws_client = KalshiWebSocketClient(
            public_market_data_url=market_data_base_url if ws_url_override is None else None,
            ws_url_override=ws_url_override,
            api_key_id=api_key_id,
            private_key_path=private_key_path,
            on_market_event=self._on_market_event,
        )

    def _ensure_file(self, day_utc: str) -> Any:
        if self._current_day != day_utc or self._fp is None:
            if self._fp is not None:
                self._fp.close()
            day_dir = self.output_dir / day_utc
            day_dir.mkdir(parents=True, exist_ok=True)
            self._fp = (day_dir / "tape.jsonl").open("a", encoding="utf-8")
            self._current_day = day_utc
        return self._fp

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            finally:
                self._fp = None
                self._current_day = None

    def _on_market_event(self, data: dict[str, Any]) -> None:
        mtype = str(data.get("type") or "")
        if mtype not in ("orderbook_snapshot", "orderbook_delta", "ticker", "trade"):
            return
        msg = data.get("msg")
        if not isinstance(msg, dict):
            return
        tk = str(msg.get("market_ticker") or "")
        if not tk:
            return

        now_dt = datetime.now(timezone.utc)
        ts_ms = int(now_dt.timestamp() * 1000)
        ts_utc = now_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        day_utc = now_dt.strftime("%Y-%m-%d")

        # Called after the client has applied this event to the local book.
        book: LiveOrderbookState | None = self.ws_client.books.get(tk)
        top_bids = None
        top_asks = None
        best_bid = None
        best_ask = None
        if book is not None:
            lvls = book.top_levels(depth=self.depth)
            top_bids = lvls["yes_bids"]
            top_asks = lvls["yes_asks"]
            best_bid = book.best_yes_bid
            best_ask = book.best_yes_ask

        ev = TapeEvent(
            ts_ms=ts_ms,
            ts_utc=ts_utc,
            event_type=mtype,
            market_ticker=tk,
            payload=msg,
            connection_id=self.ws_client.connection_id,
            sid=data.get("sid"),
            seq=data.get("seq"),
            sending_ts_ms=data.get("sending_ts_ms"),
            top_yes_bids=top_bids,
            top_yes_asks=top_asks,
            best_yes_bid=best_bid,
            best_yes_ask=best_ask,
        )
        fp = self._ensure_file(day_utc)
        fp.write(ev.to_json_line() + "\n")
        fp.flush()
        self.events_written += 1

    def discover_active_weather_tickers(self, series_tickers: Sequence[str]) -> list[str]:
        """Discover all currently open weather market tickers via read-only public REST API."""
        tickers: list[str] = []
        with KalshiPublicClient(base_url=self.market_data_base_url) as pub:
            for st in series_tickers:
                try:
                    mkts = pub.list_markets(series_ticker=st, status="open", limit=200, max_pages=2)
                    for m in mkts:
                        tk = str(m.get("ticker") or "")
                        if tk:
                            tickers.append(tk)
                except Exception as exc:
                    logger.warning("Tape discovery failed for %s: %s", st, exc)
        return sorted(set(tickers))

    async def record(
        self,
        *,
        market_tickers: Sequence[str],
        duration_seconds: float | None = None,
        channels: Sequence[str] = ("orderbook_delta", "ticker", "trade"),
    ) -> dict[str, Any]:
        """Stream public orderbook + trade channels and persist continuously to daily partitioned JSONL."""
        started = time.monotonic()
        try:
            if duration_seconds is not None:
                await self.ws_client.stream_once(
                    market_tickers=market_tickers,
                    channels=channels,
                    max_seconds=max(0.5, float(duration_seconds)),
                )
            else:
                await self.ws_client.run_forever(
                    market_tickers=market_tickers,
                    channels=channels,
                )
        finally:
            self.close()
        return {
            "tickers_subscribed": len(market_tickers),
            "events_written": self.events_written,
            "messages_received": self.ws_client.messages_received,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "output_dir": str(self.output_dir),
        }


def iter_tape_events(
    tape_dir: Path | str,
    *,
    market_ticker: str | None = None,
    start_ts_ms: int | None = None,
    end_ts_ms: int | None = None,
) -> Iterator[TapeEvent]:
    """Chronologically stream recorded `TapeEvent` records from daily-partitioned JSONL files."""
    root = Path(tape_dir)
    files = sorted(root.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL tape under {root}")
    previous = -1
    for fp_path in files:
        with fp_path.open("r", encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    event = TapeEvent.from_dict(json.loads(line))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid tape at {fp_path} line {number}") from exc
                ts_ms = event.ts_ms
                if ts_ms < previous:
                    raise ValueError(f"Tape clock reversed at {fp_path} line {number}")
                previous = ts_ms
                if market_ticker is not None and event.market_ticker != market_ticker:
                    continue
                if start_ts_ms is not None and ts_ms < start_ts_ms:
                    continue
                if end_ts_ms is not None and ts_ms > end_ts_ms:
                    continue
                yield event
