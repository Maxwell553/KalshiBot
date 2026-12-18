"""Kalshi V2 WebSocket client, live orderbook reconstructor,
real-time adverse-selection supervisor, and weather-event cancel triggers.

Zero external dependencies beyond stdlib (`asyncio`, `ssl`, `struct`, `hashlib`, `threading`)
and existing `cryptography` signing (`sign_kalshi_request`). Enforces `assert_trading_url_allowed`
on every authenticated trading connection so demo-only / two-key production host locks can never
be bypassed.

Hardened RFC 6455 & Kalshi V2 protocol features:
- Full fragmented frame reassembly (FIN=0 + continuation frames, interleaved control frames)
- Active Ping/Pong heartbeat watchdog with dead-connection timeout detection
- Protected streams discard the entire connection on a depth gap and require fresh snapshots
- Jittered exponential-backoff reconnects with automatic channel resubscription
- Public market channels (`orderbook_delta`, `ticker`, `trade`) and private account channels
  (`fill`, `user_orders`)
- Background `LiveExecutionSupervisor` thread for tracked cancellation requests
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import random
import ssl
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence
from urllib.parse import urlparse

from kalshi_weather import order_receipts
from kalshi_weather.ws_protection import ProtectedStream
from kalshi_weather.config import ALLOWED_DEMO_HOSTS, ALLOWED_PROD_HOSTS, SafetyLimits
from kalshi_weather.kalshi_demo import load_private_key, sign_kalshi_request
from kalshi_weather.safety import SafetyViolationError, assert_trading_url_allowed

logger = logging.getLogger(__name__)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_PATH = "/trade-api/ws/v2"
WS_HOSTS = {
    "external-api.demo.kalshi.co": "external-api-ws.demo.kalshi.co",
    "external-api.kalshi.com": "external-api-ws.kalshi.com",
    "demo-api.kalshi.co": "demo-api.kalshi.co",
    "api.elections.kalshi.com": "api.elections.kalshi.com",
}
MAX_WS_MESSAGE_BYTES = 16 * 1024 * 1024  # 16 MB safety ceiling against malformed frames


def trading_rest_to_ws_url(trading_base_url: str, limits: SafetyLimits) -> str:
    """Convert a verified Kalshi REST trading base URL into its matching WSS v2 URL.

    Strictly enforces `assert_trading_url_allowed` before constructing the WebSocket URL.
    """
    assert_trading_url_allowed(trading_base_url, limits)
    parsed = urlparse(trading_base_url.strip())
    host = parsed.hostname or ""
    if parsed.port not in (None, 443) or host not in WS_HOSTS:
        raise SafetyViolationError("Unknown Kalshi trading stream endpoint")
    return f"wss://{WS_HOSTS[host]}{WS_PATH}"


def public_rest_to_ws_url(market_data_base_url: str) -> str:
    """Convert a verified Kalshi read-only public market-data REST URL into its WSS v2 URL."""
    parsed = urlparse(market_data_base_url.strip())
    if parsed.scheme != "https":
        raise SafetyViolationError(f"Refusing non-HTTPS public market data URL: {market_data_base_url!r}")
    host = (parsed.hostname or "").lower()
    if host not in (ALLOWED_PROD_HOSTS | ALLOWED_DEMO_HOSTS):
        raise SafetyViolationError(
            f"Refusing non-Kalshi public market data host {host!r} for read-only WS stream."
        )
    if parsed.username is not None or parsed.password is not None or parsed.port not in (None, 443):
        raise SafetyViolationError("Invalid Kalshi public stream endpoint")
    return f"wss://{WS_HOSTS[host]}{WS_PATH}"


def _parse_px_dollars(raw_dollars: Any = None, raw_cents: Any = None) -> float | None:
    if raw_dollars is not None:
        try:
            v = float(raw_dollars)
            if 0.0 <= v <= 1.0:
                return round(v, 4)
        except (TypeError, ValueError):
            pass
    if raw_cents is not None:
        try:
            v = float(raw_cents)
            if v >= 1.0:
                v = v / 100.0
            if 0.0 <= v <= 1.0:
                return round(v, 4)
        except (TypeError, ValueError):
            pass
    return None


@dataclass
class LiveOrderbookState:
    """Incremental Kalshi binary orderbook state reconstructed from snapshot + deltas + ticker + trades."""

    market_ticker: str
    yes_bids: dict[float, float] = field(default_factory=dict)  # yes_px -> qty
    no_bids: dict[float, float] = field(default_factory=dict)  # no_px -> qty (implies YES ask = 1 - no_px)
    ticker_yes_bid: float | None = None
    ticker_yes_ask: float | None = None
    last_price: float | None = None
    last_volume: float | None = None
    last_trade_side: str | None = None
    has_snapshot: bool = False
    last_update_mono: float = 0.0
    mid_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=120))
    vol_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=120))
    trade_history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=200))

    def apply_snapshot(self, msg: dict[str, Any], *, now_mono: float | None = None) -> None:
        """Load full `orderbook_snapshot` payload (supports both cents and `*_dollars_fp` arrays)."""
        def levels(side):
            name = next((k for k in (side+"_dollars_fp", side+"_dollars", side) if k in msg), side)
            out = {}
            for level in msg.get(name) or []:
                if not isinstance(level,(list,tuple)) or len(level)!=2:
                    raise ValueError("Malformed orderbook level")
                px = (_parse_px_dollars(raw_cents=level[0]) if name == side
                      else _parse_px_dollars(raw_dollars=level[0]))
                qty = float(level[1])
                if (px is None or not 0 < px < 1 or px in out or not math.isfinite(qty)
                        or qty <= 0 or any(type(x) is bool for x in level)):
                    raise ValueError("Invalid orderbook price or quantity")
                out[px] = qty
            return out

        self.yes_bids, self.no_bids = levels("yes"), levels("no")
        self.ticker_yes_bid = self.ticker_yes_ask = None
        self.has_snapshot = True
        self._record_mid(now_mono or time.monotonic())

    def apply_delta(self, msg: dict[str, Any], *, now_mono: float | None = None) -> None:
        """Apply incremental `orderbook_delta` update to YES or NO side."""
        side = str(msg.get("side") or "").lower()
        px = _parse_px_dollars(
            raw_dollars=msg.get("price_dollars"),
            raw_cents=msg.get("price"),
        )
        raw_delta = msg.get("delta_fp") if msg.get("delta_fp") is not None else msg.get("delta")
        if (px is None or not 0 < px < 1 or raw_delta is None or type(raw_delta) is bool
                or side not in ("yes","no")):
            raise ValueError("Invalid depth delta")
        delta = float(raw_delta)
        key = px
        book = self.yes_bids if side == "yes" else self.no_bids
        new_qty = book.get(key, 0.0) + delta
        if not math.isfinite(new_qty) or new_qty < -1e-6:
            raise ValueError("Inconsistent orderbook depth")
        if new_qty <= 1e-6:
            book.pop(key, None)
        else:
            book[key] = round(new_qty, 4)
        self._record_mid(now_mono or time.monotonic())

    def apply_ticker(self, msg: dict[str, Any], *, now_mono: float | None = None) -> None:
        """Apply `ticker` top-of-book & cumulative volume update."""
        t = now_mono or time.monotonic()
        yb = _parse_px_dollars(msg.get("yes_bid_dollars"), msg.get("yes_bid"))
        ya = _parse_px_dollars(msg.get("yes_ask_dollars"), msg.get("yes_ask"))
        lp = _parse_px_dollars(msg.get("price_dollars"), msg.get("price"))
        if yb is not None:
            self.ticker_yes_bid = round(yb, 4)
        if ya is not None:
            self.ticker_yes_ask = round(ya, 4)
        if lp is not None:
            self.last_price = round(lp, 4)

        raw_vol = msg.get("volume_fp") if msg.get("volume_fp") is not None else msg.get("volume")
        if raw_vol is not None:
            try:
                v = float(raw_vol)
                if self.last_volume is not None and v > self.last_volume:
                    self.vol_history.append((t, v - self.last_volume))
                self.last_volume = v
            except (TypeError, ValueError):
                pass
        self._record_mid(t)

    def apply_trade(self, msg: dict[str, Any], *, now_mono: float | None = None) -> None:
        """Apply public `trade` print update (records trade tape & real-time burst volume)."""
        t = now_mono or time.monotonic()
        yp = _parse_px_dollars(msg.get("yes_price_dollars"), msg.get("yes_price"))
        if yp is None:
            np = _parse_px_dollars(msg.get("no_price_dollars"), msg.get("no_price"))
            yp = round(1.0 - np, 4) if np is not None else None
        raw_cnt = msg.get("count_fp") if msg.get("count_fp") is not None else msg.get("count")
        try:
            cnt = float(raw_cnt) if raw_cnt is not None else 0.0
        except (TypeError, ValueError):
            cnt = 0.0
        taker_side = str(msg.get("taker_side") or msg.get("side") or "").lower() or None
        if yp is not None:
            self.last_price = round(yp, 4)
        if taker_side:
            self.last_trade_side = taker_side
        if cnt > 0.0:
            self.vol_history.append((t, cnt))
        self.trade_history.append(
            {
                "mono": t,
                "yes_price": yp,
                "count": cnt,
                "taker_side": taker_side,
                "ts": msg.get("ts") or msg.get("created_time"),
            }
        )
        self.last_update_mono = t

    @property
    def best_yes_bid(self) -> float | None:
        if self.yes_bids:
            return max(self.yes_bids.keys())
        return None if self.has_snapshot else self.ticker_yes_bid

    @property
    def best_yes_bid_size(self) -> float | None:
        if self.yes_bids:
            return self.yes_bids[max(self.yes_bids.keys())]
        return None

    @property
    def best_yes_ask(self) -> float | None:
        if self.no_bids:
            return round(1.0 - max(self.no_bids.keys()), 4)
        return None if self.has_snapshot else self.ticker_yes_ask

    @property
    def best_yes_ask_size(self) -> float | None:
        if self.no_bids:
            return self.no_bids[max(self.no_bids.keys())]
        return None

    def top_levels(self, depth: int = 5) -> dict[str, list[list[float]]]:
        """Return top-N sorted YES bid levels and YES ask levels (`[[px, qty], ...]`)."""
        n = max(1, int(depth))
        y_bids = [
            [px, round(self.yes_bids[px], 4)]
            for px in sorted(self.yes_bids.keys(), reverse=True)[:n]
        ]
        y_asks = [
            [round(1.0 - no_px, 4), round(self.no_bids[no_px], 4)]
            for no_px in sorted(self.no_bids.keys(), reverse=True)[:n]
        ]
        return {"yes_bids": y_bids, "yes_asks": y_asks}

    @property
    def spread(self) -> float | None:
        b, a = self.best_yes_bid, self.best_yes_ask
        if b is None or a is None:
            return None
        return round(max(0.0, a - b), 4)

    @property
    def mid_price(self) -> float | None:
        b, a = self.best_yes_bid, self.best_yes_ask
        if b is not None and a is not None:
            return round(0.5 * (b + a), 4)
        return None

    @property
    def book_imbalance(self) -> float:
        bsz = self.best_yes_bid_size
        asz = self.best_yes_ask_size
        if bsz is None or asz is None or (bsz + asz) <= 0.0:
            return 0.0
        return round((bsz - asz) / (bsz + asz), 4)

    def _record_mid(self, now_mono: float) -> None:
        self.last_update_mono = now_mono
        m = self.mid_price
        if m is not None:
            self.mid_history.append((now_mono, m))

    def recent_mid_delta(self, *, lookback_seconds: float = 60.0, now_mono: float | None = None) -> float:
        """Signed mid-price change over the last `lookback_seconds`."""
        if len(self.mid_history) < 2:
            return 0.0
        ref = now_mono or time.monotonic()
        cutoff = ref - lookback_seconds
        cur_mid = self.mid_history[-1][1]
        base_mid = self.mid_history[0][1]
        for ts, m in self.mid_history:
            if ts >= cutoff:
                base_mid = m
                break
        return round(cur_mid - base_mid, 4)

    def recent_burst_volume(self, *, lookback_seconds: float = 15.0, now_mono: float | None = None) -> float:
        """Total contracts traded in the last `lookback_seconds`."""
        if not self.vol_history:
            return 0.0
        ref = now_mono or time.monotonic()
        cutoff = ref - lookback_seconds
        return round(sum(dv for ts, dv in self.vol_history if ts >= cutoff), 2)


@dataclass(frozen=True)
class RestingOrderWatch:
    """Tracked resting maker order monitored by `ToxicFlowWatcher`."""

    order_id: str
    market_ticker: str
    side: str  # "bid" (buy YES) or "ask" (sell YES)
    limit_price: float
    fair_prob_yes: float
    min_net_ev: float = 0.015
    station_icao: str = ""
    remaining_contracts: Decimal | int | None = None


@dataclass(frozen=True)
class CancelTrigger:
    """Immediate cancel signal emitted when live WS flow or weather event turns toxic against a resting quote."""

    order_id: str
    market_ticker: str
    reason: str
    mid_delta: float
    book_imbalance: float
    burst_volume: float


class ToxicFlowWatcher:
    """Sub-millisecond adverse-selection guard evaluating resting quotes on every WS tick & weather bulletin."""

    def __init__(
        self,
        *,
        max_adverse_mid_delta: float = 0.012,
        max_toxic_imbalance: float = 0.45,
        toxic_burst_contracts: float = 75.0,
        lookback_seconds: float = 60.0,
    ) -> None:
        self.max_adverse_mid_delta = float(max_adverse_mid_delta)
        self.max_toxic_imbalance = float(max_toxic_imbalance)
        self.toxic_burst_contracts = float(toxic_burst_contracts)
        self.lookback_seconds = float(lookback_seconds)
        self._watches: dict[str, RestingOrderWatch] = {}
        self._lock = threading.Lock()

    def register(self, watch: RestingOrderWatch) -> None:
        with self._lock:
            self._watches[watch.order_id] = watch

    def unregister(self, order_id: str) -> None:
        with self._lock:
            self._watches.pop(order_id, None)

    def watched_order_ids(self) -> set[str]:
        with self._lock:
            return set(self._watches.keys())

    def watches(self) -> tuple[RestingOrderWatch, ...]:
        with self._lock:
            return tuple(self._watches.values())

    def watched_tickers(self) -> set[str]:
        with self._lock:
            return {w.market_ticker for w in self._watches.values()}

    def update_fair_prob(
        self,
        market_ticker: str,
        new_fair_prob_yes: float,
        *,
        source: str = "weather",
    ) -> list[CancelTrigger]:
        """Re-evaluate resting quotes immediately when a new ASOS METAR / SPECI / DSM / forecast arrives."""
        triggers: list[CancelTrigger] = []
        with self._lock:
            items = list(self._watches.items())
            for oid, w in items:
                if w.market_ticker != market_ticker:
                    continue
                updated = replace(w, fair_prob_yes=float(new_fair_prob_yes))
                self._watches[oid] = updated
                ev = (
                    (updated.fair_prob_yes - updated.limit_price)
                    if updated.side == "bid"
                    else (updated.limit_price - updated.fair_prob_yes)
                )
                if ev < updated.min_net_ev - 1e-9:
                    triggers.append(
                        CancelTrigger(
                            order_id=oid,
                            market_ticker=market_ticker,
                            reason=(
                                f"[{source}] Fair prob shifted to {new_fair_prob_yes:.3f}; "
                                f"resting EV={ev:+.3f} < {updated.min_net_ev:.3f}"
                            ),
                            mid_delta=0.0,
                            book_imbalance=0.0,
                            burst_volume=0.0,
                        )
                    )
        return triggers

    def evaluate_book(
        self,
        book: LiveOrderbookState,
        *,
        now_mono: float | None = None,
    ) -> list[CancelTrigger]:
        """Check all resting orders on `book.market_ticker` for toxic momentum / sweeps."""
        now_m = now_mono or time.monotonic()
        md = book.recent_mid_delta(lookback_seconds=self.lookback_seconds, now_mono=now_m)
        imb = book.book_imbalance
        burst = book.recent_burst_volume(lookback_seconds=15.0, now_mono=now_m)
        b_bid = book.best_yes_bid
        b_ask = book.best_yes_ask

        triggers: list[CancelTrigger] = []
        with self._lock:
            items = list(self._watches.items())
        for oid, w in items:
            if w.market_ticker != book.market_ticker:
                continue
            reason: str | None = None
            if w.side == "ask":
                if md > self.max_adverse_mid_delta:
                    reason = f"Adverse upward mid move {md:+.3f} > +{self.max_adverse_mid_delta:.3f}"
                elif imb > self.max_toxic_imbalance and md > 0.005:
                    reason = f"Toxic bid-wall imbalance {imb:+.2f} > +{self.max_toxic_imbalance:.2f}"
                elif b_bid is not None and b_bid >= w.limit_price - 0.005:
                    reason = f"Best YES bid ({b_bid:.2f}) reached resting ask ({w.limit_price:.2f})"
                elif burst >= self.toxic_burst_contracts and md > 0.005:
                    reason = f"Toxic upward volume burst ({burst:.0f}ct, mid {md:+.3f})"
            else:
                if md < -self.max_adverse_mid_delta:
                    reason = f"Adverse downward mid move {md:+.3f} < -{self.max_adverse_mid_delta:.3f}"
                elif imb < -self.max_toxic_imbalance and md < -0.005:
                    reason = f"Toxic ask-wall imbalance {imb:+.2f} < -{self.max_toxic_imbalance:.2f}"
                elif b_ask is not None and b_ask <= w.limit_price + 0.005:
                    reason = f"Best YES ask ({b_ask:.2f}) reached resting bid ({w.limit_price:.2f})"
                elif burst >= self.toxic_burst_contracts and md < -0.005:
                    reason = f"Toxic downward volume burst ({burst:.0f}ct, mid {md:+.3f})"

            if reason is not None:
                triggers.append(
                    CancelTrigger(
                        order_id=oid,
                        market_ticker=w.market_ticker,
                        reason=reason,
                        mid_delta=md,
                        book_imbalance=imb,
                        burst_volume=burst,
                    )
                )
        return triggers


# ----------------------------------------------------------------------
# Hardened Zero-Dependency RFC 6455 Asyncio WebSocket Framing
# ----------------------------------------------------------------------
def _encode_client_frame(opcode: int, payload: bytes) -> bytes:
    """Encode a masked RFC 6455 client-to-server WebSocket frame."""
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return bytes(header) + masked


async def _read_raw_server_frame(reader: asyncio.StreamReader) -> tuple[bool, int, bytes]:
    """Read a single RFC 6455 frame from `reader`, returning `(fin, opcode, payload)`."""
    first_two = await reader.readexactly(2)
    fin = bool(first_two[0] & 0x80)
    opcode = first_two[0] & 0x0F
    masked = bool(first_two[1] & 0x80)
    length = first_two[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    if length > MAX_WS_MESSAGE_BYTES:
        raise ValueError(f"WebSocket frame length {length} exceeds safety cap {MAX_WS_MESSAGE_BYTES}")
    mask = await reader.readexactly(4) if masked else b""
    payload = await reader.readexactly(length) if length > 0 else b""
    if masked:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload


async def _read_server_frame(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter | None = None,
) -> tuple[int, bytes]:
    """Read a full RFC 6455 message, transparently reassembling fragmented frames (FIN=0).

    Also handles control frames (Ping/Pong/Close) interleaved between continuation fragments
    per RFC 6455 Section 5.4.
    """
    frag_opcode: int | None = None
    frag_chunks: list[bytes] = []
    frag_bytes = 0

    while True:
        fin, opcode, payload = await _read_raw_server_frame(reader)

        # Control frames (0x8..0xF) are never fragmented and may appear mid-fragmented message
        if opcode >= 0x8:
            if opcode == 0x9 and writer is not None and frag_opcode is not None:
                # Immediately reply Pong while preserving in-progress fragment reassembly
                writer.write(_encode_client_frame(0xA, payload))
                await writer.drain()
                continue
            if opcode == 0xA and frag_opcode is not None:
                continue
            return opcode, payload

        if opcode != 0x0:
            if fin:
                return opcode, payload
            # Start of a fragmented data message (FIN=0)
            frag_opcode = opcode
            frag_chunks = [payload]
            frag_bytes = len(payload)
        else:
            # Continuation frame (opcode == 0x0)
            if frag_opcode is None:
                raise ValueError("Received WebSocket continuation frame without an active fragmented message.")
            frag_bytes += len(payload)
            if frag_bytes > MAX_WS_MESSAGE_BYTES:
                raise ValueError(f"Reassembled WebSocket message exceeds safety cap {MAX_WS_MESSAGE_BYTES}")
            frag_chunks.append(payload)
            if fin:
                return frag_opcode, b"".join(frag_chunks)


class KalshiWebSocketClient:
    """Production-grade Kalshi V2 WebSocket streaming client.

    Supports:
    - Fragmented frame reassembly (FIN=0) + Ping/Pong heartbeat watchdog
    - Sequence-number (`sid`, `seq`) gap detection with automatic REST orderbook snapshot resync
    - Exponential-backoff reconnects with automatic channel & ticker resubscription
    - Public channels (`orderbook_delta`, `ticker`, `trade`) & private channels (`fill`, `order_update`).
    """

    def __init__(
        self,
        *,
        trading_base_url: str | None = None,
        safety_limits: SafetyLimits | None = None,
        api_key_id: str | None = None,
        private_key_path: Path | str | None = None,
        ws_url_override: str | None = None,
        public_market_data_url: str | None = None,
        toxic_watcher: ToxicFlowWatcher | None = None,
        on_cancel_trigger: Callable[[CancelTrigger], Awaitable[None] | None] | None = None,
        on_fill: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
        on_order_update: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
        on_trade: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
        on_book_update: Callable[[LiveOrderbookState], Awaitable[None] | None] | None = None,
        on_raw_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
        on_market_event: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
        resync_orderbook_fn: Callable[[str], dict[str, Any] | None] | None = None,
        heartbeat_interval_seconds: float = 15.0,
        heartbeat_timeout_seconds: float = 35.0,
    ) -> None:
        if ws_url_override is not None:
            override = urlparse(ws_url_override)
            if (api_key_id or private_key_path or override.scheme != "ws"
                    or override.hostname not in ("127.0.0.1", "::1") or override.username is not None):
                raise SafetyViolationError("WebSocket test overrides require unsigned loopback connections")
            self.ws_url = ws_url_override
        elif public_market_data_url is not None and trading_base_url is None:
            self.ws_url = public_rest_to_ws_url(public_market_data_url)
        else:
            if trading_base_url is None or safety_limits is None:
                raise ValueError("trading_base_url and safety_limits are required for trading WS connections.")
            self.ws_url = trading_rest_to_ws_url(trading_base_url, safety_limits)

        self._api_key_id = api_key_id.strip() if api_key_id else None
        self._private_key = load_private_key(private_key_path) if private_key_path else None
        self.books: dict[str, LiveOrderbookState] = {}
        self.toxic_watcher = toxic_watcher or ToxicFlowWatcher()
        self.on_cancel_trigger = on_cancel_trigger
        self.on_fill = on_fill
        self.on_order_update = on_order_update
        self.on_trade = on_trade
        self.on_book_update = on_book_update
        self.on_raw_event = on_raw_event
        self.on_market_event = on_market_event
        self.connection_id: str | None = None
        self.resync_orderbook_fn = resync_orderbook_fn
        self.heartbeat_interval_seconds = max(1.0, float(heartbeat_interval_seconds))
        self.heartbeat_timeout_seconds = max(
            self.heartbeat_interval_seconds + 2.0, float(heartbeat_timeout_seconds)
        )

        self._stop_event = asyncio.Event()
        self._msg_id = 0
        self.messages_received = 0
        self.reconnect_count = 0
        self.seq_gaps_detected = 0
        self.resyncs_performed = 0
        self.snapshot_requests = 0
        self.pongs_received = 0
        self._last_seq_by_sid: dict[int, int] = {}
        self._subscribed_tickers: list[str] = []
        self._subscribed_channels: list[str] = []
        self._active_writer: asyncio.StreamWriter | None = None
        self.protection: ProtectedStream | None = None
        self.on_protection_check: Callable[[], None] | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def _stopping(self) -> bool:
        # The supervisor closes account protection synchronously. Its queued
        # stop callback may still be waiting for the socket loop to run.
        return self._stop_event.is_set() or (self.protection is not None and self.protection.closed)

    def _build_handshake_headers(self, host_header: str, path: str, ws_key: str) -> bytes:
        lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_header}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
            "User-Agent: kalshi-weather-ws/0.3",
        ]
        if self._api_key_id and self._private_key is not None:
            ts_ms = str(int(time.time() * 1000))
            sig = sign_kalshi_request(
                self._private_key,
                timestamp_ms=ts_ms,
                method="GET",
                path=path,
            )
            lines.extend(
                [
                    f"KALSHI-ACCESS-KEY: {self._api_key_id}",
                    f"KALSHI-ACCESS-TIMESTAMP: {ts_ms}",
                    f"KALSHI-ACCESS-SIGNATURE: {sig}",
                ]
            )
        return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")

    async def _maybe_await(self, res: Any) -> None:
        if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
            await res

    async def _handle_sequence_gap(self, *, sid: int, prev_seq: int, seq: int, ticker: str | None) -> None:
        self.seq_gaps_detected += 1
        logger.warning(
            "Kalshi WS sequence gap on sid=%d (expected %d, got %d, ticker=%s); triggering REST snapshot resync",
            sid,
            prev_seq + 1,
            seq,
            ticker,
        )
        if self.resync_orderbook_fn is None:
            return
        targets = [ticker] if ticker else list(self.books.keys())
        for tk in targets:
            if not tk:
                continue
            try:
                snap = await asyncio.to_thread(self.resync_orderbook_fn, tk)
                if isinstance(snap, dict):
                    book = self.books.get(tk) or LiveOrderbookState(market_ticker=tk)
                    self.books[tk] = book
                    book.apply_snapshot(snap)
                    self.resyncs_performed += 1
            except Exception as exc:
                logger.warning("REST snapshot resync failed for %s after seq gap: %s", tk, exc)

    def _lose_protection(self) -> None:
        if self.protection is not None:
            self.protection.reset()
            self.books.clear()
            if self.on_protection_check:
                self.on_protection_check()

    async def _dispatch_message(self, data: dict[str, Any]) -> None:
        try:
            if self.protection is not None:
                self.protection.before(data)
            await self._process_message(data)
        except Exception as exc:
            if isinstance(exc, ConnectionError) and "sequence" in str(exc):
                self.seq_gaps_detected += 1
            self._lose_protection()
            raise

    async def _process_message(self, data: dict[str, Any]) -> None:
        self.messages_received += 1
        if self.on_raw_event is not None:
            await self._maybe_await(self.on_raw_event(data))

        mtype = str(data.get("type") or "")
        msg = data.get("msg")
        if not isinstance(msg, dict):
            return

        # Sequence-number gap detection per subscription sid
        sid = data.get("sid")
        seq = data.get("seq")
        if self.protection is None and isinstance(sid, int) and isinstance(seq, int):
            prev = self._last_seq_by_sid.get(sid)
            if prev is not None and seq > prev + 1:
                tk_hint = str(msg.get("market_ticker") or "") or None
                await self._handle_sequence_gap(sid=sid, prev_seq=prev, seq=seq, ticker=tk_hint)
            self._last_seq_by_sid[sid] = seq

        if mtype == "fill":
            if self.on_fill is not None:
                await self._maybe_await(self.on_fill(msg))
            return

        if mtype in ("order_update", "user_order", "order"):
            if self.on_order_update is not None:
                await self._maybe_await(self.on_order_update(msg))
            return

        tk = str(msg.get("market_ticker") or "")
        if not tk:
            return
        book = self.books.get(tk)
        if book is None:
            book = LiveOrderbookState(market_ticker=tk)
            self.books[tk] = book

        if mtype == "orderbook_snapshot":
            book.apply_snapshot(msg)
        elif mtype == "orderbook_delta":
            book.apply_delta(msg)
        elif mtype == "ticker":
            book.apply_ticker(msg)
        elif mtype == "trade":
            book.apply_trade(msg)
            if self.on_trade is not None:
                await self._maybe_await(self.on_trade(tk, msg))
        else:
            return

        if self.protection is not None and mtype in ("orderbook_snapshot", "orderbook_delta"):
            self.protection.publish(book, data.get("sending_ts_ms"))
            if self.on_protection_check and (book.mid_price is None or book.spread == 0):
                self.on_protection_check()
        if self.on_market_event is not None:
            await self._maybe_await(self.on_market_event(data))
        if self.on_book_update is not None:
            await self._maybe_await(self.on_book_update(book))

        triggers = self.toxic_watcher.evaluate_book(book)
        if triggers and self.on_cancel_trigger is not None:
            for trig in triggers:
                await self._maybe_await(self.on_cancel_trigger(trig))

    async def _send_subscriptions(
        self,
        writer: asyncio.StreamWriter,
        *,
        market_tickers: Sequence[str],
        channels: Sequence[str],
    ) -> None:
        ch_list = list(dict.fromkeys("user_orders" if ch == "order_update" else ch for ch in channels))
        tickers_list = list(dict.fromkeys(t for t in market_tickers if t))
        self._subscribed_tickers = tickers_list
        self._subscribed_channels = ch_list

        # Split private account channels (no market_tickers required) vs public market channels
        private_ch = [c for c in ch_list if c in ("fill", "user_orders")]
        public_ch = [c for c in ch_list if c not in ("fill", "user_orders")]

        if public_ch:
            # One initial set per channel. Repeated subscribes can add markets
            # to the same SID without replacing any existing snapshots.
            self._msg_id += 1
            params = {"channels": public_ch}
            if tickers_list:
                params["market_tickers"] = tickers_list
            sub_payload = json.dumps({"id": self._msg_id, "cmd": "subscribe", "params": params}).encode("utf-8")
            writer.write(_encode_client_frame(0x1, sub_payload))

        if private_ch:
            self._msg_id += 1
            sub_payload = json.dumps(
                {"id": self._msg_id, "cmd": "subscribe", "params": {"channels": private_ch}}
            ).encode("utf-8")
            writer.write(_encode_client_frame(0x1, sub_payload))

        await writer.drain()

    async def _request_depth(self, writer: asyncio.StreamWriter) -> None:
        """Renew quiet markets using sequenced snapshots. Sending does not refresh a quote."""
        sid = self.protection.depth_sid() if self.protection else None
        if sid is None or not self._subscribed_tickers:
            return
        self._msg_id += 1
        cmd = {"id":self._msg_id, "cmd":"update_subscription",
               "params":{"sid":sid, "market_tickers":self._subscribed_tickers, "action":"get_snapshot"}}
        writer.write(_encode_client_frame(0x1, json.dumps(cmd).encode()))
        await writer.drain()
        self.snapshot_requests += 1

    async def stream_once(
        self,
        *,
        market_tickers: Sequence[str],
        channels: Sequence[str] = ("orderbook_delta", "ticker", "trade", "fill", "order_update"),
        max_seconds: float | None = None,
    ) -> int:
        """Connect, subscribe, and process messages until stopped, closed, heartbeat timeout, or `max_seconds`."""
        if self._stopping():
            return 0
        parsed = urlparse(self.ws_url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or WS_PATH
        host_header = f"{host}:{port}" if parsed.port else host

        ssl_ctx = ssl.create_default_context() if use_tls else None
        reader, writer = await asyncio.open_connection(host, port, ssl=ssl_ctx)
        self._active_writer = writer
        self.connection_id = os.urandom(16).hex()
        self._last_seq_by_sid.clear()
        self.books.clear()
        pending_read = None
        try:
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = self._build_handshake_headers(host_header, path, ws_key)
            writer.write(req)
            await writer.drain()

            raw_resp = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=15.0)
            status_line = raw_resp.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            if "101" not in status_line:
                raise ConnectionError(f"WebSocket handshake failed: {status_line}")

            expected_accept = base64.b64encode(
                hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            if expected_accept.encode("ascii") not in raw_resp:
                raise ConnectionError("WebSocket handshake missing valid Sec-WebSocket-Accept")

            await self._send_subscriptions(
                writer,
                market_tickers=market_tickers,
                channels=channels,
            )

            deadline = (time.monotonic() + max_seconds) if max_seconds is not None else None
            start_count = self.messages_received
            last_rx_mono = time.monotonic()
            next_ping = last_rx_mono + self.heartbeat_interval_seconds
            next_snapshot = last_rx_mono + 20.0

            next_check = 0.
            while not self._stopping():
                now_m = time.monotonic()
                if self.on_protection_check and now_m >= next_check:
                    self.on_protection_check()
                    next_check = now_m + 1.
                if (now_m - last_rx_mono) >= self.heartbeat_timeout_seconds:
                    raise TimeoutError(
                        f"WebSocket heartbeat timeout ({now_m - last_rx_mono:.1f}s >= {self.heartbeat_timeout_seconds:.1f}s)"
                    )

                if self.protection and now_m >= next_snapshot:
                    await self._request_depth(writer)
                    next_snapshot = now_m + 20.0
                if now_m >= next_ping:
                    writer.write(_encode_client_frame(0x9, b"hb"))
                    await writer.drain()
                    next_ping = now_m + self.heartbeat_interval_seconds
                timeout = min(next_ping-now_m, self.heartbeat_timeout_seconds - (now_m - last_rx_mono))
                if self.protection:
                    timeout = min(timeout, 1., next_snapshot-now_m)
                if deadline is not None:
                    rem = deadline - now_m
                    if rem <= 0.0:
                        break
                    timeout = min(timeout, rem)
                try:
                    # Keep a single reader through watchdog wakeups, including mid-frame.
                    if pending_read is None:
                        pending_read = asyncio.create_task(_read_server_frame(reader, writer))
                    done, _ = await asyncio.wait([pending_read], timeout=timeout)
                    if not done:
                        continue
                    opcode, payload = pending_read.result()
                    pending_read = None
                except asyncio.IncompleteReadError:
                    break

                last_rx_mono = time.monotonic()
                next_ping = last_rx_mono + self.heartbeat_interval_seconds

                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping -> Pong
                    writer.write(_encode_client_frame(0xA, payload))
                    await writer.drain()
                    continue
                if opcode == 0xA:  # Pong
                    self.pongs_received += 1
                    continue
                if opcode == 0x1:  # Text JSON frame
                    try:
                        parsed_msg = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        if self.protection is not None:
                            raise ConnectionError("Unreadable protected WebSocket message")
                        continue
                    if isinstance(parsed_msg, dict):
                        await self._dispatch_message(parsed_msg)

            return self.messages_received - start_count
        finally:
            self._active_writer = None
            self._lose_protection()
            if pending_read is not None:
                pending_read.cancel()
                await asyncio.gather(pending_read, return_exceptions=True)
            try:
                writer.write(_encode_client_frame(0x8, b""))
                await writer.drain()
            except Exception:
                pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def run_forever(
        self,
        *,
        market_tickers: Sequence[str],
        channels: Sequence[str] = ("orderbook_delta", "ticker", "trade", "fill", "order_update"),
        base_reconnect_delay: float = 1.0,
        max_reconnect_delay: float = 30.0,
        max_reconnects: int | None = None,
    ) -> None:
        """Maintain persistent Kalshi WS stream with jittered exponential backoff & auto-resubscription."""
        delay = max(0.05, float(base_reconnect_delay))
        attempts = 0
        while not self._stopping():
            started = time.monotonic()
            try:
                active_tickers = self._subscribed_tickers or list(market_tickers)
                active_channels = self._subscribed_channels or list(channels)
                await self.stream_once(market_tickers=active_tickers, channels=active_channels)
                # Reset backoff after a healthy session (>= 5s)
                if (time.monotonic() - started) >= 5.0:
                    delay = max(0.05, float(base_reconnect_delay))
            except Exception as exc:
                if self._stopping():
                    break
                logger.warning("Kalshi WS stream error (%s); reconnecting in %.2fs", exc, delay)

            if self._stopping():
                break
            attempts += 1
            self.reconnect_count += 1
            if max_reconnects is not None and attempts >= max_reconnects:
                break
            jitter = random.uniform(0.85, 1.15)
            wait_s = min(max_reconnect_delay, delay * jitter)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                pass
            delay = min(max_reconnect_delay, delay * 2.0)


# ----------------------------------------------------------------------
# Live Background Execution Supervisor (WS Toxic Flow + Weather Triggers)
# ----------------------------------------------------------------------
class LiveExecutionSupervisor:
    """Runs `KalshiWebSocketClient` in a background daemon thread for millisecond adverse-selection cancels.

    Triggers immediate cancels on:
    1. Sharp orderbook imbalance / mid-price jump / burst sweep against a resting maker quote.
    2. New 5-minute ASOS METAR, SPECI, or 1-minute DSM shifting fair value across a resting quote.
    Also forwards real-time private `fill` and `user_order` events to caller hooks.
    """

    def __init__(
        self,
        *,
        trading_base_url: str,
        safety_limits: SafetyLimits,
        api_key_id: str | None = None,
        private_key_path: Path | str | None = None,
        cancel_order_fn: Callable[[str, str], Any] | None = None,
        resync_orderbook_fn: Callable[[str], dict[str, Any] | None] | None = None,
        on_fill: Callable[[dict[str, Any]], Any] | None = None,
        on_order_update: Callable[[dict[str, Any]], Any] | None = None,
        ws_url_override: str | None = None,
        toxic_watcher: ToxicFlowWatcher | None = None,
    ) -> None:
        self.toxic_watcher = toxic_watcher or ToxicFlowWatcher()
        self._cancel_order_fn = cancel_order_fn
        self._on_fill_cb = on_fill
        self._on_order_update_cb = on_order_update
        self.cancel_events: list[CancelTrigger] = []
        self._lock = threading.RLock()
        self._pending: set[str] = set()
        self._failed: set[str] = set()
        self._confirmed = 0
        self.protection = ProtectedStream()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = False
        self._stopped = False

        self.ws_client = KalshiWebSocketClient(
            trading_base_url=trading_base_url,
            safety_limits=safety_limits,
            api_key_id=api_key_id,
            private_key_path=private_key_path,
            ws_url_override=ws_url_override,
            toxic_watcher=self.toxic_watcher,
            on_cancel_trigger=self._handle_cancel_trigger,
            on_fill=self._handle_fill,
            on_order_update=self._handle_order_update,
            resync_orderbook_fn=resync_orderbook_fn,
        )

        self.ws_client.protection = self.protection
        self.ws_client.on_protection_check = self._check_watches

    def require_healthy(self, ticker: str) -> None:
        with self._lock:
            if self._pending or self._failed or self._cancel_order_fn is None:
                raise SafetyViolationError("Unavailable or unresolved WebSocket cancellation")
            self.protection.require(ticker)

    def _check_watches(self) -> None:
        quotes = self.protection.quotes()
        for w in self.toxic_watcher.watches():
            if w.market_ticker not in quotes:
                self._handle_cancel_trigger(CancelTrigger(
                    w.order_id,w.market_ticker,"Stale, disconnected or incomplete depth",0.,0.,0.))

    def _handle_cancel_trigger(self, trig: CancelTrigger) -> bool:
        oid = trig.order_id
        with self._lock:
            watch = next((w for w in self.toxic_watcher.watches()
                          if w.order_id == oid and w.market_ticker == trig.market_ticker), None)
            if oid in self._pending or oid in self._failed or watch is None:
                return False
            self._pending.add(oid)
            self.cancel_events.append(trig)
        try:
            if self._cancel_order_fn is None:
                raise RuntimeError("No cancellation handler")
            logger.info("WS cancel triggered for %s (%s): %s", oid, trig.market_ticker, trig.reason)
            ack = self._cancel_order_fn(oid, trig.market_ticker)
            order_receipts.require_engine_timestamp(ack)
            order_receipts.canceled(ack, order_id=oid, ticker=trig.market_ticker,
                                    expected=watch.remaining_contracts)
        except Exception as exc:
            with self._lock:
                if watch.remaining_contracts is not None:
                    # A terminal event can remove the watch before the HTTP reply.
                    # A short reduction may mean exposure changed in the meantime.
                    self.protection.invalidate_account()
                if oid in self.toxic_watcher.watched_order_ids():
                    self._failed.add(oid)
            logger.warning("Unconfirmed WS cancel for %s (%s)",oid,type(exc).__name__)
            return False
        else:
            with self._lock:
                self.unregister_resting_order(oid)
                self._confirmed += 1
            return True
        finally:
            with self._lock:
                self._pending.discard(oid)

    def _handle_fill(self, msg: dict[str, Any]) -> None:
        # A fill can be partial. Wait for a terminal order update or cancellation receipt.
        if self._on_fill_cb is not None:
            try:
                self._on_fill_cb(msg)
            except Exception as exc:
                logger.warning("WS on_fill callback error: %s", exc)

    def _handle_order_update(self, msg: dict[str, Any]) -> None:
        oid = str(msg.get("order_id") or "")
        status = str(msg.get("status") or "").lower()
        if oid and status in ("executed", "canceled", "filled"):
            for w in self.toxic_watcher.watches():
                if w.order_id != oid or (msg.get("ticker") or msg.get("market_ticker")) != w.market_ticker:
                    continue
                try:
                    order_receipts.identity(msg,order_id=oid,ticker=w.market_ticker)
                    if order_receipts.quantity(msg,"remaining_count") == 0:
                        self.unregister_resting_order(oid)
                except order_receipts.UncertainOrder:
                    pass
        if self._on_order_update_cb is not None:
            try:
                self._on_order_update_cb(msg)
            except Exception as exc:
                logger.warning("WS on_order_update callback error: %s", exc)

    def register_resting_order(self, watch: RestingOrderWatch) -> None:
        self.toxic_watcher.register(watch)
        if self._started or self._stopped:
            self._check_watches()

    def unregister_resting_order(self, order_id: str) -> None:
        with self._lock:
            self.toxic_watcher.unregister(order_id)
            self._failed.discard(order_id)

    def on_weather_event(
        self,
        *,
        fair_probs_by_ticker: dict[str, float],
        source: str = "METAR",
    ) -> list[CancelTrigger]:
        """Fire millisecond cancel evaluation immediately upon new METAR / SPECI / DSM fair-value shifts."""
        fired: list[CancelTrigger] = []
        for tk, p_fair in fair_probs_by_ticker.items():
            trigs = self.toxic_watcher.update_fair_prob(tk, p_fair, source=source)
            for trig in trigs:
                if self._handle_cancel_trigger(trig):
                    fired.append(trig)
        return fired

    def get_live_mids(self) -> dict[str, float]:
        return {tk:mid for tk,(_,mid) in self.protection.quotes().items()}

    def start(
        self,
        *,
        market_tickers: Sequence[str],
        channels: Sequence[str] = ("orderbook_delta", "ticker", "trade", "fill", "order_update"),
    ) -> None:
        if self._stopped:
            raise SafetyViolationError("Create a fresh supervisor after shutdown")
        if self._started:
            return
        self._started = True
        tickers_copy = list(market_tickers)
        channels_copy = list(channels)

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(
                    self.ws_client.run_forever(
                        market_tickers=tickers_copy,
                        channels=channels_copy,
                    )
                )
            except Exception as exc:
                logger.warning("LiveExecutionSupervisor loop terminated: %s", exc)
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
                self._loop = None

        self._thread = threading.Thread(
            target=_runner,
            name="kalshi-ws-supervisor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, join_timeout: float = 3.0) -> None:
        if not self._started:
            return
        self._stopped = True
        self._started = False
        self.protection.close()
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self.ws_client.stop)
            except Exception:
                self.ws_client.stop()
        else:
            self.ws_client.stop()
        self._check_watches()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)
        if self._thread is None or not self._thread.is_alive():
            self._thread = None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cancels = len(self.cancel_events)
            unresolved = len(self._failed | self._pending)
            confirmed = self._confirmed
        return {
            "running": self._started and self._thread is not None and self._thread.is_alive(),
            "messages_received": self.ws_client.messages_received,
            "reconnect_count": self.ws_client.reconnect_count,
            "seq_gaps_detected": self.ws_client.seq_gaps_detected,
            "resyncs_performed": self.ws_client.resyncs_performed,
            "watched_orders": len(self.toxic_watcher.watched_order_ids()),
            "toxic_cancels_fired": cancels,
            "confirmed_cancels": confirmed,
            "unresolved_cancels": unresolved,
            "protected_markets": len(self.protection.quotes()),
        }
