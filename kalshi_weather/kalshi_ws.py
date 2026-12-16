"""Real-time Kalshi V2 WebSocket client, live orderbook reconstructor, and sub-second toxic-flow watcher.

Zero external dependencies beyond stdlib (`asyncio`, `ssl`, `struct`, `hashlib`) and existing
`cryptography` signing (`sign_kalshi_request`). Enforces `assert_trading_url_allowed` on every
connection so demo-only / two-key production host locks can never be bypassed.

Verified Kalshi V2 WS protocol:
- Path: `/trade-api/ws/v2`
- Auth headers: `KALSHI-ACCESS-KEY`, `KALSHI-ACCESS-TIMESTAMP`, `KALSHI-ACCESS-SIGNATURE`
  signed over `f"{ts_ms}GET/trade-api/ws/v2"`.
- Channels: `orderbook_delta`, `ticker`, `fill`.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import ssl
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence
from urllib.parse import urlparse

from kalshi_weather.config import SafetyLimits
from kalshi_weather.kalshi_demo import load_private_key, sign_kalshi_request
from kalshi_weather.safety import assert_trading_url_allowed

logger = logging.getLogger(__name__)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_PATH = "/trade-api/ws/v2"


def trading_rest_to_ws_url(trading_base_url: str, limits: SafetyLimits) -> str:
    """Convert a verified Kalshi REST trading base URL into its matching WSS v2 URL.

    Strictly enforces `assert_trading_url_allowed` before constructing the WebSocket URL.
    """
    assert_trading_url_allowed(trading_base_url, limits)
    parsed = urlparse(trading_base_url.strip())
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    return f"wss://{host}{port}{WS_PATH}"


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
            # Some V2 feeds send integer cents (1..99), others send fractional dollars (0.01..0.99)
            if v > 1.0:
                v = v / 100.0
            if 0.0 <= v <= 1.0:
                return round(v, 4)
        except (TypeError, ValueError):
            pass
    return None


@dataclass
class LiveOrderbookState:
    """Incremental Kalshi binary orderbook state reconstructed from snapshot + deltas + ticker."""

    market_ticker: str
    yes_bids: dict[float, float] = field(default_factory=dict)  # yes_px -> qty
    no_bids: dict[float, float] = field(default_factory=dict)  # no_px -> qty (implies YES ask = 1 - no_px)
    ticker_yes_bid: float | None = None
    ticker_yes_ask: float | None = None
    last_price: float | None = None
    last_volume: float | None = None
    last_update_mono: float = 0.0
    mid_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=120))
    vol_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=120))

    def apply_snapshot(self, msg: dict[str, Any], *, now_mono: float | None = None) -> None:
        """Load full `orderbook_snapshot` payload (supports both cents and `*_dollars_fp` arrays)."""
        self.yes_bids.clear()
        self.no_bids.clear()

        yes_levels = msg.get("yes_dollars_fp") or msg.get("yes_dollars") or msg.get("yes") or []
        no_levels = msg.get("no_dollars_fp") or msg.get("no_dollars") or msg.get("no") or []

        for lvl in yes_levels:
            if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                continue
            px = _parse_px_dollars(raw_cents=lvl[0])
            try:
                qty = float(lvl[1])
            except (TypeError, ValueError):
                continue
            if px is not None and qty > 0:
                self.yes_bids[round(px, 2)] = qty

        for lvl in no_levels:
            if not isinstance(lvl, (list, tuple)) or len(lvl) < 2:
                continue
            px = _parse_px_dollars(raw_cents=lvl[0])
            try:
                qty = float(lvl[1])
            except (TypeError, ValueError):
                continue
            if px is not None and qty > 0:
                self.no_bids[round(px, 2)] = qty

        self._record_mid(now_mono or time.monotonic())

    def apply_delta(self, msg: dict[str, Any], *, now_mono: float | None = None) -> None:
        """Apply incremental `orderbook_delta` update to YES or NO side."""
        side = str(msg.get("side") or "").lower()
        px = _parse_px_dollars(
            raw_dollars=msg.get("price_dollars"),
            raw_cents=msg.get("price"),
        )
        raw_delta = msg.get("delta_fp") if msg.get("delta_fp") is not None else msg.get("delta")
        if px is None or raw_delta is None:
            return
        try:
            delta = float(raw_delta)
        except (TypeError, ValueError):
            return

        key = round(px, 2)
        book = self.yes_bids if side == "yes" else (self.no_bids if side == "no" else None)
        if book is None:
            return
        new_qty = book.get(key, 0.0) + delta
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
            self.ticker_yes_bid = round(yb, 2)
        if ya is not None:
            self.ticker_yes_ask = round(ya, 2)
        if lp is not None:
            self.last_price = round(lp, 2)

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

    @property
    def best_yes_bid(self) -> float | None:
        if self.yes_bids:
            return max(self.yes_bids.keys())
        return self.ticker_yes_bid

    @property
    def best_yes_bid_size(self) -> float | None:
        if self.yes_bids:
            return self.yes_bids[max(self.yes_bids.keys())]
        return None

    @property
    def best_yes_ask(self) -> float | None:
        if self.no_bids:
            return round(1.0 - max(self.no_bids.keys()), 2)
        return self.ticker_yes_ask

    @property
    def best_yes_ask_size(self) -> float | None:
        if self.no_bids:
            return self.no_bids[max(self.no_bids.keys())]
        return None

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


@dataclass(frozen=True)
class CancelTrigger:
    """Immediate cancel signal emitted when live WS flow turns toxic against a resting quote."""

    order_id: str
    market_ticker: str
    reason: str
    mid_delta: float
    book_imbalance: float
    burst_volume: float


class ToxicFlowWatcher:
    """Sub-millisecond adverse-selection guard evaluating resting quotes on every WS tick."""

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

    def register(self, watch: RestingOrderWatch) -> None:
        self._watches[watch.order_id] = watch

    def unregister(self, order_id: str) -> None:
        self._watches.pop(order_id, None)

    def update_fair_prob(self, market_ticker: str, new_fair_prob_yes: float) -> list[CancelTrigger]:
        """Re-evaluate resting quotes immediately when a new ASOS METAR / DSM / forecast arrives."""
        triggers: list[CancelTrigger] = []
        for oid, w in list(self._watches.items()):
            if w.market_ticker != market_ticker:
                continue
            updated = RestingOrderWatch(
                order_id=w.order_id,
                market_ticker=w.market_ticker,
                side=w.side,
                limit_price=w.limit_price,
                fair_prob_yes=float(new_fair_prob_yes),
                min_net_ev=w.min_net_ev,
            )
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
                        reason=f"Fair prob shifted to {new_fair_prob_yes:.3f}; resting EV={ev:+.3f} < {updated.min_net_ev:.3f}",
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
        for oid, w in list(self._watches.items()):
            if w.market_ticker != book.market_ticker:
                continue
            reason: str | None = None
            if w.side == "ask":
                # Selling YES: upward price move / heavy bid wall / upward burst is toxic
                if md > self.max_adverse_mid_delta:
                    reason = f"Adverse upward mid move {md:+.3f} > +{self.max_adverse_mid_delta:.3f}"
                elif imb > self.max_toxic_imbalance and md >= 0.0:
                    reason = f"Toxic bid-wall imbalance {imb:+.2f} > +{self.max_toxic_imbalance:.2f}"
                elif b_bid is not None and b_bid >= w.limit_price - 0.005:
                    reason = f"Best YES bid ({b_bid:.2f}) reached resting ask ({w.limit_price:.2f})"
                elif burst >= self.toxic_burst_contracts and md > 0.005:
                    reason = f"Toxic upward volume burst ({burst:.0f}ct, mid {md:+.3f})"
            else:
                # Buying YES: downward price move / heavy ask wall / downward burst is toxic
                if md < -self.max_adverse_mid_delta:
                    reason = f"Adverse downward mid move {md:+.3f} < -{self.max_adverse_mid_delta:.3f}"
                elif imb < -self.max_toxic_imbalance and md <= 0.0:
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
# Zero-Dependency RFC 6455 Asyncio WebSocket Framing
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


async def _read_server_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """Read a single RFC 6455 frame from `reader`, returning `(opcode, payload)`."""
    first_two = await reader.readexactly(2)
    opcode = first_two[0] & 0x0F
    masked = bool(first_two[1] & 0x80)
    length = first_two[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b""
    payload = await reader.readexactly(length) if length > 0 else b""
    if masked:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return opcode, payload


class KalshiWebSocketClient:
    """Authenticated Kalshi V2 WebSocket streaming client with live book state & toxic-flow hook."""

    def __init__(
        self,
        *,
        trading_base_url: str,
        safety_limits: SafetyLimits,
        api_key_id: str | None = None,
        private_key_path: Path | str | None = None,
        ws_url_override: str | None = None,
        toxic_watcher: ToxicFlowWatcher | None = None,
        on_cancel_trigger: Callable[[CancelTrigger], Awaitable[None] | None] | None = None,
        on_fill: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
        on_book_update: Callable[[LiveOrderbookState], Awaitable[None] | None] | None = None,
    ) -> None:
        if ws_url_override is not None:
            # Used strictly for local unit tests against loopback servers
            self.ws_url = ws_url_override
        else:
            self.ws_url = trading_rest_to_ws_url(trading_base_url, safety_limits)
        self._api_key_id = api_key_id.strip() if api_key_id else None
        self._private_key = load_private_key(private_key_path) if private_key_path else None
        self.books: dict[str, LiveOrderbookState] = {}
        self.toxic_watcher = toxic_watcher or ToxicFlowWatcher()
        self.on_cancel_trigger = on_cancel_trigger
        self.on_fill = on_fill
        self.on_book_update = on_book_update
        self._stop_event = asyncio.Event()
        self._msg_id = 0
        self.messages_received = 0

    def stop(self) -> None:
        self._stop_event.set()

    def _build_handshake_headers(self, host_header: str, path: str, ws_key: str) -> bytes:
        lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_header}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
            "User-Agent: kalshi-weather-ws/0.2",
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

    async def _dispatch_message(self, data: dict[str, Any]) -> None:
        self.messages_received += 1
        mtype = str(data.get("type") or "")
        msg = data.get("msg")
        if not isinstance(msg, dict):
            return

        if mtype == "fill":
            if self.on_fill is not None:
                res = self.on_fill(msg)
                if asyncio.iscoroutine(res):
                    await res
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
        else:
            return

        if self.on_book_update is not None:
            res = self.on_book_update(book)
            if asyncio.iscoroutine(res):
                await res

        triggers = self.toxic_watcher.evaluate_book(book)
        if triggers and self.on_cancel_trigger is not None:
            for trig in triggers:
                # Immediately unregister to avoid duplicate cancel storms
                self.toxic_watcher.unregister(trig.order_id)
                res = self.on_cancel_trigger(trig)
                if asyncio.iscoroutine(res):
                    await res

    async def stream_once(
        self,
        *,
        market_tickers: Sequence[str],
        channels: Sequence[str] = ("orderbook_delta", "ticker", "fill"),
        max_seconds: float | None = None,
    ) -> int:
        """Connect, subscribe, and process messages until stopped, closed, or `max_seconds` elapses."""
        parsed = urlparse(self.ws_url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or WS_PATH
        host_header = f"{host}:{port}" if parsed.port else host

        ssl_ctx = ssl.create_default_context() if use_tls else None
        reader, writer = await asyncio.open_connection(host, port, ssl=ssl_ctx)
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

            # Subscribe in chunks of 100 tickers to stay cleanly within Kalshi frame limits
            ch_list = list(channels)
            tickers_list = list(market_tickers)
            for i in range(0, max(len(tickers_list), 1), 100):
                batch = tickers_list[i : i + 100]
                self._msg_id += 1
                sub_params: dict[str, Any] = {"channels": ch_list}
                if batch:
                    sub_params["market_tickers"] = batch
                sub_payload = json.dumps(
                    {"id": self._msg_id, "cmd": "subscribe", "params": sub_params}
                ).encode("utf-8")
                writer.write(_encode_client_frame(0x1, sub_payload))
            await writer.drain()

            deadline = (time.monotonic() + max_seconds) if max_seconds is not None else None
            start_count = self.messages_received

            while not self._stop_event.is_set():
                timeout = 20.0
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    timeout = min(timeout, rem)
                try:
                    opcode, payload = await asyncio.wait_for(_read_server_frame(reader), timeout=timeout)
                except asyncio.TimeoutError:
                    # Send WebSocket keepalive ping
                    writer.write(_encode_client_frame(0x9, b"ping"))
                    await writer.drain()
                    continue
                except asyncio.IncompleteReadError:
                    break

                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping -> Pong
                    writer.write(_encode_client_frame(0xA, payload))
                    await writer.drain()
                    continue
                if opcode == 0xA:  # Pong
                    continue
                if opcode == 0x1:  # Text JSON frame
                    try:
                        parsed_msg = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if isinstance(parsed_msg, dict):
                        await self._dispatch_message(parsed_msg)

            return self.messages_received - start_count
        finally:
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
        channels: Sequence[str] = ("orderbook_delta", "ticker", "fill"),
        max_reconnect_delay: float = 30.0,
    ) -> None:
        """Maintain persistent Kalshi WS stream with bounded exponential backoff."""
        delay = 1.0
        while not self._stop_event.is_set():
            try:
                await self.stream_once(market_tickers=market_tickers, channels=channels)
                delay = 1.0
            except Exception as exc:
                logger.warning("Kalshi WS stream error (%s); reconnecting in %.1fs", exc, delay)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
                delay = min(max_reconnect_delay, delay * 2.0)
