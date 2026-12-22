"""Private fill notifications. Only the trading thread can reconcile or write."""
from __future__ import annotations

import asyncio
import logging
import threading
import time

from .kalshi_ws import KalshiWebSocketClient

logger = logging.getLogger(__name__)


class FillWakeup:
    """Coalesce hints by exchange identity, including events racing a REST scan."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending = set()
        self._seen = set()
        self._recent_cancels: dict[str, float] = {}
        self._gap = 0
        self._checked = 0
        self._sid = None
        self.online = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    @property
    def pending(self):
        with self._lock:
            return self._gap != self._checked or bool(self._pending)

    def note_cancel(self, order_id: str):
        """Remember a checked cancellation only for detecting torn working lists."""
        with self._lock:
            now = time.monotonic()
            self._recent_cancels = {k: t for k, t in self._recent_cancels.items() if now - t < 10}
            self._recent_cancels[order_id] = now

    def covers(self, order_ids, *, working_set=False):
        """Allow one full reread. A cancellation alone never triggers or confirms a fill."""
        with self._lock:
            if not self._pending or not order_ids:
                return False
            covered = {oid for oid, _ in self._pending}
            if working_set:
                now = time.monotonic()
                covered.update(k for k, t in self._recent_cancels.items() if 0 <= now - t < 10)
            return order_ids <= covered

    def begin(self):
        with self._lock:
            return self._gap

    def confirm(self, token, fills):
        # Never use a stream or a single page of fills as accounting evidence.
        keys = {(row["order_id"], row[key]) for row in fills
                for key in ("trade_id", "fill_id") if row.get(key)}
        with self._lock:
            self._seen = keys
            self._pending.difference_update(keys)
            self._recent_cancels.clear()
            self._checked = token

    def notify(self, row):
        key = (row.get("order_id"), row.get("trade_id") or row.get("fill_id"))
        with self._lock:
            if not all(isinstance(s, str) and s.strip() for s in key):
                self._gap += 1
                raise ConnectionError("Missing private fill identity")
            if key not in self._seen and key not in self._pending:
                # A racing fill may already be in REST history, but the balance
                # or inventory read earlier in that scan can still predate it.
                self._gap += 1
                self._pending.add(key)

    def disconnected(self):
        if self.online.is_set():
            with self._lock:
                self._gap += 1
        self.online.clear()
        self._sid = None

    def event(self, data):
        kind, msg = data.get("type"), data.get("msg")
        if kind == "subscribed":
            sid = msg.get("sid")
            if (msg.get("channel") != "fill" or type(sid) is not int or sid <= 0
                    or self._sid is not None):
                raise ConnectionError("Invalid private fill subscription")
            self._sid = sid
            with self._lock:
                self._gap += 1
            self.online.set()
        elif kind == "fill":
            if (type(data.get("sid")) is not int or data["sid"] != self._sid
                    or not isinstance(msg, dict)):
                raise ConnectionError("Unexpected fill channel")
            self.notify(msg)
        elif kind in ("unsubscribed", "error"):
            raise ConnectionError("Private fill subscription lost")

    def start(self, settings):
        def worker():
            try:
                asyncio.run(self._listen(settings))
            except Exception as exc:
                logger.warning("Fill stream unavailable (%s). Using REST checks.", type(exc).__name__)
            finally:
                self.disconnected()

        self._thread = threading.Thread(target=worker, daemon=True, name="private-fills")
        self._thread.start()

    async def _listen(self, settings):
        client = KalshiWebSocketClient(
            trading_base_url=settings.trading_base_url, safety_limits=settings.safety,
            api_key_id=settings.api_key_id.get_secret_value().strip(),
            private_key_path=settings.private_key_path, on_raw_event=self.event,
        )
        delay = 1
        while not self._stop.is_set():
            started = time.monotonic()
            task = asyncio.create_task(client.stream_once(market_tickers=[], channels=["fill"]))
            try:
                while not task.done() and not self._stop.is_set():
                    if not self.online.is_set() and time.monotonic() - started > 20:
                        raise TimeoutError("No private subscription acknowledgement")
                    await asyncio.wait({task}, timeout=.5)
                if task.done():
                    task.result()
            except Exception as exc:
                logger.warning("Private fill stream interrupted (%s)", type(exc).__name__)
            finally:
                if self.online.is_set() and time.monotonic() - started > 30:
                    delay = 1
                self.disconnected()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            for _ in range(delay * 2):
                if self._stop.is_set():
                    return
                await asyncio.sleep(.5)
            delay = min(delay * 2, 60)

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
