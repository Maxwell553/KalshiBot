"""Account supervisor's view of a single acknowledged, sequenced connection."""
from datetime import datetime, timezone
import threading
import time

from kalshi_weather.safety import SafetyViolationError

REQUIRED = frozenset(("fill", "user_orders", "orderbook_delta", "ticker", "trade"))


class ProtectedStream:
    """Only publish immutable two-sided prices from the current depth subscription."""

    def __init__(self, *, max_age_seconds=35.):
        self.max_age = max_age_seconds
        self._lock = threading.RLock()
        self._epoch = 0
        self._reconciled = None
        self._fills = set()
        self._closed = False
        self.reset()

    def close(self):
        """Revoke permissions immediately, even if the socket thread is busy."""
        with self._lock:
            self._closed = True
            self.reset()

    @property
    def closed(self):
        with self._lock:
            return self._closed

    def reset(self):
        with self._lock:
            self._epoch += 1
            self._channels = {}
            self._seen = set()
            self._quotes = {}
            self._seq = None

    def before(self, data):
        kind, msg = data.get("type"), data.get("msg")
        if kind in ("error", "unsubscribed"):
            raise ConnectionError("Exchange subscription rejected or closed")
        with self._lock:
            if self._closed:
                raise ConnectionError("Account stream has stopped")
            if kind == "subscribed":
                channel, sid = msg["channel"], msg["sid"]
                if (type(sid) is not int or sid <= 0 or sid in self._channels.values()
                        or channel in self._channels):
                    raise ConnectionError("Ambiguous subscription acknowledgement")
                self._channels[channel] = sid
                return
            if kind in ("fill","user_order","order_update","order"):
                expected = "fill" if kind == "fill" else "user_orders"
                if (type(data.get("sid")) is not int or data["sid"] != self._channels.get(expected)
                        or not isinstance(msg,dict)):
                    raise ConnectionError("Unverified account message")
                if kind == "fill":
                    self._epoch += 1
                    key = (msg.get("order_id"),msg.get("trade_id") or msg.get("fill_id"))
                    if not all(isinstance(k,str) and k.strip() for k in key):
                        raise ConnectionError("Missing fill identity")
                    self._fills.add(key)
                elif (str(msg.get("status", "")).lower() in ("executed", "filled")
                      or any(k in msg for k in ("fill_count", "fill_count_fp"))):
                    # Order updates can precede their private fill message.
                    from kalshi_weather import order_receipts
                    try:
                        filled = order_receipts.quantity(msg, "fill_count")
                    except order_receipts.UncertainOrder:
                        filled = None
                    if filled != 0 or str(msg.get("status", "")).lower() in ("executed", "filled"):
                        self._epoch += 1
            if kind not in ("orderbook_snapshot","orderbook_delta"):
                return
            ticker = msg.get("market_ticker") if isinstance(msg,dict) else None
            sid, seq = data.get("sid"), data.get("seq")
            if (type(sid) is not int or sid != self._channels.get("orderbook_delta")
                    or type(seq) is not int or seq < 0 or not isinstance(ticker,str) or not ticker
                    or (self._seq is not None and seq != self._seq+1)):
                raise ConnectionError("Missing or nonconsecutive depth sequence")
            if kind == "orderbook_delta" and ticker not in self._seen:
                raise ConnectionError("Depth delta before snapshot")
            self._seq = seq
            self._seen.add(ticker)
            self._quotes.pop(ticker,None)

    def publish(self, book, sent_ms):
        with self._lock:
            observed = datetime.now(timezone.utc)
            if type(sent_ms) is not int or not -1000 <= observed.timestamp()*1000 - sent_ms <= 5000:
                raise ConnectionError("Missing or stale exchange send time")
            # Queueing and decoding consume the same freshness budget as idle time.
            age = max(0., observed.timestamp()-sent_ms/1000)
            bid, ask = book.best_yes_bid, book.best_yes_ask
            if (book.market_ticker in self._seen and book.yes_bids and book.no_bids
                    and bid is not None and ask is not None and 0 < bid < ask < 1):
                self._quotes[book.market_ticker] = (
                    time.monotonic()-age, observed, book.mid_price, bid, ask)

    def quotes(self):
        with self._lock:
            if not REQUIRED.issubset(self._channels):
                return {}
            now = time.monotonic()
            return {tk:(ts,mid) for tk,(stamp,ts,mid,_,_) in self._quotes.items()
                    if 0 <= now-stamp <= self.max_age}

    def invalidate_account(self):
        with self._lock:
            self._epoch += 1

    def account_epoch(self):
        with self._lock:
            return self._epoch

    def depth_sid(self):
        with self._lock:
            return self._channels.get("orderbook_delta")

    def reconcile(self, epoch, fills):
        """A private fill requires a later, complete REST read on the trading thread."""
        with self._lock:
            if epoch != self._epoch or not REQUIRED.issubset(self._channels):
                return
            for row in fills:
                for key in ("trade_id","fill_id"):
                    self._fills.discard((row.get("order_id"),row.get(key)))
            if not self._fills:
                self._reconciled = epoch

    def require_account(self):
        with self._lock:
            if self._epoch != self._reconciled or not REQUIRED.issubset(self._channels):
                raise SafetyViolationError("Waiting for account reconciliation after stream start, loss or fill")

    def require(self, ticker):
        with self._lock:
            self.require_account()
            if ticker not in self.quotes():
                raise SafetyViolationError("No fresh, sequenced two-sided WebSocket depth for this order")
            return self._quotes[ticker][3:]
