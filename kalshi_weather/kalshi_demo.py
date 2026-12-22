"""Authenticated Kalshi DEMO Trade API v2 client (strictly demo-only).

Verified against Kalshi official documentation (OpenAPI v3.39.0):
- Demo base URL: `https://external-api.demo.kalshi.co/trade-api/v2`
- Auth headers: `KALSHI-ACCESS-KEY`, `KALSHI-ACCESS-TIMESTAMP` (ms, ±30s tolerance),
  `KALSHI-ACCESS-SIGNATURE` (base64 Ed25519 or RSA-PSS-SHA256 over `ts + METHOD + path_no_query`)
- Order V2 endpoints (v1 `/portfolio/orders` returns 410 Gone):
  - `POST /portfolio/events/orders`
  - `DELETE /portfolio/events/orders/{order_id}?market_ticker=...&exchange_index=-1`
  - `GET /portfolio/events/orders`
- Portfolio endpoints:
  - `GET /portfolio/balance`
  - `GET /portfolio/positions`
  - `GET /portfolio/fills`
  - `GET /portfolio/settlements`

HARD SAFETY GUARANTEES:
- Refuses initialization AND refuses any order/cancel call unless `trading_base_url`
  is in `ALLOWED_DEMO_HOSTS`.
- Every `create_order` passes through `SafetyGuard.check_order_allowed(...)`.
- Never prints or logs API keys or private key material.
"""

from __future__ import annotations

import base64
import logging
import math
import sqlite3
import time
import uuid
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from kalshi_weather.read_budget import ReadBudget, YieldRead, retry_delay
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey

from kalshi_weather import order_receipts
from kalshi_weather.stations import is_celsius_contract
from kalshi_weather.safety import (
    OrderSafetyContext,
    SafetyGuard,
    SafetyViolationError,
    assert_order_matches_context,
)

logger = logging.getLogger(__name__)


def _throttled_read_delay(headers, attempt: int, *, market_page: bool) -> float:
    """Back off on signed GETs even when a batch omits its bucket reading."""
    # Keep the last market-page retry within its five-second budget.
    floor = min(5. if market_page else 10., 1.5 * 2 ** (attempt - 1))
    try:
        reset = float(headers.get("X-RateLimit-Reset", ""))
    except (TypeError, ValueError, OverflowError):
        reset = 0.
    # This hint is seconds until full. An invalid or epoch-sized hint
    # must not freeze the shared reader schedule. Retry-After still wins.
    if math.isfinite(reset) and 0 < reset <= 10:
        floor = max(floor, reset)
    return retry_delay(headers, floor)


def load_private_key(pem_path: Path | str) -> Ed25519PrivateKey | RSAPrivateKey:
    """Load an Ed25519 or RSA private key from a PEM file on disk."""
    raw = Path(pem_path).read_bytes()
    key = serialization.load_pem_private_key(raw, password=None)
    if not isinstance(key, (Ed25519PrivateKey, RSAPrivateKey)):
        raise TypeError(
            f"Unsupported Kalshi private key type: {type(key).__name__}. "
            "Expected Ed25519 or RSA private key."
        )
    return key


def sign_kalshi_request(
    private_key: Ed25519PrivateKey | RSAPrivateKey,
    *,
    timestamp_ms: str,
    method: str,
    path: str,
) -> str:
    """Compute base64 `KALSHI-ACCESS-SIGNATURE` for Ed25519 or RSA-PSS-SHA256 keys.

    Per docs.kalshi.com/getting_started/quick_start_authenticated_requests:
    - Strip query string (`?` and everything after it) from `path`.
    - Pre-sign text = `f"{timestamp_ms}{method.upper()}{path_without_query}"`.
    """
    path_no_query = path.split("?", 1)[0]
    message = f"{timestamp_ms}{method.upper()}{path_no_query}".encode("utf-8")

    if isinstance(private_key, Ed25519PrivateKey):
        sig = private_key.sign(message)
    else:
        sig = private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
    return base64.b64encode(sig).decode("utf-8")


@dataclass(frozen=True)
class DemoBalance:
    balance_dollars: float
    portfolio_value_dollars: float
    updated_ts: int | None


class KalshiDemoClient:
    """Authenticated Kalshi DEMO V2 client with hard demo-host and safety-limit enforcement."""

    before_opening_dispatch: Callable[[str], None] | None = None
    live_read_timeout: httpx.Timeout | None = None
    status_interrupted = False
    status_retry_at = 0.
    fill_pending: Callable[[], bool] | None = None
    stop_requested: Callable[[], bool] | None = None

    def __init__(
        self,
        *,
        trading_base_url: str,
        api_key_id: str,
        private_key_path: Path | str,
        safety_guard: SafetyGuard,
        timeout_seconds: float = 20.0,
        min_request_interval_seconds: float = 0.20,
        budget: ReadBudget | None = None,
    ) -> None:
        # HARD SAFETY CHECK: enforce demo host lock (or verified two-key production lock)
        safety_guard.assert_venue(trading_base_url)
        if urlparse(trading_base_url).path.rstrip("/") != "/trade-api/v2":
            raise SafetyViolationError("Expected the Kalshi V2 trading API root")
        if not api_key_id or not api_key_id.strip():
            raise ValueError(
                "KALSHI_API_KEY_ID is not configured. Set it in `.env` from your Kalshi account."
            )
        if not Path(private_key_path).is_file():
            raise FileNotFoundError(
                f"KALSHI_PRIVATE_KEY_PATH file not found: {private_key_path}"
            )

        self.base_url = trading_base_url.rstrip("/")
        self._api_key_id = api_key_id.strip()
        self._private_key = load_private_key(private_key_path)
        self.safety_guard = safety_guard
        self._base_path = urlparse(self.base_url).path.rstrip("/")
        self.budget = budget
        self._min_interval = max(0.0, float(min_request_interval_seconds))
        self._last_req_mono: float = 0.0
        self.trading_session = object()
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            limits=httpx.Limits(keepalive_expiry=60),
            headers={"User-Agent": "kalshi-weather-trader/0.2"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> KalshiDemoClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _auth_headers(self, method: str, endpoint_path: str) -> dict[str, str]:
        ts_ms = str(int(time.time() * 1000))
        full_path = f"{self._base_path}{endpoint_path}"
        sig = sign_kalshi_request(
            self._private_key,
            timestamp_ms=ts_ms,
            method=method,
            path=full_path,
        )
        return {
            "KALSHI-ACCESS-KEY": self._api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts_ms,
            "KALSHI-ACCESS-SIGNATURE": sig,
        }

    def _pace(self) -> None:
        if self._min_interval <= 0.0:
            return
        now_m = time.monotonic()
        wait = self._min_interval - (now_m - self._last_req_mono)
        if wait > 0.0:
            time.sleep(wait)
        self._last_req_mono = time.monotonic()

    def _request_json(
        self,
        method: str,
        endpoint_path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        write_ctx: OrderSafetyContext | None = None,
    ) -> dict[str, Any]:
        # Re-verify allowed host lock on every authenticated call
        base = self.base_url
        self.safety_guard.assert_venue(base)
        url = f"{base}{endpoint_path}"
        m_up = method.upper()
        # A write requires a fresh safety check and reconciled order state.
        max_attempts = 4 if m_up in ("GET", "DELETE") else 1
        resp: httpx.Response | None = None
        for attempt in range(1, max_attempts + 1):
            self._pace()
            balance = m_up == "GET" and endpoint_path == "/portfolio/balance"
            market_page = m_up == "GET" and endpoint_path == "/markets"
            fill_page = m_up == "GET" and endpoint_path == "/portfolio/fills"
            if fill_page and self.budget:
                self.budget.acquire("fills", .20, max_wait=3)
                self._last_req_mono = time.monotonic()
            if market_page and self.budget:
                # Bound signed market traffic independently of balance and public reads.
                self.budget.acquire("signed-markets", .30, max_wait=5)
                self._last_req_mono = time.monotonic()
            if balance and self.budget:
                self.budget.acquire("balance", 1.1, max_wait=3)
                self._last_req_mono = time.monotonic()
            self.safety_guard.assert_venue(base)
            headers = self._auth_headers(m_up, endpoint_path)
            if m_up == "POST":
                # Pacing, SQLite locks or signing may have used up the freshness
                # budget. A stop may also have arrived since the first check.
                if write_ctx is None:
                    raise SafetyViolationError("Missing order dispatch context")
                if not write_ctx.is_reduce_only:
                    if self.base_url != base:
                        raise SafetyViolationError("Trading endpoint changed during dispatch")
                    checked_at = time.monotonic()
                    if not self.is_trading_active(require_fresh=True):
                        raise SafetyViolationError("Exchange status unavailable or paused. Reconcile before opening.")
                    session = self.trading_session
                # Pacing and signing happen after the trader's initial check.
                # Recheck the actual ticker immediately before a create or amend.
                if not write_ctx.is_reduce_only and self.before_opening_dispatch is not None:
                    ticker = (json_body or {}).get("ticker")
                    if not isinstance(ticker, str) or not ticker:
                        raise SafetyViolationError("Missing guarded order ticker")
                    self.before_opening_dispatch(ticker)
                # The callback can itself wait for the stream lock.
                self.safety_guard.check_order_allowed(write_ctx)
                if not write_ctx.is_reduce_only and (
                    session is not self.trading_session or not 0 <= time.monotonic()-checked_at < 2
                ):
                    self.trading_session = object()
                    raise SafetyViolationError("Exchange status expired during dispatch. Reconcile again.")
                expiry = (json_body or {}).get("expiration_time")
                if expiry is not None and expiry <= time.time():
                    raise SafetyViolationError("Order expired while waiting to dispatch")
            # Pacing, backoff, signing and stream checks can all yield.
            # Emergency cancellation still works under a kill switch.
            if self.base_url != base:
                raise SafetyViolationError("Trading endpoint changed during dispatch")
            self.safety_guard.assert_venue(base)
            # A graceful stop may arrive during signing, pacing or a status read.
            # Keep DELETE and reconciliation available while draining.
            if m_up == "POST" and self.stop_requested is not None and self.stop_requested():
                raise SafetyViolationError("Shutdown requested before order dispatch")
            if m_up == "POST" and self.fill_pending is not None and self.fill_pending():
                raise SafetyViolationError("Reconcile private fills before dispatch")
            resp = self._client.request(
                m_up,
                url,
                params=params,
                json=json_body,
                headers=headers,
                **({"timeout": self.live_read_timeout}
                   if m_up == "GET" and self.live_read_timeout is not None else {}),
            )
            if (balance and self.budget and resp.is_success
                    and time.monotonic() - self._last_req_mono > .10):
                # The initial reservation is still valid if this optional
                # extension contends. Do not discard a fresh account read.
                try:
                    self.budget.balance_received()
                except sqlite3.Error:
                    logger.warning("Balance pacing extension unavailable. Initial reservation retained.")
            wait_s = None
            if m_up == "GET" and resp.status_code == 429:
                wait_s = _throttled_read_delay(resp.headers, attempt, market_page=market_page)
                if self.budget and (fill_page or market_page or balance):
                    if fill_page:
                        bucket, limit = "fills", 3
                    elif market_page:
                        bucket, limit = "signed-markets", 5
                    else:
                        bucket, limit = "balance", 10
                    self.budget.defer(bucket, wait_s)
                    if self.budget.role == "chart":
                        raise YieldRead("Chart deferred after throttling")
                    if wait_s > limit:
                        resp.raise_for_status()
            retry_codes = (429, 502, 504) if m_up in ("GET", "DELETE") else (429,)
            if resp.status_code in retry_codes and attempt < max_attempts:
                if wait_s is None:
                    wait_s = retry_delay(resp.headers, 1.5 * attempt)
                # A long server hold exceeds this request's retry budget.
                # Surface the failure instead of sending an early retry.
                if wait_s > 10:
                    resp.raise_for_status()
                logger.warning(
                    "Kalshi %s %s returned %d; retrying in %.1fs (%d/%d)",
                    m_up,
                    endpoint_path,
                    resp.status_code,
                    wait_s,
                    attempt,
                    max_attempts,
                )
                time.sleep(wait_s)
                continue
            break
        assert resp is not None
        if not 200 <= resp.status_code < 300:
            logger.error("Kalshi %s %s failed (%d)", m_up, endpoint_path, resp.status_code)
            resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("Expected an object from the authenticated API")
        return data

    # ------------------------------------------------------------------
    # Portfolio Reads (with full cursor pagination)
    # ------------------------------------------------------------------
    def _paginate_cursor(
        self,
        endpoint_path: str,
        *,
        result_key: str,
        base_params: dict[str, Any],
        paginate: bool = True,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        """Walk Kalshi V2 cursor pagination completely so reconciliation never silently truncates."""
        out: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        pages = 0
        while True:
            pages += 1
            params = dict(base_params)
            if cursor:
                params["cursor"] = cursor
            data = self._request_json("GET", endpoint_path, params=params)
            if not isinstance(data, dict):
                raise RuntimeError(
                    f"Unexpected non-object payload from {endpoint_path}: {type(data).__name__}"
                )
            batch = data.get(result_key)
            if not isinstance(batch, list) or any(not isinstance(row, dict) for row in batch):
                raise RuntimeError(f"Missing or invalid {result_key} on {endpoint_path}")
            out.extend(batch)
            if not paginate:
                break
            next_cursor = data.get("cursor")
            if not isinstance(next_cursor, str) or next_cursor.strip() != next_cursor:
                raise RuntimeError(f"Missing or invalid pagination cursor on {endpoint_path}")
            if not next_cursor:
                break
            if next_cursor in seen_cursors:
                raise RuntimeError(f"Duplicate pagination cursor on {endpoint_path}")
            seen_cursors.add(next_cursor)
            if pages >= max_pages:
                raise RuntimeError(
                    f"Cursor pagination truncated on {endpoint_path} after {max_pages} pages "
                    f"(collected {len(out)} rows, more pages remain)."
                )
            cursor = next_cursor
        return out

    def open_market_pages(self, series_ticker: str) -> list[dict[str, Any]]:
        """Use the existing venue-bound GET path for a complete, single-series book."""
        rows = self._paginate_cursor(
            "/markets", result_key="markets", max_pages=5,
            base_params={"series_ticker": series_ticker, "status": "open", "limit": 200},
        )
        markets = {}
        for row in rows:
            ticker = row.get("ticker")
            if (not isinstance(ticker, str) or not ticker.startswith(series_ticker + "-")
                    or not ticker.split("-", 1)[1].strip() or ticker.strip() != ticker):
                raise ValueError("Missing or mismatched market ticker")
            if markets.setdefault(ticker, row) != row:
                raise ValueError("Market changed across pages")
        return list(markets.values())

    def get_balance(self, *, subaccount: int = 0) -> DemoBalance:
        data = self._request_json(
            "GET",
            "/portfolio/balance",
            params={"subaccount": subaccount},
        )

        def dollars(name: str) -> float:
            # Prefer the precise field. Never coerce an invalid position mark
            # into zero or silently fall back to a deprecated rounded amount.
            key = name + "_dollars"
            raw = data[key] if key in data else data.get(name)
            try:
                if isinstance(raw, bool) or (key not in data and type(raw) is not int):
                    raise ValueError
                amount = float(raw) if key in data else raw / 100.0
                if not math.isfinite(amount):
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                raise RuntimeError(f"Malformed /portfolio/balance field: {name}") from None
            return amount

        return DemoBalance(
            balance_dollars=dollars("balance"),
            portfolio_value_dollars=dollars("portfolio_value"),
            updated_ts=data.get("updated_ts"),
        )

    def get_positions(
        self,
        *,
        count_filter: str = "position",
        limit: int = 200,
        paginate: bool = True,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        return self._paginate_cursor(
            "/portfolio/positions",
            result_key="market_positions",
            base_params={"count_filter": count_filter, "limit": limit},
            paginate=paginate,
            max_pages=max_pages,
        )

    def list_orders(
        self,
        *,
        status: str | None = "resting",
        limit: int = 200,
        ticker: str | None = None,
        paginate: bool = True,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        if ticker:
            params["ticker"] = ticker
        return self._paginate_cursor(
            "/portfolio/orders",
            result_key="orders",
            base_params=params,
            paginate=paginate,
            max_pages=max_pages,
        )

    def get_fills(
        self,
        *,
        limit: int = 100,
        ticker: str | None = None,
        order_id: str | None = None,
        min_ts: int | None = None,
        paginate: bool = True,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if order_id:
            params["order_id"] = order_id
        if min_ts is not None:
            params["min_ts"] = int(min_ts)
        return self._paginate_cursor(
            "/portfolio/fills",
            result_key="fills",
            base_params=params,
            paginate=paginate,
            max_pages=max_pages,
        )

    def recover_connection(self) -> bool:
        """Only before a new account snapshot. Never reuse an old dispatch grant."""
        if not self.status_interrupted or (self.stop_requested and self.stop_requested()):
            return False
        self._pace()
        # A slow connection can warm the pool, but cannot authorize a trade.
        if not self.is_trading_active() or (self.stop_requested and self.stop_requested()):
            return False
        self._pace()
        return self.is_trading_active(require_fresh=True)

    def is_trading_active(self, *, require_fresh: bool = False) -> bool:
        """Validate automatic routing. Opening orders also need a current server clock."""
        verified = False
        self.status_interrupted = False
        try:
            if self.status_retry_at > time.monotonic():
                return False
            base = self.base_url
            self.safety_guard.assert_venue(base)
            started = time.monotonic()
            resp = self._client.get(f"{base}/exchange/status", timeout=2.0 if require_fresh else 8.0)
            self.safety_guard.assert_venue(base)
            if resp.status_code == 429 or (resp.status_code >= 500 and "retry-after" in resp.headers):
                self.status_retry_at = time.monotonic() + retry_delay(resp.headers, 5.)
            if resp.status_code in (502, 504) and "retry-after" not in resp.headers:
                self.status_interrupted = True
            if self.base_url != base or resp.status_code != 200:
                return False
            data = resp.json()
            if (not isinstance(data, dict) or data.get("exchange_active") is not True
                    or data.get("trading_active") is not True):
                return False
            # Orders use exchange_index=-1. Without an authoritative route for
            # this order, a partial outage blocks opening exposure.
            if require_fresh or "exchange_index_statuses" in data:
                routes = data.get("exchange_index_statuses")
                if not isinstance(routes, list) or not routes:
                    return False
                seen = set()
                for route in routes:
                    if not isinstance(route, dict):
                        return False
                    idx = route.get("exchange_index")
                    if (type(idx) is not int or idx < 0 or idx in seen
                            or route.get("exchange_active") is not True
                            or route.get("trading_active") is not True):
                        return False
                    seen.add(idx)
                if 0 not in seen:
                    return False
            if require_fresh:
                server = parsedate_to_datetime(resp.headers["date"])
                if (server.tzinfo is None or not 0 <= time.monotonic()-started < 2
                        or not -1 <= time.time()-server.timestamp() <= 5
                        or resp.headers.get("age","0") != "0"):
                    return False
            verified = True
            return True
        except Exception as exc:
            self.status_interrupted = isinstance(
                exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))
            logger.warning("Exchange status check failed (%s)", type(exc).__name__)
            return False
        finally:
            if not verified:
                # A later successful probe cannot revive an earlier account read.
                self.trading_session = object()
                logger.warning("Exchange status unavailable or paused. Opening orders blocked.")

    def get_settlements(
        self,
        *,
        limit: int = 100,
        paginate: bool = True,
        max_pages: int = 50,
    ) -> list[dict[str, Any]]:
        return self._paginate_cursor(
            "/portfolio/settlements",
            result_key="settlements",
            base_params={"limit": limit},
            paginate=paginate,
            max_pages=max_pages,
        )

    # ------------------------------------------------------------------
    # Order V2 Writes (Gated by SafetyGuard)
    # ------------------------------------------------------------------
    def create_order(
        self,
        *,
        ticker: str,
        side: str,  # "bid" (buy YES) or "ask" (sell YES / buy NO)
        contracts: int,
        yes_price: float,
        post_only: bool,
        safety_ctx: OrderSafetyContext,
        reduce_only: bool = False,
        time_in_force: str | None = None,
        client_order_id: str | None = None,
        subaccount: int = 0,
        expiration_time: int | None = None,
    ) -> dict[str, Any]:
        """Submit a V2 limit order to Kalshi DEMO after passing ALL hard safety gates."""
        assert_order_matches_context(safety_ctx, side=side, contracts=contracts, yes_price=yes_price,
                                     post_only=post_only, reduce_only=reduce_only, time_in_force=time_in_force)
        self.safety_guard.check_order_allowed(safety_ctx)

        if not reduce_only and is_celsius_contract(ticker):
            raise SafetyViolationError("Unsupported Celsius market")
        if side not in ("bid", "ask"):
            raise ValueError(f"Invalid V2 BookSide: {side!r} (expected 'bid' or 'ask')")

        tif = time_in_force or ("good_till_canceled" if post_only else "immediate_or_cancel")
        coid = client_order_id or f"kwb-{uuid.uuid4().hex[:20]}"

        body: dict[str, Any] = {
            "ticker": ticker,
            "client_order_id": coid,
            "side": side,
            "count": f"{contracts:.2f}",
            "price": f"{yes_price:.4f}",
            "time_in_force": tif,
            "post_only": bool(post_only) if tif == "good_till_canceled" else False,
            "self_trade_prevention_type": "taker_at_cross",
            "cancel_order_on_pause": True,
            "subaccount": subaccount,
            "exchange_index": -1,  # auto-route by ticker
        }
        if reduce_only:
            body["reduce_only"] = True
        if expiration_time is not None:
            if (tif != "good_till_canceled" or type(expiration_time) is not int
                    or expiration_time <= time.time()):
                # A proven local rejection must not strand a pending intent.
                raise SafetyViolationError("An expiring order requires GTC and a future Unix timestamp")
            body["expiration_time"] = expiration_time

        resp = self._request_json("POST", "/portfolio/events/orders", json_body=body, write_ctx=safety_ctx)
        self.safety_guard.record_order_timestamp()
        # Normalize Kalshi V2 response shape: unwrap {"order": {...}} cleanly while preserving
        # top-level metadata so every caller sees exact order_id, fill_count_fp, remaining_count_fp.
        if isinstance(resp.get("order"), dict):
            normalized = dict(resp["order"])
            if resp.get("error") or any(
                key in resp and resp[key] != normalized.get(key)
                for key in ("order_id", "client_order_id", "ticker")
            ):
                raise order_receipts.UncertainOrder("Conflicting order envelope. Intent left pending.")
            normalized["_raw_envelope"] = resp
            resp = normalized
        order_receipts.require_engine_timestamp(resp)
        return order_receipts.created(
            resp, ticker=ticker, client_id=coid, contracts=contracts,
            post_only=post_only, immediate=tif == "immediate_or_cancel",
        )

    def cancel_order(
        self,
        *,
        order_id: str,
        market_ticker: str,
        subaccount: int = 0,
    ) -> dict[str, Any]:
        """Cancel a resting V2 order (includes `market_ticker` for shard auto-routing)."""
        response = self._request_json(
            "DELETE",
            f"/portfolio/events/orders/{order_id}",
            params={
                "market_ticker": market_ticker,
                "exchange_index": -1,
                "subaccount": subaccount,
            },
        )

        order_receipts.require_engine_timestamp(response)
        order_receipts.canceled(response, order_id=order_id, ticker=market_ticker)
        return response

    def cancel_orders_batch(
        self,
        order_ids: list[str],
        *,
        market_tickers: dict[str, str] | None = None,
        expected: dict | None = None,
        chunk_size: int = 20,
    ) -> list[str]:
        """V2 auto-routing needs each order's market. Unconfirmed IDs require reconciliation."""
        if not order_ids:
            return []
        if (not market_tickers or not 1 <= chunk_size <= 20 or len(set(order_ids)) != len(order_ids)
                or any(not isinstance(oid,str) or not oid.strip() or not market_tickers.get(oid)
                       for oid in order_ids)):
            raise ValueError("Batch cancellation requires distinct order IDs and market tickers")
        confirmed = []
        for i in range(0,len(order_ids),chunk_size):
            chunk = order_ids[i:i+chunk_size]
            payload = [{"order_id":oid, "market_ticker":market_tickers[oid],
                        "subaccount":0, "exchange_index":-1} for oid in chunk]
            response = self._request_json("DELETE", "/portfolio/events/orders/batched",
                                          json_body={"orders":payload})
            rows = response.get("orders")
            if not isinstance(rows,list):
                raise order_receipts.UncertainOrder("Malformed cancellation batch")
            seen = set()
            for row in rows:
                if not isinstance(row,dict) or row.get("error"):
                    continue
                oid = row.get("order_id")
                if oid not in chunk or oid in seen:
                    raise order_receipts.UncertainOrder("Unexpected batch cancellation ID")
                seen.add(oid)
                order_receipts.require_engine_timestamp(row)
                order_receipts.canceled(row,order_id=oid,ticker=market_tickers[oid],
                                        expected=(expected or {}).get(oid))
                confirmed.append(oid)
        return confirmed

    def amend_order(
        self,
        *,
        order_id: str,
        ticker: str,
        side: str,
        contracts: int,
        yes_price: float,
        client_order_id: str | None = None,
        updated_client_order_id: str | None = None,
        safety_ctx: OrderSafetyContext | None = None,
    ) -> dict[str, Any]:
        """Amend an existing V2 order. Count is total fillable size including prior fills."""
        assert_order_matches_context(safety_ctx, side=side, contracts=contracts, yes_price=yes_price,
                                     post_only=False, reduce_only=False, time_in_force="good_till_canceled")
        self.safety_guard.check_order_allowed(safety_ctx)
        if is_celsius_contract(ticker):
            raise SafetyViolationError("Unsupported Celsius market")
        if abs(yes_price-round(yes_price, 2)) > 1e-10:
            raise SafetyViolationError("Amendment price conflicts with the integer-cent field")
        body: dict[str, Any] = {
            "ticker": ticker,
            "side": side,
            "count": f"{contracts:.2f}",
            "price": f"{yes_price:.4f}",
            "exchange_index": -1,
        }
        if client_order_id:
            body["client_order_id"] = client_order_id
        if updated_client_order_id:
            body["updated_client_order_id"] = updated_client_order_id
        resp = self._request_json(
            "POST",
            f"/portfolio/events/orders/{order_id}/amend",
            json_body=body, write_ctx=safety_ctx,
        )
        self.safety_guard.record_order_timestamp()
        order_receipts.require_engine_timestamp(resp)
        order_receipts.amended(resp, ticker=ticker, order_id=order_id, contracts=contracts,
                               client_id=updated_client_order_id or client_order_id)
        return resp
