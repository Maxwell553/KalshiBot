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
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey

from kalshi_weather.kalshi_public import parse_float
from kalshi_weather.safety import (
    OrderSafetyContext,
    SafetyGuard,
    assert_trading_url_allowed,
)

logger = logging.getLogger(__name__)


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

    def __init__(
        self,
        *,
        trading_base_url: str,
        api_key_id: str,
        private_key_path: Path | str,
        safety_guard: SafetyGuard,
        timeout_seconds: float = 20.0,
        min_request_interval_seconds: float = 0.14,
    ) -> None:
        # HARD SAFETY CHECK: enforce demo host lock (or verified two-key production lock)
        assert_trading_url_allowed(trading_base_url, safety_guard.limits)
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
        self._min_interval = max(0.0, float(min_request_interval_seconds))
        self._last_req_mono: float = 0.0
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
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
    ) -> dict[str, Any]:
        # Re-verify allowed host lock on every authenticated call
        assert_trading_url_allowed(self.base_url, self.safety_guard.limits)
        url = f"{self.base_url}{endpoint_path}"
        m_up = method.upper()
        # Safe retries: GET & DELETE are idempotent; POST /orders carries deterministic
        # client_order_id so retrying strictly on 429 rate-limit is safe and never double-submits.
        max_attempts = 4 if m_up in ("GET", "DELETE") else 2
        resp: httpx.Response | None = None
        for attempt in range(1, max_attempts + 1):
            self._pace()
            headers = self._auth_headers(m_up, endpoint_path)
            resp = self._client.request(
                m_up,
                url,
                params=params,
                json=json_body,
                headers=headers,
            )
            retry_codes = (429, 502, 504) if m_up in ("GET", "DELETE") else (429,)
            if resp.status_code in retry_codes and attempt < max_attempts:
                retry_after = resp.headers.get("Retry-After")
                try:
                    wait_s = min(max(float(retry_after), 0.5), 10.0) if retry_after else 1.5 * attempt
                except ValueError:
                    wait_s = 1.5 * attempt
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
        if resp.status_code >= 400:
            # Log status & error code without ever logging auth headers
            logger.error(
                "Kalshi %s %s failed (%d): %s",
                m_up,
                endpoint_path,
                resp.status_code,
                resp.text[:400],
            )
            resp.raise_for_status()
        return dict(resp.json())

    # ------------------------------------------------------------------
    # Portfolio Reads
    # ------------------------------------------------------------------
    def get_balance(self, *, subaccount: int = 0) -> DemoBalance:
        data = self._request_json(
            "GET",
            "/portfolio/balance",
            params={"subaccount": subaccount},
        )
        bal = parse_float(data.get("balance_dollars"))
        if bal is None and data.get("balance") is not None:
            bal = float(data["balance"]) / 100.0
        pv = parse_float(data.get("portfolio_value_dollars"))
        if pv is None and data.get("portfolio_value") is not None:
            pv = float(data["portfolio_value"]) / 100.0
        return DemoBalance(
            balance_dollars=bal or 0.0,
            portfolio_value_dollars=pv or 0.0,
            updated_ts=data.get("updated_ts"),
        )

    def get_positions(self, *, count_filter: str = "position", limit: int = 200) -> list[dict[str, Any]]:
        data = self._request_json(
            "GET",
            "/portfolio/positions",
            params={"count_filter": count_filter, "limit": limit},
        )
        return list(data.get("market_positions") or [])

    def list_orders(self, *, status: str | None = "resting", limit: int = 200) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        data = self._request_json("GET", "/portfolio/orders", params=params)
        return list(data.get("orders") or [])

    def get_fills(self, *, limit: int = 100) -> list[dict[str, Any]]:
        data = self._request_json("GET", "/portfolio/fills", params={"limit": limit})
        return list(data.get("fills") or [])

    def is_trading_active(self) -> bool:
        """Check Kalshi /exchange/status so maintenance windows skip order writes cleanly."""
        try:
            resp = self._client.get(f"{self.base_url}/exchange/status", timeout=8.0)
            if resp.status_code >= 500:
                logger.warning(
                    "Kalshi /exchange/status returned HTTP %s; pausing order writes for this cycle",
                    resp.status_code,
                )
                return False
            data = resp.json()
            active = bool(data.get("exchange_active", True)) and bool(
                data.get("trading_active", True)
            )
            if not active:
                logger.warning(
                    "Kalshi /exchange/status inactive: exchange_active=%s trading_active=%s",
                    data.get("exchange_active"),
                    data.get("trading_active"),
                )
            return active
        except Exception as exc:
            logger.debug("Kalshi /exchange/status check failed (%s); assuming active", exc)
            return True

    def get_settlements(self, *, limit: int = 100) -> list[dict[str, Any]]:
        data = self._request_json("GET", "/portfolio/settlements", params={"limit": limit})
        return list(data.get("settlements") or [])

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
        self.safety_guard.check_order_allowed(safety_ctx)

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
                raise ValueError("An expiring order requires GTC and a future Unix timestamp")
            body["expiration_time"] = expiration_time

        resp = self._request_json("POST", "/portfolio/events/orders", json_body=body)
        self.safety_guard.record_order_timestamp()
        # Normalize Kalshi V2 response shape: unwrap {"order": {...}} cleanly while preserving
        # top-level metadata so every caller sees exact order_id, fill_count_fp, remaining_count_fp.
        if isinstance(resp.get("order"), dict):
            normalized = dict(resp["order"])
            normalized.setdefault("client_order_id", coid)
            normalized["_raw_envelope"] = resp
            return normalized
        resp.setdefault("client_order_id", coid)
        return resp

    def cancel_order(
        self,
        *,
        order_id: str,
        market_ticker: str,
        subaccount: int = 0,
    ) -> dict[str, Any]:
        """Cancel a resting V2 order (includes `market_ticker` for shard auto-routing)."""
        return self._request_json(
            "DELETE",
            f"/portfolio/events/orders/{order_id}",
            params={
                "market_ticker": market_ticker,
                "exchange_index": -1,
                "subaccount": subaccount,
            },
        )
