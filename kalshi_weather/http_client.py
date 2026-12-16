"""Resilient HTTP client with per-host pacing, rate-limit handling, and retries."""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class RateLimitedHttpClient:
    """Thread-safe GET-only HTTP client with per-host pacing and exponential backoff."""

    def __init__(
        self,
        *,
        user_agent: str,
        default_headers: dict[str, str] | None = None,
        timeout_seconds: float = 20.0,
        min_interval_seconds: float = 0.08,
        max_retries: int = 5,
        backoff_base_seconds: float = 0.6,
        backoff_max_seconds: float = 30.0,
    ) -> None:
        headers = {"User-Agent": user_agent}
        if default_headers:
            headers.update(default_headers)
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            headers=headers,
            follow_redirects=True,
        )
        self._min_interval = min_interval_seconds
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds
        self._backoff_max = backoff_max_seconds
        self._lock = threading.Lock()
        self._last_request_by_host: dict[str, float] = {}

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> RateLimitedHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _pace(self, host: str) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            last = self._last_request_by_host.get(host, 0.0)
            wait = self._min_interval - (now - last)
            if wait > 0:
                time.sleep(wait)
            self._last_request_by_host[host] = time.monotonic()

    def _compute_retry_delay(
        self, attempt: int, response: httpx.Response | None
    ) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(float(retry_after), self._backoff_max)
                except ValueError:
                    pass
            kalshi_reset = response.headers.get("X-RateLimit-Reset")
            if kalshi_reset:
                try:
                    # Kalshi X-RateLimit-Reset is seconds until bucket refills
                    return min(max(float(kalshi_reset), 0.1), self._backoff_max)
                except ValueError:
                    pass
        base = min(self._backoff_base * (2**attempt), self._backoff_max)
        jitter = random.uniform(0.0, base * 0.25)
        return base + jitter

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Issue a rate-limited, retried GET request and decode JSON."""
        host = (urlparse(url).hostname or "").lower()
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            self._pace(host)
            try:
                response = self._client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise
                delay = self._compute_retry_delay(attempt, None)
                logger.warning(
                    "HTTP transport error for %s (%s); retrying in %.2fs (%d/%d)",
                    url,
                    exc,
                    delay,
                    attempt + 1,
                    self._max_retries,
                )
                time.sleep(delay)
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self._max_retries:
                    response.raise_for_status()
                delay = self._compute_retry_delay(attempt, response)
                logger.warning(
                    "HTTP %d for %s; retrying in %.2fs (%d/%d)",
                    response.status_code,
                    url,
                    delay,
                    attempt + 1,
                    self._max_retries,
                )
                time.sleep(delay)
                continue

            response.raise_for_status()
            return response.json()

        assert last_exc is not None
        raise last_exc
