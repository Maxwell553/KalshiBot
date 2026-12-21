"""Resilient HTTP client with per-host pacing, rate-limit handling, and retries."""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from kalshi_weather.read_budget import ReadBudget, retry_delay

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
        adaptive_pacing: bool = False,
        budget: ReadBudget | None = None,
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
        self.budget = budget
        self._adaptive = adaptive_pacing
        self._slow_until: dict[str, float] = {}
        self._cooldown: dict[str, float] = {}
        self._market_penalty: dict[str, float] = {}

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> RateLimitedHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _pace(self, host: str, deadline: float | None = None) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            last = self._last_request_by_host.get(host, -math.inf)
            # Back off across series in this sweep without lowering the normal floor.
            factor = self._market_penalty.get(host, 1.25) if now < self._slow_until.get(host, 0) else 1.0
            ready = max(last + self._min_interval * factor, self._cooldown.get(host, 0))
            if deadline is not None and ready >= deadline:
                raise TimeoutError("Public read deadline would expire during pacing")
            if ready > now:
                time.sleep(ready - now)
            self._last_request_by_host[host] = time.monotonic()

    def _compute_retry_delay(
        self, attempt: int, response: httpx.Response | None
    ) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    seconds = float(retry_after)
                    if math.isfinite(seconds) and seconds >= 0:
                        return min(seconds, self._backoff_max)
                except ValueError:
                    pass
            kalshi_reset = response.headers.get("X-RateLimit-Reset")
            if kalshi_reset:
                try:
                    # Kalshi X-RateLimit-Reset is seconds until bucket refills
                    seconds = float(kalshi_reset)
                    if math.isfinite(seconds) and seconds >= 0:
                        return min(max(seconds, 0.1), self._backoff_max)
                except ValueError:
                    pass
        base = min(self._backoff_base * (2**attempt), self._backoff_max)
        jitter = random.uniform(0.0, base * 0.25)
        return base + jitter

    def _reserve_market_headroom(self, host, headers):
        """Leave room for two more reads when the venue reports a low IP balance."""
        try:
            remaining, cost, reset = (
                float(headers["X-RateLimit-" + name]) for name in ("Remaining", "Cost", "Reset"))
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        if (all(map(math.isfinite, (remaining, cost, reset))) and cost > 0
                and 0 <= remaining < 2 * cost and reset > 0):
            with self._lock:
                until = time.monotonic() + min(reset, self._backoff_max)
                self._cooldown[host] = max(until, self._cooldown.get(host, 0))

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        deadline: float | None = None,
    ) -> Any:
        """Issue a rate-limited, retried GET request and decode JSON."""
        host = (urlparse(url).hostname or "").lower()
        last_exc: Exception | None = None
        collector_backoff = 0.0
        background = self._adaptive and self.budget is not None and self.budget.role == "collector"

        for attempt in range(self._max_retries + 1):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Public read deadline expired")
            self._pace(host, deadline)
            if self.budget:
                self.budget.acquire(host, self._min_interval, deadline=deadline,
                                    max_wait=70 if background else (5 if self.budget.role == "trader" else 35),
                                    background_market=background)
            try:
                if deadline is None:
                    response = self._client.get(url, params=params)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Public read deadline expired during pacing")
                    response = self._client.get(url, params=params, timeout=remaining)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    raise
                delay = self._compute_retry_delay(attempt, None)
                if deadline is not None and time.monotonic() + delay >= deadline:
                    raise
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

            if background and response.is_success:
                self._reserve_market_headroom(host, response.headers)

            if response.status_code in RETRYABLE_STATUS_CODES:
                delay = self._compute_retry_delay(attempt, response)
                if self.budget and response.status_code == 429:
                    if background:
                        # Server hints are minimum waits. Repeated 429s must still
                        # back off exponentially when the hint stays constant.
                        delay = max(delay, min(self._backoff_max, 2. ** min(attempt, 6)))
                    cooldown = retry_delay(response.headers, max(delay, 1.0))
                    self.budget.defer(host, cooldown)
                    if cooldown > self._backoff_max or (self.budget.role == "trader" and cooldown > 5):
                        response.raise_for_status()
                    delay = cooldown
                    if background:
                        # Grow from the last actual wait for this page even if the
                        # reset hint shrinks. Keep the extra delay off the trader.
                        delay = max(delay, min(self._backoff_max, 2 * collector_backoff))
                        collector_backoff = delay
                if self._adaptive and response.status_code == 429:
                    with self._lock:
                        until = time.monotonic() + delay
                        self._cooldown[host] = max(until, self._cooldown.get(host, 0))
                        if background:
                            prior = 1.
                            if time.monotonic() < self._slow_until.get(host, 0):
                                prior = self._market_penalty.get(host, 1.)
                            self._market_penalty[host] = min(2., prior * 1.5)
                        self._slow_until[host] = self._cooldown[host] + (120 if background else 60)
                if attempt >= self._max_retries or (deadline is not None and time.monotonic() + delay >= deadline):
                    response.raise_for_status()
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
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Public read response arrived too late")
            return response.json()

        assert last_exc is not None
        raise last_exc
