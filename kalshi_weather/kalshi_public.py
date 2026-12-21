"""Read-only public Kalshi Trade API v2 client for Stage 1 market discovery & snapshots.

This client NEVER sends authentication headers and NEVER exposes any order-placement
endpoints. It talks exclusively to public read-only market data endpoints.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

from kalshi_weather.config import DEFAULT_PUBLIC_MARKET_DATA_BASE_URL
from kalshi_weather.read_budget import ReadBudget
from kalshi_weather.http_client import RateLimitedHttpClient

logger = logging.getLogger(__name__)

# Non-weather series inside Kalshi's "Climate and Weather" category to exclude
EXCLUDED_NON_WEATHER_SERIES: frozenset[str] = frozenset(
    {
        "KXBIGGESTQUAKE",
    }
)


def parse_float(value: Any) -> float | None:
    """Safely parse a fixed-point string (`yes_bid_dollars`, `volume_fp`) to float."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class ParsedOrderbook:
    """Normalized top-of-book and depth metrics from `GET /markets/{ticker}/orderbook`."""

    best_yes_bid: float | None
    best_yes_bid_size: float | None
    best_yes_ask: float | None
    best_yes_ask_size: float | None
    spread_dollars: float | None
    yes_bid_depth_5: float
    yes_ask_depth_5: float
    raw_orderbook: dict[str, Any]


def parse_orderbook_response(payload: dict[str, Any]) -> ParsedOrderbook:
    """Parse Kalshi's `orderbook_fp` payload into best YES bid/ask and top-5 depth.

    Per Kalshi docs (`GET /markets/{ticker}/orderbook`):
    - `orderbook_fp.yes_dollars` and `orderbook_fp.no_dollars` are `[price_str, qty_str]`
      lists sorted ascending by price, so the BEST (highest) bid is the LAST element.
    - A NO bid at price `p` is equivalent to a YES ask at `1.00 - p` with the same size.
    """
    ob = payload.get("orderbook_fp") or {}
    yes_levels: list[list[str]] = ob.get("yes_dollars") or []
    no_levels: list[list[str]] = ob.get("no_dollars") or []

    best_yes_bid: float | None = None
    best_yes_bid_size: float | None = None
    if yes_levels:
        best_yes_bid = parse_float(yes_levels[-1][0])
        best_yes_bid_size = parse_float(yes_levels[-1][1])

    best_yes_ask: float | None = None
    best_yes_ask_size: float | None = None
    if no_levels:
        best_no_bid = parse_float(no_levels[-1][0])
        if best_no_bid is not None:
            best_yes_ask = round(1.0 - best_no_bid, 4)
        best_yes_ask_size = parse_float(no_levels[-1][1])

    spread: float | None = None
    if best_yes_bid is not None and best_yes_ask is not None:
        spread = round(best_yes_ask - best_yes_bid, 4)

    yes_bid_depth_5 = sum(
        parse_float(lvl[1]) or 0.0 for lvl in yes_levels[-5:]
    )
    yes_ask_depth_5 = sum(
        parse_float(lvl[1]) or 0.0 for lvl in no_levels[-5:]
    )

    return ParsedOrderbook(
        best_yes_bid=best_yes_bid,
        best_yes_bid_size=best_yes_bid_size,
        best_yes_ask=best_yes_ask,
        best_yes_ask_size=best_yes_ask_size,
        spread_dollars=spread,
        yes_bid_depth_5=round(yes_bid_depth_5, 2),
        yes_ask_depth_5=round(yes_ask_depth_5, 2),
        raw_orderbook=ob,
    )


class KalshiPublicClient:
    """Public read-only Kalshi API client (no authentication, no write endpoints)."""

    def __init__(
        self,
        base_url: str = DEFAULT_PUBLIC_MARKET_DATA_BASE_URL,
        http_client: RateLimitedHttpClient | None = None,
        budget: ReadBudget | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_http = http_client is None
        self._http = http_client or RateLimitedHttpClient(
            user_agent="kalshi-weather-collector/0.1",
            # Keep the slower, unauthenticated background sweep off the trading path.
            min_interval_seconds=0.65 if budget and budget.role == "collector" else 0.42,
            adaptive_pacing=True,
            budget=budget,
        )

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> KalshiPublicClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def list_series(
        self,
        *,
        category: str = "Climate and Weather",
        include_volume: bool = True,
    ) -> list[dict[str, Any]]:
        """List Kalshi series in a category (`GET /series`)."""
        params: dict[str, Any] = {
            "category": category,
            "include_volume": str(include_volume).lower(),
        }
        data = self._http.get_json(f"{self.base_url}/series", params=params)
        return list(data.get("series") or [])

    def list_markets(
        self,
        *,
        series_ticker: str,
        status: str | None = "open",
        limit: int = 200,
        max_pages: int = 5,
        require_complete: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch markets for a series with cursor pagination and ticker deduplication."""
        markets_by_ticker: dict[str, dict[str, Any]] = {}
        cursor: str | None = None
        seen: set[str] = set()

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "series_ticker": series_ticker,
                "limit": limit,
            }
            if status:
                params["status"] = status
            if cursor:
                params["cursor"] = cursor

            data = self._http.get_json(f"{self.base_url}/markets", params=params)
            if require_complete:
                if not isinstance(data, dict) or not isinstance(data.get("markets"), list):
                    raise ValueError("Invalid market page")
                token = data.get("cursor")
                if not isinstance(token, str) or token.strip() != token or token in seen:
                    raise ValueError("Invalid or repeated market cursor")
                seen.add(token)
            for m in data.get("markets") or []:
                if require_complete and (not isinstance(m, dict) or not isinstance(m.get("ticker"), str)
                                         or not m["ticker"].strip()):
                    raise ValueError("Invalid market record")
                ticker = m.get("ticker")
                if ticker:
                    if require_complete and ticker in markets_by_ticker and markets_by_ticker[ticker] != m:
                        raise ValueError("Market changed across pages")
                    markets_by_ticker[ticker] = m

            cursor = data.get("cursor") or None
            if not cursor:
                break
        else:
            if require_complete:
                raise ValueError("Incomplete market sweep at page limit")

        return list(markets_by_ticker.values())

    def get_market(self, ticker: str) -> dict[str, Any]:
        """Fetch live top-of-book metadata for one market (`GET /markets/{ticker}`)."""
        data = self._http.get_json(f"{self.base_url}/markets/{ticker}")
        return dict(data.get("market") or data)

    @staticmethod
    def _best_bid(book: dict, key: str) -> tuple[Decimal, Decimal] | None:
        if not isinstance(book, dict) or key not in book or not isinstance(book[key], list):
            raise ValueError("Missing book side")
        best = None
        for row in book[key]:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError("Malformed book level")
            try:
                bid, size = (Decimal(str(value)) for value in row)
            except InvalidOperation as exc:
                raise ValueError("Invalid book number") from exc
            if not bid.is_finite() or not size.is_finite() or not 0 < bid < 1 or size <= 0:
                raise ValueError("Invalid book price or size")
            if best is None or bid > best[0]:
                best = (bid, size)
        return best

    def maker_would_cross(
        self, ticker: str, side: str, yes_price: float, *, deadline: float,
        verify_top: Callable | None = None,
    ) -> bool:
        """Check crossing first, then optionally validate both sides of the same response."""
        if side not in ("bid", "ask"):
            raise ValueError("Invalid maker side")
        data = self._http.get_json(
            f"{self.base_url}/markets/{ticker}/orderbook", params={"depth": 1}, deadline=deadline,
        )
        book = data.get("orderbook_fp") if isinstance(data, dict) else None
        buying = side == "bid"
        opposite = self._best_bid(book, "no_dollars" if buying else "yes_dollars")
        price = Decimal(str(yes_price))
        if opposite and (price >= 1 - opposite[0] if buying else price <= opposite[0]):
            return True
        if verify_top is not None:
            same = self._best_bid(book, "yes_dollars" if buying else "no_dollars")
            yes, no = (same, opposite) if buying else (opposite, same)
            verify_top(yes, no)
        return False

    def get_orderbook(self, ticker: str, *, depth: int = 5) -> ParsedOrderbook:
        """Fetch and parse a market orderbook (`GET /markets/{ticker}/orderbook`)."""
        params: dict[str, Any] = {}
        if depth > 0:
            params["depth"] = depth
        data = self._http.get_json(
            f"{self.base_url}/markets/{ticker}/orderbook",
            params=params,
        )
        return parse_orderbook_response(data)

    def discover_open_daily_weather_series(
        self,
        *,
        include_single_date_rain: bool = False,
    ) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        """Discover all daily weather series that currently have open markets.

        By default focuses on recurring daily temperature (`KXHIGH*`, `KXLOWT*`) and
        multi-city daily rain (`KXRAIN`). Set `include_single_date_rain=True` to also
        include one-off future-dated daily rain series (`KXRAIND*`, `KXRAINONT`).
        """
        all_series = self.list_series(category="Climate and Weather", include_volume=True)
        daily_candidates = [
            s
            for s in all_series
            if s.get("frequency") == "daily"
            and s.get("ticker") not in EXCLUDED_NON_WEATHER_SERIES
        ]

        discovered: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for s in daily_candidates:
            ticker = str(s["ticker"])
            if not include_single_date_rain and (
                ticker.startswith("KXRAIND") or ticker == "KXRAINONT"
            ):
                continue
            markets = self.list_markets(series_ticker=ticker, status="open", limit=200)
            if markets:
                discovered.append((s, markets))
                logger.debug("Discovered %s with %d open markets", ticker, len(markets))

        discovered.sort(
            key=lambda item: -(parse_float(item[0].get("volume_fp")) or 0.0)
        )
        return discovered
