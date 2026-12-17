"""Paced, credential-free public GETs. Never use a partial page set as evidence."""
import json
from decimal import Decimal, InvalidOperation
from math import ceil, floor, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from kalshi_weather.config import DEFAULT_PUBLIC_MARKET_DATA_BASE_URL as PUBLIC
from kalshi_weather.http_client import RateLimitedHttpClient
from .inputs import epoch, fingerprint


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(value, out, sort_keys=True, allow_nan=False)
    Path(out.name).replace(path)


def _amount(value):
    try:
        amount = Decimal(str(value))
        if (not amount.is_finite() or amount <= 0 or amount != amount.quantize(Decimal(".0001"))
                or Decimal(str(float(amount))) != amount):
            raise ValueError("Invalid public fixed-point value")
        return amount
    except InvalidOperation as exc:
        raise ValueError("Invalid public fixed-point value") from exc


def fetch(client, ticker: str, start: int, end: int, cutoff: float) -> list:
    trades = {}
    endpoints = []
    if start <= cutoff:
        endpoints.append("/historical/trades")
    if end >= cutoff:
        endpoints.append("/markets/trades")
    for endpoint in endpoints:
        seen = set()
        params = dict(ticker=ticker, min_ts=start-1, max_ts=end+1, limit=1000)
        while True:
            page = client.get_json(PUBLIC+endpoint, params=params)
            if not isinstance(page.get("trades"), list) or "cursor" not in page:
                raise ValueError("Incomplete public trade response")
            for row in page["trades"]:
                if (row["ticker"] != ticker or not isinstance(row["trade_id"], str)
                        or not row["trade_id"].strip()):
                    raise ValueError("Invalid trade identity")
                if row["is_block_trade"] is True:
                    continue
                side = row.get("taker_outcome_side", row.get("taker_side"))
                px, size = _amount(row["yes_price_dollars"]), _amount(row["count_fp"])
                if (row["is_block_trade"] is not False or side not in ("yes", "no")
                        or row.get("taker_side",side) != side
                        or ("taker_book_side" in row and
                            row["taker_book_side"] != ("bid" if side=="yes" else "ask"))
                        or px >= 1 or ("no_price_dollars" in row and px+_amount(row["no_price_dollars"])!=1)):
                    raise ValueError("Invalid public trade")
                stamp = epoch(row["created_time"])
                item = [stamp, side, float(px), float(size), row["trade_id"]]
                if start <= stamp <= end and trades.setdefault(row["trade_id"], item) != item:
                    raise ValueError("Conflicting trade ID")
            cursor = page["cursor"]
            if cursor == "":
                break
            if not isinstance(cursor, str) or cursor in seen or len(seen) >= 1000:
                raise ValueError("Broken pagination")
            seen.add(cursor)
            params["cursor"] = cursor
    return sorted(trades.values())


def windows(data: dict) -> dict:
    bounds = {}
    for q in data["quotes"]:
        t = q["ticker"]
        lo, hi = bounds.get(t, (q["ready"], q["expires"]))
        bounds[t] = [floor(min(lo, q["ready"])), ceil(max(hi, q["expires"]))]
    return bounds


def book_windows(data):
    """Include the time spent collecting a book, even for minute-resolution archives."""
    bounds = windows(data)
    for q in data["quotes"]:
        start = q.get("book_requested", q["snapshot"])
        if (("book_requested" in q) != ("book_received" in q)
                or not 0 <= q["snapshot"] <= start <= q.get("book_received",start) <= q["ready"] < q["expires"]
                or not isfinite(q["expires"])):
            raise ValueError("Invalid market observation interval")
        span = bounds[q["ticker"]]
        span[0] = min(span[0],floor(start))
    return bounds


def backfill(data: dict, cache: Path, *, include_book=False) -> dict:
    result = {}
    spans = book_windows(data) if include_book else windows(data)
    with RateLimitedHttpClient(user_agent="weather-pilot-research/1", min_interval_seconds=0.75) as client:
        cutoff = epoch(client.get_json(PUBLIC+"/historical/cutoff")["trades_created_ts"])
        for tk, (start, end) in sorted(spans.items()):
            path = cache / (fingerprint(["trade_fields_v2", tk, start, end]) + ".json")
            if not path.exists():
                rows = fetch(client, tk, start, end, cutoff)
                write_json(path, dict(ticker=tk, start=start, end=end, trades=rows, digest=fingerprint(rows)))
            doc = json.loads(path.read_text())
            if ([doc["ticker"], doc["start"], doc["end"]] != [tk, start, end]
                    or doc.get("digest") != fingerprint(doc["trades"])):
                raise ValueError("Cache window mismatch")
            result[tk] = doc["trades"]
    return result
