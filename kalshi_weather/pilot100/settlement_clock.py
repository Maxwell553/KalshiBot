"""When a historical settlement can affect collateral and later decisions."""
from math import isfinite

RECEIPT_CLOCK = "exchange_and_local_receipt_v1"
LEGACY = "exchange_only_unverified"


def validate_clock(data):
    """Never silently downgrade a partial or damaged receipt-aware archive."""
    quotes = data["quotes"]
    if "settlement_clock" not in data and all("available_at" not in q for q in quotes):
        return LEGACY
    if data.get("settlement_clock") != RECEIPT_CLOCK:
        raise ValueError("Unknown settlement clock")
    seen = {}
    for q in quotes:
        settle, available = q.get("settle"), q.get("available_at")
        if (any(type(t) not in (float, int) or not isfinite(t) for t in (settle, available))
                or not 0 < settle <= available):
            raise ValueError("Invalid or missing settlement receipt")
        label = (settle, available, q["result"])
        if seen.setdefault(q["ticker"], label) != label:
            raise ValueError("Inconsistent settlement records for one market")
    return RECEIPT_CLOCK


def available_at(q):
    """For use after validate_clock. Only legacy fixtures lack available_at."""
    return q.get("available_at", q["settle"])
