"""Public hourly city temperature index. No trading client or credential access.

The timestamp on an index point is the observation minute. Historical replay
reserves five minutes for publication plus one minute for transport. A live
consumer must also enforce its own response receipt time.
"""
from __future__ import annotations

from decimal import Decimal
from math import isfinite

MEMBERS = {
    "nyc": frozenset("KCDW KEWR KFRG KHPN KISP KLGA KSMQ KTEB".split()),
    "miami": frozenset("KFLL KFXE KMIA KOPF KPMP".split()),
    "chicago": frozenset("KARR KDPA KMDW KORD KPWK".split()),
    "la-coastal": frozenset("KHHR KLAX KLGB KSMO KSNA".split()),
}
PUBLICATION = 300
HISTORICAL_DELAY = PUBLICATION + 60


def _numeric(x):
    return type(x) in (int, float) and -100 <= x <= 160


def canonical(city: str, row: dict, minute: int, decision: float, *,
              received: float | None = None, delay: int = HISTORICAL_DELAY) -> int | None:
    """Return integer hundredths of a degree or abstain. No gap filling."""
    if (city not in MEMBERS or type(minute) is not int or minute % 60
            or type(delay) is not int or delay < HISTORICAL_DELAY
            or type(decision) not in (int, float) or not isfinite(decision)
            or minute + delay > decision or not isinstance(row, dict)):
        return None
    if received is not None and (type(received) not in (float, int)
                                 or not minute + PUBLICATION <= received <= decision):
        return None
    t = minute * 1000
    if (type(row.get("t")) is not int or row["t"] != t or "receipt_basis" in row
            or row.get("status") not in ("normal", "degraded")
            or not _numeric(row.get("v")) or type(row.get("contributors")) is not int
            or not isinstance(row.get("stations"), list)):
        return None
    value = Decimal(str(row["v"])) * 100
    if value != int(value):
        return None
    members = MEMBERS[city]
    remaining = set(members)
    count = 0
    exact = True
    for station in row["stations"]:
        if not isinstance(station, dict) or not isinstance(station.get("station_id"), str):
            return None
        key = station["station_id"].removesuffix("1M")
        if key not in remaining:
            return None
        remaining.remove(key)
        if station.get("code") in ("missing", "late", "range", "rate_spatial", "extreme"):
            exact = False
            continue
        if station.get("code") != "ok" or not _numeric(station.get("temp_f")):
            return None
        obs = station.get("obs_time_ms", t)
        wire = station.get("received_at_ms")
        if (type(obs) is not int or type(wire) is not int or not obs <= wire <= t+300000
                or not t-4500000 <= obs <= t):
            return None
        if station.get("source") == "metar":
            if "obs_time_ms" not in station:
                return None
            exact = False
        elif (station.get("source") != "hf_asos" or obs != t
              or not station["station_id"].endswith("1M")):
            return None
        count += 1
    if (remaining or count != row["contributors"] or count < len(members)-1
            or (row["status"] == "normal") != exact):
        return None
    return int(value)
