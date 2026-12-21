"""Bounded direct NWS reads when both bulk daily bulletin feeds are down."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import logging
import re
import time
from uuid import UUID

import httpx

from kalshi_weather.read_budget import retry_delay
from kalshi_weather.stations import lst_day_utc_bounds
from kalshi_weather.weather_nws import (
    NWS_BASE_URL, _CLI_VALID_AS_OF_RE, _to_hhmm_24, parse_nws_cli_bulletins, parse_nws_dsm_bulletins,
)

logger = logging.getLogger(__name__)
HOST = "api.weather.gov"
PRODUCTS = NWS_BASE_URL + "/products"
PIL = re.compile(r"(?m)^[ \t]*(DSM|CLI)([A-Z0-9]{3})[ \t]*\r?$")


def _parse(product, stations, issued):
    """Only accept one mapped station, a complete report and a known LST cutoff."""
    text = product["productText"]
    headers = PIL.findall(text)
    if len(headers) != 1 or headers[0][0] != product["productCode"]:
        return None
    kind, code = headers[0]
    station = "K" + code
    if station not in stations:
        return None
    if kind == "DSM":
        rows = parse_nws_dsm_bulletins(text, reference_date=issued.date())
    else:
        # Reject ambiguous or invalid cutoffs before 12-hour conversion can wrap them.
        times = _CLI_VALID_AS_OF_RE.findall(text)
        if len(times) > 1 or any(not 1 <= int(h) <= 12 or int(m) > 59 for h, m, _ in times):
            raise ValueError("Invalid CLI cutoff")
        rows = parse_nws_cli_bulletins(text, pil_to_icao={"CLI" + code: station})
    if len(rows) != 1 or rows[0]["station_icao"] != station:
        return None
    row = rows[0]
    high, low = row["max_temp_f"], row["min_temp_f"]
    if high is None or low is None or not -55 <= low <= high <= 135:
        return None
    hhmm = row["as_of_lst_hhmm"]
    if not re.fullmatch(r"(?:[01]\d|2[0-3])[0-5]\d|2400", hhmm):
        return None
    start, _ = lst_day_utc_bounds(date.fromisoformat(row["target_date_lst"]), stations[station])
    cutoff = start + timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[2:]))
    if not cutoff <= issued <= cutoff + timedelta(hours=12):
        return None
    return row


def _agree(dsm, cli):
    """Compare both extremes for the same station, day and cutoff without changing source rows."""
    for extreme in ("max", "min"):
        if dsm[extreme + "_temp_f"] != cli[extreme + "_temp_f"]:
            return False
        field = extreme + "_time_lst"
        clock = re.fullmatch(r"(0?[1-9]|1[0-2]):?([0-5][0-9])[ \t]*(AM|PM)", cli[field] or "", re.I)
        if not clock:
            return False
        hhmm = _to_hhmm_24(int(clock[1]), int(clock[2]), clock[3])
        if hhmm != dsm[field] or hhmm > cli["as_of_lst_hhmm"]:
            return False
    return True


def _get(client, path, budget, deadline, params=None):
    budget.acquire(HOST, .15, deadline=deadline, max_wait=.4)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError()
    data = bytearray()
    with client.stream("GET", PRODUCTS + path, params=params, timeout=min(1.5, remaining)) as response:
        if response.status_code in (429, 503):
            budget.defer(HOST, retry_delay(response.headers, 60))
        response.raise_for_status()
        for chunk in response.iter_bytes():
            if time.monotonic() > deadline:
                raise TimeoutError()
            if len(data) + len(chunk) > 512_000:
                raise ValueError("Oversized bulletin response")
            data.extend(chunk)
    return json.loads(data)


class BulletinBackup:
    def __init__(self):
        self.products = {}
        self.next_poll = 0.

    def missing(self, db, budget, user_agent):
        """Backfill new keys only. The ordinary receipt/revision writer owns all timestamps."""
        if time.monotonic() < self.next_poll:
            return []
        self.next_poll = time.monotonic() + 90
        try:
            stations = dict(db.execute("""
                SELECT icao_station, MIN(timezone) FROM station_mappings
                WHERE icao_station GLOB 'K[A-Z0-9][A-Z0-9][A-Z0-9]' AND latitude IS NOT NULL
                GROUP BY icao_station HAVING COUNT(DISTINCT timezone)=1
                AND COUNT(timezone)=COUNT(*) AND MIN('K'||cli_code=icao_station)=1
                AND COUNT(cli_code)=COUNT(*)
            """))
            if not stations:
                return []
            with httpx.Client(headers={"User-Agent": user_agent}) as client:
                rows = self._recent(client, stations, budget, datetime.now(timezone.utc))
            logger.info("Direct NWS bulletin backup checked %d products, %d eligible reports",
                        len(self.products), len(rows))
            return [row for key, row in rows.items() if not db.execute("""
                SELECT 1 FROM nws_dsm_reports WHERE station_icao=? AND target_date_lst=?
                AND as_of_lst_hhmm=?
            """, key).fetchone()]
        except httpx.HTTPStatusError as exc:
            logger.warning("Direct NWS bulletin backup unavailable (HTTP %d)", exc.response.status_code)
            return []
        except Exception as exc:
            logger.warning("Direct NWS bulletin backup unavailable (%s)", type(exc).__name__)
            return []

    def _recent(self, client, stations, budget, now):
        deadline = time.monotonic() + 3
        since = now - timedelta(hours=1)
        params = dict(type="DSM,CLI", location=",".join(sorted(s[1:] for s in stations)),
                      start=since.strftime("%Y-%m-%dT%H:%M:%SZ"), limit=100)
        listing = _get(client, "", budget, deadline, params)["@graph"]
        if not isinstance(listing, list) or len(listing) >= 100:
            raise ValueError("Incomplete listing")
        self.products = {m["id"]: self.products[m["id"]] for m in listing if m["id"] in self.products}
        fetched = 0
        grouped = {}
        for meta in listing:
            uid = str(UUID(meta["id"]))
            issued = datetime.fromisoformat(meta["issuanceTime"])
            if issued.tzinfo is None:
                raise ValueError("Missing issuance timezone")
            issued = issued.astimezone(timezone.utc)
            if uid != meta["id"] or not since.replace(microsecond=0) <= issued <= now:
                raise ValueError("Invalid bulletin identity or issuance")
            if uid not in self.products:
                if fetched >= 5:
                    # Finish large releases over several scans before checking for conflicts.
                    return {}
                product = _get(client, "/" + uid, budget, deadline)
                fetched += 1
            else:
                product = self.products[uid]
            if any(product[k] != meta[k] for k in ("id", "productCode", "issuanceTime", "issuingOffice")):
                raise ValueError("Mismatched bulletin metadata")
            self.products[uid] = product
            row = _parse(product, stations, issued)
            if not row:
                continue
            key = row["station_icao"], row["target_date_lst"], row["as_of_lst_hhmm"]
            sources = grouped.setdefault(key, {})
            if sources.setdefault(product["productCode"], row) != row:
                raise ValueError("Conflicting daily bulletins")

        # Compare across sources only after checking every within-source duplicate.
        rows = {}
        for key, sources in grouped.items():
            if len(sources) == 2 and not _agree(sources["DSM"], sources["CLI"]):
                raise ValueError("Conflicting daily bulletins")
            rows[key] = sources.get("CLI") or sources["DSM"]
        return rows
