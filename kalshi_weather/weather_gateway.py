"""Bounded, temperature-only fallback for stations near their next hourly report."""
from datetime import datetime, timezone
import logging
import re
import time

import httpx

from .read_budget import retry_delay
from .weather_nws import parse_metar_exact_temps_f

HOST = "tgftp.nws.noaa.gov"
ROOT = f"https://{HOST}/data/observations/metar/stations"
logger = logging.getLogger(__name__)


def gateway_row(content, station, now):
    """Accept one recent US METAR with an independent, matching UTC file header."""
    if len(content) > 2048 or not re.fullmatch(r"K[A-Z0-9]{3}", station):
        return None
    try:
        header, raw = content.decode("ascii").strip().splitlines()
        stamp = datetime.strptime(header, "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    if not 0 <= (now - stamp).total_seconds() <= 1800:
        return None
    head = raw.partition(" RMK ")[0]
    if not head.startswith(f"{station} {stamp:%d%H%M}Z "):
        return None
    if not re.search(r"Z (?:AUTO )?(?:\d{3}|VRB)\d{2,3}(?:G\d{2,3})?KT ", head):
        return None
    if len(re.findall(r"\b\d{6}Z\b", raw)) != 1 or re.search(r"\b(?:NIL|COR|TEST)\b", raw):
        return None
    temps = re.findall(r"(?:^| )(M?\d{2})/(?:M?\d{2}|//)?(?= |$)", head)
    if len(temps) != 1 or not re.search(r" M?\d{2}/(?:M?\d{2}|//)? A\d{4}$", head):
        return None
    tc = int(temps[0].replace("M", "-"))
    tf = round(32 + 1.8 * tc, 2)
    exact, _, _ = parse_metar_exact_temps_f(raw)
    if not -55 <= tf <= 135 or (exact is not None and abs(exact - tf) > .901):
        return None
    # Coarse evidence only. AviationWeather can replace it with the full report.
    return dict(station_icao=station, obs_time_utc=stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
                temp_c=tc, temp_f=tf, raw_text="NWS TG TEMP")


class GatewayFeed:
    def __init__(self):
        self.attempts = {}
        self.next_poll = 0.

    def refresh(self, store, ages, user_agent, budget, stop):
        now = time.monotonic()
        if now < self.next_poll:
            return
        # Allow small jitter from the bulk download at the start of each pass.
        self.next_poll = now + 55
        due = [s for s, age in ages.items() if age >= 55 and re.fullmatch(r"K[A-Z0-9]{3}", s)]
        for station in sorted(due, key=lambda s: (self.attempts.get(s, -1), -ages[s], s))[:2]:
            if stop.is_set():
                return
            self.attempts[station] = now
            try:
                if budget:
                    budget.acquire(HOST, .65, max_wait=1)
                with httpx.stream("GET", f"{ROOT}/{station}.TXT", timeout=3,
                                  headers={"User-Agent": user_agent, "Accept-Encoding": "identity"}) as r:
                    if r.status_code in (429, 503):
                        delay = retry_delay(r.headers, 120)
                        self.next_poll = time.monotonic() + delay
                        if budget:
                            budget.defer(HOST, delay)
                        logger.warning("NWS gateway deferred after HTTP %d", r.status_code)
                        return
                    r.raise_for_status()
                    content = bytearray()
                    for chunk in r.iter_raw():
                        content.extend(chunk)
                        if len(content) > 2048 or time.monotonic() - now > 8:
                            raise ValueError("Gateway response exceeded budget")
                row = gateway_row(content, station, datetime.now(timezone.utc))
                if row and not stop.is_set() and store.insert_nws_observations([row], new_times_only=True):
                    logger.info("NWS gateway received newer temperature for %s", station)
            except Exception as exc:
                logger.warning("NWS gateway unavailable (%s). Retaining direct feeds.", type(exc).__name__)
