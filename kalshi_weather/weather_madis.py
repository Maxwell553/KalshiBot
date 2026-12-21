"""Supplemental NOAA high-frequency ASOS reports, independent of station count."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
import io
import logging
import math
import tempfile
import time

import httpx

from kalshi_weather.read_budget import retry_delay

logger = logging.getLogger(__name__)
HOST = "madis-data.ncep.noaa.gov"
ROOT = f"https://{HOST}/madisPublic1/data/LDAD/hfmetar/netCDF"
MAX_PACKED = 4_000_000
# NOAA may preallocate tens of thousands of blank NetCDF records.
# Bound the whole archive separately from the number of actual reports.
MAX_UNPACKED = 128_000_000
MAX_RECORDS = 80_000
MAX_REPORTS = 30_000
TIME_UNIT = b"seconds since 1970-1-1 00:00:00.0"


def _text(value):
    return value.tobytes().rstrip(b"\0 ").decode("ascii")


def _reports(dataset, stations, hour, now):
    if (dataset.title != b"MADIS - Meteorological Surface - High frequency METAR"
            or dataset.startTime != hour.strftime("%Y-%m-%dT%H:00:00Z").encode()
            or dataset.endTime != hour.strftime("%Y-%m-%dT%H:59:59Z").encode()):
        raise ValueError("Wrong MADIS product or hour")
    v = dataset.variables
    if (v["temperature"].units != b"kelvin"
            or any(v[k].units != TIME_UNIT for k in ("observationTime", "reportTime", "receivedTime"))):
        raise ValueError("Unexpected MADIS units")

    accepted = {}
    reports = 0
    for i, ident in enumerate(v["stationId"][:]):
        station = _text(ident)
        if not station:
            continue
        reports += 1
        if reports > MAX_REPORTS:
            raise ValueError("Too many populated MADIS reports")
        if station not in stations:
            continue
        stamp = float(v["observationTime"][i])
        if not (hour.timestamp() <= stamp < hour.timestamp() + 3600
                and stamp % 300 == 0 and 0 <= now.timestamp() - stamp <= 1800):
            continue
        key = station, stamp
        obs = datetime.fromtimestamp(stamp, timezone.utc)
        celsius = float(v["temperature"][i]) - 273.15
        raw = _text(v["rawMessage"][i]).split(",")
        # No interpolation. Only a full QC pass, a healthy sensor, and a
        # matching original station, timestamp and whole-degree report qualify.
        if not (_text(v["providerId"][i]) == station
                and _text(v["dataProvider"][i]) == "HF-METAR"
                and stamp <= float(v["reportTime"][i]) <= float(v["receivedTime"][i]) <= now.timestamp()
                and v["temperatureDD"][i] == b"V" and v["temperatureQCR"][i] == 0
                and v["temperatureStatus"][i] == 0 and -48 <= celsius <= 57
                and math.isclose(celsius, round(celsius), abs_tol=.0001)
                and len(raw) > 15 and raw[0] == station
                and raw[2] == obs.strftime("%y/%m/%d %H:%M:%S")
                and raw[15] == str(round(celsius))):
            accepted[key] = None
            continue
        tc = round(celsius)
        row = dict(station_icao=station, obs_time_utc=obs.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   temp_c=tc, temp_f=round(32 + tc * 1.8, 2), raw_text="MADIS ASOS TEMP")
        if accepted.setdefault(key, row) != row:
            accepted[key] = None
    return [r for r in accepted.values() if r is not None]


def decode(content, stations, hour, now):
    """Decode the classic NetCDF archive, bounding both wire and inflated sizes."""
    if len(content) > MAX_PACKED:
        raise ValueError("Oversized MADIS response")
    from scipy.io import netcdf_file

    # Stream into a private temporary file rather than duplicating the inflated
    # archive in memory. Read through EOF so gzip verifies the checksum.
    with tempfile.TemporaryFile() as data:
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as stream:
            header = stream.read(8)
            count = int.from_bytes(header[4:], "big")
            if len(header) != 8 or header[:4] != b"CDF\x01" or not 0 < count <= MAX_RECORDS:
                raise ValueError("Invalid MADIS archive")
            data.write(header)
            while chunk := stream.read(1024 * 1024):
                if data.tell() + len(chunk) > MAX_UNPACKED:
                    raise ValueError("Oversized MADIS archive")
                data.write(chunk)
        data.seek(0)
        with netcdf_file(data, "r", mmap=True) as dataset:
            if dataset.variables["stationId"].shape[0] != count:
                raise ValueError("Inconsistent MADIS record count")
            try:
                return _reports(dataset, stations, hour, now)
            except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
                # Release the traceback's references to mapped arrays before close.
                reason = str(exc)
        raise ValueError(reason)


class MadisFeed:
    """One conditional request per file per minute. Handle delayed hour rollover."""

    def __init__(self):
        self.modified = {}
        self.retry_at = 0.

    def refresh(self, store, stations, user_agent, budget, stop):
        now = datetime.now(timezone.utc)
        current = now.replace(minute=0, second=0, microsecond=0)
        hours = [current] if now.minute >= 5 else []
        if now.minute < 25:
            hours.append(current - timedelta(hours=1))
        self.modified = {h: m for h, m in self.modified.items() if h in hours}
        for hour in hours:
            if stop.is_set() or time.monotonic() < self.retry_at:
                return
            try:
                if budget:
                    budget.acquire(HOST, .5, max_wait=1)
                headers = {"User-Agent": user_agent, "Accept-Encoding": "identity"}
                if hour in self.modified:
                    headers["If-Modified-Since"] = self.modified[hour]
                start = time.monotonic()
                with httpx.stream("GET", f"{ROOT}/{hour:%Y%m%d_%H00}.gz",
                                  headers=headers, timeout=5) as response:
                    if response.status_code in (304, 404):
                        continue
                    if response.status_code in (429, 503):
                        wait = retry_delay(response.headers, 120)
                        self.retry_at = time.monotonic() + wait
                        if budget:
                            budget.defer(HOST, wait)
                    response.raise_for_status()
                    payload = bytearray()
                    for chunk in response.iter_raw():
                        payload.extend(chunk)
                        if len(payload) > MAX_PACKED or time.monotonic() - start > 8:
                            raise ValueError("MADIS download exceeded budget")
                    modified = response.headers.get("last-modified")
                rows = decode(payload, stations, hour, datetime.now(timezone.utc))
                if stop.is_set():
                    return
                count = store.insert_nws_observations(rows, new_times_only=True)
                if modified:
                    self.modified[hour] = modified
                logger.info("MADIS ASOS TEMP %d stations, %d new reports",
                            len({r["station_icao"] for r in rows}), count)
            except Exception as exc:
                logger.warning("MADIS ASOS TEMP unavailable (%s). Retaining direct feeds.", type(exc).__name__)
