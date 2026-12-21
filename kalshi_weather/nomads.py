"""Restore missing MOS cycles from NOAA's fixed-width station files."""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone

import httpx

from kalshi_weather.read_budget import retry_delay
from kalshi_weather.weather_mos import latest_available_mos_cycle, map_iem_station, parse_mos_api_rows

logger = logging.getLogger(__name__)
HOST = "nomads.ncep.noaa.gov"
ROOT = "https://" + HOST + "/pub/data/nccf/com/"
ISO = "%Y-%m-%dT%H:%M:%SZ"
LABELS = {"GFS": "GFS MOS", "NBS": "NBM NBS", "LAV": "GFS LAMP"}
HEADER = re.compile(rb"^ (K[A-Z0-9]{3}) +([^\n]+?) +GUIDANCE +(.+?) +UTC *$", re.M)


def paths(model, run):
    day, hour = run.strftime("%Y%m%d"), run.strftime("%H")
    if model == "GFS":
        return [f"gfs_mos/prod/gfs_mos.{day}/mdl_gfsmav.t{hour}z"]
    if model == "NBS":
        return [f"blend/prod/blend.{day}/{hour}/text/blend_nbstx.t{hour}z"]
    if model == "LAV":
        # IEM stores the half-hour edition under the containing hour.
        return [f"lmp/prod/lmp.{day}/lmp.t{hour}30z.lavtxt{suffix}.ascii" for suffix in ("", "_ext")]
    raise ValueError("Unknown MOS model")


def _station(lines, model, run, leads):
    fields = {}
    for line in lines:
        if not line.strip():
            break
        if "GUIDANCE" in line:
            raise ValueError("Missing station separator")
        label = line[1:4].strip()
        if label not in {"HR", "UTC", "FHR", "TMP", "N/X", "X/N", "TXN", "XND", "P06", "P12"}:
            continue
        end = 5 + len(leads) * 3
        if label in fields or len(line) < end or line[end:].strip():
            raise ValueError("Invalid MOS field width or duplicate")
        fields[label] = [int(line[i:i+3]) if line[i:i+3].strip() else None for i in range(5, end, 3)]
    hours = fields["HR" if model == "GFS" else "UTC"]
    if hours != [(run.hour + h) % 24 for h in leads]:
        raise ValueError("Unexpected valid hours")
    if model == "NBS" and fields["FHR"] != list(leads):
        raise ValueError("Unexpected NBS leads")
    if model == "LAV" and leads[0] == 26 and fields["HR"] != list(leads):
        raise ValueError("Unexpected LAMP extension")
    if model == "GFS":
        fields["TXN"] = fields["N/X" if "N/X" in fields else "X/N"]
    expected = ["TMP", "P06"]
    if model != "LAV":
        expected += ["TXN", "P12"]
    if model == "NBS":
        expected.append("XND")
    for key in expected:
        lo, hi = (-55, 135) if key in ("TMP", "TXN") else (0, 100)
        if not any(v is not None for v in fields[key]) or any(
            v is not None and not lo <= v <= hi for v in fields[key]
        ):
            raise ValueError("Missing or invalid MOS field")
    result = []
    for i, lead in enumerate(leads):
        if fields["TMP"][i] is None:
            raise ValueError("Missing temperature")
        row = {k.lower(): fields[k][i] for k in expected}
        if model == "GFS":
            row["n_x"] = row.pop("txn")
        row["runtime"] = run.strftime(ISO)
        row["ftime"] = (run + timedelta(hours=lead)).strftime(ISO)
        result.append(row)
    return result


def parse_files(model, run, stations, files):
    """Only return complete forecasts for the exact requested model and UTC run."""
    segments = {"NBS": [range(6, 73, 3)], "GFS": [(*range(6, 61, 3), 66, 72)],
                "LAV": [range(1, 26), range(26, 39)]}[model]
    edition = run.replace(minute=30 if model == "LAV" else 0)
    wanted = {map_iem_station(s) for s in stations}
    combined = {s: [] for s in wanted}
    for leads, body in zip(segments, files, strict=True):
        seen = set()
        for match in HEADER.finditer(body):
            station = match[1].decode("ascii")
            if station not in wanted:
                continue
            stamp = datetime.strptime(match[3].decode("ascii"), "%m/%d/%Y %H%M").replace(tzinfo=timezone.utc)
            if station in seen or stamp != edition or " ".join(match[2].decode().split()) != LABELS[model]:
                raise ValueError("Ambiguous or incorrect MOS header")
            seen.add(station)
            lines = body[match.end()+1:match.end()+5000].decode("ascii").splitlines()
            combined[station].extend(_station(lines, model, run, leads))
        if seen != wanted:
            raise ValueError("Missing station in NOAA file")
    return [r for s in sorted(stations) for r in parse_mos_api_rows(
        station_icao=s, model=model, api_rows=combined[map_iem_station(s)])]


def _download(client, budget, path, deadline):
    budget.acquire(HOST, 10., deadline=deadline, max_wait=11)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError()
    body = bytearray()
    with client.stream("GET", ROOT + path, timeout=min(8., remaining)) as response:
        if response.status_code in (429, 503):
            budget.defer(HOST, retry_delay(response.headers, 900))
        response.raise_for_status()
        for chunk in response.iter_bytes():
            if time.monotonic() > deadline or len(body) + len(chunk) > 40_000_000:
                raise ValueError("NOMADS download exceeded budget")
            body.extend(chunk)
    return body


def _missing(db, model, runtime):
    return db.execute("SELECT 1 FROM mos_forecasts WHERE model=? AND runtime_utc>=? LIMIT 1",
                      (model, runtime)).fetchone() is None


def recover(store, budget, *, user_agent, now, deadline, stopped):
    """Use collector idle time only. The archive owns revisions and partial runs."""
    recovered = 0
    db = store.conn
    # Allow ordinary archive ingestion to finish before checking for a gap.
    for model in ("LAV", "GFS", "NBS"):
        if stopped() or time.monotonic() >= deadline:
            break
        rt = latest_available_mos_cycle(now - timedelta(minutes=15), model=model)
        run = datetime.fromisoformat(rt)
        runtime = run.strftime(ISO)
        if not _missing(db, model, runtime):
            continue
        # Only cover stations already supplied by the same model in this ledger.
        stations = {s for s, in db.execute("""
            SELECT DISTINCT station_icao FROM mos_forecasts
            WHERE model=? AND runtime_utc>=? AND runtime_utc<?
              AND station_icao IN (SELECT icao_station FROM station_mappings
                                   WHERE icao_station GLOB 'K[A-Z0-9][A-Z0-9][A-Z0-9]')
        """, (model, (run - timedelta(hours=48)).strftime(ISO), runtime))}
        if not stations:
            continue
        try:
            with httpx.Client(headers={"User-Agent": user_agent}) as client:
                files = []
                for path in paths(model, run):
                    if stopped():
                        return recovered
                    files.append(_download(client, budget, path, deadline))
            rows = parse_files(model, run, stations, files)
            if stopped() or time.monotonic() >= deadline or db.in_transaction:
                return recovered
            # No transaction during HTTP. Recheck under the write lock in case a
            # trader refresh won the race. Preserve the real receipt time on insert.
            with db:
                db.execute("BEGIN IMMEDIATE")
                if not _missing(db, model, runtime):
                    continue
                inserted = store.upsert_mos_forecasts(rows)
            recovered += inserted
            logger.info("NOAA restored %s run %s for %d stations (%d rows)",
                        model, runtime, len(stations), inserted)
        except Exception as exc:
            logger.warning("Direct NOAA %s unavailable (%s), retaining prior forecasts",
                           model, type(exc).__name__)
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (429, 503):
                break
    return recovered
