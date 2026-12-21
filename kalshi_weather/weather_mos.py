"""NOAA Station MOS (NBS / GFS / LAV), IEM NWS CLI archive, and Open-Meteo Previous Runs client.

Provides zero-lookahead station-calibrated meteorological guidance:
- `NBS`: NOAA National Blend of Models station bulletin (00/06/12/18Z cycles, +2h publication latency).
  Includes daytime/nighttime extremes (`txn`), calibrated uncertainty (`xnd`), 3-hourly `tmp`, and `p06`/`p12`.
- `GFS`: NOAA GFS MAV MOS (00/06/12/18Z cycles, +4h publication latency).
- `LAV`: NOAA LAMP hourly METAR-anchored station guidance (hourly cycles, +1h publication latency).
- IEM Official NWS CLI archive (`cli.py`) and Open-Meteo Previous Runs (`previous-runs-api.open-meteo.com`)
  for rolling 30-day strictly out-of-sample (`target_date < before_date`) per-station bias calibration.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Sequence

import httpx

from kalshi_weather.read_budget import ReadBudget, retry_delay
from kalshi_weather.stations import lst_day_utc_bounds

logger = logging.getLogger(__name__)

IEM_MOS_URL = "https://mesonet.agron.iastate.edu/api/1/mos.json"
IEM_CLI_URL = "https://mesonet.agron.iastate.edu/json/cli.py"
OPEN_METEO_PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

# Publication latencies (hours after synoptic initialization) guaranteeing zero lookahead
MOS_PUBLICATION_LATENCY_HOURS: dict[str, float] = {
    "NBS": 2.0,
    "GFS": 4.0,
    "LAV": 1.0,
}

# Station alias for IEM MOS/CLI when a Kalshi ASOS ICAO isn't in the MOS station list
IEM_STATION_ALIASES: dict[str, str] = {
    "KDJT": "KPBI",  # West Palm Beach / Boca Raton coastal station proxy
}

# Elite deterministic models supported by Open-Meteo's previous-runs-api
PREV_RUNS_ELITE_MODELS: tuple[str, ...] = (
    "ecmwf_aifs025_single",
    "ncep_nbm_conus",
    "icon_seamless",
    "ecmwf_ifs025",
)


def map_iem_station(station_icao: str) -> str:
    code = str(station_icao).strip().upper()
    return IEM_STATION_ALIASES.get(code, code)


def latest_available_mos_cycle(
    as_of_utc: str | datetime,
    *,
    model: str,
) -> str:
    """Return the latest MOS cycle timestamp (`YYYY-MM-DDTHH:00Z`) available at `as_of_utc`."""
    m = model.upper()
    step_h = 1 if m == "LAV" else 6
    latency_h = MOS_PUBLICATION_LATENCY_HOURS.get(m, 3.0)
    if isinstance(as_of_utc, str):
        dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    else:
        dt = as_of_utc.astimezone(timezone.utc)
    effective = dt - timedelta(hours=latency_h)
    hr = (effective.hour // step_h) * step_h
    return effective.replace(hour=hr, minute=0, second=0, microsecond=0).strftime(
        "%Y-%m-%dT%H:%MZ"
    )


def _normalize_utc_iso(ts_str: str | None) -> str | None:
    if not ts_str:
        return None
    s = str(ts_str).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def compute_mos_available_at_utc(runtime_utc: str, model: str) -> str:
    """Compute conservative publication availability UTC timestamp for a MOS run."""
    dt = datetime.fromisoformat(runtime_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
    latency_h = MOS_PUBLICATION_LATENCY_HOURS.get(model.upper(), 3.0)
    return (dt + timedelta(hours=latency_h)).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class MosGuidance:
    """Structured zero-lookahead guidance extracted from stored MOS bulletins."""

    nbs_temp_f: float | None = None
    nbs_xnd_f: float | None = None
    nbs_rem_extreme_f: float | None = None
    nbs_cur_temp_f: float | None = None
    nbs_daily_pop: float | None = None
    gfs_temp_f: float | None = None
    gfs_daily_pop: float | None = None
    lav_rem_extreme_f: float | None = None
    lav_cur_temp_f: float | None = None


def parse_mos_api_rows(
    *,
    station_icao: str,
    model: str,
    api_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize raw IEM `mos.json` rows into storage-ready dicts."""
    m = model.upper()
    nx_field = "txn" if m in ("NBS", "NBE") else "n_x"
    out: list[dict[str, Any]] = []
    for r in api_rows:
        rt = _normalize_utc_iso(r.get("runtime_utc") or r.get("runtime"))
        ft = _normalize_utc_iso(r.get("ftime_utc") or r.get("ftime"))
        if not rt or not ft:
            continue
        avail = compute_mos_available_at_utc(rt, m)
        out.append(
            {
                "station_icao": station_icao.upper(),
                "model": m,
                "runtime_utc": rt,
                "available_at_utc": avail,
                "ftime_utc": ft,
                "tmp_f": float(r["tmp"]) if r.get("tmp") is not None else None,
                "txn_f": float(r[nx_field]) if r.get(nx_field) is not None else None,
                "xnd_f": float(r["xnd"]) if r.get("xnd") is not None else None,
                "p06_pct": float(r["p06"]) if r.get("p06") is not None else None,
                "p12_pct": float(r["p12"]) if r.get("p12") is not None else None,
            }
        )
    return out


def extract_mos_daily_summary(
    *,
    rows: Sequence[tuple[Any, ...]],
    target_date_lst: str,
    tz_name: str,
    metric: str,
    as_of_utc: str | None = None,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """Extract `(temp_f, xnd_f, rem_extreme_f, cur_temp_f, daily_pop)` from one MOS run's rows.

    Each row is `(ftime_utc, tmp_f, txn_f, xnd_f, p06_pct, p12_pct)`.
    Includes `start_dt <= fdt <= end_dt` (inclusive of LST midnight) so late-evening cold-front
    lows (e.g. 06:00 UTC = midnight CST) are properly captured in `min(tmp)`.
    """
    if not rows:
        return None, None, None, None, None

    d = date.fromisoformat(target_date_lst)
    start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
    next_d = (d + timedelta(days=1)).isoformat()
    # NOAA MOS convention: daytime max `txn`/`n_x` is stamped at 00Z of target_date+1;
    # overnight min `txn`/`n_x` is stamped at 12Z of target_date.
    target_nx_iso = f"{next_d}T00:00:00Z" if metric == "high" else f"{target_date_lst}T12:00:00Z"

    as_of_dt: datetime | None = None
    if as_of_utc:
        as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00")).astimezone(timezone.utc)

    nx: float | None = None
    xnd: float | None = None
    in_day_temps: list[float] = []
    rem_temps: list[float] = []
    pts: list[tuple[datetime, float]] = []
    pops_6: list[float] = []
    pops_12: list[float] = []

    first_fdt: datetime | None = None
    for ftime_iso, tmp_f, txn_f, xnd_f, p06_pct, p12_pct in rows:
        ft_s = str(ftime_iso or "")
        if ft_s == target_nx_iso and txn_f is not None:
            nx = float(txn_f)
            if xnd_f is not None:
                xnd = float(xnd_f)
        try:
            fdt = datetime.fromisoformat(ft_s.replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            continue
        if tmp_f is not None:
            tv = float(tmp_f)
            pts.append((fdt, tv))
            if first_fdt is None or fdt < first_fdt:
                first_fdt = fdt
            if start_dt <= fdt <= end_dt:
                in_day_temps.append(tv)
            if as_of_dt is not None and (as_of_dt - timedelta(minutes=30)) <= fdt <= end_dt:
                rem_temps.append(tv)
        # 6h PoP window (fdt - 6h, fdt] overlaps [start_dt, end_dt]
        if p06_pct is not None and (start_dt + timedelta(hours=3)) <= fdt <= (end_dt + timedelta(hours=3)):
            pops_6.append(min(max(float(p06_pct) / 100.0, 0.0), 1.0))
        if p12_pct is not None and (start_dt + timedelta(hours=6)) <= fdt <= (end_dt + timedelta(hours=6)):
            pops_12.append(min(max(float(p12_pct) / 100.0, 0.0), 1.0))

    cur_temp_f: float | None = None
    if as_of_dt is not None and pts:
        pts.sort(key=lambda x: x[0])
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            if t0 <= as_of_dt <= t1 and t1 > t0:
                frac = (as_of_dt - t0).total_seconds() / (t1 - t0).total_seconds()
                cur_temp_f = round(v0 + frac * (v1 - v0), 2)
                break

    he = (max(in_day_temps) if metric == "high" else min(in_day_temps)) if in_day_temps else None
    if nx is not None and he is not None:
        comb_temp: float | None = max(nx, he) if metric == "high" else min(nx, he)
    elif nx is not None:
        comb_temp = nx
    else:
        # Guard against partial-day MOS corruption: once the morning low (12Z) or afternoon high (00Z)
        # window has passed, `txn_f` (`nx`) is absent from newer runs and `in_day_temps` only covers
        # remaining hours (e.g. afternoon warmth masquerading as daily low, causing +4.7°F bias).
        # Keep `rem_ext` for intraday nowcasting, but do NOT emit a corrupted full-day `comb_temp`.
        full_day_cutoff = start_dt + timedelta(hours=(15 if metric == "high" else 3))
        if first_fdt is not None and first_fdt > full_day_cutoff:
            comb_temp = None
        else:
            comb_temp = he

    rem_ext = (max(rem_temps) if metric == "high" else min(rem_temps)) if rem_temps else None

    daily_pop: float | None = None
    if pops_6:
        block = pops_6[:4]
        indep = 1.0 - math.prod(1.0 - p for p in block)
        mx = max(block)
        daily_pop = mx + 0.55 * (indep - mx)
    elif pops_12:
        block = pops_12[:2]
        indep = 1.0 - math.prod(1.0 - p for p in block)
        mx = max(block)
        daily_pop = mx + 0.55 * (indep - mx)

    return comb_temp, xnd, rem_ext, cur_temp_f, daily_pop


def fetch_live_mos_bulletins(
    station_icaos: Sequence[str],
    *,
    models: Sequence[str] = ("NBS", "GFS", "LAV"),
    runtime_by_model: dict[str, str] | None = None,
    timeout_seconds: float = 15.0,
    max_workers: int = 10,
    budget: ReadBudget | None = None,
) -> list[dict[str, Any]]:
    """Fetch latest (or explicit-runtime) IEM MOS bulletins in parallel across stations."""
    ids = sorted({str(s).strip().upper() for s in station_icaos if str(s).strip()})
    if not ids or not models:
        return []

    jobs: list[tuple[str, str, str | None]] = []
    for icao in ids:
        for m in models:
            rt = runtime_by_model.get(m.upper()) if runtime_by_model else None
            jobs.append((icao, m.upper(), rt))

    # 40 stations x 3 models used to wait for 12 waves of 12s connection
    # timeouts during a single archive outage. Never give each wave a fresh clock.
    host = "mesonet.agron.iastate.edu"
    deadline = time.monotonic() + 20
    stop = threading.Event()
    lock = threading.Lock()
    failures = 0
    client = httpx.Client(headers={"User-Agent": "kalshi-weather-bot/1.0 (iem-mos)"})
    rows_out: list[dict[str, Any]] = []

    def _fetch_one(job: tuple[str, str, str | None]) -> list[dict[str, Any]]:
        nonlocal failures
        if stop.is_set():
            return []
        icao, m, rt = job
        params = {"station": map_iem_station(icao), "model": m}
        if rt:
            params["runtime"] = rt
        try:
            if budget:
                budget.acquire(host, .05, deadline=deadline, max_wait=20)
            remaining = min(timeout_seconds, deadline - time.monotonic())
            if stop.is_set() or remaining <= 0:
                return []
            timeout = httpx.Timeout(remaining, connect=min(4., remaining))
            with client.stream("GET", IEM_MOS_URL, params=params, timeout=timeout) as resp:
                if resp.status_code in (429, 503):
                    stop.set()
                    if budget:
                        budget.defer(host, retry_delay(resp.headers, 60))
                    return []
                if resp.status_code != 200:
                    return []
                body = bytearray()
                for chunk in resp.iter_bytes():
                    if time.monotonic() > deadline or len(body) + len(chunk) > 2_000_000:
                        return []
                    body.extend(chunk)
            data = json.loads(body).get("data") or []
            with lock:
                failures = 0
            return parse_mos_api_rows(station_icao=icao, model=m, api_rows=data)
        except (httpx.TransportError, TimeoutError):
            with lock:
                failures += 1
                if failures >= 3:
                    stop.set()
            return []
        except Exception as exc:
            logger.debug("IEM MOS fetch failed for %s %s: %s", icao, m, exc)
            return []

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for batch in pool.map(_fetch_one, jobs):
                rows_out.extend(batch)
    finally:
        client.close()
    if stop.is_set() or time.monotonic() >= deadline:
        logger.warning("MOS batch stopped early after service errors or deadline, retained %d rows", len(rows_out))
    return rows_out


def fetch_historical_cli_daily(
    station_icaos: Sequence[str],
    *,
    year: int,
    start_date: str | None = None,
    end_date: str | None = None,
    timeout_seconds: float = 20.0,
    max_workers: int = 10,
) -> list[dict[str, Any]]:
    """Fetch official NWS CLI daily highs, lows, and precip from IEM archive."""
    ids = sorted({str(s).strip().upper() for s in station_icaos if str(s).strip()})
    if not ids:
        return []

    client = httpx.Client(
        timeout=timeout_seconds,
        headers={"User-Agent": "kalshi-weather-bot/1.0 (iem-cli)"},
    )
    out: list[dict[str, Any]] = []

    def _fetch_one(icao: str) -> list[dict[str, Any]]:
        q_icao = map_iem_station(icao)
        try:
            resp = client.get(IEM_CLI_URL, params={"station": q_icao, "year": int(year)})
            if resp.status_code != 200:
                return []
            results = resp.json().get("results") or []
        except Exception as exc:
            logger.debug("IEM CLI fetch failed for %s: %s", icao, exc)
            return []
        rows: list[dict[str, Any]] = []
        for item in results:
            d_str = str(item.get("valid") or "")
            if not d_str:
                continue
            if start_date and d_str < start_date:
                continue
            if end_date and d_str > end_date:
                continue
            hi = item.get("high")
            lo = item.get("low")
            pr = item.get("precip")
            try:
                hi_f = float(hi) if hi is not None else None
            except (TypeError, ValueError):
                hi_f = None
            try:
                lo_f = float(lo) if lo is not None else None
            except (TypeError, ValueError):
                lo_f = None
            try:
                pr_f = 0.0 if str(pr).upper() == "T" else (float(pr) if pr is not None else None)
            except (TypeError, ValueError):
                pr_f = None
            rows.append(
                {
                    "station_icao": icao,
                    "target_date_lst": d_str,
                    "high_temp_f": hi_f,
                    "low_temp_f": lo_f,
                    "precip_in": pr_f,
                }
            )
        return rows

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for batch in pool.map(_fetch_one, ids):
                out.extend(batch)
    finally:
        client.close()
    return out


def fetch_previous_runs_daily(
    stations: Sequence[dict[str, Any]],
    *,
    start_date: str,
    end_date: str,
    models: Sequence[str] = PREV_RUNS_ELITE_MODELS,
    chunk_size: int = 20,
    timeout_seconds: float = 45.0,
) -> list[dict[str, Any]]:
    """Fetch Open-Meteo `previous_day1` hourly forecasts aggregated to LST daily high/low.

    Used strictly for zero-lookahead 30-day station bias calibration and historical evaluation.
    """
    valid = [
        s
        for s in stations
        if s.get("icao_station")
        and s.get("latitude") is not None
        and s.get("longitude") is not None
    ]
    if not valid or not models:
        return []

    out: list[dict[str, Any]] = []
    client = httpx.Client(
        timeout=timeout_seconds,
        headers={"User-Agent": "kalshi-weather-bot/1.0 (om-prev-runs)"},
    )
    try:
        for i in range(0, len(valid), chunk_size):
            chunk = valid[i : i + chunk_size]
            try:
                resp = client.get(
                    OPEN_METEO_PREV_RUNS_URL,
                    params={
                        "latitude": ",".join(f"{float(s['latitude']):.4f}" for s in chunk),
                        "longitude": ",".join(f"{float(s['longitude']):.4f}" for s in chunk),
                        "start_date": start_date,
                        "end_date": end_date,
                        "hourly": "temperature_2m_previous_day1",
                        "temperature_unit": "fahrenheit",
                        "models": ",".join(models),
                        "timezone": "UTC",
                    },
                )
                if resp.status_code != 200:
                    continue
                payload = resp.json()
                items = payload if isinstance(payload, list) else [payload]
            except Exception as exc:
                logger.warning("Open-Meteo previous-runs batch failed: %s", exc)
                continue

            for st, item in zip(chunk, items):
                icao = str(st["icao_station"]).upper()
                tz_name = str(st.get("timezone") or "America/New_York")
                hourly = item.get("hourly") or {}
                times = hourly.get("time") or []
                if not times:
                    continue
                d0_start, _ = lst_day_utc_bounds(date(2026, 12, 1), tz_name)
                off_h = int(
                    (d0_start - datetime(2026, 12, 1, tzinfo=timezone.utc)).total_seconds() // 3600
                )
                ldates = [
                    (
                        datetime.fromisoformat(str(t)).replace(tzinfo=timezone.utc)
                        - timedelta(hours=off_h)
                    ).strftime("%Y-%m-%d")
                    for t in times
                ]
                for mid in models:
                    key = (
                        f"temperature_2m_previous_day1_{mid}"
                        if len(models) > 1
                        else "temperature_2m_previous_day1"
                    )
                    vals = hourly.get(key)
                    if not vals:
                        continue
                    by_day: dict[str, list[float]] = defaultdict(list)
                    for ld, v in zip(ldates, vals):
                        if v is not None:
                            by_day[ld].append(float(v))
                    for ld, vlist in by_day.items():
                        if len(vlist) >= 20:
                            out.append(
                                {
                                    "station_icao": icao,
                                    "model_id": mid,
                                    "target_date_lst": ld,
                                    "max_temp_f": round(max(vlist), 2),
                                    "min_temp_f": round(min(vlist), 2),
                                    "source": "previous_day1",
                                }
                            )
    finally:
        client.close()
    return out
