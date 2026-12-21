"""Receipt-time and local-standard-day filters shared by replay and trading."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import math
import sqlite3
import statistics
from typing import Any

from kalshi_weather.stations import lst_day_utc_bounds
from kalshi_weather.weather_nws import (
    parse_metar_active_liquid_rain,
    parse_metar_exact_temps_f,
    parse_metar_precip_observed,
)


def _parse_utc_dt(value: Any) -> datetime | None:
    """Parse an explicit timezone-aware ISO-8601 timestamp into UTC.

    Never invents a timezone for naive timestamps and never falls back to raw string comparisons.
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    try:
        return dt.astimezone(timezone.utc)
    except OverflowError:
        return None


def decision_time(value: str) -> datetime:
    at = _parse_utc_dt(value)
    if at is None:
        raise ValueError("Decision time requires an explicit timezone")
    return at


def _receipt_bound(value: Any) -> datetime | None:
    # Storage truncates receipts to seconds. A same-second report may still be in flight.
    at = _parse_utc_dt(value)
    if at is None or at >= datetime.max.replace(tzinfo=timezone.utc) - timedelta(seconds=1):
        return None
    return at + timedelta(seconds=1)


def _observation_rows(conn, station=None, since=None):
    """Link a poll only to the precise observation payload it saw."""
    corroborated = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nws_observation_receipts'"
    ).fetchone()
    join = """
        LEFT JOIN nws_observation_receipts r
          ON r.station_icao=o.station_icao AND r.obs_time_utc=o.obs_time_utc
         AND r.temp_f IS o.temp_f AND r.precip_last_hour_mm IS o.precip_last_hour_mm
         AND r.raw_text IS o.raw_text
    """ if corroborated else ""
    recorded = "r.recorded_at" if corroborated else "NULL"
    where, params = [], []
    if station is not None:
        where.append("o.station_icao=?")
        params.append(station)
    if since is not None:
        where.append("unixepoch(o.obs_time_utc)>=?")
        params.append(int(since.timestamp()))
    predicate = " WHERE " + " AND ".join(where) if where else ""
    query = f"""SELECT o.obs_time_utc, o.fetched_at, o.temp_f, o.precip_last_hour_mm,
                       o.raw_text, {recorded}, NULL FROM nws_observations o {join} {predicate}"""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nws_observation_revisions'").fetchone():
        # One statement sees a consistent set even if the next poll is committing.
        query += f""" UNION ALL SELECT o.obs_time_utc, o.fetched_at, o.temp_f, o.precip_last_hour_mm,
                       o.raw_text, o.recorded_at, o.superseded_at FROM nws_observation_revisions o {predicate}"""
        params = params * 2
    return conn.execute(query, params)


def _observation_times(stamp, received, recorded):
    obs = _parse_utc_dt(stamp)
    actual = _parse_utc_dt(received)
    if obs is None or actual is None or actual < obs:
        return None, None
    if actual - obs == timedelta(seconds=120):
        # The legacy archive has a mass of imputed two-minute timestamps,
        # including observations dated before the first collector run.
        proof = _parse_utc_dt(recorded)
        if proof is None or proof < obs:
            return obs, None
        actual = max(actual, proof)
    return obs, _receipt_bound(actual)


def latest_usable_temperature(conn, at, station=None):
    """Only receipt-eligible, recent valid observations may clear stale-data checks."""
    # Most stations report within an hour. A valid recent observation
    # outranks every older row. On a miss, repeat the complete query so
    # current and superseded rows always come from a single snapshot.
    recent = _latest_since(conn, at, station, at - timedelta(hours=2))
    if recent is not None:
        return recent
    return _latest_since(conn, at, station, at - timedelta(days=2))


def _latest_since(conn, at, station, since):
    latest = None
    for stamp, received, temp, _, _, recorded, replaced in _observation_rows(conn, station, since):
        if replaced is not None:
            until = _receipt_bound(replaced)
            if until is None or at >= until:
                continue
        obs, available = _observation_times(stamp, received, recorded)
        if (available is None or available > at or obs > at - timedelta(minutes=2)
                or temp is None or not isinstance(temp, (int, float)) or not -55 <= temp <= 135):
            continue
        if latest is None or latest < obs:
            latest = obs
    return latest


# Observation time, first usable time, temperature, rain, raw report, exclusive end.
_Reading = tuple[datetime, datetime, float | None, float | None, str, datetime | None]


class ObservationIndex:
    """Use one instance per decision cycle or immutable historical snapshot."""

    def __init__(self, conn: sqlite3.Connection, audit=None) -> None:
        self.conn = conn
        self.audit = audit
        self._obs_by_stn_cache: dict[str, tuple[list[datetime], list[_Reading]]] = {}
        # Preload DSM reports (small table)
        self._dsm_by_stn_day: dict[tuple[str, str], list[tuple[str, float | None, float | None, datetime, datetime | None]]] = defaultdict(list)
        try:
            # One statement gives a consistent snapshot even during a correction.
            # Legacy archives have no revision history. Do not invent any.
            query = """
                SELECT station_icao, target_date_lst, as_of_lst_hhmm, max_temp_f, min_temp_f, fetched_at, NULL
                FROM nws_dsm_reports
            """
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nws_dsm_revisions'").fetchone():
                query += """
                    UNION ALL
                    SELECT station_icao, target_date_lst, as_of_lst_hhmm, max_temp_f, min_temp_f,
                           fetched_at, superseded_at FROM nws_dsm_revisions
                """
            for station, day, cutoff, high, low, received, superseded in conn.execute(query).fetchall():
                icao = str(station or "").strip().upper()
                tdate = str(day or "").strip()
                hhmm = str(cutoff or "").strip()
                f_dt = _receipt_bound(received)
                until = _receipt_bound(superseded)
                valid_hhmm = hhmm == "2400" or (
                    len(hhmm) == 4 and hhmm.isascii() and hhmm.isdigit()
                    and int(hhmm[:2]) < 24 and int(hhmm[2:]) < 60
                )
                if (f_dt is None or not valid_hhmm or not icao or not tdate
                        or (superseded is not None and (until is None or until < f_dt))):
                    self._record("nws_dsm_missing_or_invalid_timestamps", (icao, tdate, hhmm))
                    continue
                if until == f_dt:
                    # Two revisions in one truncated second have no distinct visibility interval.
                    continue
                self._dsm_by_stn_day[(icao, tdate)].append(
                    (
                        hhmm,
                        float(high) if high is not None else None,
                        float(low) if low is not None else None,
                        f_dt,
                        until,
                    )
                )
        except sqlite3.OperationalError:
            pass

    def _record(self, key, item):
        if self.audit is not None:
            self.audit.record(key, item)

    def _get_station_observations(
        self, station_icao: str
    ) -> tuple[list[datetime], list[_Reading]]:
        icao = station_icao.upper()
        cached = self._obs_by_stn_cache.get(icao)
        if cached is not None:
            return cached
        try:
            rows = _observation_rows(self.conn, icao)
        except sqlite3.OperationalError:
            rows = []
        out: list[_Reading] = []
        for stamp, received, temp, precip, raw, recorded, replaced in rows:
            obs_raw = str(stamp or "")
            obs_dt, f_dt = _observation_times(obs_raw, received, recorded)
            if obs_dt is not None and f_dt is None:
                self._record("nws_observations_unverified_receipt", (icao, obs_raw))
                continue
            if obs_dt is None:
                self._record("nws_observations_missing_or_invalid_timestamps", (icao, obs_raw))
                continue
            until = _receipt_bound(replaced)
            if replaced is not None and (until is None or until <= f_dt):
                # A change in the same truncated second has no visible interval.
                continue
            out.append(
                (
                    obs_dt,
                    f_dt,
                    float(temp) if temp is not None else None,
                    float(precip) if precip is not None else None,
                    str(raw or ""),
                    until,
                )
            )
        out.sort(key=lambda x: x[0])
        pair = ([x[0] for x in out], out)
        self._obs_by_stn_cache[icao] = pair
        return pair

    def load_intraday_observed_extremes_detailed(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        tz_name: str,
        as_of_dt: datetime,
        track_audit: bool = True,
    ) -> tuple[float | None, float | None, bool, bool, bool, bool, bool]:
        """Strictly as-of intraday observations + DSM confirmation.

        Returns `(obs_max_f, obs_min_f, observed_rain, obs_is_exact_asos,
                  obs_covers_day_start, dsm_max_confirmed, dsm_min_confirmed)`.
        """
        icao = station_icao.upper()
        d = date.fromisoformat(target_date_lst)
        start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
        obs_avail_dt = min(end_dt, as_of_dt - timedelta(minutes=2))
        if obs_avail_dt < start_dt:
            return None, None, False, False, False, False, False

        dsm_max_cutoff_dt: datetime | None = None
        dsm_min_cutoff_dt: datetime | None = None
        dsm_max_f: float | None = None
        dsm_min_f: float | None = None
        for hhmm, d_max, d_min, f_dt, until in self._dsm_by_stn_day.get((icao, target_date_lst), []):
            if until is not None and as_of_dt >= until:
                continue
            if hhmm == "2400":
                c_dt = end_dt
            else:
                c_dt = start_dt + timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[2:]))
            if c_dt > as_of_dt:
                continue
            if f_dt > as_of_dt:
                if track_audit:
                    self._record("nws_dsm_blocked_by_ingestion_lag", (icao, target_date_lst, hhmm))
                continue
            if d_max is not None and not -55 <= d_max <= 135:
                d_max = None
            if d_min is not None and not -55 <= d_min <= 135:
                d_min = None
            if d_max is None and d_min is None:
                continue
            if d_max is not None and (dsm_max_cutoff_dt is None or c_dt >= dsm_max_cutoff_dt):
                dsm_max_cutoff_dt = c_dt
                dsm_max_f = d_max
            if d_min is not None and (dsm_min_cutoff_dt is None or c_dt >= dsm_min_cutoff_dt):
                dsm_min_cutoff_dt = c_dt
                dsm_min_f = d_min

        eligible_obs: list[tuple[datetime, float | None, float | None, str]] = []
        obs_dts, obs_rows = self._get_station_observations(icao)
        lo_i = bisect_left(obs_dts, start_dt)
        hi_i = min(bisect_right(obs_dts, obs_avail_dt), bisect_left(obs_dts, end_dt))
        for obs_dt, f_dt, tf, p1h, raw_txt, until in obs_rows[lo_i:hi_i]:
            if until is not None and as_of_dt >= until:
                continue
            if f_dt > as_of_dt:
                if track_audit:
                    self._record("nws_observations_blocked_by_ingestion_lag", (icao, obs_dt.isoformat()))
                continue
            eligible_obs.append((obs_dt, tf, p1h, raw_txt))

        obs_covers_start = False

        if not eligible_obs and dsm_max_f is None and dsm_min_f is None:
            return None, None, False, False, False, False, False

        six_hr_safe_dt = start_dt + timedelta(hours=6)
        exact_highs: list[float] = []
        exact_lows: list[float] = []
        coarse_highs: list[float] = []
        coarse_lows: list[float] = []
        rained = False

        if dsm_max_f is not None:
            exact_highs.append(dsm_max_f)
        if dsm_min_f is not None:
            exact_lows.append(dsm_min_f)

        for obs_dt, tf, p1h, raw_s in eligible_obs:
            t_exact, max6, min6 = parse_metar_exact_temps_f(raw_s)
            has_1h_rain, has_6h_rain = parse_metar_precip_observed(raw_s)
            # A rolling accumulation just after midnight can belong to yesterday.
            # When raw METAR remarks are present (`RMK`), trust `parse_metar_precip_observed`
            # (which enforces `>= 0.02"` under ASOS `$` maintenance or snow-only conditions)
            # instead of letting raw `p1h == 0.254mm` bypass that guard.
            has_rmk = bool(raw_s and "RMK" in raw_s)
            if obs_dt >= start_dt + timedelta(hours=1) and (
                has_1h_rain
                or (not has_rmk and p1h is not None and math.isfinite(p1h) and p1h >= 0.254)
            ):
                rained = True

            early = (obs_dt - start_dt).total_seconds() <= 7500
            if t_exact is not None and -55.0 <= t_exact <= 135.0:
                obs_covers_start |= early
                exact_highs.append(t_exact)
                exact_lows.append(t_exact)
            elif tf is not None and -55.0 <= tf <= 135.0:
                obs_covers_start |= early
                if dsm_max_cutoff_dt is None or obs_dt > dsm_max_cutoff_dt:
                    coarse_highs.append(tf)
                if dsm_min_cutoff_dt is None or obs_dt > dsm_min_cutoff_dt:
                    coarse_lows.append(tf)

            if (max6 is not None or min6 is not None or has_6h_rain) and obs_dt >= six_hr_safe_dt:
                if max6 is not None and -55.0 <= max6 <= 135.0:
                    exact_highs.append(max6)
                if min6 is not None and -55.0 <= min6 <= 135.0:
                    exact_lows.append(min6)
                if has_6h_rain:
                    rained = True

        all_valid_ref = exact_highs if exact_highs else coarse_highs
        if len(all_valid_ref) >= 3 and (coarse_highs or coarse_lows):
            ref_med = statistics.median(all_valid_ref)
            coarse_highs = [v for v in coarse_highs if abs(v - ref_med) <= 25.0]
            coarse_lows = [v for v in coarse_lows if abs(v - ref_med) <= 25.0]

        max_is_exact = False
        if exact_highs:
            e_max = max(exact_highs)
            c_max = max(coarse_highs) if coarse_highs else None
            if c_max is not None and c_max > e_max + 0.9:
                obs_max: float | None = c_max
                max_is_exact = False
            else:
                obs_max = e_max
                max_is_exact = not (c_max is not None and c_max > e_max + 0.4)
        else:
            obs_max = max(coarse_highs) if coarse_highs else None

        min_is_exact = False
        if exact_lows:
            e_min = min(exact_lows)
            c_min = min(coarse_lows) if coarse_lows else None
            if c_min is not None and c_min < e_min - 0.9:
                obs_min: float | None = c_min
                min_is_exact = False
            else:
                obs_min = e_min
                min_is_exact = not (c_min is not None and c_min < e_min - 0.4)
        else:
            obs_min = min(coarse_lows) if coarse_lows else None

        has_exact_asos = (
            bool(max_is_exact and min_is_exact)
            if (obs_max is not None and obs_min is not None)
            else bool(max_is_exact or min_is_exact)
        )
        dsm_max_conf = (
            dsm_max_f is not None
            and obs_max is not None
            and abs(float(obs_max) - dsm_max_f) <= 0.15
        )
        dsm_min_conf = (
            dsm_min_f is not None
            and obs_min is not None
            and abs(float(obs_min) - dsm_min_f) <= 0.15
        )
        return obs_max, obs_min, rained, has_exact_asos, obs_covers_start, dsm_max_conf, dsm_min_conf

    def latest_temperature(self, icao: str, as_of_dt: datetime, *, track_audit=True) -> float | None:
        latest_obs_f: float | None = None
        obs_w_start = as_of_dt - timedelta(minutes=90)
        obs_w_end = as_of_dt - timedelta(minutes=2)
        obs_dts, obs_rows = self._get_station_observations(icao)
        lo_i = bisect_left(obs_dts, obs_w_start)
        hi_i = bisect_right(obs_dts, obs_w_end)
        for obs_dt, f_dt, tf, _, raw_txt, until in reversed(obs_rows[lo_i:hi_i]):
            if until is not None and as_of_dt >= until:
                continue
            if f_dt > as_of_dt:
                if track_audit:
                    self._record("nws_observations_blocked_by_ingestion_lag", (icao, obs_dt.isoformat()))
                continue
            if "RMK" in raw_txt:
                cur_exact, _, _ = parse_metar_exact_temps_f(raw_txt)
                if cur_exact is not None and -55.0 <= cur_exact <= 135.0:
                    latest_obs_f = cur_exact
                    break
            if tf is not None and -55.0 <= tf <= 135.0:
                latest_obs_f = tf
                break
        return latest_obs_f

    def load_intraday_active_liquid_rain(
        self,
        *,
        station_icao: str,
        target_date_lst: str,
        tz_name: str,
        as_of_dt: datetime,
        recent_minutes: int = 90,
        track_audit: bool = True,
    ) -> tuple[bool, bool]:
        """Return `(active_rain_today, active_rain_recent)` from strictly as-of METAR/ASOS obs."""
        icao = station_icao.upper()
        d = date.fromisoformat(target_date_lst)
        start_dt, end_dt = lst_day_utc_bounds(d, tz_name)
        obs_avail_dt = min(end_dt, as_of_dt - timedelta(minutes=2))
        if obs_avail_dt < start_dt:
            return False, False
        recent_cutoff = as_of_dt - timedelta(minutes=max(1, int(recent_minutes)))
        obs_dts, obs_rows = self._get_station_observations(icao)
        lo_i = bisect_left(obs_dts, start_dt)
        hi_i = min(bisect_right(obs_dts, obs_avail_dt), bisect_left(obs_dts, end_dt))
        rain_today = False
        rain_recent = False
        for obs_dt, f_dt, _, _, raw_txt, until in obs_rows[lo_i:hi_i]:
            if until is not None and as_of_dt >= until:
                continue
            if f_dt > as_of_dt:
                if track_audit:
                    self._record("nws_observations_blocked_by_ingestion_lag", (icao, obs_dt.isoformat()))
                continue
            txt = str(raw_txt or "").strip()
            if not txt:
                continue
            is_rain_now = parse_metar_active_liquid_rain(txt)
            if is_rain_now:
                rain_today = True
                if obs_dt >= recent_cutoff:
                    rain_recent = True
            elif obs_dt >= recent_cutoff and ("METAR" in txt or "SPECI" in txt or "RMK" in txt):
                # A newer official METAR/SPECI with dry sky or RAE (rain ended) clears active-now status
                # while preserving `rain_today = True`.
                rain_recent = False
        return rain_today, rain_recent
