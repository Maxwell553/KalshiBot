"""Automated Settlement-Source Discrepancy Auditor & Station Quarantine Engine.

Continuously cross-checks Kalshi's settled `expiration_value` against official NWS CLI
(`nws_cli_reports`, `historical_cli_daily`) and NWS DSM (`nws_dsm_reports`) observations per
station-date, automatically quarantining any station where rounding rules, missing reports,
or station swaps introduce unmodeled settlement basis risk.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from kalshi_weather.settlement_reviews import reviewed_correction
from kalshi_weather.storage import utc_now_iso
from kalshi_weather.weather_nws import final_cli_values

AUDITOR_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS settlement_discrepancies (
    station_icao TEXT NOT NULL,
    target_date TEXT NOT NULL,
    metric TEXT NOT NULL,
    series_ticker TEXT NOT NULL,
    kalshi_value REAL,
    nws_cli_value REAL,
    nws_dsm_value REAL,
    diff_vs_cli REAL,
    diff_vs_dsm REAL,
    discrepancy_type TEXT NOT NULL,
    detail TEXT,
    audited_at TEXT NOT NULL,
    PRIMARY KEY (station_icao, target_date, metric)
);

CREATE TABLE IF NOT EXISTS quarantined_stations (
    station_icao TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    discrepancy_count INTEGER NOT NULL,
    audited_days INTEGER NOT NULL,
    max_abs_diff REAL,
    quarantined_at TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
"""

_NUM_RE = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)")


def parse_expiration_numeric(raw: Any) -> float | None:
    if raw is None:
        return None
    m = _NUM_RE.fullmatch(str(raw).strip())
    if not m:
        return None
    try:
        value = float(m.group(0))
        return value if math.isfinite(value) else None
    except ValueError:
        return None


@dataclass(frozen=True)
class AuditSummary:
    station_days_audited: int
    discrepancies_found: int
    missing_official_reports: int
    newly_quarantined: tuple[str, ...]
    active_quarantined_stations: tuple[str, ...]
    by_station: dict[str, dict[str, Any]]
    findings: tuple[dict[str, Any], ...] = ()
    binary_rain_checks: int = 0
    contracts_checked: int = 0
    incomplete_contracts: int = 0
    affected_payouts: tuple[dict[str, str], ...] = ()

    reviewed_corrections: tuple[dict[str, Any], ...] = ()

    @property
    def unresolved_checks(self) -> int:
        return (self.discrepancies_found - len(self.reviewed_corrections)
                + self.missing_official_reports + self.incomplete_contracts)


def _payout(value: float, kind: str, floor: float | None, cap: float | None) -> bool | None:
    if any(type(x) not in (int, float) or not math.isfinite(x)
           for x in (floor, cap) if x is not None):
        return None
    if kind == "greater" and floor is not None and cap is None:
        return value > floor
    if kind == "less" and cap is not None and floor is None:
        return value < cap
    if kind == "between" and floor is not None and cap is not None and floor <= cap:
        return floor <= value <= cap
    return None


def ensure_auditor_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(AUDITOR_SCHEMA_SQL)
    conn.commit()


def get_quarantined_stations(conn: sqlite3.Connection) -> set[str]:
    """Return the set of currently active quarantined station ICAOs."""
    tbl = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='quarantined_stations'"
    ).fetchone()
    if tbl is None:
        return set()
    rows = conn.execute(
        "SELECT station_icao FROM quarantined_stations WHERE active = 1"
    ).fetchall()
    return {str(r[0]).upper() for r in rows if r[0]}


def unquarantine_station(conn: sqlite3.Connection, station_icao: str) -> None:
    ensure_auditor_tables(conn)
    with conn:
        conn.execute(
            "UPDATE quarantined_stations SET active = 0 WHERE station_icao = ?",
            (station_icao.strip().upper(),),
        )


def audit_settlement_discrepancies(
    conn: sqlite3.Connection,
    *,
    persist: bool = True,
    temp_tolerance_f: float = 0.5,
    precip_tolerance_in: float = 0.01,
    severe_single_temp_diff_f: float = 2.0,
    min_discrepancies_for_quarantine: int = 2,
    discrepancy_rate_threshold: float = 0.15,
    min_missing_rate_for_quarantine: float = 0.50,
    min_days_for_rate_quarantine: int = 4,
) -> AuditSummary:
    """Cross-check Kalshi settled `expiration_value` against NWS CLI and DSM per station-day.

    With persist=False, only report findings and previously active quarantines.
    The operational audit automatically quarantines stations with:
    - Any single severe discrepancy >= `severe_single_temp_diff_f` (classic station swap / wrong CLI!)
    - >= `min_discrepancies_for_quarantine` value mismatches AND mismatch rate >= `discrepancy_rate_threshold`
    - Missing official CLI+DSM reports on >= `min_missing_rate_for_quarantine` of >= `min_days_for_rate_quarantine` days.
    """
    if persist:
        ensure_auditor_tables(conn)
    now_iso = utc_now_iso()

    # Every bracket must agree on the measurement. MAX(text) hid conflicts.
    groups = defaultdict(list)
    for row in conn.execute(
        """
        SELECT station_icao, target_date, series_ticker, expiration_value, result,
               strike_type, floor_strike, cap_strike, settlement_value_dollars, market_ticker
        FROM settlements
        WHERE result IN ('yes', 'no')
        ORDER BY station_icao, target_date, series_ticker, market_ticker
        """
    ):
        groups[(str(row[0] or "").upper(), str(row[1] or ""), str(row[2]).upper())].append(row[3:])

    # Load NWS CLI official values (preferring nws_cli_reports, falling back to historical_cli_daily)
    cli_map: dict[tuple[str, str], tuple[float | None, float | None, float | None]] = {}
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='historical_cli_daily'").fetchone():
        for r in conn.execute(
            "SELECT station_icao, target_date_lst, high_temp_f, low_temp_f, precip_in FROM historical_cli_daily"
        ).fetchall():
            cli_map[(str(r[0]).upper(), str(r[1]))] = (
                float(r[2]) if r[2] is not None else None,
                float(r[3]) if r[3] is not None else None,
                float(r[4]) if r[4] is not None else None,
            )
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nws_cli_reports'").fetchone():
        for r in conn.execute(
            """
            SELECT station_icao, report_date, cli_code, issuance_time_utc, raw_text
            FROM nws_cli_reports
            WHERE report_date IS NOT NULL
            ORDER BY julianday(issuance_time_utc), product_id
            """
        ).fetchall():
            key = str(r[0]).upper(), str(r[1])
            values = final_cli_values(station=key[0], day=key[1], code=r[2], issued=r[3], raw=r[4])
            if values is not None:
                cli_map[key] = values

    # An intraday maximum or minimum cannot verify a full-day settlement.
    dsm_map: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nws_dsm_reports'").fetchone():
        for r in conn.execute(
            """
            SELECT station_icao, target_date_lst, max_temp_f, min_temp_f
            FROM nws_dsm_reports
            WHERE as_of_lst_hhmm = '2400'
            """
        ).fetchall():
            dsm_map[(str(r[0]).upper(), str(r[1]))] = (
                float(r[2]) if r[2] is not None else None,
                float(r[3]) if r[3] is not None else None,
            )

    station_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "audited": 0,
            "value_mismatches": 0,
            "reviewed_corrections": 0,
            "missing_reports": 0,
            "max_abs_diff": 0.0,
            "severe_mismatch": False,
        }
    )

    total_audited = 0
    total_discrepancies = 0
    total_missing = 0
    discrepancy_rows: list[tuple[Any, ...]] = []

    binary_checks = checked = incomplete = 0
    affected_payouts = []
    reviews = []
    for (icao, tdate, st), rows in groups.items():
        if st.startswith("KXHIGH"):
            metric = "high"
            tol = temp_tolerance_f
        elif st.startswith("KXLOWT"):
            metric = "low"
            tol = temp_tolerance_f
        elif st.startswith("KXRAIN"):
            metric = "precip"
            tol = precip_tolerance_in
        else:
            continue

        total_audited += 1
        ss = station_stats[icao]
        ss["audited"] += 1

        cli_vals = cli_map.get((icao, tdate))
        dsm_vals = dsm_map.get((icao, tdate))

        cli_v: float | None = None
        dsm_v: float | None = None
        if cli_vals is not None:
            cli_v = cli_vals[0] if metric == "high" else (cli_vals[1] if metric == "low" else cli_vals[2])
        if dsm_vals is not None and metric in ("high", "low"):
            dsm_v = dsm_vals[0] if metric == "high" else dsm_vals[1]

        # Some rain events publish a binary outcome in place of measured inches.
        # Never coerce "Yes" to an inch or assume an unknown threshold is zero.
        values = {parse_expiration_numeric(row[0]) for row in rows}
        kval = next(iter(values)) if len(values) == 1 else None
        binary = (metric == "precip" and len(rows) == 1
                  and str(rows[0][0]).strip().lower() in ("yes", "no"))
        error = None
        if not icao or not tdate or (not binary and (kval is None or (metric == "precip" and kval < 0))):
            error = "INVALID_EXCHANGE_MEASUREMENT"
        for raw, result, kind, floor, cap, dollars, ticker in rows:
            if error:
                break
            if binary and (kind != "greater" or floor != 0 or cap is not None):
                error = "UNVERIFIED_RAIN_THRESHOLD"
                break
            expected = str(raw).strip().lower() == "yes" if binary else _payout(kval, kind, floor, cap)
            if expected is None or dollars is None:
                incomplete += 1
            else:
                checked += 1
            if ((expected is not None and expected != (result == "yes"))
                    or (dollars is not None and dollars != int(result == "yes"))):
                error = "INCONSISTENT_EXCHANGE_PAYOUT"
                break
        if error:
            total_discrepancies += 1
            ss["value_mismatches"] += 1
            discrepancy_rows.append((icao, tdate, metric, st, kval, cli_v, dsm_v, None, None,
                                     error, f"Review exchange terms and payouts for {ticker}", now_iso))
            continue

        if cli_v is None and dsm_v is None:
            total_missing += 1
            ss["missing_reports"] += 1
            discrepancy_rows.append(
                (
                    icao,
                    tdate,
                    metric,
                    st,
                    kval,
                    None,
                    None,
                    None,
                    None,
                    "MISSING_OFFICIAL_REPORT",
                    f"Kalshi settled {rows[0][0]} with neither final CLI nor DSM present",
                    now_iso,
                )
            )
            continue

        reference = cli_v if cli_v is not None else dsm_v
        if binary:
            binary_checks += 1
        # A 0.01-inch discrepancy can flip the payout despite being inside
        # the numeric weather tolerance. Apply the actual contract boundaries.
        flipped = False
        for _, result, kind, floor, cap, _, ticker in rows:
            outcome = _payout(reference, kind, floor, cap)
            if outcome is not None and outcome != (result == "yes"):
                flipped = True
                affected_payouts.append(dict(ticker=ticker, exchange_result=result,
                                             weather_implied_result="yes" if outcome else "no"))
        if binary and not flipped:
            continue
        diff_cli = round(kval - cli_v, 4) if cli_v is not None and kval is not None else None
        diff_dsm = round(kval - dsm_v, 4) if dsm_v is not None and kval is not None else None
        ref_diff = diff_cli if diff_cli is not None else diff_dsm
        abs_diff = abs(ref_diff) if ref_diff is not None else 0.
        ss["max_abs_diff"] = max(ss["max_abs_diff"], abs_diff)

        if flipped or abs_diff > tol + 1e-9:
            total_discrepancies += 1
            ss["value_mismatches"] += 1
            is_severe = metric in ("high", "low") and abs_diff >= severe_single_temp_diff_f
            review = reviewed_correction(conn, station=icao, day=tdate, metric=metric,
                                         series=st, original=cli_v, exchange=kval, dsm=dsm_v, now=now_iso)
            if review:
                # Keep the original disagreement and every flipped payout visible.
                reviews.append(review)
                ss["reviewed_corrections"] += 1
                dtype = "VERIFIED_WEATHER_CORRECTION"
            elif is_severe:
                ss["severe_mismatch"] = True
                dtype = "SEVERE_STATION_BASIS"
            else:
                dtype = "WEATHER_PAYOUT_MISMATCH" if flipped else "ROUNDING_OR_VALUE_MISMATCH"
            discrepancy_rows.append(
                (
                    icao,
                    tdate,
                    metric,
                    st,
                    kval,
                    cli_v,
                    dsm_v,
                    diff_cli,
                    diff_dsm,
                    dtype,
                    f"Kalshi={rows[0][0]} vs CLI={cli_v} DSM={dsm_v} (diff={ref_diff})",
                    now_iso,
                )
            )

    fields = ("station", "date", "metric", "series", "exchange_value", "cli_value",
              "dsm_value", "diff_vs_cli", "diff_vs_dsm", "type")
    findings = tuple(dict(zip(fields, row[:len(fields)], strict=True)) for row in discrepancy_rows)
    prev_quarantined = get_quarantined_stations(conn)
    if not persist:
        return AuditSummary(
            station_days_audited=total_audited,
            discrepancies_found=total_discrepancies,
            missing_official_reports=total_missing,
            newly_quarantined=(),
            active_quarantined_stations=tuple(sorted(prev_quarantined)),
            by_station={k: dict(v) for k, v in sorted(station_stats.items())},
            findings=findings,
            binary_rain_checks=binary_checks, contracts_checked=checked, incomplete_contracts=incomplete,
            affected_payouts=tuple(affected_payouts), reviewed_corrections=tuple(reviews),
        )
    newly_quarantined: list[str] = []

    with conn:
        if discrepancy_rows:
            conn.executemany(
                """
                INSERT INTO settlement_discrepancies (
                    station_icao, target_date, metric, series_ticker,
                    kalshi_value, nws_cli_value, nws_dsm_value,
                    diff_vs_cli, diff_vs_dsm, discrepancy_type, detail, audited_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(station_icao, target_date, metric) DO UPDATE SET
                    kalshi_value=excluded.kalshi_value,
                    nws_cli_value=excluded.nws_cli_value,
                    nws_dsm_value=excluded.nws_dsm_value,
                    diff_vs_cli=excluded.diff_vs_cli,
                    diff_vs_dsm=excluded.diff_vs_dsm,
                    discrepancy_type=excluded.discrepancy_type,
                    detail=excluded.detail,
                    audited_at=excluded.audited_at
                """,
                discrepancy_rows,
            )

        for icao, ss in sorted(station_stats.items()):
            n = ss["audited"]
            mism = ss["value_mismatches"] - ss["reviewed_corrections"]
            miss = ss["missing_reports"]
            mism_rate = mism / max(n, 1)
            miss_rate = miss / max(n, 1)

            q_reason: str | None = None
            if ss["severe_mismatch"]:
                q_reason = f"Severe settlement basis mismatch (max |diff|={ss['max_abs_diff']:.2f}F >= {severe_single_temp_diff_f:.1f}F)"
            elif mism >= min_discrepancies_for_quarantine and mism_rate >= discrepancy_rate_threshold:
                q_reason = f"Repeated settlement value discrepancies ({mism}/{n} = {mism_rate:.0%}, max |diff|={ss['max_abs_diff']:.2f})"
            elif n >= min_days_for_rate_quarantine and miss_rate >= min_missing_rate_for_quarantine:
                q_reason = f"Missing NWS CLI/DSM settlement reports ({miss}/{n} = {miss_rate:.0%})"

            if q_reason is not None:
                conn.execute(
                    """
                    INSERT INTO quarantined_stations (
                        station_icao, reason, discrepancy_count, audited_days, max_abs_diff, quarantined_at, active
                    ) VALUES (?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(station_icao) DO UPDATE SET
                        reason=excluded.reason,
                        discrepancy_count=excluded.discrepancy_count,
                        audited_days=excluded.audited_days,
                        max_abs_diff=excluded.max_abs_diff,
                        quarantined_at=excluded.quarantined_at,
                        active=1
                    """,
                    (icao, q_reason, mism + miss, n, round(ss["max_abs_diff"], 4), now_iso),
                )
                if icao not in prev_quarantined:
                    newly_quarantined.append(icao)

    active_q = sorted(get_quarantined_stations(conn))
    return AuditSummary(
        station_days_audited=total_audited,
        discrepancies_found=total_discrepancies,
        missing_official_reports=total_missing,
        newly_quarantined=tuple(sorted(newly_quarantined)),
        active_quarantined_stations=tuple(active_q),
        by_station={k: dict(v) for k, v in sorted(station_stats.items())},
        findings=findings,
        binary_rain_checks=binary_checks, contracts_checked=checked, incomplete_contracts=incomplete,
        affected_payouts=tuple(affected_payouts), reviewed_corrections=tuple(reviews),
    )
