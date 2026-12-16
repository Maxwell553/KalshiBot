"""Stage 1 reporting: discovered weather series, station audit, and book depth analysis."""

from __future__ import annotations

import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _median_or_none(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(float(statistics.median(clean)), 4)


def generate_stage1_report(db_path: Path | str) -> dict[str, Any]:
    """Compute a comprehensive Stage 1 summary from the SQLite database."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        series_rows = conn.execute(
            """
            SELECT ticker, title, frequency, fee_type, fee_multiplier,
                   settlement_sources_json, contract_terms_url, volume_fp
            FROM series
            ORDER BY COALESCE(volume_fp, 0) DESC
            """
        ).fetchall()

        station_rows = conn.execute(
            """
            SELECT target_key, series_ticker, city_name, cli_code, icao_station,
                   station_name, latitude, longitude, timezone, settlement_source,
                   is_non_obvious_station, non_obvious_reason
            FROM station_mappings
            ORDER BY series_ticker, target_key
            """
        ).fetchall()

        # Bracket structures per series (sample from latest event)
        market_rows = conn.execute(
            """
            SELECT series_ticker, event_ticker, ticker, strike_type,
                   floor_strike, cap_strike, yes_sub_title, status
            FROM markets
            WHERE status IN ('active', 'open')
            ORDER BY series_ticker, event_ticker, ticker
            """
        ).fetchall()

        brackets_by_series: dict[str, dict[str, Any]] = {}
        by_series_event: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for m in market_rows:
            by_series_event[m["series_ticker"]][m["event_ticker"]].append(dict(m))

        for st, events_map in by_series_event.items():
            latest_evt = sorted(events_map.keys())[0]
            mkts = events_map[latest_evt]
            strike_types = sorted({str(m["strike_type"]) for m in mkts if m["strike_type"]})
            between_widths = sorted(
                {
                    round(float(m["cap_strike"]) - float(m["floor_strike"]), 2)
                    for m in mkts
                    if m["strike_type"] == "between"
                    and m["floor_strike"] is not None
                    and m["cap_strike"] is not None
                }
            )
            brackets_by_series[st] = {
                "open_events": len(events_map),
                "markets_per_event": len(mkts),
                "strike_types": strike_types,
                "between_bracket_span": between_widths,
                "sample_event": latest_evt,
            }

        # Book depth stats from snapshots
        snap_rows = conn.execute(
            """
            SELECT snapshot_ts, series_ticker, market_ticker,
                   yes_bid_dollars, yes_bid_size_fp,
                   yes_ask_dollars, yes_ask_size_fp,
                   spread_dollars, volume_24h_fp, open_interest_fp,
                   ob_best_yes_bid_size, ob_best_yes_ask_size,
                   ob_bid_depth_5, ob_ask_depth_5
            FROM market_snapshots
            """
        ).fetchall()

        per_series_spreads: dict[str, list[float]] = defaultdict(list)
        per_series_bid_sz: dict[str, list[float]] = defaultdict(list)
        per_series_ask_sz: dict[str, list[float]] = defaultdict(list)
        per_series_bid_d5: dict[str, list[float]] = defaultdict(list)
        per_series_ask_d5: dict[str, list[float]] = defaultdict(list)
        per_series_oi: dict[str, list[float]] = defaultdict(list)

        per_hour_spreads: dict[str, list[float]] = defaultdict(list)
        per_hour_bid_sz: dict[str, list[float]] = defaultdict(list)
        per_hour_ask_sz: dict[str, list[float]] = defaultdict(list)

        for r in snap_rows:
            st = r["series_ticker"]
            hour_utc = str(r["snapshot_ts"])[11:13] + ":00Z"

            spread = r["spread_dollars"]
            bid_sz = (
                r["ob_best_yes_bid_size"]
                if r["ob_best_yes_bid_size"] is not None
                else r["yes_bid_size_fp"]
            )
            ask_sz = (
                r["ob_best_yes_ask_size"]
                if r["ob_best_yes_ask_size"] is not None
                else r["yes_ask_size_fp"]
            )

            if spread is not None:
                per_series_spreads[st].append(float(spread))
                per_hour_spreads[hour_utc].append(float(spread))
            if bid_sz is not None:
                per_series_bid_sz[st].append(float(bid_sz))
                per_hour_bid_sz[hour_utc].append(float(bid_sz))
            if ask_sz is not None:
                per_series_ask_sz[st].append(float(ask_sz))
                per_hour_ask_sz[hour_utc].append(float(ask_sz))
            if r["ob_bid_depth_5"] is not None:
                per_series_bid_d5[st].append(float(r["ob_bid_depth_5"]))
            if r["ob_ask_depth_5"] is not None:
                per_series_ask_d5[st].append(float(r["ob_ask_depth_5"]))
            if r["open_interest_fp"] is not None:
                per_series_oi[st].append(float(r["open_interest_fp"]))

        series_book_stats: list[dict[str, Any]] = []
        for s in series_rows:
            st = s["ticker"]
            sources = [
                src.get("name")
                for src in json.loads(s["settlement_sources_json"] or "[]")
            ]
            series_book_stats.append(
                {
                    "series_ticker": st,
                    "title": s["title"],
                    "volume_fp": s["volume_fp"],
                    "settlement_sources": sources,
                    "fee_type": s["fee_type"],
                    "brackets": brackets_by_series.get(st, {}),
                    "snapshot_count": len(per_series_spreads.get(st, [])),
                    "median_spread_dollars": _median_or_none(
                        per_series_spreads.get(st, [])
                    ),
                    "median_best_bid_size": _median_or_none(
                        per_series_bid_sz.get(st, [])
                    ),
                    "median_best_ask_size": _median_or_none(
                        per_series_ask_sz.get(st, [])
                    ),
                    "median_bid_depth_5": _median_or_none(
                        per_series_bid_d5.get(st, [])
                    ),
                    "median_ask_depth_5": _median_or_none(
                        per_series_ask_d5.get(st, [])
                    ),
                    "median_open_interest": _median_or_none(
                        per_series_oi.get(st, [])
                    ),
                }
            )

        by_hour_utc = [
            {
                "hour_utc": hr,
                "snapshot_rows": len(per_hour_spreads[hr]),
                "median_spread_dollars": _median_or_none(per_hour_spreads[hr]),
                "median_best_bid_size": _median_or_none(per_hour_bid_sz[hr]),
                "median_best_ask_size": _median_or_none(per_hour_ask_sz[hr]),
            }
            for hr in sorted(
                set(per_hour_spreads.keys())
                | set(per_hour_bid_sz.keys())
                | set(per_hour_ask_sz.keys())
            )
        ]

        # Table counts
        counts = {}
        for tbl in (
            "series",
            "station_mappings",
            "markets",
            "market_snapshots",
            "nws_forecasts",
            "open_meteo_runs",
            "open_meteo_daily_members",
            "nws_observations",
            "nws_cli_reports",
            "settlements",
        ):
            counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

        flagged_stations = [
            dict(r) for r in station_rows if int(r["is_non_obvious_station"]) == 1
        ]

        return {
            "table_counts": counts,
            "series_summary": series_book_stats,
            "book_by_hour_utc": by_hour_utc,
            "flagged_station_discrepancies": flagged_stations,
            "all_station_mappings": [dict(r) for r in station_rows],
        }
    finally:
        conn.close()


def format_report_markdown(report: dict[str, Any]) -> str:
    """Render a clean Markdown summary of Stage 1 data and book depth."""
    lines: list[str] = []
    counts = report["table_counts"]
    lines.append("# Stage 1 Data Collection & Liquidity Report")
    lines.append("")
    lines.append("## Database Row Counts")
    for k, v in counts.items():
        lines.append(f"- `{k}`: **{v:,}**")
    lines.append("")

    lines.append("## Book Liquidity by Time of Day (UTC)")
    if not report["book_by_hour_utc"]:
        lines.append("_No snapshots recorded yet._")
    else:
        lines.append(
            "| Hour (UTC) | Snapshot Rows | Median Spread ($) | Median Best Bid Size | Median Best Ask Size |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        for row in report["book_by_hour_utc"]:
            lines.append(
                f"| {row['hour_utc']} | {row['snapshot_rows']} | "
                f"{row['median_spread_dollars']} | {row['median_best_bid_size']} | "
                f"{row['median_best_ask_size']} |"
            )
    lines.append("")

    lines.append("## Discovered Daily Weather Series & Book Depth (Top by Volume)")
    lines.append(
        "| Series | Title | Total Vol | Mkts/Evt | Med Spread ($) | Med Bid Sz | Med Ask Sz | Med Bid D5 | Med Ask D5 | Settlement Source |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for s in report["series_summary"]:
        b = s["brackets"]
        vol = f"{int(s['volume_fp']):,}" if s["volume_fp"] is not None else "-"
        srcs = ", ".join(s["settlement_sources"]) or "-"
        lines.append(
            f"| `{s['series_ticker']}` | {s['title']} | {vol} | "
            f"{b.get('markets_per_event', '-')} | "
            f"{s['median_spread_dollars']} | {s['median_best_bid_size']} | "
            f"{s['median_best_ask_size']} | {s['median_bid_depth_5']} | "
            f"{s['median_ask_depth_5']} | {srcs} |"
        )
    lines.append("")

    lines.append("## Flagged Non-Obvious Settlement Station Discrepancies")
    seen_icao: set[str] = set()
    for st in report["flagged_station_discrepancies"]:
        icao = st["icao_station"]
        if icao in seen_icao:
            continue
        seen_icao.add(icao)
        lines.append(
            f"- **{st['city_name']}** (`{st['icao_station']}` / `CLI{st['cli_code']}`, "
            f"{st['station_name'] or 'NWS station'}): {st['non_obvious_reason']}"
        )
    lines.append("")
    return "\n".join(lines)
