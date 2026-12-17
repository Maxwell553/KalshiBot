"""Offline corroboration of weather corrections for the post-settlement audit only.

The reviewed file pins the primary report history, independent bulletin and
the entire public event. A correction cannot supply a price, a forecast, a
settlement label or a release time. It never lifts an existing quarantine.
"""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).with_name("reviewed_weather")
# Each digest requires a review of the underlying published evidence. A new
# file in the directory alone conveys no authority. See research.review_correction.
REVIEWED = {
    ("KHOU","2026-12-04","high","KXHIGHTHOU"): (
        "KXHIGHTHOU-26DEC04", "d589297cb5bea5b00cb006428c878299c7bd490b801a0604b6a2ddd3bc922a78",
        "2026-12-17T08:50:20Z",
    )
}


def reviewed_correction(conn, *, station, day, metric, series, original, exchange, dsm, now):
    item = REVIEWED.get((station,day,metric,series))
    if item is None:
        return None
    event, digest, reviewed_at = item
    try:
        raw = (ROOT/(event+".json")).read_bytes()
        if sha256(raw).hexdigest() != digest:
            return None
        doc = json.loads(raw)
        if (datetime.fromisoformat(now) < datetime.fromisoformat(reviewed_at)
                or (station,day,metric,series,event) != tuple(doc[k] for k in
                    ("station","day","metric","series","event"))
                or original != doc["original"] or exchange != doc["corrected"]
                or dsm not in (None, exchange)):
            return None
        source = conn.execute("SELECT settlement_sources_json FROM series WHERE ticker=?",
                              (series,)).fetchone()
        if not source or json.loads(source[0]) != doc["source"]:
            return None
        # Include ungraded rows and unexpected members on either side of the
        # event mapping. A subset of winning/losing brackets cannot qualify.
        rows = conn.execute("""
            SELECT market_ticker, strike_type, floor_strike, cap_strike,
                   settlement_value_dollars, result, close_time, settlement_ts,
                   station_icao, cli_code, target_date, series_ticker, event_ticker, expiration_value
            FROM settlements WHERE event_ticker=? OR (series_ticker=? AND target_date=?)
            ORDER BY market_ticker""", (event,series,day)).fetchall()
        if len(rows) != len(doc["contracts"]) or not rows:
            return None
        for row, expected in zip(rows,doc["contracts"],strict=True):
            if (tuple(row[:8]) != tuple(expected[k] for k in
                    ("market_ticker","strike_type","floor_strike","cap_strike",
                     "settlement_value_dollars","result","close_time","settlement_ts"))
                    or tuple(row[8:13]) != (station,doc["cli"],day,series,event)
                    or float(row[13]) != exchange):
                return None
    except (OSError,ValueError,TypeError,KeyError,sqlite3.Error):
        return None
    return dict(event=event, original=original, corrected=exchange, checked_contracts=len(rows),
                correction_issued=doc["correction_issued"], settled_at=rows[0][7],
                primary_revised=doc["primary_revised"], reviewed_at=reviewed_at,
                bulletin=doc["bulletin"], weather_history=doc["weather_history"],
                exchange_url=doc["exchange"], evidence_sha256=digest)
