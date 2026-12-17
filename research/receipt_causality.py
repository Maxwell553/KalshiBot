"""Remove later database rows before generating signals, then stress replay submissions."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from kalshi_weather.pilot100.inputs import epoch, fingerprint
from kalshi_weather.pilot100.tape import write_json
from research import inventory_audit, receipt_replay as replay, arrival_causality
from research.inventory_replay import read
from research.forward_inputs_audit import mos_cutoff_views
from research.prepare_inventory import dates, sources


def truncate(db, cutoff):
    """Use temp views on a read-only connection, leaving main tables intact."""
    if not isinstance(cutoff, int) or cutoff <= 0:
        raise ValueError("Invalid cutoff")
    conditions = {k:"unixepoch(fetched_at) < @t" for k in (
        "historical_cli_daily","historical_model_daily","nws_forecasts","open_meteo_runs",
        "mos_forecasts","nws_observations","nws_dsm_reports","settlements")}
    conditions.update(
        market_snapshots="unixepoch(snapshot_ts) <= @t",
        collector_runs="unixepoch(finished_at) < @t",
        nws_observation_receipts="unixepoch(recorded_at) < @t",
        market_receipts="unixepoch(snapshot_ts) <= @t",
        open_meteo_daily_members="""EXISTS (
            SELECT 1 FROM open_meteo_runs r WHERE r.station_icao=m.station_icao
                AND r.model_id=m.model_id AND r.init_time_utc=m.init_time_utc)""")
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for revisions in ("nws_observation_revisions", "nws_dsm_revisions"):
        if revisions in tables:
            conditions[revisions] = "unixepoch(fetched_at) < @t"
    counts = mos_cutoff_views(db, cutoff)
    if counts:
        del conditions["mos_forecasts"]
    for table, where in conditions.items():
        if table not in tables:
            if table in {"nws_observation_receipts", "market_receipts"}:
                continue
            raise ValueError(f"Missing source {table}")
        projection = "m.*"
        if table in {"nws_observation_revisions", "nws_dsm_revisions"}:
            # A payload that was current at cutoff was not yet known to be
            # superseded. Do not expose its future replacement or poll time.
            fields = [row[1] for row in db.execute(f"PRAGMA main.table_info({table})")]
            projection = ", ".join(
                f"CASE WHEN unixepoch({k}) < @t THEN {k} END AS {k}"
                if k in ("superseded_at","recorded_at") else k for k in fields)
        if table == "market_receipts":
            # An incomplete pass must suppress the legacy fallback.
            projection = """snapshot_ts, started_at, CASE WHEN unixepoch(completed_at)<@t
                             THEN completed_at END AS completed_at, batches_json, contract_count"""
        sql = f"CREATE TEMP VIEW {table} AS SELECT {projection} FROM main.{table} m WHERE {where}"
        db.execute(sql.replace("@t",str(cutoff)))
        counts[table] = db.execute(f"SELECT (SELECT count(*) FROM main.{table}) - count(*) FROM temp.{table}").fetchone()[0]
    db.execute("PRAGMA query_only=ON")
    return counts


def prefix(path, selected, when):
    cutoff = int(epoch(when))
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        removed = truncate(db, cutoff)
        computed = inventory_audit.decisions(db, selected["calendar"])
    result = dict(cutoff=when, removed=removed)
    for old, name in (("asof_calendar_dec16","pilot"),("expanded_dec16","expanded")):
        expected = [q for q in selected[name] if q["ready"] <= cutoff]
        actual = computed[old]
        if not expected or fingerprint(expected) != fingerprint(actual):
            missing = next((q for q in expected if q not in actual),None)
            extra = next((q for q in actual if q not in expected),None)
            raise AssertionError((name, when, len(expected), len(actual), missing, extra))
        result[name] = dict(proposals=len(actual), sha256=fingerprint(actual))
    return result


def check(db_path, selection, dest):
    selected = read(selection)
    if selection.stem != fingerprint(selected) or sources() != selected["sources"]:
        raise ValueError("Original selection or its sources changed")
    checks = []
    for day in dates("2026-12-10", "2026-12-16"):
        r = prefix(db_path, selected, day+"T00:00:00Z")
        checks.append(r)
        print(day, r["pilot"]["proposals"], r["expanded"]["proposals"])
    if sources() != selected["sources"]:
        raise ValueError("Source drift during test")
    write_json(dest, dict(live_authorized=False, eligible_for_promotion=False,
                           selection=selection.stem, comparisons=checks,
                           scope="receipt-truncated selection on static contract metadata"))


def submissions(root, selection, supplement, dest):
    new, _, pilot, expanded, history, prior, bounds, need, _ = replay.prepare(root, selection)
    more = read(supplement)
    if fingerprint(more) != supplement.stem or more["selection"] != selection.stem:
        raise ValueError("Unexpected supplement")
    tape = replay.check_tape(history, prior, bounds, need, more["trades"], supplement.parent)
    p, e = replay.attach(new, pilot, expanded, more["labels"])
    result = arrival_causality.check_sequences(p, e, tape, bounds, selection.stem)
    write_json(dest, result)
    print(len(result["comparisons"]), "order comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--db",type=Path,default=Path("data/kalshi_weather.sqlite"))
    p.add_argument("--supplement",type=Path)
    args = p.parse_args()
    if args.supplement:
        submissions(Path("data/pilot100"), args.selection, args.supplement, args.dest)
    else:
        check(args.db, args.selection, args.dest)
