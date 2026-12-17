"""SQLite views for an independent as-of check. No mutation of underlying rows."""

from contextlib import contextmanager


@contextmanager
def before_cutoff(db, when):
    if when.tzinfo is None:
        raise ValueError("Missing cutoff timezone")
    db.execute("SAVEPOINT pilot_cutoff")
    try:
        cutoff_views(db, when, counts=False)
        yield
    finally:
        db.execute("ROLLBACK TO pilot_cutoff")
        db.execute("RELEASE pilot_cutoff")


def mos_cutoff_views(db, cutoff, *, counts=True):
    """Rebuild the then-current bulletin without exposing future replacement times."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='mos_forecast_revisions'").fetchone():
        return {}
    t = int(cutoff)
    fields = "station_icao,model,runtime_utc,available_at_utc,ftime_utc,tmp_f,txn_f,xnd_f,p06_pct,p12_pct,fetched_at"
    db.execute(f"""CREATE TEMP VIEW mos_forecasts AS
        SELECT {fields} FROM main.mos_forecasts WHERE unixepoch(fetched_at)<{t}
        UNION ALL SELECT {fields} FROM main.mos_forecast_revisions
        WHERE unixepoch(fetched_at)<{t} AND unixepoch(superseded_at)>={t}""")
    db.execute(f"""CREATE TEMP VIEW mos_forecast_revisions AS SELECT * FROM main.mos_forecast_revisions
        WHERE unixepoch(fetched_at)<{t} AND unixepoch(superseded_at)<{t}""")
    if not counts:
        return {"mos_forecasts": None, "mos_forecast_revisions": None}
    return {
        name: db.execute(f"SELECT (SELECT count(*) FROM main.{name})-count(*) FROM temp.{name}").fetchone()[0]
        for name in ("mos_forecasts", "mos_forecast_revisions")
    }


def cutoff_views(db, when, *, counts=True):
    """Hide later ingestions on this read-only connection only."""
    where = {
        name: "unixepoch(fetched_at) < @t"
        for name in (
            "historical_cli_daily",
            "historical_model_daily",
            "nws_forecasts",
            "open_meteo_runs",
            "mos_forecasts",
            "nws_observations",
            "nws_dsm_reports",
            "settlements",
        )
    }
    where.update(
        nws_observation_receipts="unixepoch(recorded_at) < @t",
        collector_runs="unixepoch(finished_at) < @t",
        market_snapshots="unixepoch(snapshot_ts) <= @t",
        market_receipts="unixepoch(completed_at) < @t",
        open_meteo_daily_members="""EXISTS(SELECT 1 FROM open_meteo_runs r
                    WHERE r.station_icao=m.station_icao AND r.model_id=m.model_id
                      AND r.init_time_utc=m.init_time_utc)""",
    )
    for revisions in ("nws_observation_revisions", "nws_dsm_revisions"):
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=?", (revisions,)).fetchone():
            where[revisions] = "unixepoch(fetched_at) < @t"
    removed = mos_cutoff_views(db, when.timestamp(), counts=counts)
    if removed:
        del where["mos_forecasts"]
    for name, condition in where.items():
        query = condition.replace("@t", str(int(when.timestamp())))
        projection = "*"
        if name in {"nws_observation_revisions", "nws_dsm_revisions"}:
            projection = ", ".join(
                f"CASE WHEN unixepoch({k}) < {int(when.timestamp())} THEN {k} END AS {k}"
                if k in ("superseded_at", "recorded_at")
                else k
                for _, k, *_ in db.execute(f"PRAGMA main.table_info({name})")
            )
        db.execute(f"CREATE TEMP VIEW {name} AS SELECT {projection} FROM main.{name} m WHERE {query}")
        if counts:
            removed[name] = db.execute(
                f"SELECT (SELECT count(*) FROM main.{name})-count(*) FROM temp.{name}"
            ).fetchone()[0]
    if counts:
        db.execute("PRAGMA query_only=ON")
    return removed
