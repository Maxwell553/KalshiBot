"""Seed a new, separate cost ledger from public tables. Never modify the source or replace a ledger."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from kalshi_weather.config import BotSettings
from kalshi_weather.storage import WeatherStorage

from .cost_pilot import check_ledger
from .demo import require

DESTINATION = Path("data/pilot100/cost-only/ledger.sqlite")
PUBLIC = (
    "series",
    "station_mappings",
    "markets",
    "market_snapshots",
    "market_receipts",
    "nws_forecasts",
    "open_meteo_runs",
    "open_meteo_daily_members",
    "nws_observations",
    "nws_observation_receipts",
    "nws_observation_revisions",
    "nws_cli_reports",
    "settlements",
    "collector_runs",
    "mos_forecasts",
    "mos_forecast_revisions",
    "historical_cli_daily",
    "historical_model_daily",
    "nws_dsm_reports",
    "nws_dsm_revisions",
)


def prepare(source, destination=DESTINATION):
    require(
        source.is_file()
        and destination.resolve() != source.resolve()
        and not destination.exists()
        and not destination.is_symlink(),
        "New isolated ledger required",
    )
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    counts = {}
    with TemporaryDirectory(dir=destination.parent) as folder:
        staged = Path(folder) / "new.sqlite"
        with WeatherStorage(staged) as db:
            con = db.conn
            con.execute("ATTACH DATABASE ? AS feed", (source.resolve().as_uri() + "?mode=ro",))
            try:
                with con:
                    con.execute("BEGIN")
                    for table in PUBLIC:
                        fields = [r[1] for r in con.execute(f"PRAGMA main.table_info({table})")]
                        names = ",".join('"' + k.replace('"', '""') + '"' for k in fields)
                        counts[table] = con.execute(
                            f"INSERT INTO main.{table}({names}) SELECT {names} FROM feed.{table}"
                        ).rowcount
                    require(counts["series"] and counts["station_mappings"], "Missing weather inventory")
                    check_ledger(con)
            finally:
                con.execute("DETACH DATABASE feed")
            require(con.execute("PRAGMA quick_check").fetchone()[0] == "ok", "Ledger integrity error")
            require(con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0, "Pending WAL")
        staged.chmod(0o600)
        os.link(staged, destination)
    return {
        "database": str(destination),
        "copied": counts,
        "private_rows_copied": 0,
        "live_authorized": False,
        "exchange_writes": 0,
    }


if __name__ == "__main__":
    print(json.dumps(prepare(BotSettings().db_path), indent=2))
