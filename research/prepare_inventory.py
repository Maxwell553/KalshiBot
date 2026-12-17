"""Seal research proposals on a stated interval of weather dates, independently of settlement coverage."""
import argparse
from contextlib import closing
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path

from kalshi_weather import backtest
from kalshi_weather.lockbox import package_sources
from kalshi_weather.pilot100.inputs import fingerprint
from research.inventory_audit import decisions


def dates(first,last):
    a,b=date.fromisoformat(first),date.fromisoformat(last)
    if a>b:
        raise ValueError("Reversed dates")
    return [(a+timedelta(days=i)).isoformat() for i in range((b-a).days+1)]


def sources():
    return package_sources() | {"research/"+name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ("inventory_audit.py","prepare_inventory.py")}


def prepare(db_path,first,last,dest):
    calendar=dates(first,last)
    manifest=sources()
    diagnostics={}
    with closing(backtest._open_readonly_sqlite(db_path)) as db:
        db.execute("BEGIN")
        selected=decisions(db,calendar,diagnostics=diagnostics)
    if sources()!=manifest or not selected["markets"] or not diagnostics["timed"]+diagnostics["legacy"]:
        raise ValueError("Source drift or no verified sweeps")
    pilot=selected.pop("asof_calendar_dec16")
    expanded=selected.pop("expanded_dec16")
    if any(set(q)&{"result","settle","available_at"} for q in pilot+expanded):
        raise ValueError("Outcome found in proposed orders")
    payload=dict(selected,pilot=pilot,expanded=expanded,sources=manifest,diagnostics=diagnostics,
                 evidence="Historical selection before joining results. Static contract and fee metadata.")
    digest=fingerprint(payload)
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/(digest+".json")
    if not file.exists():
        with file.open("x") as f:
            json.dump(payload,f,allow_nan=False,sort_keys=True)
    if fingerprint(json.loads(file.read_text()))!=digest:
        raise ValueError("Unverified proposal file")
    return dict(file=str(file),markets=len(selected["markets"]),pilot=len(pilot),expanded=len(expanded),
                timed=diagnostics["timed"],legacy=diagnostics["legacy"],excluded=diagnostics["excluded"],
                live_authorized=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("last")
    parser.add_argument("--db",type=Path,default=Path("data/kalshi_weather.sqlite"))
    parser.add_argument("--dest",type=Path,default=Path("data/pilot100/selections"))
    a=parser.parse_args()
    print(json.dumps(prepare(a.db,a.first,a.last,a.dest),indent=2))
