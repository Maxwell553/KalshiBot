"""Verify a V8 decision using the pinned model and a later SQLite snapshot."""
from collections import Counter
from contextlib import closing
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory


def mos_cutoff_views(db, cutoff):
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
    return {name: db.execute(f"SELECT (SELECT count(*) FROM main.{name})-count(*) FROM temp.{name}").fetchone()[0]
            for name in ("mos_forecasts","mos_forecast_revisions")}


def cutoff_views(db, when):
    """Hide later ingestions on this read-only connection only."""
    where={name:"unixepoch(fetched_at) < @t" for name in (
        "historical_cli_daily","historical_model_daily","nws_forecasts","open_meteo_runs",
        "mos_forecasts","nws_observations","nws_dsm_reports","settlements")}
    where.update(nws_observation_receipts="unixepoch(recorded_at) < @t",
                 collector_runs="unixepoch(finished_at) < @t",
                 market_snapshots="unixepoch(snapshot_ts) <= @t",
                 market_receipts="unixepoch(completed_at) < @t",
                 open_meteo_daily_members="""EXISTS(SELECT 1 FROM open_meteo_runs r
                    WHERE r.station_icao=m.station_icao AND r.model_id=m.model_id
                      AND r.init_time_utc=m.init_time_utc)""")
    for revisions in ("nws_observation_revisions", "nws_dsm_revisions"):
        if db.execute("SELECT 1 FROM sqlite_master WHERE name=?",(revisions,)).fetchone():
            where[revisions]="unixepoch(fetched_at) < @t"
    removed=mos_cutoff_views(db, when.timestamp())
    if removed:
        del where["mos_forecasts"]
    for name,condition in where.items():
        query=condition.replace("@t",str(int(when.timestamp())))
        projection="*"
        if name in {"nws_observation_revisions","nws_dsm_revisions"}:
            projection=", ".join(
                f"CASE WHEN unixepoch({k}) < {int(when.timestamp())} THEN {k} END AS {k}"
                if k in ("superseded_at","recorded_at") else k
                for _,k,*_ in db.execute(f"PRAGMA main.table_info({name})"))
        db.execute(f"CREATE TEMP VIEW {name} AS SELECT {projection} FROM main.{name} m WHERE {query}")
        removed[name]=db.execute(f"SELECT (SELECT count(*) FROM main.{name})-count(*) FROM temp.{name}").fetchone()[0]
    db.execute("PRAGMA query_only=ON")
    return removed


def prior_inventory(db, doc, is_celsius, stamp):
    """Rebuild previous midpoints without consulting the later mutable market table."""
    latest = doc["prior_snapshot"]
    start, finished = map(stamp, doc["collector"])
    t = stamp(latest)
    cutoff = stamp(doc["input_cutoff"])
    if not (start <= finished and finished.timestamp()+1 <= cutoff.timestamp()):
        raise ValueError("Collection not complete by pricing")
    runs = [(stamp(a),stamp(b)) for a,b in db.execute(
        """SELECT started_at,finished_at FROM collector_runs
           WHERE status='succeeded' AND markets_logged>0 AND finished_at IS NOT NULL""")]
    owners = [(a,b) for a,b in runs if a.timestamp()<t.timestamp()+60 and max(t,a)<=b]
    stamps = [stamp(r[0]) for r in db.execute("SELECT DISTINCT snapshot_ts FROM market_snapshots")]
    matches = [v for v in stamps if start.timestamp()<v.timestamp()+60 and max(v,start)<=finished]
    if owners != [(start,finished)] or matches != [t]:
        raise ValueError("Collector and snapshot do not have one-to-one ownership")
    names, mids = set(), {}
    for tk, event, series, bid, ask in db.execute(
        """SELECT market_ticker,event_ticker,series_ticker,yes_bid_dollars,yes_ask_dollars
           FROM market_snapshots WHERE snapshot_ts=? AND status='active'""", (latest,)):
        if not series.startswith(("KXHIGH","KXLOWT")) or is_celsius(series):
            continue
        m = doc["metadata"].get(tk)
        if tk in names or not m or (m["series_ticker"],m["event_ticker"]) != (series,event):
            raise ValueError("Duplicate or changed prior inventory")
        names.add(tk)
        if bid is not None and ask is not None and 0 <= bid < ask <= 1:
            mids[tk] = (bid+ask)/2
    if names != set(doc["metadata"]) or mids != doc["prior_midpoints"]:
        raise ValueError("Prior books disagree with the saved inputs")
    return mids


def state_before(journal, binding, window):
    """Only consume events before the requested capture to reconstruct its funding."""
    prior = journal.Journal(journal.BOOK, binding)
    observed = journal.now()
    count = 0
    for path in sorted((journal.BOOK/"events").glob("*.json")):
        record = journal.read(path)
        if record["kind"]=="capture":
            count += 1
            if count == window:
                doc = journal.read(journal.BOOK/"captures"/(record["capture"]+".json"))
                if record["previous"] != prior.head or doc["state_hash"] != journal.fingerprint(prior.state):
                    raise ValueError("Pre-decision account differs")
                return record["capture"],doc,prior.state
        prior.consume(record,observed)
    raise ValueError("No such paper window")


def check(window=1):
    from kalshi_weather import backtest,public_makers
    from kalshi_weather.pilot100.inputs import fingerprint
    from kalshi_weather.weather_snapshot import WeatherSnapshot
    from research import forward_book as journal,forward_signal as selector
    from types import SimpleNamespace
    from kalshi_weather.book_comparison import stamp
    from kalshi_weather.pilot100.tape import write_json

    with journal.exclusive(journal.BOOK):
        binding=selector.binding()
        journal.restore(journal.BOOK,binding)
        digest,doc,state=state_before(journal,binding,window)
    cutoff=stamp(doc["input_cutoff"])
    def replay(db):
        prior=prior_inventory(db,doc,selector.shadow.is_celsius_contract,stamp)
        index=backtest._AsOfDataIndex(db,backtest._PointInTimeAudit())
        weather=WeatherSnapshot(cutoff,reader=index)
        first,count=selector.score(weather,doc["metadata"],doc["books"],prior,stamp(doc["screen_at"]))
        second,_=selector.score(weather,doc["metadata"],doc["refreshed_books"],prior,stamp(doc["ready"]))
        quotes=selector.final_quotes(first,second)
        decisions=selector.allocate(quotes,state,stamp(doc["ready"]).timestamp())
        fields=dict(prior_midpoints=prior,weather=weather.records,screened=first,quotes=quotes,decisions=decisions,observed_books=count)
        changed=[name for name,value in fields.items() if fingerprint(value)!=fingerprint(doc[name])]
        delta=Counter(json.loads(key)[0] for key in set(doc["weather"])|set(weather.records)
                      if weather.records.get(key)!=doc["weather"].get(key))
        return dict(changed=changed,weather_differences=dict(delta),
                    hashes={k:fingerprint(v) for k,v in fields.items()})

    with closing(sqlite3.connect(journal.SOURCE_DB.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute("BEGIN")
        full=replay(db)
        removed=cutoff_views(db,cutoff)
        truncated=replay(db)
        limits=SimpleNamespace(max_obs_age_minutes=120,max_forecast_age_hours=24)
        stations={}
        for q,r in zip(doc["quotes"],doc["decisions"],strict=True):
            if not r["accepted"]:
                continue
            station=doc["metadata"][q["ticker"]]["station_icao"]
            expires=public_makers.station_valid_until(db,station,q["day"],limits,cutoff)
            stations[q["ticker"]]=dict(station=station,valid_until=expires.isoformat() if expires else None,
                                      covers_order=bool(expires and expires.timestamp()>=q["expires"]))
    verified=(not full["changed"] and not truncated["changed"] and sum(removed.values())>0
              and bool(stations) and all(r["covers_order"] for r in stations.values()))
    out=dict(scope="fixed contract metadata and public quote batches, reconstructed prior prices and account",
             window=window,starting_state=state,prior_prices=len(doc["prior_midpoints"]),
             capture=digest,candidate=binding["candidate"],weather_inputs=len(doc["weather"]),
             captured=doc["input_cutoff"],checked=datetime.now(timezone.utc).isoformat(),
             later_snapshot=full,later_data_removed=truncated,removed=removed,stations=stations,
             reproduced=verified,live_authorized=False,eligible_for_promotion=False,
             audit_source=sha256(Path(__file__).read_bytes()).hexdigest())
    path=journal.BOOK/"input-audit"/(fingerprint(out)+".json")
    write_json(path,out)
    print(path,verified,removed,full["weather_differences"],truncated["weather_differences"],stations)
    if not verified:
        raise ValueError("Incomplete evidence or pricing differences")


def run(window=1):
    from research.frozen_observer import verified_copy, V8, ROOT
    with TemporaryDirectory(prefix="paper-input-") as tmp:
        root=Path(tmp)
        verified_copy(V8,root,version=8)
        command="import sys,runpy;sys.path.insert(0,sys.argv[1]);runpy.run_path(sys.argv[2])['check'](int(sys.argv[3]))"
        subprocess.run([sys.executable,"-I","-B","-c",command,tmp,str(Path(__file__).resolve()),str(window)],
                       cwd=ROOT,check=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window",type=int,default=1)
    run(parser.parse_args().window)
