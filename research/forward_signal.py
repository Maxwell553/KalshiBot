"""Capture the frozen pilot on read-only public books. No account client or orders."""
from contextlib import closing
from datetime import timedelta
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import httpx

from kalshi_weather import backtest, lockbox, public_shadow as shadow
from kalshi_weather.book_comparison import now, stamp
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.signals import score, allocate, empty_state, final_quotes
from kalshi_weather.pilot100.policy import profile, matches_profile, LIMITS
from kalshi_weather.weather_snapshot import WeatherSnapshot

ROOT=Path("data/pilot100")
# Earlier paper positions remain in their individual archived observers.
FREEZE=ROOT/"demo-audit/forward-v8.sqlite"
SOURCE_DB=Path("data/kalshi_weather.sqlite")
BOOK=ROOT/"public-pilot-v8"
PROTOCOL="strict-refresh-v8"
ZERO=D(0)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def observer_hashes():
    return {name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("forward_signal.py","forward_book.py","forward_comparison.py")}


def binding():
    """The existing candidate is opened read-only. It never receives shadow evidence."""
    with closing(backtest._open_readonly_sqlite(FREEZE)) as db:
        rows=db.execute("""SELECT r.*,s.manifest_hash FROM lockbox_runs r JOIN lockbox_seals s
                          USING(lockbox_id)""").fetchall()
        require(len(rows)==1,"Expected a single isolated candidate")
        row=rows[0]
        require(row is not None and row["status"]=="ACTIVE","No matching frozen candidate")
        config=json.loads(row["config_json"])
        require(lockbox._manifest(row)==row["manifest_hash"] and
                lockbox.compute_config_hash(config)==row["config_hash"] and
                row["lockbox_id"].endswith("-"+row["config_hash"][:16]) and
                config["evidence_scope"]=="public_paper_only" and config["live_authorized"] is False and
                config["protocol"]==PROTOCOL and config["observer"]==observer_hashes() and
                config["mirror_public_makers"] is False and matches_profile(config["profile"],profile())
                and config["sources"]==lockbox.package_sources(),"Pilot configuration or source drift")
        return dict(candidate=row["lockbox_id"],protocol=PROTOCOL,config_hash=row["config_hash"],frozen_at=row["created_at_utc"],
                    selector=sha256(Path(__file__).read_bytes()).hexdigest(),
                    scope="public_paper_only",live_authorized=False,actual_fills=False)


def capture(path,client,state,previous,manifest):
    cutoff=now()
    with closing(backtest._open_readonly_sqlite(path)) as db:
        db.execute("BEGIN")
        latest,meta,prior=shadow.universe(db,cutoff)
        require(0<=(cutoff-stamp(latest)).total_seconds()<=LIMITS.max_snapshot_age,"Stale inventory")
        runs=[(a,b) for a,b in db.execute("""SELECT started_at,finished_at FROM collector_runs
                  WHERE status='succeeded' AND markets_logged>0 AND finished_at IS NOT NULL""")
              if stamp(a)<stamp(latest)+timedelta(minutes=1) and stamp(b)>=max(stamp(latest),stamp(a))]
        require(len(runs)==1 and stamp(runs[0][1])+timedelta(seconds=1)<=cutoff,"Unverified collector pass")
        audit=backtest._PointInTimeAudit()
        index=backtest._AsOfDataIndex(db,audit)
        meta={tk:dict(m,timezone=index.get_timezone(m["station_icao"])) for tk,m in meta.items()
              if m["series_ticker"].startswith(("KXHIGH","KXLOWT"))}
        prior={tk:v for tk,v in prior.items() if tk in meta}
        books,times=shadow._fetch_books(client,meta,cutoff,cutoff)
        shadow._verify_contracts(meta,books)
        screen=now()
        weather=WeatherSnapshot(cutoff,reader=index)
        first,count=score(weather,meta,books,prior,screen)
        require(count>0,"Empty screen")
        selected=shadow._selected_events(meta,first)
        if selected:
            sleep(.7)
        refresh,receipts=shadow._fetch_books(client,selected,cutoff,screen)
        shadow._verify_contracts(selected,refresh,books)
        ready=now()+timedelta(seconds=2)
        second,_=score(weather,meta,refresh,prior,ready)
        quotes=final_quotes(first,second)
    data=dict(binding=manifest,previous=previous,state_hash=fingerprint(state),profile=profile(),
              prior_snapshot=latest,collector=list(runs[0]),input_cutoff=cutoff.isoformat(),
              screen_at=screen.isoformat(),ready=ready.isoformat(),metadata=meta,prior_midpoints=prior,
              books=books,quote_batches=times,refreshed_books=refresh,refresh_batches=receipts,
              weather=weather.records,observed_books=count,screened=first,quotes=quotes,
              decisions=allocate(quotes,state,ready.timestamp()),live_authorized=False,actual_fills=False)
    verify(data,state,previous,manifest)
    require(manifest==binding(),"Sources changed during capture")
    return data


def verify(data,state,previous,manifest):
    require(data["binding"]==manifest and data["previous"]==previous
            and data["state_hash"]==fingerprint(state) and matches_profile(data["profile"],profile())
            and data["live_authorized"] is False and data["actual_fills"] is False,"Wrong journal or profile")
    cutoff,screen,ready=[stamp(data[k]) for k in ("input_cutoff","screen_at","ready")]
    last=stamp(data["prior_snapshot"])
    start,end=map(stamp,data["collector"])
    require(stamp(manifest["frozen_at"])<=cutoff<=screen<ready<=cutoff+timedelta(seconds=40)
            and 0<=(cutoff-last).total_seconds()<=LIMITS.max_snapshot_age
            and start<last+timedelta(minutes=1) and max(last,start)<=end<=cutoff-timedelta(seconds=1),
            "Invalid timing")
    meta,prior=data["metadata"],data["prior_midpoints"]
    require(set(prior)<=set(meta) and all(m["fee_type"]=="quadratic" and m["fee_multiplier"]==1
            and m["series_ticker"].startswith(("KXHIGH","KXLOWT")) for m in meta.values()),"Invalid terms")
    shadow._check_batches(meta,data["books"],data["quote_batches"],cutoff,screen,refresh=False)
    shadow._verify_contracts(meta,data["books"])
    weather=WeatherSnapshot(cutoff,records=data["weather"])
    first,count=score(weather,meta,data["books"],prior,screen)
    require(count and count==data["observed_books"] and fingerprint(first)==fingerprint(data["screened"]),
            "First screen disagrees")
    selected=shadow._selected_events(meta,first)
    shadow._check_batches(selected,data["refreshed_books"],data["refresh_batches"],screen,ready,refresh=True)
    shadow._verify_contracts(selected,data["refreshed_books"],data["books"])
    second,_=score(weather,meta,data["refreshed_books"],prior,ready)
    quotes=final_quotes(first,second)
    require(weather.used==set(weather.records) and fingerprint(quotes)==fingerprint(data["quotes"])
            and fingerprint(allocate(quotes,state,ready.timestamp()))==fingerprint(data["decisions"]),
            "Repriced pilot or allocation disagrees")
    return [q for q,r in zip(quotes,data["decisions"],strict=True) if r["accepted"]]
