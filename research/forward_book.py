"""Persistent public paper observations. Only GET requests, no account or lockbox writes.

The input seal predates the interval. Rebuild risk and decisions from the entire
chain before accepting another observation. Keep unavailable outcomes pending.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
from email.utils import parsedate_to_datetime
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from kalshi_weather import public_shadow as shadow
from kalshi_weather.book_comparison import now,stamp
from kalshi_weather.capacity_study import arrival_touch_ids, match_resting_ask
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.replay import SCENARIOS,match
from kalshi_weather.pilot100.tape import backfill,windows,write_json
from research.forward_signal import BOOK,SOURCE_DB,ZERO,PROTOCOL,binding,capture,empty_state,require,verify


def read(path):
    require(path.is_file() and not path.is_symlink(),"Missing or unsafe receipt")
    return json.loads(path.read_text())


def journal_source():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def deadline(data):
    return stamp(data["ready"])+timedelta(seconds=930)


def admit(state,accepted,data):
    ready=stamp(data["ready"]).timestamp()
    state["recent"]=[t for t in state["recent"] if t>ready-3600]
    for q in accepted:
        tk=q["ticker"]
        require(tk not in state["pending"],"Duplicate exposure")
        m=data["refreshed_books"][tk]
        state["pending"][tk]=dict(region=q["region"],risk=str(1-D(str(q["limit"]))),
                                  limit=q["limit"],qty=None,expires=q["expires"],day=q["day"],
                                  terms={k:m[k] for k in ("ticker","event_ticker","strike_type",
                                                          "floor_strike","cap_strike","close_time")})
        state["recent"].append(ready)
    require(sum((D(p["risk"]) for p in state["pending"].values()),ZERO)<=5,"Exposure breach")


def extended(accepted, batches):
    times={tk:(stamp(batch["request_at"]).timestamp(),stamp(batch["received_at"]).timestamp())
           for batch in batches for tk in batch["tickers"]}
    out=[]
    for q in accepted:
        require(q["ticker"] in times,"Missing refresh clock")
        start,end=times[q["ticker"]]
        require(start<=end<=q["ready"],"Late refresh")
        out.append(dict(q,book_requested=start,book_received=end))
    return out


def coverage(quotes):
    return dict(quotes=[dict(q,ready=q.get("book_requested",q["ready"])) for q in quotes])


def reconcile(state,accepted,tape,used,*,strict=False):
    """Primary scenario sets paper risk. Stress cases use the same accepted proposals."""
    spans=windows(coverage(accepted))
    require(not strict or all("book_requested" in q and "book_received" in q for q in accepted),
            "Missing refresh clock")
    require(set(tape)==set(spans),"Incomplete public trade coverage")
    for tk,trades in tape.items():
        a,b=spans[tk]
        require(isinstance(trades,list) and trades==sorted(trades),"Unordered trades")
        for t,side,px,qty,uid in trades:
            require(all(type(x) in (int,float) and math.isfinite(x) for x in (t,px,qty))
                    and a<=t<=b and side in ("yes","no") and 0<=px<=1 and qty>0
                    and isinstance(uid,str) and uid and uid not in used,"Invalid or reused public print")
            used.add(uid)
    checks={}
    for case in SCENARIOS[:3]:
        rows=[]
        remaining={r[4]:D(str(r[3])) for trades in tape.values() for r in trades}
        for q in accepted:
            tk=q["ticker"]
            too_late=q["ready"]+case.latency>=q["expires"]
            touches=arrival_touch_ids(q,tape[tk],case,"book",spans) if strict and not too_late else []
            fills=[] if touches or too_late else match(q,tape[tk],case)
            second=[] if touches or too_late else match_resting_ask(
                q,tape[tk],case,requested_contracts=1,remaining_print_qty=remaining)
            require([(f["time"],D(str(f["qty"])),f["trade_id"]) for f in fills]==
                    [(f["time"],f["qty_dec"],f["trade_id"]) for f in second],"Fill engines disagree")
            n=sum((D(str(f["qty"])) for f in fills),ZERO)
            require(0<=n<=1,"Invalid eligible volume")
            rows.append(dict(ticker=tk,quantity=str(n),prints=fills,pre_entry_touch_ids=touches,
                             expired_before_arrival=too_late))
            if case==SCENARIOS[1 if strict else 0]:
                position=state["pending"][tk]
                require(position["qty"] is None,"Already assessed")
                if n:
                    position.update(qty=str(n),risk=str(n*(1-D(str(q["limit"])))))
                else:
                    del state["pending"][tk]
        checks[case.name]=rows
    return checks


def settle(state,receipts):
    # Commit a batch only after every result and every receipt clock verifies.
    work=deepcopy(state)
    rows=_settle_batch(work,receipts)
    state.update(work)
    return rows


def _settle_batch(state,receipts):
    """Only final, consistent exchange payouts observed after closing release risk."""
    completed=[]
    seen=set()
    for item in receipts:
        m=item["market"]
        tk=m["ticker"]
        require(tk in state["pending"] and tk not in seen,"Unknown or repeated settlement")
        seen.add(tk)
        position=state["pending"][tk]
        require(position["qty"] is not None,"Ungraded proposal")
        terms=position["terms"]
        require(all(k in m and m[k]==v and not isinstance(m[k],bool) for k,v in terms.items()),
                "Changed contract")
        requested,server,received=[stamp(item[k]) for k in ("requested","server","received")]
        close=stamp(terms["close_time"])
        require(position["expires"]<=close.timestamp()<=requested.timestamp()
                and requested<=received<=requested+timedelta(seconds=5)
                and abs((server-received).total_seconds())<=5,"Uncertain settlement receipt")
        if m["status"] in ("active","closed","determined","disputed","amended"):
            continue
        require(m["status"]=="finalized" and m.get("result") in ("yes","no")
                and m.get("settlement_ts") and m.get("settlement_value_dollars") is not None,
                "Unverified exchange result")
        settled=stamp(m["settlement_ts"])
        payout=D(str(m["settlement_value_dollars"]))
        value=D(str(m["expiration_value"]))
        require(close<=settled<=received and payout.is_finite() and payout==int(m["result"]=="yes")
                and value.is_finite() and value==value.to_integral_value(),"Ambiguous payout")
        kind=m["strike_type"]
        require(kind in ("less","between","greater"),"Unsupported bracket")
        win=(value<m["cap_strike"] if kind=="less" else value>m["floor_strike"] if kind=="greater"
             else m["floor_strike"]<=value<=m["cap_strike"])
        require(win==(m["result"]=="yes"),"Official temperature disagrees with payout")
        net=D(position["qty"])*(D(str(position["limit"]))-payout)
        state["equity"]=str(D(state["equity"])+net)
        for when in {int(t.timestamp()//86400) for t in (settled,received)}:
            key=str(when)
            state["losses"][key]=str(D(state["losses"].get(key,"0"))+max(ZERO,-net))
        del state["pending"][tk]
        completed.append(dict(ticker=tk,net=str(net),received=item["received"]))
    return completed


class Journal:
    def __init__(self,folder,manifest):
        self.folder=folder
        self.manifest=manifest
        self.state=empty_state()
        self.head=fingerprint(manifest)
        self.seq=0
        self.captures=set()
        self.window=None
        self.last=stamp(manifest["frozen_at"])
        self.used=set()
        self.history=[]

    def consume(self,record,observed):
        require(record["seq"]==self.seq+1 and record["previous"]==self.head
                and record["engine"]==journal_source() and record["live_authorized"] is False,
                "Broken journal chain or engine drift")
        received=stamp(record["time"])
        require(self.last<=received<=observed,"Invalid journal time")
        kind=record["kind"]
        event=dict(type=kind,time=record["time"])
        if kind=="capture":
            name=record["capture"]
            require(self.window is None and len(name)==64 and all(c in "0123456789abcdef" for c in name)
                    and name not in self.captures,"Overlapping or invalid capture")
            path=self.folder/"captures"/(name+".json")
            data=read(path)
            mtime=path.stat().st_mtime
            require(name==fingerprint(data) and self.last<=stamp(data["input_cutoff"])
                    and stamp(data["input_cutoff"]).timestamp()<=mtime<stamp(data["ready"]).timestamp()
                    and abs(mtime-received.timestamp())<=0.000001,"Late or changed capture")
            accepted=verify(data,self.state,self.head,self.manifest)
            admit(self.state,accepted,data)
            self.window=(name,data,accepted)
            self.captures.add(name)
            event.update(capture=name,books=data["observed_books"],screened=len(data["screened"]),
                         refreshed=len(data["quotes"]),accepted=len(accepted),grade_after=deadline(data).isoformat())
        elif kind=="grade":
            require(self.window is not None and record["capture"]==self.window[0],"No such pending window")
            name,data,accepted=self.window
            require(deadline(data)<=stamp(record["requested"])<=received,"Premature trade collection")
            strict=self.manifest.get("protocol")==PROTOCOL
            if strict:
                require(record["confirmed"]==fingerprint(record["tape"]),"Unconfirmed public history")
                accepted=extended(accepted,data["refresh_batches"])
            checks=reconcile(self.state,accepted,record["tape"],self.used,strict=strict)
            event.update(capture=name,records=sum(map(len,record["tape"].values())),checks=checks)
            self.window=None
        elif kind=="settle":
            require(self.window is None and record["receipts"] and
                    all(self.last<=stamp(r["requested"])<=stamp(r["received"])<=received
                        for r in record["receipts"]),"Inconsistent settlement batch")
            event["settled"]=settle(self.state,record["receipts"])
        else:
            raise ValueError("Unknown event")
        self.history.append(event)
        self.last=received
        self.seq+=1
        self.head=fingerprint(record)

    def append(self,kind,at,**payload):
        rec=dict(kind=kind,time=at.isoformat(),seq=self.seq+1,previous=self.head,
                 engine=journal_source(),live_authorized=False,**payload)
        self.consume(rec,now())
        path=self.folder/"events"/f"{self.seq:08d}.json"
        require(not path.exists(),"Refusing to replace an observation")
        write_json(path,rec)
        self.checkpoint()

    def checkpoint(self):
        write_json(self.folder/"head.json",dict(seq=self.seq,hash=self.head))

    def report(self):
        open_risk=sum((D(p["risk"]) for p in self.state["pending"].values()),ZERO)
        return dict(candidate=self.manifest["candidate"],scope="public_paper_only",live_authorized=False,
                    principal_case="trade_through" if self.manifest.get("protocol")==PROTOCOL else "displayed_queue",
                    actual_fills=False,eligible_for_promotion=False,sequence=self.seq,head=self.head,
                    waiting_for_grade=self.window is not None,open_risk=str(open_risk),
                    simulated_equity=self.state["equity"],worst_case_equity=str(D(self.state["equity"])-open_risk),
                    pending=self.state["pending"],history=self.history)


def restore(folder,manifest,*,recover=False):
    journal=Journal(folder,manifest)
    headfile=folder/"head.json"
    require(not headfile.is_symlink(),"Unsafe checkpoint")
    expected=read(headfile) if headfile.exists() else dict(seq=0,hash=journal.head)
    paths=sorted((folder/"events").glob("*.json"))
    require(expected["seq"]<=len(paths) and len(paths)-expected["seq"]<=int(recover),"Missing journal tail")
    if expected["seq"]==0:
        require(expected["hash"]==journal.head,"Changed journal root")
    observed=now()
    for path in paths:
        require(path.name==f"{journal.seq+1:08d}.json","Missing journal event")
        journal.consume(read(path),observed)
        if journal.seq==expected["seq"]:
            require(journal.head==expected["hash"],"Journal head mismatch")
    extra={p.stem for p in (folder/"captures").glob("*.json")}-journal.captures
    require(not extra or (recover and len(extra)==1),"Unindexed capture")
    if extra:
        digest=next(iter(extra))
        file=folder/"captures"/(digest+".json")
        journal.append("capture",datetime.fromtimestamp(file.stat().st_mtime,timezone.utc),capture=digest)
    if recover:
        journal.checkpoint()
    return journal


@contextmanager
def exclusive(folder):
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/".writer").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def grade(journal):
    require(journal.window is not None,"No open window")
    name,data,accepted=journal.window
    started=now()
    require(started>=deadline(data),"Observation window still open")
    strict=journal.manifest.get("protocol")==PROTOCOL
    if strict:
        accepted=extended(accepted,data["refresh_batches"])
    def collect():
        with TemporaryDirectory(prefix="public-clock-") as cache:
            return backfill(coverage(accepted),Path(cache)) if accepted else {}
    tape=collect()
    if strict and accepted:
        shadow.sleep(2)
        require(fingerprint(collect())==fingerprint(tape),"Public history changed on second read")
    journal.append("grade",now(),requested=started.isoformat(),capture=name,tape=tape,confirmed=fingerprint(tape))


def update_settlements(journal):
    require(journal.window is None,"Finish the open window first")
    targets=[tk for tk,p in journal.state["pending"].items() if stamp(p["terms"]["close_time"])<=now()]
    receipts=[]
    with httpx.Client(timeout=5,follow_redirects=False) as client:
        for tk in sorted(targets):
            if receipts:
                shadow.sleep(.8)
            requested=now()
            resp=client.get(shadow.PUBLIC+"/markets/"+tk)
            resp.raise_for_status()
            received=now()
            server=parsedate_to_datetime(resp.headers["Date"])
            m=resp.json()["market"]
            require(m["ticker"]==tk,"Wrong settlement market")
            keys=("ticker","status","result","strike_type","floor_strike","cap_strike","close_time",
                  "event_ticker","settlement_ts","settlement_value_dollars","expiration_value")
            receipts.append(dict(market={k:m.get(k) for k in keys},requested=requested.isoformat(),
                                 received=received.isoformat(),server=server.isoformat()))
    if receipts:
        journal.append("settle",now(),receipts=receipts)


def persist(folder,doc):
    # A late or interrupted write stays out of the series. Linking retains
    # the original receipt timestamp and refuses to replace any prior seal.
    folder.mkdir(exist_ok=True,parents=True)
    staging=folder/"staging"
    path=shadow.seal(staging,doc)
    dest=folder/"captures"/path.name
    dest.parent.mkdir(exist_ok=True)
    require(now()<stamp(doc["ready"]),"Missed capture deadline")
    os.link(path,dest)
    path.unlink()
    return dest


def run(action):
    with exclusive(BOOK):
        manifest=binding()
        journal=restore(BOOK,manifest,recover=action=="recover")
        if action=="capture":
            require(journal.window is None,"Grade the prior observation first")
            with httpx.Client(timeout=5,follow_redirects=False) as client:
                doc=capture(SOURCE_DB,client,journal.state,journal.head,manifest)
            file=persist(BOOK,doc)
            journal.append("capture",datetime.fromtimestamp(file.stat().st_mtime,timezone.utc),capture=file.stem)
        elif action=="grade":
            grade(journal)
        elif action=="settle":
            update_settlements(journal)
        elif action not in ("status","recover"):
            raise ValueError("Unsupported action")
        checked=restore(BOOK,binding())
        require(fingerprint(checked.report())==fingerprint(journal.report()),"Journal replay disagrees")
        return checked.report()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["capture","grade","settle","status","recover"])
    print(json.dumps(run(parser.parse_args().action),indent=2))
