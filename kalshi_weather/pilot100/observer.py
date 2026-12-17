"""One-shot actions for an isolated $100 paper trial. No private API or execution path."""
from dataclasses import asdict
from datetime import timedelta
from decimal import Decimal
import json
from pathlib import Path

from kalshi_weather import graduation, lockbox
from kalshi_weather.book_comparison import now, stamp
from . import forward
from .signals import require

ROOT = Path("data/pilot100/forward-proof/v2")
LEDGER = ROOT/"trial.sqlite"
WEATHER = Path("data/kalshi_weather.sqlite")
ACTIONS = ("freeze","status","capture","confirm","settle")


def _active(db):
    runs = db.list_runs()
    require(len(runs)==1 and runs[0]["strategy_name"]==forward.PROTOCOL, "Unexpected pilot ledger")
    lid = runs[0]["lockbox_id"]
    state = db._order_state(lid)
    require(state.account is not None, "No pinned pilot")
    return lid,state


def run(action):
    require(action in ACTIONS,"Unknown paper action")
    require(not LEDGER.is_symlink() and LEDGER.resolve()!=WEATHER.resolve(),"Unsafe trial database")
    if action=="freeze":
        require(not LEDGER.exists(),"This trial is already frozen")
    else:
        require(LEDGER.is_file(),"No frozen trial")
    with lockbox.LockboxLedger(LEDGER,read_only=action=="status") as db:
        if action=="freeze":
            db.freeze_pilot()
        lid,state = _active(db)
        result = dict(candidate=lid, mode="public_get_only", live_authorized=False,
                      actual_fills=False, action=action, updates=[])
        if action=="capture":
            require(forward.slot(now())==stamp(forward.coverage(state,now())["next_utc"]),
                    "Outside next observation slot")
            result["updates"].append(db.commit_pilot_sweep(lid,WEATHER))
        if action=="confirm":
            for key,(q,*_) in state.pending.items():
                if now()>=stamp(q["expires"])+timedelta(seconds=30):
                    result["updates"].append(db.confirm_shadow_order(lid,key))
        if action=="settle":
            for tr in state.trades:
                tk = tr["market_ticker"]
                if tk not in state.settlements and now()>=stamp(tr["close_time"]):
                    seen = db.observe_pilot_settlement(lid,tk)
                    if seen:
                        result["updates"].append(seen)
        if result["updates"]:
            state = db._order_state(lid)
        account = state.account
        grade = db.grade(lid)
        coverage = forward.coverage(state,now())
        guard = graduation.evaluate_gate1_shadow(grade,ws_toxic_guard_verified=False)
        # This public-only experiment cannot attest to the separate WebSocket guard.
        return dict(result, coverage=coverage, settled_equity=account["equity"],
                    reserved=str(sum((Decimal(p["risk"]) for p in account["pending"].values()),Decimal(0))),
                    open_positions=account["pending"], history_head=state.head,
                    awaiting_confirmation={key:dict(ticker=q["market_ticker"],
                        earliest=(stamp(q["expires"])+timedelta(seconds=30)).isoformat(),
                        deadline=q["close_time"]) for key,(q,*_) in state.pending.items()},
                    grade=asdict(grade), gate1=asdict(guard), recommended_live_dollars=0)


if __name__=="__main__":
    import sys
    print(json.dumps(run(sys.argv[1]),allow_nan=False))
