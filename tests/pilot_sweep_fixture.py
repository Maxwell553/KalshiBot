"""Two public temperature partitions with frozen weather. All trades and outcomes are synthetic."""
from pathlib import Path
import json

from kalshi_weather import shadow_orders
from kalshi_weather.pilot100 import forward
from kalshi_weather.pilot100.signals import empty_state

FIXTURE = Path(__file__).with_name("fixtures")/"temperature_sweep.json"
START = "2026-12-17T07:48:47.418596Z"
CLOSE = "2026-12-18T10:00:00Z"
AFTER = "2026-12-19T08:00:00Z"


def start_pilot(ledger,clock,patch):
    lid = ledger.freeze_candidate(strategy_name=forward.PROTOCOL,config_dict=forward.config(),
             target_forward_days=1,target_city_days=2,git_commit="unit-test")["lockbox_id"]
    doc = json.loads(FIXTURE.read_text())
    clock[0] = START
    patch.setattr(forward,"capture",lambda path,account,head:dict(doc,previous=head))
    return lid,doc


def make_stale_sweep(doc, *, kind="stale_observation"):
    """Mutate a fixture sweep into a truthful no-order stale sweep with valid receipts."""
    for tk, rec in doc["freshness"].items():
        if kind == "stale_observation":
            rec["observation"]["obs_time_utc"] = "2026-12-17T04:50:00+00:00"
            rec["observation"]["fetched_at"] = "2026-12-17T05:05:00+00:00"
            rec["observation"]["recorded_at"] = "2026-12-17T05:05:00+00:00"
            rec["valid_until"] = None
            doc["valid_until"][tk] = None
        elif kind == "missing_observation":
            rec["observation"] = None
            rec["valid_until"] = None
            doc["valid_until"][tk] = None
        elif kind == "expiring_before_quote":
            rec["observation"]["obs_time_utc"] = "2026-12-17T05:55:00+00:00"
            rec["observation"]["fetched_at"] = "2026-12-17T06:05:00+00:00"
            rec["observation"]["recorded_at"] = "2026-12-17T06:05:00+00:00"
            rec["valid_until"] = "2026-12-17T07:55:00+00:00"
            doc["valid_until"][tk] = "2026-12-17T07:55:00+00:00"
        elif kind == "stale_ensemble":
            rec["ensemble"]["init_time_utc"] = "2026-12-16T06:00:00+00:00"
            rec["ensemble"]["availability_time_utc"] = "2026-12-16T11:30:00+00:00"
            rec["ensemble"]["fetched_at"] = "2026-12-16T12:00:00+00:00"
            rec["valid_until"] = None
            doc["valid_until"][tk] = None
        else:
            raise ValueError(f"Unknown stale sweep kind: {kind}")
    doc["decisions"] = forward._decisions(
        doc["quotes"], empty_state(), forward.stamp(doc["ready"]), doc["valid_until"]
    )
    return doc


def print_for(order):
    return [[shadow_orders.instant(START).timestamp()+10,"yes",.25,1,order["market_ticker"]+"-id"]]


def receipt(trade, **updates):
    data = dict(trade["market"],status="finalized",result="no",expiration_value="47",
                settlement_value_dollars="0.0000",settlement_ts="2026-12-18T09:00:00Z")
    return dict(market=data | updates,clock=dict(requested=CLOSE,received=CLOSE,server=CLOSE))


def confirmed_pilot(ledger,clock,patch):
    lid,doc = start_pilot(ledger,clock,patch)
    report = ledger.commit_pilot_sweep(lid,Path("unused.sqlite"))
    assert len(report["order_keys"])==2
    clock[0] = "2026-12-17T08:05:00Z"
    patch.setattr(shadow_orders,"query",print_for)
    for key in report["order_keys"]:
        ledger.confirm_shadow_order(lid,key)
    assert ledger.grade(lid).forward_trades_settled==0
    patch.setattr(forward,"fetch_settlement",receipt)
    clock[0] = CLOSE
    for q in doc["quotes"]:
        ledger.observe_pilot_settlement(lid,q["ticker"])
    clock[0] = AFTER
    return ledger.grade(lid)
