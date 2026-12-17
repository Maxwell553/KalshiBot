"""Synthetic private ledgers. No credentials, shared accounts or network."""
from datetime import datetime, timedelta, timezone

import pytest

from execution_fixture import synthetic_proof
from test_pilot_recommendations import sample
from kalshi_weather.graduation import evaluate_graduation_protocol
from kalshi_weather.scaling import MarkoutMonitor

STATIONS = ("KNYC","KORD","KMIA","KDEN","KLAX","KAUS")


def evaluate(rows, **limits):
    settings, grade, _ = sample()
    for name, value in limits.items():
        setattr(settings.safety, name, value)
    mon = MarkoutMonitor()
    for i, (when, station, loss) in enumerate(rows):
        tk = f"KXHIGHNY-X-{i}"
        mon.record_fill(market_ticker=tk,station_icao=station,segment="TEMP_LONGSHOT_SELL",
                        side="ask",fill_price=.20,contracts=1,model_prob=.1,fee_dollars=0,
                        fill_ts=when.isoformat(),fill_id=str(i))
        mon.update_markouts_from_live_mids({tk:.16},now=when+timedelta(minutes=5))
        mon.record_settlement(market_ticker=tk,outcome_yes=int(loss))
    proof = synthetic_proof(grade,mon,authorized_contracts=1)
    return evaluate_graduation_protocol(settings=settings,lockbox_grade=grade,
        ws_toxic_guard_verified=True,execution_proof=proof,markout_monitor=mon,
        live_fills_count=len(rows),live_settled_markets=len(rows),live_mean_markout_dollars=.04,
        sim_mean_markout_dollars=.04,max_realized_drawdown_pct=0.)


def base():
    return (datetime.now(timezone.utc)-timedelta(days=1)).replace(
        hour=6,minute=0,second=0,microsecond=0)


@pytest.mark.parametrize("case",["open","region","hourly","daily","tighter","reserve"])
def test_profitable_receipts_cannot_erase_an_unsafe_opening(case):
    when = base()
    limits = {}
    if case == "open":
        rows = [(when,STATIONS[i%6],False) for i in range(7)]
    elif case == "region":
        rows = [(when,s,False) for s in ("KNYC","KBOS","KPHL")]
    elif case == "hourly":
        rows = [(when+timedelta(minutes=i*5),STATIONS[i%6],False) for i in range(11)]
    elif case == "daily":
        rows = [(when+timedelta(minutes=i*10),STATIONS[i%6],i<6) for i in range(7)]
    elif case == "tighter":
        rows = [(when,s,False) for s in STATIONS[:2]]
        limits["max_open_exposure_dollars"] = 1.
    else:
        rows = [(when,s,False) for s in STATIONS[:2]]
        limits["min_cash_reserve_dollars"] = 99.
    result = evaluate(rows,**limits)
    assert result.gate1.passed and result.gate2.metrics["executions_verified"]
    assert result.recommended_max_bankroll_dollars == 0, result.current_stage
    assert result.gate2.metrics["operational_ok"] is False
    assert result.gate2.metrics["private_risk"]["reservations"]["breaches"]


def test_safe_sequential_orders_do_not_use_tomorrows_cash():
    result = evaluate([(base()+timedelta(minutes=i*12),"KNYC",False) for i in range(9)])
    assert result.gate2.metrics["operational_ok"] and not result.live_authorized
    risk = result.gate2.metrics["private_risk"]["reservations"]
    assert risk["peak_open_dollars"]==.8 and risk["minimum_unreserved_dollars"]==99.2
    assert risk["peak_hourly_orders"]==5 and not risk["breaches"]


def partial_account(tmp_path, *, resting=False, local=.1+.2, alias=None, stamp=None):
    """Two private fills on one one-contract maker order with no payout yet."""
    from types import SimpleNamespace
    from execution_fixture import account_snapshot
    from kalshi_weather.storage import WeatherStorage
    from kalshi_weather.execution_proof import ExecutionProof

    settings,grade,_ = sample()
    t = datetime.now(timezone.utc)-timedelta(seconds=60)
    tk = "KXHIGHNY-X-TEST"
    mon = MarkoutMonitor()
    for i,n in enumerate((.10,.20)):
        mon.record_fill(market_ticker=tk,station_icao="KNYC",segment="TEMP_LONGSHOT_SELL",
                        side="ask",fill_price=.2,contracts=n,model_prob=.1,fee_dollars=0.,
                        fill_ts=(t+timedelta(seconds=i)).isoformat(),fill_id=str(i))
    mon.record_settlement(market_ticker=tk,outcome_yes=0)
    q = dict(market_ticker=tk,series_ticker="KXHIGHNY",station_icao="KNYC",side="ask",
             limit_price=.2,segment="TEMP_LONGSHOT_SELL",contracts=1,model_prob=.1,
             expires=(t+timedelta(seconds=120)).isoformat(),
             close_time=(t+timedelta(hours=3)).isoformat())
    keys = {tk:(q,t-timedelta(seconds=5))}
    for i in range(grade.committed_orders-1):
        keys[str(i)]=(dict(market_ticker="other"),t)
    state = SimpleNamespace(head=grade.order_history_head,account={},sweeps=grade.signal_sweeps,
                            settlements={},commitments=keys)
    path = tmp_path/"audit.db"
    with WeatherStorage(path) as st:
        api = account_snapshot(st,grade,mon,keys)
        api.settlements.clear()
        api.positions.append(dict(ticker=tk,position_fp="-.30"))
        order = api.orders[0]
        status = "resting" if resting else "canceled"
        rem = ".70" if resting else "0"
        order.update(status=status,initial_count_fp="1",remaining_count_fp=rem,
                     last_update_time=(stamp or t+timedelta(seconds=5)).isoformat())
        if alias is not None:
            order["fill_count"]=alias
        if resting:
            api.resting.append(order.copy())
        for r in mon.records:
            r.settlement_pnl_pc=None
        with st.conn as db:
            db.execute("DELETE FROM demo_settlements")
            db.execute("UPDATE order_intents SET count=1")
            db.execute("UPDATE live_fill_markouts SET settlement_pnl_pc=NULL")
            db.execute("UPDATE demo_orders SET count=1,fill_count=?,remaining_count=?,status=?",
                       (local,rem,status))
        from execution_fixture import record_clocks
        record_clocks(st,api)
    with WeatherStorage(path,read_only=True) as st:
        ledger=SimpleNamespace(conn=st.conn,grade=lambda lid:grade,_order_state=lambda lid:state)
        proof=ExecutionProof(ledger,st,api,grade,mon)
    return settings,grade,mon,proof


@pytest.mark.parametrize("resting,expected",[(False,.24),(True,.80)])
def test_one_contract_split_does_not_release_unsettled_risk(tmp_path,resting,expected):
    settings,grade,mon,proof=partial_account(tmp_path,resting=resting)
    result=evaluate_graduation_protocol(settings=settings,lockbox_grade=grade,markout_monitor=mon,
        ws_toxic_guard_verified=True,execution_proof=proof,live_fills_count=2)
    assert result.gate2.metrics["operational_ok"]
    risk=result.gate2.metrics["private_risk"]["reservations"]
    assert risk["orders"]==1 and risk["peak_open_dollars"]==.8
    assert risk["open_dollars"]==expected and risk["working_orders"]==int(resting)
    assert not result.gate3.passed
    object.__setattr__(proof,"orders",())
    assert not proof.matches(grade,mon.records)


@pytest.mark.parametrize("change",[dict(local=.3000001),dict(local=.3,alias=".20"),dict(local=.3,stamp=base())])
def test_disputed_quantity_or_cancel_time_does_not_release_risk(tmp_path, change):
    with pytest.raises(ValueError):
        partial_account(tmp_path,**change)


def ticket(idx,when,*,station="KNYC",status="executed",filled="1",release=120):
    from kalshi_weather.private_reservations import Reservation
    return Reservation(str(idx),f"KXHIGHNY-X-{idx}",station,"ask",".20","1",filled,status,
        when.isoformat(),(when+timedelta(seconds=1)).isoformat(),
        (when+timedelta(seconds=120)).isoformat(),(when+timedelta(seconds=release)).isoformat(),"0")


def replay(rows, receipts=(), cutoff=None):
    from kalshi_weather.private_reservations import review
    settings,grade,_=sample()
    return review(rows,receipts,grade.freeze_date_utc,(cutoff or datetime.now(timezone.utc)).isoformat(),
                  settings.safety)


def test_unreleased_result_and_midnight_do_not_clear_inventory():
    t=base()-timedelta(hours=6,minutes=10)
    first=ticket(1,t)
    later=t+timedelta(minutes=12)
    entries=[first,ticket(2,later),ticket(3,later)]
    before=replay(entries,cutoff=later+timedelta(minutes=1))
    assert before["peak_open_dollars"]==2.4 and before["breaches"]["market_or_region"]==1
    for net in (".20","-.80"):
        receipt=((later+timedelta(minutes=15)).isoformat(),first.ticker,net,"0")
        after=replay(entries,[receipt])
        assert after["first_breach_utc"]==before["first_breach_utc"] and after["open_dollars"]==1.6
        assert after["peak_open_dollars"]==before["peak_open_dollars"]


def test_release_requires_strictly_earlier_evidence():
    when=base()
    canceled=ticket(1,when,status="canceled",filled="0",release=20)
    keep=ticket(2,when)
    same=ticket(3,when+timedelta(seconds=20))
    later=ticket(3,when+timedelta(seconds=21))
    assert replay([same,canceled,keep])["peak_open_dollars"]==2.4
    assert replay([later,canceled,keep])["peak_open_dollars"]==1.6


def test_no_room_for_next_order_is_not_a_historical_breach():
    when=base()
    rows=[ticket(i,when,station=s) for i,s in enumerate(STATIONS)]
    risk=replay(rows,cutoff=when+timedelta(seconds=2))
    assert risk["peak_open_dollars"]==4.8 and risk["remaining_risk_budget_dollars"]==.2
    assert not risk["breaches"] and not risk["room_for_minimum_order"]


def test_no_backdated_release_on_expired_order_without_cancel_clock():
    from kalshi_weather.private_reservations import reservations
    when=base()
    ordered=ticket(1,when)
    order=dict(client_order_id="c",ticker=ordered.ticker,book_side="ask",status="canceled",
               created_time=ordered.created,yes_price_dollars=".20",initial_count_fp="1",fill_count_fp="0",
               maker_fees_dollars="0",taker_fees_dollars="0")
    commitments={"k":(dict(station_icao="KNYC",contracts=1,expires=ordered.expires),when)}
    rows=reservations({"1":order},{"1":ordered.intent},commitments,{"c":"k"},when+timedelta(hours=2),{})
    assert rows[0].released==ordered.expires
    risk=replay([*rows,ticket(2,when+timedelta(seconds=119))])
    assert risk["peak_open_dollars"]==1.6 and risk["open_dollars"]==.8


def test_zero_fee_partial_fill_and_prior_loss_exact_budget():
    when=base()
    first=ticket(1,when,status="canceled",filled=".25",release=60)
    rows=[first]+[ticket(i+2,when+timedelta(minutes=10),station=s) for i,s in enumerate(STATIONS)]
    receipt=((when+timedelta(minutes=8)).isoformat(),first.ticker,"-.20","0")
    risk=replay(rows,[receipt],cutoff=when+timedelta(minutes=12))
    assert risk["peak_daily_budget_used_dollars"]==5 and risk["remaining_risk_budget_dollars"]==0
    assert not risk["breaches"] and not risk["room_for_minimum_order"]
