"""No network calls. Test real SQLite transactions and both trading environments."""
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock
import sqlite3

import pytest
from pydantic import SecretStr

from kalshi_weather import cli, demo_trader, storage
from kalshi_weather.account_audit import AccountEvidence, compare
from kalshi_weather.config import BotSettings
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.partial_cancels import apply_verified, verified_plan, ERROR

NOW = datetime(2026,12,17,8,tzinfo=timezone.utc)
START = "2026-12-17T01:00:00Z"
END = "2026-12-17T01:12:00Z"


@pytest.fixture
def ledger(tmp_path):
    with storage.WeatherStorage(tmp_path/"account.sqlite") as st:
        st.upsert_demo_order(dict(order_id="o",client_order_id="kwb-a",market_ticker="T",side="ask",
            count=5,fill_count=2.25,price=.09,avg_fill_price=.09,status="executed",created_at=START))
        st.upsert_demo_fills([dict(fill_id="f",order_id="o",market_ticker="T",side="no",action="sell",
            count=2.25,created_time=END,fee_dollars=0,yes_price=.09,no_price=.91,is_taker=False)])
        order = dict(order_id="o",client_order_id="kwb-a",ticker="T",book_side="ask",status="canceled",
            initial_count_fp="5",fill_count_fp="2.25",remaining_count_fp="0.00",yes_price_dollars=".09",
            maker_fees_dollars="0",taker_fees_dollars="0",created_time=START,last_update_time=END,subaccount_number=0)
        fill = dict(fill_id="f",order_id="o",ticker="T",book_side="ask",count_fp="2.25",side="no",
            action="sell",yes_price_dollars=".09",no_price_dollars=".91",created_time=END,
            is_taker=False,fee_cost="0",subaccount_number=0)
        yield st,AccountEvidence([order],[fill],[],[dict(ticker="T",position_fp="-2.25")],[])


def test_repair_only_changes_status_and_rechecks_reviewed_set(ledger):
    st, api = ledger
    rows, pre = verified_plan(st.conn,api,NOW)
    assert pre["errors"] == {ERROR:1}
    with pytest.raises(ValueError,match="changed"):
        apply_verified(st.conn,api,"wrong",NOW)
    assert dict(st.conn.execute("SELECT * FROM demo_orders").fetchone()) == rows[0]["before"]
    result = apply_verified(st.conn,api,fingerprint(rows),NOW)
    assert result["changed"]==1 and result["after"]["matched"]
    assert dict(st.conn.execute("SELECT * FROM demo_orders").fetchone()) == dict(rows[0]["before"],status="canceled")
    assert st.reconcile_orders_from_fills(live_resting_orders=[])==0
    assert verified_plan(st.conn,api,NOW)[0]==[]


@pytest.mark.parametrize("problem",["fee","late","duplicate","subaccount","quantity","orphan","position",
                                     "resting","direction","unknown_intent","taker"])
def test_repair_refuses_inconsistent_exchange_or_ledger(ledger,problem):
    st,a = ledger
    if problem=="fee": a.fills[0]["fee_cost"]=".01"
    if problem=="late": a.orders[0]["last_update_time"]=NOW.isoformat()
    if problem=="duplicate": a.fills.append(a.fills[0])
    if problem=="subaccount": a.fills[0]["subaccount_number"]=1
    if problem=="quantity": a.orders[0]["fill_count_fp"]="3"
    if problem=="orphan": a.orders.clear()
    if problem=="position": a.positions.clear()
    if problem=="resting": a.resting.append(a.orders[0])
    if problem=="direction": a.fills[0]["book_side"]="bid"
    if problem=="taker": a.fills[0]["is_taker"]=True
    if problem=="unknown_intent":
        st.create_order_intent(client_order_id="other",trading_env="demo",market_ticker="X",
            series_ticker="S",side="bid",price=.20,count=1,post_only=True,reduce_only=False,intent_key="k")
    with pytest.raises(ValueError):
        verified_plan(st.conn,a,NOW)
    assert st.conn.execute("SELECT status FROM demo_orders").fetchone()[0]=="executed"


def test_offsetting_missing_fills_cannot_hide_behind_net_position(ledger):
    st, a = ledger
    st.conn.execute("UPDATE demo_orders SET status='canceled'")
    a.positions.clear()
    for extra in (0, 1):
        # Both snapshots agree on inventory, fees and P&L. Only the second
        # claims a round trip that never appeared in the execution ledger.
        a.settlements[:] = [dict(ticker="T", market_result="no", settled_time=END,
            yes_count_fp=str(extra), no_count_fp=str(2.25 + extra),
            yes_total_cost_dollars=".09" if extra else "0",
            no_total_cost_dollars="2.9575" if extra else "2.0475",
            fee_cost="0", revenue_dollars="2.25")]
        st.upsert_demo_settlements([dict(market_ticker="T", market_result="no", settled_time=END,
            yes_count=extra, no_count=2.25 + extra, yes_total_cost_dollars=.09 * extra,
            no_total_cost_dollars=2.9575 if extra else 2.0475, fee_cost_dollars=0,
            revenue_dollars=2.25, net_pnl_dollars=.2025)])
        report, _ = compare(st.conn, "demo", a)
        assert report["errors"] == ({"settled_fill_totals": 1} if extra else {})


def test_reconciled_intent_requires_matching_order_terms(ledger):
    st, a = ledger
    st.conn.execute("UPDATE demo_orders SET status='canceled'")
    st.create_order_intent(client_order_id="kwb-a", trading_env="demo", market_ticker="T",
        series_ticker="S", side="ask", price=.09, count=5, post_only=True,
        reduce_only=False, intent_key="k")
    st.mark_order_intent_reconciled("kwb-a", "o")
    assert compare(st.conn, "demo", a)[0]["matched"]
    st.conn.execute("UPDATE order_intents SET price=.10")
    assert compare(st.conn, "demo", a)[0]["errors"] == {"unresolved_intents": 1}


def test_cross_environment_rows_stay_separate(ledger):
    st,a = ledger
    for env,value in [("demo",4),("production",8),("demo",3)]:
        st.upsert_demo_settlements([dict(market_ticker="K",net_pnl_dollars=value,settled_time=END)],trading_env=env)
        st.insert_demo_account_snapshot(dict(snapshot_ts=START,balance_dollars=value),trading_env=env)
    for table,field in [("demo_settlements","net_pnl_dollars"),("demo_account_snapshots","balance_dollars")]:
        assert dict(st.conn.execute(f"SELECT trading_env,{field} FROM {table}")) == {"demo":3,"production":8}
    with pytest.raises(sqlite3.IntegrityError,match="environment"):
        st.upsert_demo_order(dict(order_id="o",market_ticker="X",side="bid",count=1,price=.5,
                                   status="resting"),trading_env="production")
    with pytest.raises(sqlite3.IntegrityError,match="environment"):
        st.upsert_demo_fills([dict(fill_id=fid,market_ticker="X") for fid in ("new","f")],trading_env="production")
    assert st.conn.execute("SELECT count(*) FROM demo_fills").fetchone()[0]==1
    assert st.conn.execute("SELECT trading_env FROM demo_orders").fetchone()[0]=="demo"


def test_legacy_keys_cannot_replace_other_environment(tmp_path):
    path = tmp_path/"old.sqlite"
    db = sqlite3.connect(path)
    db.executescript("""CREATE TABLE demo_settlements (market_ticker TEXT PRIMARY KEY, event_ticker,
        market_result, yes_count, no_count, yes_total_cost_dollars, no_total_cost_dollars, revenue_dollars,
        fee_cost_dollars, net_pnl_dollars, settled_time, raw_json);
        CREATE TABLE demo_account_snapshots(snapshot_ts TEXT PRIMARY KEY,balance_dollars,
        portfolio_value_dollars,open_positions_count,resting_orders_count,estimated_open_exposure_dollars,
        realized_daily_loss_dollars);""")
    db.close()
    with storage.WeatherStorage(path) as st:
        st.upsert_demo_settlements([dict(market_ticker="K",net_pnl_dollars=-5)])
        st.insert_demo_account_snapshot(dict(snapshot_ts=START,balance_dollars=25))
        with pytest.raises(sqlite3.IntegrityError):
            st.upsert_demo_settlements([dict(market_ticker="K",net_pnl_dollars=30)],trading_env="production")
        with pytest.raises(sqlite3.IntegrityError):
            st.insert_demo_account_snapshot(dict(snapshot_ts=START,balance_dollars=80),trading_env="production")
        assert st.conn.execute("SELECT net_pnl_dollars FROM demo_settlements").fetchone()[0]==-5
        assert st.conn.execute("SELECT balance_dollars FROM demo_account_snapshots").fetchone()[0]==25


def test_read_only_graduation_no_schema_or_quarantine_write(ledger,monkeypatch,capsys):
    st,_ = ledger
    monkeypatch.setenv("KALSHI_DB_PATH",str(st.db_path))
    before = list(st.conn.iterdump())
    assert cli.main(["graduation-status"])==0
    assert '"live_authorized": false' in capsys.readouterr().out
    assert list(st.conn.iterdump())==before
    with storage.WeatherStorage(st.db_path,read_only=True) as ro:
        with pytest.raises(sqlite3.OperationalError):
            ro.conn.execute("DELETE FROM demo_orders")
    path = st.db_path.parent/"absent.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        storage.WeatherStorage(path,read_only=True)
    assert not path.exists()


def test_graduation_distinguishes_missing_and_disagreeing_weather(ledger, monkeypatch, capsys):
    import json
    st, _ = ledger
    monkeypatch.setenv("KALSHI_DB_PATH", str(st.db_path))
    st.upsert_settlements([dict(market_ticker="KXHIGHTHOU-26DEC04-T86",
        series_ticker="KXHIGHTHOU", event_ticker="KXHIGHTHOU-26DEC04",
        target_date="2026-12-04", station_icao="KHOU", result="no", expiration_value="86")])
    for hour in ("1700", "2400"):
        st.upsert_nws_dsm_reports([dict(station_icao="KHOU", target_date_lst="2026-12-04",
            as_of_lst_hhmm=hour, max_temp_f=88, fetched_at=START)])
        before = list(st.conn.iterdump())
        assert cli.main(["graduation-status"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert not report["live_authorized"]
        audit = report["weather_source_audit"]
        assert audit["missing_reports"] == int(hour == "1700")
        assert audit["value_mismatches"] == int(hour == "2400")
        assert audit["findings"][0]["station"] == "KHOU"
        assert audit["findings"][0]["diff_vs_dsm"] == (-2 if hour == "2400" else None)
        assert list(st.conn.iterdump()) == before


def test_readiness_blocks_inactive_exchange_and_mismatch(ledger,monkeypatch,tmp_path):
    st,a=ledger
    key=tmp_path/"dummy"
    key.write_text("test")
    cfg=BotSettings().model_copy(update=dict(db_path=st.db_path,api_key_id=SecretStr("test"),private_key_path=key))
    cfg.safety.kill_switch=False
    cfg.safety.kill_switch_file=tmp_path/"off"
    cfg.safety.trading_env="demo"
    client=MagicMock()
    client.is_trading_active.return_value=False
    client.get_balance.return_value=MagicMock(balance_dollars=20,portfolio_value_dollars=35)
    client.__enter__.return_value=client
    monkeypatch.setattr(demo_trader,"KalshiDemoClient",lambda **kw:client)
    monkeypatch.setattr(AccountEvidence,"fetch",lambda _client:a)
    result=demo_trader.run_production_readiness_audit(cfg)
    assert not result["live_authorized"] and not result["production_ready_engineering"]
    assert result["reconciliation"]["errors"]=={ERROR:1}
    assert {r["check"] for r in result["checks"] if r["status"]=="FAIL"}>={
        "authenticated_exchange_active","authenticated_api_reconciliation"}
    client.reset_mock()
    cfg.safety.kill_switch=True
    demo_trader.run_production_readiness_audit(cfg)
    client.is_trading_active.assert_not_called()


def test_model_freshness_requires_publication_receipt_and_usable_data(ledger):
    st,_=ledger
    def add(t,issued,fetched,hours=24):
        st.conn.execute("""INSERT INTO open_meteo_runs(station_icao,model_id,init_time_utc,availability_time_utc,
                fetched_at,member_count,hourly_json) VALUES('KHOU','ncep_gefs025',?,?,?,31,'{}')""",(t,issued,fetched))
        st.conn.execute("""INSERT INTO open_meteo_daily_members(station_icao,model_id,init_time_utc,
            target_date_lst,member_index,max_temp_f,min_temp_f,hours_count)
            VALUES('KHOU','ncep_gefs025',?,'2026-12-17',0,65,54,?)""",(t,hours))
        st.conn.execute("""INSERT INTO mos_forecasts(station_icao,model,runtime_utc,available_at_utc,
            ftime_utc,tmp_f,fetched_at) VALUES('KHOU','NBS',?,?,'2026-12-17T12:00:00Z',50,?)""",(t,issued,fetched))
    add(START,END,END)
    add("2026-12-17T02:00:00Z","2026-12-17T09:00:00Z","2026-12-17T06:00:00Z")
    add("2026-12-17T03:00:00Z","2026-12-17T04:00:00Z",NOW.isoformat())
    add("2026-12-17T04:00:00Z","2026-12-17T05:00:00Z","2026-12-17T05:20:00")
    assert st.get_latest_data_freshness(NOW)["forecast_age_hours"]==7
    assert st.get_latest_data_freshness(NOW)["mos_age_hours"]==7
    later=NOW+timedelta(seconds=1)
    assert st.get_latest_data_freshness(later)["forecast_age_hours"]==pytest.approx(5+1/3600)
    add("2026-12-17T05:00:00Z","2026-12-17T06:00:00Z","2026-12-17T06:05:00Z",hours=4)
    assert st.get_latest_data_freshness(later)["forecast_age_hours"]==pytest.approx(5+1/3600)
    with pytest.raises(ValueError):
        st.get_latest_data_freshness(NOW.replace(tzinfo=None))
