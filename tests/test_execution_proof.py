"""Offline replay of actual ledger code against synthetic private receipts."""
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from execution_fixture import account_snapshot, synthetic_proof
from pilot_sweep_fixture import AFTER, confirmed_pilot
from kalshi_weather.execution_proof import ExecutionProof
from kalshi_weather.graduation import evaluate_gate3_segmented_scaling
from kalshi_weather.lockbox import LockboxLedger
from kalshi_weather.scaling import MarkoutMonitor
from kalshi_weather.storage import WeatherStorage


@pytest.fixture
def paired(tmp_path, monkeypatch):
    clock = ["2026-12-16T01:00:00Z"]
    monkeypatch.setattr("kalshi_weather.lockbox.utc_now_iso",lambda: clock[0])
    monkeypatch.setattr("kalshi_weather.execution_proof._now", lambda: datetime.fromisoformat(AFTER))
    trial, account = tmp_path/"paper.db", tmp_path/"private.db"
    with LockboxLedger(trial) as ledger:
        grade = confirmed_pilot(ledger, clock, monkeypatch)
        state = ledger._order_state(grade.lockbox_id)
    mon = MarkoutMonitor()
    for key,(q,when) in state.commitments.items():
        executed = when + timedelta(seconds=10)
        mon.record_fill(market_ticker=q["market_ticker"],segment=q["segment"],side=q["side"],
            fill_price=q["limit_price"],contracts=1,model_prob=q["model_prob"],station_icao=q["station_icao"],
            fill_ts=executed.isoformat(),fill_id="f-"+key,fee_dollars=0.)
        mon.update_markouts_from_live_mids({q["market_ticker"]:q["limit_price"]-.02},
                                           now=executed+timedelta(minutes=5))
        mon.record_settlement(market_ticker=q["market_ticker"],outcome_yes=0)
    with WeatherStorage(account) as st:
        api = account_snapshot(st,grade,mon,state.commitments)
    with WeatherStorage(account,read_only=True) as st, LockboxLedger(trial,read_only=True) as ledger:
        yield ledger, st, api, grade, mon


def test_matching_private_sample_is_independent_of_promotion(paired):
    ledger, st, api, grade, mon = paired
    before = [list(db.conn.iterdump()) for db in (ledger,st)]
    proof = ExecutionProof(*paired)
    assert proof.matches(grade,mon.records)
    assert not grade.ready_for_promotion and grade.missed_signal_slots > 0
    assert grade.settled_scope == tuple(sorted((r.market_ticker.split("-")[0],r.segment,r.side)
                                               for r in mon.records))
    assert not proof.matches(replace(grade,config_hash="another"),mon.records)
    assert not proof.matches(grade,mon.records[:1])
    mon.records[0].markout_5m += .01
    assert not proof.matches(grade,mon.records)
    assert [list(db.conn.iterdump()) for db in (ledger,st)] == before


@pytest.mark.parametrize("fault",["venue","fee","taker","omit","stale","wrong_segment","wrong_station",
                                  "unverified_mark","wrong_clock","wrong_fill","earlier_order","wrong_intent",
                                  "id_reuse","settlement","late_fill","different_order"])
def test_incomplete_or_unrelated_private_evidence_is_rejected(paired, fault):
    ledger, st, api, grade, mon = paired
    r = mon.records[0]
    if fault == "venue": api = replace(api,venue="https://demo-api.kalshi.co/trade-api/v2")
    if fault == "fee": r.fee_dollars = .01
    if fault == "taker": api.fills[0]["is_taker"] = True
    if fault == "omit": mon._records.pop()
    if fault == "stale": grade = replace(grade,order_history_head="old")
    if fault == "wrong_segment": r.segment = "KXRAIN_SELL"
    if fault == "wrong_station": r.station_icao = "KXXX"
    if fault == "unverified_mark": r.markout_5m += .01
    if fault == "wrong_clock": r.markout_5m_started_at = None
    if fault == "wrong_fill": r.fill_ts = r.markout_5m_observed_at
    if fault == "earlier_order": api.orders[0]["created_time"] = "2026-12-14T00:00:00Z"
    if fault == "wrong_intent": api.orders[0]["client_order_id"] = "foreign"
    if fault == "id_reuse": api.fills[1]["fill_id"] = api.fills[0]["fill_id"]
    if fault == "settlement": r.settlement_pnl_pc -= 1
    if fault == "late_fill": api.fills[0]["created_time"] = AFTER
    if fault == "different_order": api.fills[0]["order_id"] = api.orders[1]["order_id"]
    with pytest.raises(ValueError):
        ExecutionProof(ledger, st, api, grade, mon)


@pytest.mark.parametrize("scope", [(), (("KXRAIN","KXRAIN_SELL","bid"),),
        (("KXHIGHNY","TEMP_LONGSHOT_SELL","ask"),),
        (("KXRAIN","KXRAIN_BUY","bid"),("KXRAIN","KXRAIN_SELL","ask"))])
def test_capacity_cannot_be_transferred_across_series_side_or_segment(scope):
    from test_segment_concentration import evidence, book
    args, mon = evidence(), book()
    grade = args["lockbox_grade"] = replace(args["lockbox_grade"], settled_scope=scope)
    proof = synthetic_proof(grade,mon)
    gate, unlocked, _, amount = evaluate_gate3_segmented_scaling(**args,markout_monitor=mon,
        max_realized_drawdown_pct=1.,execution_proof=proof)
    assert gate.metrics["executions_verified"] and gate.metrics["capacity"]["mean_daily_pct"] > 3
    assert not gate.passed and not unlocked and amount == 0
    assert any("scaled mix" in reason for reason in gate.blockers)


@pytest.mark.parametrize("fault",["foreign_key","other_segment","changed_payout","late_fill","oversize"])
def test_agreeing_private_ledgers_cannot_override_frozen_decisions(paired, tmp_path, fault):
    from kalshi_weather.account_audit import compare
    ledger, _, _, grade, mon = paired
    state = ledger._order_state(grade.lockbox_id)
    key = next(iter(state.commitments))
    q, when = state.commitments[key]
    row = mon.records[0]
    if fault == "foreign_key":
        state.commitments["other"] = state.commitments.pop(key)
    if fault == "other_segment":
        row.segment = "TEMP_MID_SELL"
    if fault == "changed_payout":
        row.settlement_pnl_pc = round(row.fill_price-1,5)
    if fault == "late_fill":
        row.fill_ts = q["expires"]
    if fault == "oversize":
        row.contracts = 2
    other = tmp_path / "consistent.db"
    with WeatherStorage(other) as fresh:
        snapshot = account_snapshot(fresh,grade,mon,state.commitments)
    with WeatherStorage(other,read_only=True) as fresh:
        assert compare(fresh.conn,"production",snapshot)[0]["matched"]
        with pytest.raises(ValueError,match="another candidate|frozen order|Settlement result|committed model"):
            ExecutionProof(ledger,fresh,snapshot,grade,mon)


def test_cli_includes_earliest_loss_beyond_rolling_sample(tmp_path, monkeypatch, capsys):
    import json
    from kalshi_weather import cli
    from kalshi_weather.config import BotSettings, SafetyLimits
    path = tmp_path/"older-loss.db"
    with WeatherStorage(path) as st:
        st.conn.executemany("""INSERT INTO live_fill_markouts
            (fill_id,trading_env,market_ticker,segment,side,fill_price,contracts,fill_ts,
             settlement_pnl_pc,updated_at) VALUES (?,'production',?,'TEMP_LONGSHOT_SELL',
             'ask',.2,1,?,?,?)""",
            ((str(i),f"KXHIGHNY-{i}",(datetime.fromisoformat(AFTER)+timedelta(seconds=i)).isoformat(),
              -.8 if not i else .2,AFTER) for i in range(501)))
        st.conn.commit()
    settings = BotSettings(_env_file=None, safety=SafetyLimits(_env_file=None))
    settings.db_path = path
    settings.safety.trading_env = "production"
    monkeypatch.setattr(cli,"BotSettings",lambda:settings)
    assert cli.main(["graduation-status"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["gate2"]["metrics"]["live_fills_count"] == 501
    assert result["gate2"]["metrics"]["live_settled_markets"] == 501
    assert not result["gate2"]["metrics"]["executions_verified"]
    assert not result["live_authorized"] and result["recommended_max_bankroll_dollars"] == 0


@pytest.mark.parametrize("fault", [
    "missing_expiry", "extended", "shortened", "pause_disabled", "maker_disabled",
    "reduce_only", "different_account", "late_intent", "early_intent", "changed_key",
    "edited_forecast", "changed_persisted_forecast", "changed_persisted_price",
    "missing_intent_forecast", "changed_intent_forecast",
])
def test_receipts_cannot_rewrite_the_committed_window_or_forecast(paired, tmp_path, fault):
    ledger, _, _, grade, mon = paired
    state = ledger._order_state(grade.lockbox_id)
    key, (q, committed) = next(iter(state.commitments.items()))
    path = tmp_path / "edited.db"
    if fault == "edited_forecast":
        mon.records[0].model_prob += .01
    with WeatherStorage(path) as fresh:
        snapshot = account_snapshot(fresh, grade, mon, state.commitments)
        order = snapshot.orders[0]
        if fault == "missing_expiry":
            order.pop("expiration_time", None)
        if fault in ("extended", "shortened"):
            end = datetime.fromisoformat(q["expires"])
            order["expiration_time"] = (end + timedelta(seconds=1 if fault == "extended" else -1)).isoformat()
        if fault == "pause_disabled":
            order["cancel_order_on_pause"] = False
        if fault == "maker_disabled":
            order["post_only"] = False
        if fault == "reduce_only":
            order["reduce_only"] = True
        if fault == "different_account":
            order["subaccount_number"] = 2
        with fresh.conn as db:
            if fault in ("late_intent", "early_intent"):
                stamp = committed + timedelta(seconds=2 if fault == "late_intent" else -1)
                db.execute("UPDATE order_intents SET created_at=? WHERE intent_key=?", (stamp.isoformat(), key))
            if fault == "changed_key":
                db.execute("UPDATE order_intents SET intent_key='unrelated' WHERE intent_key=?", (key,))
            if fault == "missing_intent_forecast":
                db.execute("UPDATE order_intents SET model_prob=NULL WHERE intent_key=?", (key,))
            if fault == "changed_intent_forecast":
                db.execute("UPDATE order_intents SET model_prob=model_prob+.01 WHERE intent_key=?", (key,))
            if fault == "changed_persisted_forecast":
                db.execute("UPDATE live_fill_markouts SET model_prob=model_prob+.01")
            if fault == "changed_persisted_price":
                db.execute("UPDATE live_fill_markouts SET fill_price=fill_price+.01")
    with WeatherStorage(path, read_only=True) as fresh, pytest.raises(ValueError):
        ExecutionProof(ledger, fresh, snapshot, grade, mon)
