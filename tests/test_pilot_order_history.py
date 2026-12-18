"""Exercise restart evidence against the in-memory exchange only."""
from datetime import datetime, timedelta

import pytest

from kalshi_weather.pilot100.demo import PilotTrader
from kalshi_weather.safety import SafetyViolationError
from test_pilot100_demo import pilot, settings, proposal


def lost_ack(trader, monkeypatch):
    create = trader.demo_client.create_order

    def accepted(**kw):
        create(**kw)
        raise RuntimeError("lost ack")

    monkeypatch.setattr(trader.demo_client, "create_order", accepted)
    with pytest.raises(RuntimeError, match="lost ack"):
        trader._submit_order_idempotent(**proposal())
    assert trader.cancel_all_resting_orders().canceled == 1
    assert len(trader.storage.get_pending_order_intents()) == 1


@pytest.mark.parametrize("change", [
    {"expiration_time": None}, {"expiration_time": "2040-01-01T00:00:00Z"},
    {"created_time": "2040-01-01T00:00:00Z"}, {"created_time": "bogus"},
    {"post_only": False}, {"reduce_only": True}, {"cancel_order_on_pause": False},
    {"subaccount_number": 1}, {"maker_fees_dollars": ".01"}, {"taker_fees_dollars": ".01"},
    {"maker_fees_dollars": None}, {"fill_count": "1"}, {"remaining_count": "1"},
])
def test_malformed_cancel_cannot_resolve_lost_ack(pilot, monkeypatch, change):
    trader, ex = pilot
    lost_ack(trader, monkeypatch)
    ex.orders["shadow-1"].update(change)
    with PilotTrader(trader.settings) as restarted:
        ex.attach(restarted)
        with pytest.raises(SafetyViolationError):
            restarted._reconcile_account()
        assert not restarted._ready
        assert len(restarted.storage.get_pending_order_intents()) == 1
        assert not restarted.storage.conn.execute("SELECT 1 FROM demo_orders").fetchone()


def test_disagreeing_pages_cannot_cancel_local_order(pilot, monkeypatch):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    read = trader.demo_client.list_orders
    monkeypatch.setattr(trader.demo_client, "list_orders",
                        lambda **kw: [] if kw["status"] == "resting" else read(**kw))
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready
    assert tuple(trader.storage.conn.execute(
        "SELECT status, remaining_count FROM demo_orders").fetchone()) == ("resting", 1)


def test_recovered_cancel_cannot_reopen_on_restart(pilot, monkeypatch):
    trader, ex = pilot
    lost_ack(trader, monkeypatch)
    trader._reconcile_account()
    assert trader._ready and not trader.storage.get_pending_order_intents()
    ex.orders["shadow-1"].update(status="resting", remaining_count_fp="1")
    with PilotTrader(trader.settings) as restarted:
        ex.attach(restarted)
        with pytest.raises(SafetyViolationError):
            restarted._reconcile_account()
        assert not restarted._ready
        assert restarted.cancel_all_resting_orders().canceled == 1


def test_submitted_order_requires_local_row(pilot):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    with trader.storage.conn as db:
        db.execute("DELETE FROM demo_orders")
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready


def test_working_page_cannot_revise_creation_time(pilot, monkeypatch):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    read = trader.demo_client.list_orders

    def revised(**kw):
        rows = read(**kw)
        if kw["status"] == "resting":
            stamp = datetime.fromisoformat(rows[0]["created_time"])
            rows[0]["created_time"] = (stamp + timedelta(microseconds=1)).isoformat()
        return rows

    monkeypatch.setattr(trader.demo_client, "list_orders", revised)
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready


def test_expired_empty_cancel_can_recover_but_never_with_a_position(pilot, monkeypatch):
    trader, ex = pilot
    lost_ack(trader, monkeypatch)
    order = ex.orders["shadow-1"]
    start = datetime.fromisoformat(order["created_time"]) - timedelta(hours=1)
    end = datetime.fromisoformat(order["expiration_time"]) - timedelta(hours=1)
    order.update(created_time=start.isoformat(), expiration_time=end.isoformat())
    with trader.storage.conn as db:
        db.execute("UPDATE order_intents SET created_at=?", (start.isoformat(),))
        db.execute("UPDATE pilot100_order_deadlines SET expires=?", (int(end.timestamp()),))
    ex.positions = [dict(ticker=order["ticker"], position_fp="-.25")]
    with pytest.raises(SafetyViolationError, match="Position mismatch"):
        trader._reconcile_account()
    assert len(trader.storage.get_pending_order_intents()) == 1
    ex.positions = []
    trader._reconcile_account()
    assert trader._ready and not trader._risk
    assert not trader.storage.get_pending_order_intents()


def test_history_fetch_time_counts_toward_dispatch_deadline(pilot, monkeypatch):
    from kalshi_weather import demo_trader
    trader, ex = pilot
    read = trader.demo_client.list_orders
    clock = [demo_trader.time.monotonic()]

    def slow(**kw):
        rows = read(**kw)
        if kw["status"] is None:
            clock[0] += 61
        return rows

    monkeypatch.setattr(trader.demo_client, "list_orders", slow)
    monkeypatch.setattr(demo_trader.time, "monotonic", lambda: clock[0])
    trader._reconcile_account()
    with pytest.raises(SafetyViolationError, match="snapshot expired"):
        trader._check_opening_dispatch(proposal()["ticker"])
    assert not ex.requests


def test_omitted_cancel_order_on_pause_passes_while_explicit_false_fails(pilot):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    ex.orders["shadow-1"].pop("cancel_order_on_pause", None)
    trader._reconcile_account()
    assert trader._ready
    ex.orders["shadow-1"]["cancel_order_on_pause"] = False
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready


def test_post_readback_retries_brief_exchange_visibility_lag(pilot, monkeypatch):
    from kalshi_weather.pilot100 import demo as pilot_demo
    trader, ex = pilot
    read = trader.demo_client.list_orders
    calls = {"resting": 0}

    def lagged(**kw):
        if kw.get("status") == "resting" and kw.get("ticker"):
            calls["resting"] += 1
            if calls["resting"] < 3:
                return []
        return read(**kw)

    monkeypatch.setattr(trader.demo_client, "list_orders", lagged)
    monkeypatch.setattr(pilot_demo.time, "sleep", lambda _s: None)
    resp = trader._submit_order_idempotent(**proposal())
    assert resp["order_id"] == "shadow-1"
    assert calls["resting"] == 3
    assert trader._ready
