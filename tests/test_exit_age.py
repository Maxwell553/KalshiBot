"""Passive closes do not turn old positions into fresh entries."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.storage import WeatherStorage

NOW = datetime(2026, 12, 1, 12, 30, tzinfo=timezone.utc)


def record(db, oid, age, *, passive=False, side="ask", env="demo"):
    ts = (NOW - timedelta(seconds=age)).isoformat()
    cid = "opaque-" + oid
    key = f"TEMP:{side}:0.7000:3:L1:O:20261201T1200" + ("-passivetp" if passive else "")
    db.execute("""INSERT INTO demo_orders
        (trading_env,order_id,client_order_id,market_ticker,side,price,count,status,created_at,updated_at)
        VALUES (?,?,?,'TEMP',?,0.7,3,'resting',?,?)""", (env, oid, cid, side, ts, ts))
    db.execute("""INSERT INTO order_intents
        (trading_env,order_id,client_order_id,market_ticker,side,price,count,state,intent_key,created_at,updated_at)
        VALUES (?,?,?,'TEMP',?,0.7,3,'SUBMITTED',?,?,?)""", (env, oid, cid, side, key, ts, ts))
    db.execute("""INSERT INTO demo_fills
        (trading_env,fill_id,order_id,market_ticker,yes_price,count,created_time,is_taker,side,action)
        VALUES (?,?,?,'TEMP',0.7,0.5,?,0,?,?)""",
               (env, "fill-" + oid, oid, ts, "yes" if side == "bid" else "no",
                "buy" if side == "bid" else "sell"))


@pytest.fixture
def trader():
    storage = WeatherStorage(":memory:")
    yield SimpleNamespace(storage=storage, _trading_env="demo")
    storage.conn.close()


def recent(trader):
    return DemoTrader._position_opened_recently(trader, "TEMP", NOW)


@pytest.mark.parametrize("entry,exit_side", [("bid", "ask"), ("ask", "bid")])
def test_passive_partial_fill_does_not_reset_opening_time(trader, entry, exit_side):
    db = trader.storage.conn
    record(db, "old", 901, side=entry)
    record(db, "partial", 30, passive=True, side=exit_side)
    record(db, "other", 10, side=entry, env="production")
    assert not recent(trader)
    record(db, "topup", 60, side=entry)
    assert recent(trader)


@pytest.mark.parametrize("change", [
    "DELETE FROM order_intents", "DELETE FROM demo_orders",
    "UPDATE order_intents SET market_ticker='OTHER'",
    "UPDATE order_intents SET intent_key='invalid-passivetp'",
    "UPDATE demo_orders SET side='bid'",
    "UPDATE demo_fills SET is_taker=1",
    "UPDATE demo_fills SET created_time='invalid'",
])
def test_uncertain_recent_fill_retains_protection(trader, change):
    db = trader.storage.conn
    record(db, "partial", 30, passive=True)
    db.execute(change)
    assert recent(trader)


@pytest.mark.parametrize("age,expected", [(299.99, True), (300, True), (300.01, False)])
def test_age_compares_instants_including_fractional_seconds(trader, age, expected):
    record(trader.storage.conn, "opening", age)
    assert recent(trader) == expected


@pytest.mark.parametrize("cycle", ["20261201T120", "20261301T1200", "20261201T1231"])
def test_invalid_passive_bucket_cannot_bypass_protection(trader, cycle):
    db = trader.storage.conn
    record(db, "partial", 30, passive=True)
    db.execute("UPDATE order_intents SET intent_key=replace(intent_key,'20261201T1200',?)", (cycle,))
    assert recent(trader)


def test_close_does_not_disguise_new_entry_or_database_error(trader):
    db = trader.storage.conn
    record(db, "exit", 15)
    db.execute("UPDATE order_intents SET reduce_only=1")
    assert not recent(trader)
    record(db, "fresh", 120, side="bid")
    assert recent(trader)
    db.execute("DROP TABLE demo_fills")
    assert recent(trader)
