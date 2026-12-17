"""A repriced ladder quote must have a durable receipt and cannot reuse an earlier forecast."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D

import pytest

from kalshi_weather.account_audit import AccountEvidence, compare
from kalshi_weather.order_changes import effective, record
from kalshi_weather.order_receipts import UncertainOrder
from kalshi_weather.order_transitions import verify
from kalshi_weather.storage import WeatherStorage
from test_order_receipts import setup, quote, resting, rung


def tracked(store):
    created = (datetime.now(timezone.utc)-timedelta(seconds=3)).isoformat()
    store.create_order_intent(client_order_id="cid",trading_env="demo",market_ticker="TEST",
         series_ticker="SER",side="ask",price=.21,count=1,post_only=True,reduce_only=False,
         intent_key="original",model_prob=.14)
    store.upsert_demo_order(dict(order_id="one",client_order_id="cid",market_ticker="TEST",
        series_ticker="SER",status="resting",side="ask",price=.21,count=1,remaining_count=1,created_at=created))
    store.mark_order_intent_reconciled("cid","one")
    return resting(client_order_id="cid",initial_count_fp="1",created_time=created,
                   maker_fees_dollars="0",taker_fees_dollars="0",status="resting")


def ack():
    return dict(order_id="one",client_order_id="cid",status="resting",
                ts_ms=int(datetime.now(timezone.utc).timestamp()*1000)-500)


@pytest.mark.parametrize("path",["daemon","service"])
def test_reprice_survives_restart_and_counts_towards_hourly_limit(setup,path):
    first = tracked(setup.store)
    setup.api.amend_order.return_value = ack()
    quote(setup, path, [first], [rung()])
    after = dict(first,yes_price_dollars=".22")
    with WeatherStorage(setup.store.db_path,read_only=True) as st:
        assert st.count_demo_orders_last_hour() == 2
        assert st.count_demo_orders_last_hour(trading_env="production") == 0
        assert effective(st.conn,"demo")["one"][0] == D(".22")
        assert st.conn.execute("SELECT price FROM demo_orders").fetchone()[0] == .21
        assert st.conn.execute("SELECT price FROM order_intents").fetchone()[0] == .21
        verify(st.conn,"demo",[after],[after],[],[],[])
        result,_ = compare(st.conn,"demo",AccountEvidence([after],[],[],[],[after]))
        assert result["matched"]
        with pytest.raises(UncertainOrder):
            verify(st.conn,"demo",[first],[first],[],[],[])
    now = datetime.now(timezone.utc).isoformat()
    setup.store.upsert_demo_fills([dict(fill_id="f", order_id="one", market_ticker="TEST", count=1,
        yes_price=.22,no_price=.78,side="yes",action="sell",fee_dollars=0,created_time=now)])
    assert setup.store.fill_forecasts(trading_env="demo") == {}


@pytest.mark.parametrize("change", [dict(ts_ms=None),dict(ts_ms=1000000000000),dict(price=".30"),
    dict(book_side="bid"),dict(client_order_id="wrong"),dict(fill_count=".10",remaining_count=".90")])
def test_ambiguous_amendment_cannot_change_limit(setup,change):
    first = tracked(setup.store)
    with pytest.raises(UncertainOrder):
        record(setup.store.conn,"demo",first,rung(),ack()|change)
    assert effective(setup.store.conn,"demo") == {}


def test_price_chain_cannot_skip_a_change_or_move_toward_spread(setup):
    db = setup.store.conn
    first = tracked(setup.store)
    receipt = ack()
    record(db,"demo",first,rung(),receipt)
    second = dict(first,yes_price_dollars=".22")
    later = receipt | dict(ts_ms=receipt["ts_ms"]+1)
    for prev,px in [(first,.23),(second,.20)]:
        with pytest.raises(UncertainOrder):
            record(db,"demo",prev,rung(px),later)
        assert effective(db,"demo")["one"][0] == D(".22")
    record(db,"demo",second,rung(.23),later)
    assert effective(db,"demo")["one"][0] == D(".23")
    db.execute("DELETE FROM order_price_changes WHERE id=1")
    with pytest.raises(UncertainOrder):
        effective(db,"demo")
