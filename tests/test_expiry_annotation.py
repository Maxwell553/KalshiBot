"""Only newly confirmed cancellations can gain timing metadata."""
import pytest

from kalshi_weather.order_transitions import verified_expiry_counts
from kalshi_weather.storage import WeatherStorage


def terminal(**fields):
    return dict(dict(order_id="known", status="canceled", remaining_count_fp="0.00",
                     fill_count_fp="0.50", created_time="2026-12-01T17:00:00Z",
                     expiration_time="2026-12-01T12:10:00-05:00",
                     last_update_time="2026-12-01T17:10:00.000222Z"), **fields)


@pytest.mark.parametrize("bad", [
    {"status": "executed"}, {"status": "resting"}, {"remaining_count_fp": "1"},
    {"expiration_time": None}, {"expiration_time": "2026-12-01T17:10:00"},
    {"last_update_time": "2026-12-01T17:10:00.001000Z"},
    {"last_update_time": "2026-12-01T17:09:59.999999Z"},
    {"created_time": "2026-12-01T17:10:00Z"},
    {"fill_count_fp": "nan"}, {"fill_count": 5},
])
def test_only_cancellation_within_first_millisecond(bad):
    assert verified_expiry_counts([terminal(**bad)]) == {}
    assert verified_expiry_counts([terminal()]) == {"known": .5}


@pytest.mark.parametrize("env,status,prior,filled,remote,expected", [
    ("production", "resting", None, .5, .5, True),
    ("production", "resting", None, 0, 0, True),
    ("demo", "resting", None, .5, .5, False),
    ("production", "canceled", None, .5, .5, False),
    ("production", "resting", "local", .5, .5, False),
    ("production", "resting", None, .5, 1, False),
    ("production", "resting", None, .5, None, False),
    ("production", "resting", None, 2, 2, False),
])
def test_atomic_label_on_transition_only(env, status, prior, filled, remote, expected):
    store = WeatherStorage(":memory:")
    db = store.conn
    db.execute("""INSERT INTO demo_orders
        (trading_env,order_id,market_ticker,side,price,count,status,canceled_reason,created_at,updated_at)
        VALUES (?,'known','T','ask',0.5,2,?,?,'2026-12-01T17:00:00Z','2026-12-01T17:00:00Z')""",
               (env, status, prior))
    if filled:
        db.execute("""INSERT INTO demo_fills
            (trading_env,fill_id,order_id,market_ticker,count,yes_price,fee_dollars)
            VALUES (?,'one','known','T',?,.5,0)""", (env, filled))
    info = {} if remote is None else verified_expiry_counts([terminal(fill_count_fp=str(remote))])
    store.reconcile_orders_from_fills(trading_env=env, live_resting_orders=[], verified_expiry_counts=info)
    row = db.execute("SELECT status,fill_count,canceled_reason FROM demo_orders").fetchone()
    assert row["status"] == ("executed" if filled == 2 else "canceled")
    assert row["fill_count"] == filled
    if expected:
        assert "within 1 ms of expiry" in row["canceled_reason"]
    else:
        assert row["canceled_reason"] == prior
    db.close()
