"""Synthetic round trips only."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import sqlite3

import pytest

from kalshi_weather.storage import WeatherStorage
from research.trade_review import instant, movement, publish, report, snapshot

START = datetime(2026, 12, 1, tzinfo=timezone.utc)
NOW = START + timedelta(days=1)


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "fixture.sqlite"
    db = WeatherStorage(path).conn
    yield path, db
    db.close()


def fill(db, n, side, px, qty, *, close=False, fee=0, mark=None):
    oid, cid, fid = f"oid{n}", f"opaque{n}", f"fid{n}"
    at = START + timedelta(minutes=n)
    ts = at.isoformat()
    key = f"TEMP:{side}:{px:.4f}:3:L1:O:20261201T0000" + ("-passivetp" if close else "")
    db.execute("""INSERT INTO demo_orders
        (order_id,client_order_id,market_ticker,side,price,count,status,created_at,updated_at)
        VALUES (?,?,'TEMP',?,?,3,'executed',?,?)""", (oid, cid, side, px, ts, ts))
    db.execute("""INSERT INTO order_intents
        (order_id,client_order_id,market_ticker,side,price,count,state,intent_key,created_at,updated_at)
        VALUES (?,?,'TEMP',?,?,3,'SUBMITTED',?,?,?)""", (oid, cid, side, px, key, ts, ts))
    yes, action = ("yes", "buy") if side == "bid" else ("no", "sell")
    db.execute("""INSERT INTO demo_fills
        (fill_id,order_id,market_ticker,yes_price,no_price,count,fee_dollars,created_time,is_taker,side,action)
        VALUES (?,?,'TEMP',?,?,?,?,?,0,?,?)""",
               (fid, oid, px, round(1-px, 4), qty, fee, ts, yes, action))
    db.execute("""INSERT INTO live_fill_markouts
        (fill_id,market_ticker,segment,side,fill_price,contracts,fill_ts,updated_at,markout_5m,
         markout_5m_started_at,markout_5m_observed_at,markout_30m)
        VALUES (?,'TEMP','temp',?,?,?,?,?,?,?,?,?)""",
               (fid, side, px, qty, ts, ts, mark, (at+timedelta(minutes=5)).isoformat(),
                (at+timedelta(minutes=8)).isoformat(), mark))
    db.commit()


def test_round_trips_with_carry_fees_topup_and_partial_close(ledger):
    path, db = ledger
    fill(db, 1, "bid", .6, 1.25, fee=.01)
    fill(db, 2, "bid", .7, .75)
    fill(db, 4, "ask", .8, 1, close=True, mark=.05)
    fill(db, 5, "ask", .9, 1, close=True, fee=.01, mark=-.02)
    fill(db, 6, "ask", .3, 2)
    fill(db, 7, "bid", .5, 1.5, close=True)
    trades, excluded = snapshot(path, "demo", NOW)
    assert excluded == 0
    first, second = trades
    assert first.closed and first.cash == D(".405") and first.risk == D("1.275")
    assert movement(first.exits, "mark5") == D(".03")
    assert second.quantity == D("-.5") and second.risk == D("1.4")
    assert movement(second.exits, "mark30") is None
    text = report(trades, excluded, START + timedelta(minutes=3), NOW, "demo")
    assert "0 closed (0 wins, 0 losses, 0 flat), 1 open" in text
    assert "carried" in text and "1 closed (1 wins" in text and "opaque" not in text
    assert snapshot(path, "production", NOW) == ([], 0)


@pytest.mark.parametrize("result,expected", [("yes", "-1.01"), ("no", ".99")])
def test_settlement_after_flat_cycle_matches_ticker_total(ledger, result, expected):
    path, db = ledger
    fill(db, 1, "bid", .5, 1)
    fill(db, 2, "ask", .6, 1, close=True)
    fill(db, 3, "ask", .5, 2, fee=.01)
    db.execute("""INSERT INTO demo_settlements(market_ticker,market_result,settled_time,net_pnl_dollars)
                  VALUES ('TEMP',?,?,?)""", (result, NOW.isoformat(), float(expected)+.1))
    db.commit()
    (one, two), excluded = snapshot(path, "demo", NOW)
    assert not excluded and one.cash == D(".1") and two.settled == NOW and two.cash == D(expected)
    assert two.realized == two.cash and not two.basis
    db.execute("UPDATE demo_settlements SET net_pnl_dollars=0")
    db.commit()
    assert snapshot(path, "demo", NOW) == ([], 1)


@pytest.mark.parametrize("change", [
    "DELETE FROM order_intents WHERE order_id='oid1'",
    "UPDATE demo_fills SET fee_dollars=NULL",
    "UPDATE demo_fills SET count=2 WHERE order_id='oid2'",
    "UPDATE demo_fills SET created_time='2026-12-01' WHERE order_id='oid1'",
    "UPDATE demo_fills SET action='sell'",
    "UPDATE demo_fills SET count=4",
    "UPDATE demo_orders SET price=.2",
    "UPDATE order_intents SET state='FAILED'",
    "UPDATE demo_fills SET created_time='2026-12-01T00:02:00Z'",
    "UPDATE order_intents SET intent_key='unexpected' WHERE order_id='oid1'",
])
def test_cannot_count_invalid_profit(ledger, change):
    path, db = ledger
    fill(db, 1, "bid", .4, 1)
    fill(db, 2, "ask", .8, 1, close=True)
    db.execute(change)
    db.commit()
    assert snapshot(path, "demo", NOW) == ([], 1)


def test_marks_missing_or_unlinked_do_not_become_zeros(ledger):
    path, db = ledger
    fill(db, 1, "bid", .7, 2)
    fill(db, 2, "ask", .5, 1, close=True, mark=-.4)
    fill(db, 3, "ask", .5, 1, close=True, mark=.05)
    (trade,), _ = snapshot(path, "demo", NOW)
    assert movement(trade.exits, "mark5") == D("-.35")
    db.execute("UPDATE live_fill_markouts SET markout_5m_started_at=fill_ts WHERE fill_id='fid2'")
    db.commit()
    (trade,), _ = snapshot(path, "demo", NOW)
    assert movement(trade.exits, "mark5") is None and movement(trade.exits, "mark30") == D("-.35")
    db.execute("UPDATE live_fill_markouts SET side='bid'")
    db.commit()
    (trade,), _ = snapshot(path, "demo", NOW)
    assert movement(trade.exits, "mark30") is None and trade.cash == D("-.4")


def test_read_only_and_private_output(tmp_path):
    missing = tmp_path / "absent"
    with pytest.raises(sqlite3.OperationalError):
        snapshot(missing, "demo")
    assert not missing.exists()
    path = tmp_path / "summary.md"
    publish(path, report([], 0, START, NOW, "demo"))
    publish(path, report([], 1, START, NOW, "demo"))
    assert "1 markets excluded" in path.read_text()
    assert path.stat().st_mode & 0o077 == 0
    path.write_text("unrelated")
    with pytest.raises(ValueError):
        publish(path, "")
    assert path.read_text() == "unrelated"
    link = tmp_path / "report.md"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        publish(link, "")
    with pytest.raises(ValueError):
        instant("2026-12-01T00:00:00")


@pytest.mark.parametrize("side,exit_side", [("bid", "ask"), ("ask", "bid")])
def test_partial_cash_basis_after_fractional_sale_and_topup(ledger, side, exit_side):
    path, db = ledger

    def px(held_price):
        return held_price if side == "bid" else round(1-held_price, 4)

    fill(db, 1, side, px(.40), 2, fee=.02)
    fill(db, 2, exit_side, px(.60), .5, close=True, fee=.005)
    fill(db, 3, side, px(.75), .5, fee=.01)
    (trade,), excluded = snapshot(path, "demo", NOW)
    assert not excluded and trade.realized == D(".09") and trade.basis == 1
    fill(db, 4, exit_side, px(.45), 1, close=True, fee=.01)
    (trade,), excluded = snapshot(path, "demo", NOW)
    assert trade.realized == D(".03") and trade.basis == D(".5")
    text = report([trade], excluded, START + timedelta(minutes=5), NOW, "demo")
    assert "| TEMP | +0.03 | 0.50 |" in text and "Trading cash change -0.47" in text
    fill(db, 5, exit_side, px(.70), 1, close=True)
    (trade,), excluded = snapshot(path, "demo", NOW)
    assert trade.closed and trade.realized == trade.cash == D(".23") and not trade.basis
    text = report([trade], excluded, START + timedelta(minutes=6), NOW, "demo")
    assert "Closed net +0.23" in text and "Partial exits on open trades +0.00" in text


def test_incomplete_history_cannot_publish_cash_totals(ledger):
    path, db = ledger
    fill(db, 1, "bid", .40, 1)
    db.execute("DELETE FROM order_intents")
    db.commit()
    trades, excluded = snapshot(path, "demo", NOW)
    text = report(trades, excluded, START, NOW, "demo")
    assert "Cash attribution unavailable" in text and "Trading cash change" not in text


@pytest.mark.parametrize("side,px,bid,ask,missing", [
    ("bid", .60, 0., .04, "bid"), ("ask", .40, .96, 1., "ask"),
])
def test_one_sided_quote_is_separate_from_marks_and_accounting(ledger, side, px, bid, ask, missing):
    path, db = ledger
    fill(db, 1, side, px, 1.25)
    at = START + timedelta(minutes=31)
    db.execute("""INSERT INTO maker_loss_bounds
        (trading_env,fill_id,market_ticker,minutes,started,observed,bid,ask)
        VALUES ('demo','fid1','TEMP',30,?,?,?,?)""",
               (at.isoformat(), (at + timedelta(seconds=1)).isoformat(), bid, ask))
    db.commit()
    trades, excluded = snapshot(path, "demo", NOW)
    text = report(trades, excluded, START, NOW, "demo")
    assert not excluded and f"| {missing} | 30m | 1.25 | -0.70 |" in text
    assert movement(trades[0].entries, "mark30") is None
    assert trades[0].realized == 0 and "fid1" not in text
    assert not snapshot(path, "demo", at)[0][0].entries[0].one_sided


@pytest.mark.parametrize("change", [
    "trading_env='production'", "market_ticker='OTHER'", "fill_id='bad'", "minutes=5",
    "started='bad'", "observed='2026-12-01T00:30:59Z'", "bid=.01", "ask=.61",
])
def test_invalid_quote_does_not_change_valid_trade(ledger, change):
    path, db = ledger
    fill(db, 1, "bid", .6, 1, mark=.02)
    db.execute("""INSERT INTO maker_loss_bounds
        (trading_env,fill_id,market_ticker,minutes,started,observed,bid,ask)
        VALUES ('demo','fid1','TEMP',30,'2026-12-01T00:31:00Z','2026-12-01T00:31:01Z',0,.01)""")
    db.execute("UPDATE maker_loss_bounds SET " + change)
    db.commit()
    (trade,), excluded = snapshot(path, "demo", NOW)
    assert not excluded and not trade.entries[0].one_sided
    assert movement(trade.entries, "mark30") == D(".02")
