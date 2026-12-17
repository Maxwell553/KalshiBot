import sqlite3
from unittest.mock import MagicMock

import httpx
import pytest

from kalshi_weather.cancel_recovery import details, history, persist, plan, run
from kalshi_weather.config import BotSettings


@pytest.fixture
def ledger():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE demo_orders(order_id,client_order_id,market_ticker,side,count,price,
            fill_count,remaining_count,status,post_only,created_at,trading_env,fee_dollars);
        INSERT INTO demo_orders VALUES('a','ca','TEMP','ask',1,.18,0,0,'canceled',1,'t','demo',0);
        CREATE TABLE trade_decisions(order_id,market_ticker,side,limit_price,contracts,is_maker,
            action,decision_ts,dry_run);
        INSERT INTO trade_decisions VALUES('a','TEMP','ask',.18,1,1,'PLACE_MAKER','t',0);
        CREATE TABLE demo_fills(fill_id,order_id,trading_env);
        CREATE TABLE order_intents(order_id,client_order_id);
    """)
    orders = {'b': dict(user_id='private', ticker='OTHER', order_id='b', client_order_id='cb',
        status='canceled', subaccount_number=0, book_side='bid', yes_price_dollars='.29',
        initial_count_fp='2', created_time='2026-01-01T00:00:00Z', last_update_time='2026-01-01T00:00:01Z',
        maker_fees_dollars='0', taker_fees_dollars='0', maker_fill_cost_dollars='0',
        taker_fill_cost_dollars='0', remaining_count_fp='0', fill_count_fp='0')}
    yield db, orders
    db.close()


def test_additive_repair_preserves_unknown_flags_and_repeats(ledger):
    db, orders = ledger
    records = plan(db, orders, {}, orders.get)
    assert "private" not in str(records)
    db.execute("BEGIN IMMEDIATE")
    assert persist(db, records) == 2
    db.commit()
    db.execute("BEGIN IMMEDIATE")
    assert persist(db, records) == 0
    assert [tuple(r) for r in db.execute(
        'SELECT order_id,post_only,source FROM demo_reconciled_history ORDER BY order_id')] == [
            ('a', 1, 'awaiting_exchange'), ('b', None, 'exchange_unattributed')]
    assert db.execute('SELECT count(*) FROM demo_orders').fetchone()[0] == 1
    for sql in ("UPDATE demo_cancel_recovery SET evidence='{}'", "DELETE FROM demo_cancel_recovery",
                "INSERT OR REPLACE INTO demo_cancel_recovery SELECT * FROM demo_cancel_recovery"):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(sql)
    with pytest.raises(ValueError, match="Evidence changed"):
        persist(db, {})


@pytest.mark.parametrize("change", [dict(fill_count_fp=".1"), dict(maker_fees_dollars=".01"),
    dict(taker_fill_cost_dollars=".02"), dict(subaccount_number=1), dict(client_order_id="ca"),
    dict(status="resting"), dict(remaining_count_fp="1"), dict(fill_count=1)])
def test_disputed_receipts_never_imported(ledger, change):
    db, orders = ledger
    orders["b"].update(change)
    with pytest.raises(ValueError):
        plan(db, orders, {}, orders.get)


@pytest.mark.parametrize("sql", ["INSERT INTO order_intents VALUES ('a','ca')",
    "UPDATE demo_orders SET fee_dollars=.01", "DELETE FROM trade_decisions",
    "UPDATE trade_decisions SET dry_run=1", "INSERT INTO demo_fills VALUES ('f','a','demo')"])
def test_local_proof_required(ledger, sql):
    db, orders = ledger
    db.execute(sql)
    with pytest.raises(ValueError):
        plan(db, orders, {}, orders.get)


def test_detail_and_list_agreement_required(ledger):
    db, orders = ledger
    for lookup in (lambda oid: None, lambda oid: orders["b"]):
        with pytest.raises(ValueError):
            plan(db, orders, {}, lookup)
    client = MagicMock()
    oid = "00000000-0000-0000-0000-000000000001"
    client._request_json.side_effect = httpx.HTTPStatusError(
        "unauthorized", request=httpx.Request("GET", "https://example.org"), response=httpx.Response(401))
    with pytest.raises(httpx.HTTPStatusError):
        details(client, oid)
    with pytest.raises(ValueError):
        details(client, "../fills")


def test_archive_conflict_and_production_refusal():
    client = MagicMock()
    client._request_json.side_effect = [
        {"cursor":"", "orders":[{"order_id":"a"}]},
        {"cursor":"", "orders":[{"order_id":"a", "status":"executed"}]}]
    with pytest.raises(ValueError, match="Conflicting"):
        history(client)
    assert [c.args for c in client._request_json.call_args_list] == [
        ("GET","/portfolio/orders"), ("GET","/historical/orders")]
    settings = BotSettings(_env_file=None)
    settings.safety.trading_env = "production"
    with pytest.raises(ValueError, match="demo only"):
        run(settings)
