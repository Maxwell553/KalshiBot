"""Production-only reconciliation of old, previously proven empty cancellations."""
from unittest.mock import Mock

import pytest

from kalshi_weather import cash_observations as cash, order_transitions as transitions
from kalshi_weather.order_receipts import UncertainOrder
from kalshi_weather.storage import WeatherStorage


@pytest.fixture
def account(tmp_path):
    client = Mock()
    row = dict(order_id="o", client_order_id="c", ticker="TEST", book_side="ask",
               initial_count_fp="10", remaining_count_fp="0", fill_count_fp="0", status="canceled",
               yes_price_dollars=".20", maker_fees_dollars="0", taker_fees_dollars="0",
               maker_fill_cost_dollars="0", taker_fill_cost_dollars="0",
               created_time="2026-01-01T00:00:00Z", last_update_time="2026-01-01T00:01:00Z")
    with WeatherStorage(tmp_path / "test.sqlite") as store:
        db = store.conn
        store.upsert_demo_order(dict(order_id="o", client_order_id="c", market_ticker="TEST",
            side="ask", price=.20, count=10, status="canceled", post_only=True,
            fill_count=0, remaining_count=0, created_at=row["created_time"]), trading_env="production")
        db.execute("""INSERT INTO order_intents(client_order_id,trading_env,market_ticker,side,
                   price,count,post_only,intent_key,state,order_id,created_at,updated_at)
                   VALUES('c','production','TEST','ask',.20,10,1,'test','SUBMITTED','o',?,?)""",
                   (row["created_time"], row["created_time"]))
        client.list_orders.return_value = [row]
        client._paginate_cursor.return_value = []
        confirmed = transitions.check_account(client, db, "production", [], [], [], [])
        assert cash.observe(db, "production", confirmed, []) == 1
        client.list_orders.return_value = []
        yield client, db, row


def test_retained_terms_verify_only_and_are_never_returned_as_current_receipts(account):
    client, db, _ = account
    before = db.total_changes
    assert transitions.check_account(client, db, "production", [], [], [], []) == []
    client._paginate_cursor.assert_called_once_with(
        "/historical/orders", result_key="orders", base_params={"limit": 200})
    assert db.total_changes == before


@pytest.mark.parametrize("fault", [
    "missing", "digest", "other_env", "still_local", "working", "new_fill", "local_fee",
    "average_price", "count", "remaining", "intent", "wrong_client", "reused_client",
    "archive_conflict", "fee", "cost", "time", "partial", "changed_price", "future",
])
def test_never_bridge_missing_or_inconsistent_evidence(account, fault):
    client, db, row = account
    working, fills = [], []
    mutations = dict(missing="DELETE FROM account_cash_observations",
                     digest="UPDATE account_cash_observations SET digest='changed'",
                     other_env="UPDATE account_cash_observations SET trading_env='demo'",
                     still_local="UPDATE demo_orders SET status='resting'",
                     local_fee="UPDATE demo_orders SET fee_dollars=.01",
                     average_price="UPDATE demo_orders SET avg_fill_price=.2",
                     count="UPDATE demo_orders SET fill_count=1",
                     remaining="UPDATE demo_orders SET remaining_count=1",
                     intent="UPDATE order_intents SET price=.21",
                     wrong_client="UPDATE demo_orders SET client_order_id='other'")
    if fault in mutations:
        db.execute(mutations[fault])
    elif fault == "working":
        working.append(dict(row, status="resting", remaining_count_fp="10"))
    elif fault == "new_fill":
        fills.append(dict(order_id="o"))
    elif fault == "archive_conflict":
        client._paginate_cursor.return_value = [dict(row, yes_price_dollars=".30")]
    elif fault == "reused_client":
        client.list_orders.return_value = [dict(row, order_id="other")]
    else:
        changes = dict(fee=dict(taker_fees_dollars=".01"), cost=dict(maker_fill_cost_dollars=".01"),
                       time=dict(last_update_time="2025-12-31T23:59:59Z"),
                       future=dict(last_update_time="2099-12-31T23:59:59Z"),
                       partial=dict(fill_count_fp="1"), changed_price=dict(yes_price_dollars=".23"))
        cash.observe(db, "production", [dict(row, **changes[fault])], [])
    before = db.total_changes
    with pytest.raises((UncertainOrder, ValueError)):
        transitions.check_account(client, db, "production", working, fills, [], [])
    assert db.total_changes == before


def test_archive_failure_is_not_an_absent_record(account):
    client, db, _ = account
    client._paginate_cursor.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        transitions.check_account(client, db, "production", [], [], [], [])
