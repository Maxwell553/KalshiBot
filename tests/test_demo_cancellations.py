"""A receipt can prove an observation. It cannot grant trading permission."""

from datetime import datetime, timezone, timedelta
import logging
import sqlite3
import time
from unittest.mock import MagicMock

import pytest

from kalshi_weather import cli, demo_cancellations as journal, order_transitions
from kalshi_weather.account_audit import AccountEvidence, compare
from kalshi_weather.order_receipts import UncertainOrder
from kalshi_weather.pilot100.demo import PilotTrader
from kalshi_weather.safety import SafetyViolationError
from kalshi_weather.storage import WeatherStorage
from test_cancel_integrity import cancellation
from test_pilot100_demo import pilot, settings
from test_pilot_order_history import lost_ack

AT = datetime(2026, 12, 13, 18, 2, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path):
    with WeatherStorage(tmp_path / "demo.sqlite") as st:
        yield st.conn


def test_utc_logger_preserves_host_format_and_uses_utc(monkeypatch):
    config = {}
    host_converter = logging.Formatter.converter
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: config.update(kw))
    cli._configure_logging(False)
    (handler,) = config["handlers"]
    assert handler.formatter.converter is time.gmtime
    record = logging.LogRecord("demo", logging.INFO, "demo", 1, "status", (), None)
    record.created = AT.timestamp()
    assert handler.format(record).startswith("2026-12-13T18:02:00Z INFO")
    assert logging.Formatter.converter is host_converter


def test_foreign_cancellation_cannot_disappear_from_both_pages(tmp_path):
    path = tmp_path / "review.sqlite"
    row = cancellation(user_id="private-demo-user")
    with WeatherStorage(path) as st:
        assert journal.observe(st.conn, [row], now=AT) == 1
        assert journal.observe(st.conn, [row], now=AT + timedelta(hours=1)) == 0
        assert not st.conn.in_transaction
        first, body = st.conn.execute("SELECT first_seen,body FROM demo_cancel_receipts").fetchone()
        assert first == AT.isoformat() and "private-demo-user" not in body
        for table in ("demo_orders", "order_intents", "demo_fills"):
            assert not st.conn.execute("SELECT * FROM " + table).fetchone()
    with WeatherStorage(path, read_only=True) as st:
        account = AccountEvidence([row], [], [], [], [])
        report, _ = compare(st.conn, "demo", account)
        assert report["matched"] and report["warnings"] == {"missing_local_order_empty_cancel": 1}
        gone = AccountEvidence([], [], [], [], [])
        report, _ = compare(st.conn, "demo", gone)
        assert not report["matched"] and report["errors"] == {"changed_demo_cancel_history": 1}
        assert compare(st.conn, "production", gone)[0]["matched"]
        assert st.conn.total_changes == 0


def test_archive_required_after_restart_for_nonlocal_order(db):
    client = MagicMock()
    rows = [cancellation()]
    client.list_orders.return_value = rows

    def scan():
        return order_transitions.check_account(client, db, "demo", [], [], [], [])

    assert scan() == rows
    client._paginate_cursor.assert_not_called()
    client.list_orders.return_value = []
    client._paginate_cursor.return_value = rows
    assert scan() == rows
    client._paginate_cursor.assert_called_once_with(
        "/historical/orders", result_key="orders", base_params={"limit": 200}
    )
    client._paginate_cursor.return_value = []
    with pytest.raises(UncertainOrder):
        scan()
    assert journal.expected(db) == {"o1"}


@pytest.mark.parametrize(
    "change",
    [
        {"ticker": "different"},
        {"client_order_id": "different"},
        {"user_id": "changed"},
        {"yes_price_dollars": ".25"},
        {"initial_count_fp": "2"},
        {"remaining_count_fp": "1"},
        {"fill_count_fp": "1"},
        {"remaining_count": 1},
        {"last_update_time": "2026-12-13T18:01:00.000001Z"},
        {"created_time": "2026-12-13T18:00:00.000001Z"},
        {"status": "resting"},
        {"maker_fees_dollars": ".01"},
        {"taker_fill_cost_dollars": ".01"},
        {"maker_fees": 1},
        {"subaccount_number": False},
        {"exchange_index": 1},
        {"cancel_order_on_pause": False},
        {"expiration_time": "2026-12-13T19:00:00Z"},
        {"post_only": False},
        {"no_price_dollars": ".21"},
        {"action": "buy", "side": "yes"},
    ],
)
def test_changed_term_never_overwrites_first_observation(db, change):
    row = cancellation()
    journal.observe(db, [row], now=AT)
    with pytest.raises(UncertainOrder):
        journal.observe(db, [row | change], now=AT)
    assert journal.observe(db, [row], now=AT) == 0


def test_nonzero_subaccount_fails_before_journal_compare(db):
    journal.observe(db, [cancellation()], now=AT)
    with pytest.raises(ValueError, match="Unexpected subaccount"):
        journal.observe(db, [cancellation(subaccount_number=1)], now=AT)
    assert journal.observe(db, [cancellation()], now=AT) == 0


def test_equivalent_formats_across_tiers(db):
    journal.observe(db, [cancellation()], now=AT)
    assert (
        journal.observe(
            db,
            [
                cancellation(
                    initial_count_fp="1.00",
                    yes_price_dollars="0.2000",
                    created_time="2026-12-13T13:00:00-05:00",
                )
            ],
            now=AT,
        )
        == 0
    )


@pytest.mark.parametrize(
    "change",
    [
        {"last_update_time": "2026-12-13T19:01:00Z"},
        {"created_time": "2026-12-13T17:00:00"},
        {"maker_fill_cost_dollars": "1"},
        {"client_order_id": "c1"},
        {"user_id": "other"},
    ],
)
def test_invalid_batch_is_atomic(db, change):
    second = cancellation(order_id="o2", client_order_id="c2") | change
    with pytest.raises((UncertainOrder, ValueError)):
        journal.observe(db, [cancellation(), second], now=AT)
    assert not journal.expected(db)


def test_rollback_belongs_to_the_caller(db):
    db.execute("BEGIN")
    journal.observe(db, [cancellation()], now=AT)
    assert db.in_transaction and journal.expected(db) == {"o1"}
    db.rollback()
    assert not journal.expected(db)


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM demo_cancel_receipts",
        "UPDATE demo_cancel_receipts SET digest='x'",
        "INSERT OR REPLACE INTO demo_cancel_receipts VALUES('o1','a','b','c')",
    ],
)
def test_rewrite_blocked(db, query):
    journal.observe(db, [cancellation()], now=AT)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(query)
    assert journal.observe(db, [cancellation()], now=AT) == 0


def test_pilot_cancel_time_revision_cannot_clear_restart(pilot, monkeypatch):
    trader, ex = pilot
    lost_ack(trader, monkeypatch)
    row = ex.orders["shadow-1"]
    row["last_update_time"] = datetime.now(timezone.utc).isoformat()
    trader._reconcile_account()
    assert journal.expected(trader.storage.conn) == {"shadow-1"}
    row["last_update_time"] = datetime.now(timezone.utc).isoformat()
    with PilotTrader(trader.settings) as restarted:
        ex.attach(restarted)
        with pytest.raises(SafetyViolationError):
            restarted._reconcile_account()
        assert not restarted._ready
