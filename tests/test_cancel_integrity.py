"""A canceled status alone does not establish a zero-cost order."""
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr

from kalshi_weather import demo_trader
from kalshi_weather.account_audit import AccountEvidence, compare
from kalshi_weather.config import BotSettings, SafetyLimits
from kalshi_weather.storage import WeatherStorage


def cancellation(**changes):
    row = dict(order_id="o1", client_order_id="c1", ticker="KXHIGHNY-X", book_side="ask",
               status="canceled", yes_price_dollars=".2", initial_count_fp="1", fill_count_fp="0",
               remaining_count_fp="0", maker_fees_dollars="0", taker_fees_dollars="0",
               maker_fill_cost_dollars="0", taker_fill_cost_dollars="0",
               created_time="2026-12-13T18:00:00Z", last_update_time="2026-12-13T18:01:00Z")
    return row | changes


def local(st, **changes):
    row = dict(order_id="o1", client_order_id="c1", market_ticker="KXHIGHNY-X",
               side="ask", status="canceled", price=.2, count=1, created_at="2026-12-13T18:00:00Z")
    st.upsert_demo_order(row | changes)


@pytest.mark.parametrize("changes", [
    {"maker_fees_dollars": ".01"}, {"taker_fees_dollars": ".01"},
    {"maker_fill_cost_dollars": ".01"}, {"taker_fill_cost_dollars": ".01"},
    {"fill_count": 1}, {"remaining_count": 1}, {"initial_count_fp": "0"},
    {"book_side": "unknown"}, {"yes_price_dollars": "1"}, {"client_order_id": ""},
    {"last_update_time": "2026-12-13T17:59:00Z"},
])
def test_suspect_exchange_only_order_is_a_discrepancy(tmp_path, changes):
    with WeatherStorage(tmp_path/"demo.db") as st:
        api = AccountEvidence([cancellation(**changes)], [], [], [], [])
        result, _ = compare(st.conn, "demo", api)
        assert not result["matched"] and result["errors"] == {"missing_local_order": 1}
        assert not result["warnings"]


@pytest.mark.parametrize("changes", [
    {"fee_dollars": .01}, {"avg_fill_price": .2}, {"count": 0}, {"price": 1},
    {"side": "unknown"}, {"client_order_id": ""},
])
def test_suspect_local_only_order_is_a_discrepancy(tmp_path, changes):
    with WeatherStorage(tmp_path/"demo.db") as st:
        local(st, **changes)
        result, _ = compare(st.conn, "demo", AccountEvidence([], [], [], [], []))
        assert not result["matched"] and result["errors"] == {"missing_exchange_order": 1}
        assert not result["warnings"]


def test_even_matched_cancellation_cannot_report_cost_without_fills(tmp_path):
    with WeatherStorage(tmp_path/"demo.db") as st:
        local(st)
        api = AccountEvidence([cancellation(taker_fill_cost_dollars=".01")], [], [], [], [])
        result, _ = compare(st.conn, "demo", api)
        assert not result["matched"] and result["errors"]["empty_cancel_cost"]


def test_same_client_id_cannot_hide_changed_order_id(tmp_path):
    with WeatherStorage(tmp_path/"demo.db") as st:
        local(st)
        api = AccountEvidence([cancellation(order_id="o2")], [], [], [], [])
        result, _ = compare(st.conn, "demo", api)
        assert not result["matched"] and not result["warnings"]


def test_missing_empty_cancellation_blocks_engineering_and_checks_archive(tmp_path, monkeypatch):
    key = tmp_path/"dummy"
    key.write_text("test")
    cfg = BotSettings(_env_file=None, db_path=tmp_path/"demo.db", api_key_id=SecretStr("test"),
                      private_key_path=key, safety=SafetyLimits(_env_file=None, trading_env="demo",
                          kill_switch=False, kill_switch_file=tmp_path/"off"))
    with WeatherStorage(cfg.db_path) as st:
        local(st)
    client = MagicMock()
    client.__enter__.return_value = client
    client.is_trading_active.return_value = True
    client.get_balance.return_value = MagicMock(balance_dollars=100, portfolio_value_dollars=0)
    client._paginate_cursor.return_value = []
    monkeypatch.setattr(demo_trader, "KalshiDemoClient", lambda **kw: client)
    monkeypatch.setattr(AccountEvidence, "fetch", lambda c: AccountEvidence([], [], [], [], []))
    result = demo_trader.run_production_readiness_audit(cfg)
    checks = {r["check"]: r["status"] for r in result["checks"]}
    assert checks["empty_cancel_history"] == "FAIL"
    assert not result["production_ready_engineering"] and not result["live_authorized"]
    assert result["reconciliation"]["warnings"] == {"missing_exchange_order_empty_cancel": 1}
    client._paginate_cursor.side_effect = lambda path, **kw: [cancellation()] if path.endswith("/orders") else []
    result = demo_trader.run_production_readiness_audit(cfg)
    assert result["reconciliation"]["matched"] and not result["reconciliation"]["warnings"]
    assert client._paginate_cursor.call_count == 8


def test_arbitrarily_changing_archive_cannot_clear_history():
    from kalshi_weather.account_review import ReviewError, stable_history
    client = MagicMock()
    client.list_orders.return_value = []
    client.get_settlements.return_value = []
    client.get_fills.return_value = []
    client.get_positions.return_value = []
    client._paginate_cursor.side_effect = [[cancellation()], [], [], []]
    with pytest.raises(ReviewError, match="changed"):
        stable_history(client)


def test_lost_receipt_can_be_detected_without_synthesizing_an_order(tmp_path):
    import json
    from research.cancellation_history import capture, digest, previous_summary, ReviewError
    from kalshi_weather.config import DEFAULT_DEMO_TRADING_BASE_URL
    client = MagicMock()
    client.base_url = DEFAULT_DEMO_TRADING_BASE_URL
    client._request_json.return_value = {"orders_updated_ts":"2026-12-03T00:00:00Z"}
    client._paginate_cursor.return_value = []
    path = tmp_path/"demo.db"
    with WeatherStorage(path) as st:
        local(st)
    receipt = cancellation(user_id="private-owner")
    other = cancellation(user_id="private-owner", order_id="remote-id", client_order_id="remote-client",
                         created_time="2026-12-16T14:00:00Z", last_update_time="2026-12-16T14:01:00Z")
    api = AccountEvidence([receipt, other], [], [], [], [], venue=client.base_url)
    with WeatherStorage(path, read_only=True) as st:
        first = capture(st, api, client)
        first["history"] = dict(environment="demo", observed_at="2026-12-17T02:14:00Z")
        saved = tmp_path/(digest(first)+".json")
        saved.write_text(json.dumps(first))
        for secret in ("private-owner", "remote-client", "remote-id"):
            assert secret not in saved.read_text()
        api.orders[:] = [other]
        later = capture(st, api, client)
        later["history"] = dict(environment="demo", observed_at="2026-12-17T02:20:00Z")
        assert later["dated_read"]["recovered_ids"] == 0
        assert later["local_only_by_day"] == {"2026-12-13":1}
        comparison = previous_summary(tmp_path, later)
        assert comparison["previously_observed"] == 2 and comparison["now_absent"] == 1
        assert comparison["local_only_with_prior_terms"] == 1
        assert later["reconciliation"]["warnings"] == {
            "missing_exchange_order_empty_cancel":1, "missing_local_order_empty_cancel":1}
        assert not later["live_authorized"] and st.conn.total_changes == 0
        other["yes_price_dollars"] = ".24"
        changed = capture(st, api, client) | {"history": later["history"]}
        comp = previous_summary(tmp_path, changed)
        assert comp["changed_terms"] == comp["changed_receipts"] == 1
        assert previous_summary(tmp_path, first)["previously_observed"] == 0
        assert previous_summary(tmp_path, later | {"scope":"other"})["previously_observed"] == 0
        client._paginate_cursor.return_value = [receipt]
        with pytest.raises(ReviewError, match="Dated orders"):
            capture(st, api, client)
        saved.write_text(json.dumps(first | {"live_authorized":True}))
        with pytest.raises(ReviewError, match="Invalid historical"):
            previous_summary(tmp_path, later)


def test_offset_classification_never_uses_later_executions():
    from research.cancellation_history import inventory_context
    order = cancellation()
    earlier = dict(created_time="2026-12-13T17:59:00Z", ticker=order["ticker"], count_fp="1",
                   book_side="bid")
    later = dict(earlier, created_time="2026-12-13T18:01:00Z", book_side="ask")
    api = AccountEvidence([order], [earlier, later], [], [], [])
    assert inventory_context(order, api) == "exact_offset"
    later["created_time"] = order["created_time"]
    assert inventory_context(order, api) == "ambiguous_time"
