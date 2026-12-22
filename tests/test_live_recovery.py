"""Fault injection for the production scheduler. No credentials or remote I/O."""
import asyncio
from email.utils import formatdate
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import execution_health, fill_wakeup, live_trader
from kalshi_weather.execution_health import ExecutionHealth, read_execution
from kalshi_weather.fill_wakeup import FillWakeup
from kalshi_weather.live_trader import LiveTrader
from kalshi_weather.safety import SafetyViolationError
from test_dispatch_boundary import bot, send
from test_live_chart import _seed_sample_db, LiveChartServer
from test_order_transition import account, partial, order


def status(**changes):
    flags = dict(exchange_active=True, trading_active=True)
    body = dict(**flags, exchange_index_statuses=[dict(**flags, exchange_index=0)])
    body.update(changes)
    return httpx.Response(200, json=body, headers={"date": formatdate(1000, usegmt=True)})


@pytest.mark.parametrize("fault", ["recovered", "stale", "paused", "stop", "outage", "routes"])
def test_cold_connection_requires_new_session_and_fresh_probe(bot, fault):
    c = bot.demo_client
    del c.is_trading_active
    old = c.trading_session
    bot._full_strategy = True
    fresh = status()
    if fault == "stale":
        fresh.headers["Age"] = "1"
    if fault == "routes":
        fresh = status(exchange_index_statuses=[])
    if fault == "stop":
        bot._stop_requested = True
    warm = status(exchange_active=fault != "paused")
    c._client.get.side_effect = [
        httpx.ConnectTimeout("cold"), warm, httpx.ReadTimeout("late") if fault == "outage" else fresh]
    c.get_balance = c.get_positions = c.list_orders = c.get_fills = c.get_settlements = Mock(return_value=[])
    session, *_ = bot._read_account_snapshot()
    assert c.trading_session is not old
    assert session is (c.trading_session if fault == "recovered" else None)
    expected = [2.] if fault == "stop" else [2., 8.] if fault == "paused" else [2., 8., 2.]
    assert [call.kwargs["timeout"] for call in c._client.get.call_args_list] == expected
    c._client.request.assert_not_called()


def test_rate_limit_and_explicit_pause_do_not_warm_or_spin(bot):
    c = bot.demo_client
    del c.is_trading_active
    c._client.get.side_effect = [status(trading_active=False),
                                 httpx.Response(429, headers={"Retry-After": "100"})]
    for _ in range(3):
        assert not c.is_trading_active(require_fresh=True)
        assert not c.recover_connection()
    assert c._client.get.call_count == 2


@pytest.mark.parametrize("reduce", [False, True])
def test_private_fill_during_signing_blocks_post_including_exit(bot, reduce):
    w = FillWakeup()
    c = bot.demo_client
    c.fill_pending = lambda: w.pending
    c._auth_headers.side_effect = lambda *_: w.notify(dict(order_id="o", fill_id="f"))
    with pytest.raises(SafetyViolationError, match="private fills"):
        c._request_json("POST", "/portfolio/events/orders", json_body={"ticker": "TEST"},
                        write_ctx=SimpleNamespace(is_reduce_only=reduce))
    c._client.request.assert_not_called()


def test_failed_status_at_dispatch_never_retries_or_writes(bot):
    c = bot.demo_client
    del c.is_trading_active
    c._client.get.side_effect = httpx.ConnectTimeout("cold")
    with pytest.raises(SafetyViolationError, match="Exchange status"):
        c._request_json("POST", "/portfolio/events/orders", json_body={"ticker": "TEST"},
                        write_ctx=SimpleNamespace(is_reduce_only=False))
    assert c._client.get.call_count == 1
    c._client.request.assert_not_called()


def subscribe(w):
    w.event(dict(type="subscribed", msg=dict(channel="fill", sid=7)))


def test_event_racing_snapshot_disconnect_replay_and_wrong_order():
    w = FillWakeup()
    token = w.begin()
    subscribe(w)
    w.confirm(token, [])
    assert w.pending
    w.confirm(w.begin(), [])
    assert not w.pending
    token = w.begin()
    event = dict(type="fill", sid=7, msg=dict(order_id="O", trade_id="T"))
    w.event(event)
    w.event(event)
    w.confirm(token, [dict(order_id="wrong", fill_id="T")])
    assert w.pending
    w.disconnected()
    assert not w.online.is_set()
    w.confirm(token, [dict(order_id="O", fill_id="T")])
    assert w.pending
    subscribe(w)
    w.confirm(w.begin(), [dict(order_id="O", fill_id="T")])
    w.event(event)
    assert not w.pending


@pytest.mark.parametrize("data", [
    dict(type="fill", sid=True, msg={}), dict(type="fill", sid=9, msg={}),
    dict(type="fill", sid=7, msg={}), dict(type="error"), dict(type="unsubscribed"),
    dict(type="subscribed", msg=dict(channel="fill", sid=7))])
def test_invalid_stream_event_requires_reconnect(data):
    w = FillWakeup()
    subscribe(w)
    with pytest.raises(ConnectionError):
        w.event(data)


def test_real_listener_coroutine_and_clean_shutdown(monkeypatch):
    w = FillWakeup()
    class FakeSocket:
        def __init__(self, **kwargs):
            self.event = kwargs["on_raw_event"]

        async def stream_once(self, market_tickers, channels):
            assert market_tickers == [] and channels == ["fill"]
            subscribe(w)
            self.event(dict(type="fill", sid=7, msg=dict(order_id="O", fill_id="F")))
            await asyncio.sleep(60)

    monkeypatch.setattr(fill_wakeup, "KalshiWebSocketClient", FakeSocket)
    w.start(Mock())
    try:
        assert w.online.wait(timeout=2)
        assert w.pending
    finally:
        w.close()
    assert not w._thread.is_alive() and not w.online.is_set()


class Clock:
    now = 1000.
    def monotonic(self):
        return self.now

    time = monotonic

    def sleep(self, seconds):
        self.now += seconds


@pytest.mark.parametrize("source", ["stream", "poll", "lag"])
def test_idle_sync_uses_complete_account_without_order_or_extra_scan(account, monkeypatch, source):
    trader, row, *_ = account
    trader._fill_wakeup = w = FillWakeup()
    clock = Clock()
    monkeypatch.setattr(live_trader, "time", clock)
    partial(trader, row)
    client = trader.demo_client
    if source != "poll":
        w.notify(dict(order_id="o", trade_id="f"))
    if source == "lag":
        client.get_positions.side_effect = [[], client.get_positions.return_value]
    h = ExecutionHealth(trader.settings.db_path)
    LiveTrader._wait_for_scan(trader, 35 if source == "poll" else 8, h)
    assert order(trader) == ("canceled", .25, 0)
    assert not w.pending and trader._account_session is None
    assert client.get_balance.call_count == (2 if source == "lag" else 1)
    assert client.get_fills.call_count == (1 if source == "stream" else 2)
    assert trader.storage.conn.execute("SELECT count(*) FROM demo_fills").fetchone()[0] == 1
    client.create_order.assert_not_called()
    client.cancel_order.assert_not_called()


def test_backoff_resets_and_distinguishes_empty_scans_from_missed_cycles(tmp_path):
    h = ExecutionHealth(tmp_path/"db")
    for i, expected in enumerate([15, 30, 60, 120, 120], 1):
        h.finish(0, "exchange")
        assert h.delay(180, 60, True) == expected
        assert h.state["misses"] == i
    h.finish(676, None)
    assert h.delay(180, 13, False) == 167 and h.state["misses"] == 0
    h.finish(0, "account")
    assert h.delay(180, 20, True) == 15 and h.state["markets"] == 676
    assert h.delay(180, 20, False) == 160


def test_dashboard_separates_ledger_from_trader_and_detects_stalls(tmp_path, monkeypatch):
    db = tmp_path/"chart.sqlite"
    _seed_sample_db(db)
    assert read_execution(db)["phase"] == "unknown"
    clock = Clock()
    monkeypatch.setattr(execution_health, "time", clock)
    h = ExecutionHealth(db)
    h.finish(676, None)
    h.publish("waiting", reconciled=True)
    server = LiveChartServer(db, trading_env="production", port=0)
    server.start_in_background()
    try:
        assert server._build_payload()["summary"]["execution"]["markets"] == 676
        h.finish(0, "exchange")
        h.publish("waiting")
        state = server._build_payload()["summary"]["execution"]
        assert state["misses"] == 1 and state["reason"] == "exchange"
        assert "pid" not in state
        clock.sleep(21)
        assert read_execution(db)["phase"] == "stale"
        h.publish("scanning")
        clock.sleep(50)
        assert read_execution(db)["phase"] == "scanning"
        clock.sleep(41)
        assert read_execution(db)["phase"] == "stale"
        h.path.write_text("{")
        assert read_execution(db)["phase"] == "unknown"
    finally:
        server.close()


def test_fill_in_same_snapshot_requires_subsequent_balance_read():
    w = FillWakeup()
    token = w.begin()
    row = dict(order_id="O", fill_id="T")
    w.notify(row)
    w.confirm(token, [row])
    assert w.pending
    w.confirm(w.begin(), [row])
    assert not w.pending


def test_shared_fill_rate_limit_defers_fallback_and_chart(bot, tmp_path):
    from kalshi_weather.read_budget import ReadBudget, YieldRead
    c = bot.demo_client
    c.budget = ReadBudget(tmp_path/"test.sqlite", role="trader")
    c._client.request.side_effect = [httpx.Response(
        429, headers={"Retry-After": "50"}, request=httpx.Request("GET", c.base_url))]
    with pytest.raises(httpx.HTTPStatusError):
        c.get_fills(paginate=False)
    with pytest.raises(TimeoutError):
        c.get_fills()
    c.budget.role = "chart"
    with pytest.raises(YieldRead):
        c.get_fills()
    assert c._client.request.call_count == 1


def test_real_loop_restarts_only_missed_scans_and_exits_cleanly(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(live_trader, "time", clock)
    monkeypatch.setattr(live_trader.signal, "signal", Mock())
    monkeypatch.setattr(FillWakeup, "start", lambda *_: None)
    t = object.__new__(LiveTrader)
    t._full_strategy = True
    t._stop_requested = t.dry_run = t._incomplete_markets = False
    t._assert_execution_environment = t._send_alert = Mock()
    t.demo_client = Mock()
    t.demo_client.get_fills.return_value = []
    t.settings = SimpleNamespace(db_path=tmp_path/"bot.sqlite", safety=SimpleNamespace(
        max_open_exposure_dollars=1, max_daily_loss_dollars=1))
    starts = []
    cases = iter([(False, False, True, 0, 0), (True, True, True, 0, 0),
                  (True, False, False, 676, 0), (True, True, False, 0, 0),
                  (True, False, True, 676, 1), (True, False, False, 676, 0)])

    def cycle():
        starts.append(clock.now)
        ok, unavailable, transport, count, sent = next(cases)
        t._last_reconciliation_ok = ok
        t._exchange_unavailable = unavailable
        t._transport_failure = transport
        t._incomplete_markets = bool(sent)
        clock.sleep(20)
        return live_trader.DemoCycleSummary(False, 0, 0, markets_evaluated=count, orders_submitted=sent)

    t.run_cycle = cycle
    t.run_loop(interval_minutes=3, max_cycles=6)
    assert starts == [1000, 1035, 1085, 1265, 1445, 1625]
    assert read_execution(t.settings.db_path)["phase"] == "stopped"
    t.demo_client.create_order.assert_not_called()
    t.demo_client.cancel_order.assert_not_called()


def test_stop_before_wait_performs_no_poll(account):
    trader, *_ = account
    trader._fill_wakeup = FillWakeup()
    trader._fill_wakeup.notify(dict(order_id="O", fill_id="F"))
    trader._stop_requested = True
    LiveTrader._wait_for_scan(trader, 30, ExecutionHealth(trader.settings.db_path))
    trader.demo_client.get_fills.assert_not_called()


def test_no_intent_created_for_known_fill(bot):
    bot._fill_wakeup = FillWakeup()
    bot._fill_wakeup.notify(dict(order_id="O", fill_id="T"))
    with pytest.raises(SafetyViolationError, match="private fills"):
        send(bot)
    assert not bot.storage.conn.execute("SELECT 1 FROM order_intents").fetchall()


@pytest.mark.parametrize("code", [502, 504])
def test_gateway_failure_can_warm_only_before_a_new_read(bot, code):
    c = bot.demo_client
    del c.is_trading_active
    c._client.get.side_effect = [httpx.Response(code), status(), status()]
    old = c.trading_session
    assert not c.is_trading_active(require_fresh=True)
    assert c.recover_connection()
    assert old is not c.trading_session
    c._client.request.assert_not_called()


@pytest.mark.parametrize("case", [
    "caught_up", "lagging_history", "another_fill", "persistent", "missing_position",
    "unrelated", "multiple", "gap_only", "stop", "stop_during_wait", "disabled", "fees",
])
def test_racing_working_and_historical_reads(account, monkeypatch, case):
    from kalshi_weather import demo_trader

    t, row, history, working = account
    t._full_strategy = case != "disabled"
    t._stop_requested = case == "stop"
    t._fill_wakeup = w = FillWakeup()
    if case == "gap_only":
        w.event(dict(type="subscribed", msg=dict(sid=1, channel="fill")))
    else:
        w.notify(dict(order_id="other" if case == "unrelated" else "o", trade_id="f"))
    partial(t, row)
    client = t.demo_client
    old = dict(row, status="resting", remaining_count_fp="1", fill_count_fp="0")
    if case == "lagging_history":
        history[:] = [old]
    elif case == "fees":
        row["maker_fees_dollars"] = "1"
    else:
        working.append(old)
    if case == "multiple":
        working.append(dict(old, order_id="other"))
    if case == "caught_up":
        client.get_positions.side_effect = [[], client.get_positions.return_value]
        client.get_fills.side_effect = [[], client.get_fills.return_value]
    clock = Clock()
    monkeypatch.setattr(demo_trader, "time", clock)
    sleeps = []

    def wait(seconds):
        sleeps.append(seconds)
        assert order(t) == ("resting", 0, 1)
        assert not t.storage.conn.execute("SELECT 1 FROM demo_fills").fetchall()
        assert t._account_session is None and w.pending
        if case == "stop_during_wait":
            t._stop_requested = True
        if case == "another_fill":
            w.notify(dict(order_id="other", trade_id="f2"))
        if case == "missing_position":
            client.get_positions.return_value = []
        if case != "persistent":
            working.clear()
            history[:] = [row]

    clock.sleep = wait
    t._reconcile_account()
    resolved = case in ("caught_up", "lagging_history", "another_fill")
    retry = resolved or case in ("persistent", "missing_position")
    assert sleeps == ([.5] if retry or case == "stop_during_wait" else [])
    for read in (client.is_trading_active, client.get_balance, client.get_positions,
                 client.get_fills, client.get_settlements):
        assert read.call_count == 1 + int(retry)
    assert client.list_orders.call_count == 2 * (1 + int(retry))
    assert t._last_reconciliation_ok == resolved
    assert order(t) == (("canceled", .25, 0) if resolved else ("resting", 0, 1))
    assert t.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == int(resolved)
    assert w.pending == (not resolved or case == "another_fill")
    if w.pending:
        assert t._account_session is None
    client.create_order.assert_not_called()
    client.cancel_order.assert_not_called()


@pytest.mark.parametrize("fault, delay, expected", [
    (None, 155, [55, 110]),
    ("transport", 155, [55, 70, 125]),
    ("transport", 80, [55]),
    ("budget", 155, [55, 110]),
    ("http", 155, [55, 110]),
    ("stop", 155, [55]),
    ("offline", 61, [15, 30, 45]),
])
def test_fill_checks_before_idle_expiry_and_one_early_retry(account, monkeypatch, fault, delay, expected):
    t, *_ = account
    t._fill_wakeup = w = FillWakeup()
    if fault != "offline":
        w.online.set()
    clock = Clock()
    monkeypatch.setattr(live_trader, "time", clock)
    times = []

    def poll(**kwargs):
        assert kwargs == dict(limit=100, paginate=False)
        times.append(clock.now - 1000)
        if fault == "stop":
            t._stop_requested = True
        if fault in ("stop", "transport"):
            raise httpx.ConnectTimeout("cold connection")
        if fault == "budget":
            raise TimeoutError("read deferred")
        if fault == "http":
            raise httpx.HTTPStatusError("busy", request=httpx.Request("GET", "https://example.invalid"),
                                        response=httpx.Response(429))
        return []

    t.demo_client.get_fills.side_effect = poll
    LiveTrader._wait_for_scan(t, delay, ExecutionHealth(t.settings.db_path))
    assert times == expected
    t.demo_client.get_balance.assert_not_called()
    t.demo_client.create_order.assert_not_called()
    t.demo_client.cancel_order.assert_not_called()


def test_fill_notification_preempts_early_poll(account, monkeypatch):
    t, row, *_ = account
    partial(t, row)
    t._fill_wakeup = w = FillWakeup()
    w.online.set()
    clock = Clock()
    monkeypatch.setattr(live_trader, "time", clock)
    reads = []

    def poll(**kwargs):
        reads.append((clock.now - 1000, kwargs.get("paginate", True)))
        if not reads[-1][1]:
            w.notify(dict(order_id="o", trade_id="f"))
            raise httpx.ConnectTimeout("timeout while hint arrived")
        return t.demo_client.get_fills.return_value

    t.demo_client.get_fills.side_effect = poll
    LiveTrader._wait_for_scan(t, 100, ExecutionHealth(t.settings.db_path))
    assert reads == [(55, False), (55, True)]
    assert not w.pending and order(t) == ("canceled", .25, 0)
    t.demo_client.create_order.assert_not_called()


@pytest.mark.parametrize("case", ["partial", "persistent", "unrelated", "price", "owner",
                                  "unbalanced", "reverse", "fee", "no_hint", "stop"])
def test_fresh_snapshot_for_partial_fill_only(account, monkeypatch, case):
    from kalshi_weather import demo_trader

    trader, row, _, working = account
    trader._full_strategy = True
    trader._fill_wakeup = w = FillWakeup()
    if case != "no_hint":
        w.notify(dict(order_id="different" if case == "unrelated" else "o", trade_id="f"))
    partial(trader, row)
    row.update(status="resting", remaining_count_fp=".75", maker_fill_cost_dollars=".20")
    prior = dict(row, fill_count_fp="0", remaining_count_fp="1", maker_fill_cost_dollars="0")
    prior.update({
        "price": dict(yes_price_dollars=".19"), "owner": dict(client_order_id="reused"),
        "unbalanced": dict(remaining_count_fp=".75"),
        "reverse": dict(fill_count_fp=".5", remaining_count_fp=".5"),
    }.get(case, {}))
    working.append(prior)
    if case == "fee":
        row["maker_fees_dollars"] = ".04"
    trader._stop_requested = case == "stop"
    clock = Clock()
    monkeypatch.setattr(demo_trader, "time", clock)
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        assert order(trader) == ("resting", 0, 1)
        assert not trader.storage.conn.execute("SELECT 1 FROM demo_fills").fetchall()
        if case == "partial":
            working[:] = [dict(row)]

    clock.sleep = sleep
    trader._reconcile_account()
    ok = case == "partial"
    assert waits == ([.5] if case in ("partial", "persistent") else [])
    assert trader._last_reconciliation_ok == ok
    assert order(trader) == (("resting", .25, .75) if ok else ("resting", 0, 1))
    assert trader.demo_client.get_balance.call_count == 1 + len(waits)
    assert trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == int(ok)
    assert trader.storage.conn.execute("SELECT COUNT(*) FROM live_fill_markouts").fetchone()[0] == int(ok)
    assert w.pending == (case not in ("partial", "no_hint"))
    trader.demo_client.create_order.assert_not_called()
    trader.demo_client.cancel_order.assert_not_called()


@pytest.mark.parametrize("case", ["late_position", "late_fills", "persistent_position",
                                  "persistent_fills", "wrong_delta", "unrelated", "excess"])
def test_position_or_receipt_lag_never_commits_a_torn_snapshot(account, monkeypatch, case):
    from kalshi_weather import demo_trader

    trader, row, *_ = account
    partial(trader, row)
    trader._full_strategy = True
    trader._fill_wakeup = w = FillWakeup()
    w.notify(dict(order_id="other" if case == "unrelated" else "o", trade_id="f"))
    c = trader.demo_client
    positions, fills = c.get_positions.return_value, c.get_fills.return_value
    if case == "wrong_delta":
        positions[0]["position_fp"] = "-.5"
    elif case == "excess":
        row["fill_count_fp"] = ".10"
    elif case.endswith("fills"):
        c.get_positions.side_effect = [[], positions if case == "late_fills" else []]
        c.get_fills.side_effect = [[], fills if case == "late_fills" else []]
    else:
        c.get_positions.side_effect = [[], positions if case == "late_position" else []]
    clock = Clock()
    monkeypatch.setattr(demo_trader, "time", clock)
    trader._reconcile_account()
    success = case.startswith("late")
    attempts = 2 if success or case.startswith("persistent") else 1
    assert c.get_balance.call_count == c.get_fills.call_count == attempts
    assert trader._last_reconciliation_ok == success
    assert w.pending != success
    assert order(trader) == (("canceled", .25, 0) if success else ("resting", 0, 1))
    assert trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == int(success)
    c.create_order.assert_not_called()


@pytest.mark.parametrize("hint, sent, blocked, expected", [
    (True, 0, 0, 35), (False, 0, 0, 180), (True, 1, 0, 180), (True, 0, 1, 180),
])
def test_only_retry_interrupted_account_scan_before_any_dispatch(tmp_path, monkeypatch,
                                                                  hint, sent, blocked, expected):
    clock = Clock()
    monkeypatch.setattr(live_trader, "time", clock)
    monkeypatch.setattr(live_trader.signal, "signal", Mock())
    monkeypatch.setattr(FillWakeup, "start", lambda *_: None)
    trader = object.__new__(LiveTrader)
    trader._full_strategy = True
    trader._stop_requested = trader.dry_run = trader._incomplete_markets = False
    trader._transport_failure = trader._exchange_unavailable = False
    trader._assert_execution_environment = trader._send_alert = Mock()
    trader.demo_client = Mock()
    trader.demo_client.get_fills.return_value = []
    trader.settings = SimpleNamespace(db_path=tmp_path/"bot.sqlite", safety=SimpleNamespace(
        max_open_exposure_dollars=1, max_daily_loss_dollars=1))
    starts = []
    event = dict(order_id="o", trade_id="f")

    def reconcile():
        w = trader._fill_wakeup
        w.confirm(w.begin(), [event])
        trader._last_reconciliation_ok = True
        return 0, 0, [], [], 1, 0

    def cycle():
        starts.append(clock.now)
        clock.sleep(20)
        trader._last_reconciliation_ok = len(starts) > 1
        if len(starts) == 1 and hint:
            trader._fill_wakeup.notify(event)
        return live_trader.DemoCycleSummary(False, 0, 0, orders_submitted=sent, safety_blocks=blocked)

    trader.run_cycle = cycle
    trader._reconcile_account = reconcile
    trader.run_loop(interval_minutes=3, max_cycles=2)
    assert starts == [1000, 1000 + expected]
    trader.demo_client.create_order.assert_not_called()
    trader.demo_client.cancel_order.assert_not_called()


def test_long_weather_scan_publishes_real_progress_only(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(execution_health, "time", clock)
    db = tmp_path / "weather.sqlite"
    health = ExecutionHealth(db)
    health.finish(676, None)
    last = health.state["last_scan"]
    health.finish(0, "account")
    health.publish("scanning", reconciled=False)
    trader = object.__new__(LiveTrader)
    trader._scan_health = health
    trader._fill_wakeup = SimpleNamespace(pending=False, online=Mock())
    trader._fill_wakeup.online.is_set.return_value = True
    trader._refresh_live_asos_metars = lambda: clock.sleep(61)

    def forecasts():
        clock.sleep(35)
        assert read_execution(db)["phase"] == "scanning"
        trader._fill_wakeup.pending = True

    trader._refresh_highres_conus_forecasts = forecasts
    trader._refresh_live_nws_forecasts = trader._refresh_live_mos_bulletins = Mock()
    trader._refresh_cycle_weather()
    clock.sleep(62)
    h = read_execution(db)
    assert h["phase"] == "scanning" and h["last_scan"] == last
    assert h["markets"] == 676 and h["reason"] == "account" and h["misses"] == 1
    assert h["pending"] and h["fill_stream"] and not h["reconciled"]
    clock.sleep(29)
    assert read_execution(db)["phase"] == "stale"


def test_burst_persists_verified_receipts_without_waiting_for_pricing(account):
    from datetime import timedelta

    trader, row, _, working = account
    trader._fill_wakeup = w = FillWakeup()
    partial(trader, row)
    client = trader.demo_client
    seed = client.get_fills.return_value[0]
    db = trader.storage.conn
    for n in range(1, 4):
        filled = n * .25
        row.update(status="resting", remaining_count_fp=str(1-filled), fill_count_fp=str(filled))
        working[:] = [dict(row)]
        client.get_positions.return_value[0]["position_fp"] = str(-filled)
        client.get_fills.return_value = [dict(seed, fill_id=str(i)) for i in range(n)]
        w.notify(dict(order_id="o", trade_id=str(n-1)))
        assert trader._reconcile_account()[4] == 1
        assert trader._last_reconciliation_ok and not w.pending
        assert tuple(db.execute("""
            SELECT count(*),sum(contracts),count(markout_1m),count(markout_5m),count(markout_30m)
            FROM live_fill_markouts WHERE trading_env='demo'
        """).fetchone()) == (n, filled, 0, 0, 0)
    rec = trader.markout_monitor.records[0]
    now = rec.execution_time() + timedelta(minutes=5)
    trader._sync_markouts_and_persist(quote_batches=[(now, now, {rec.market_ticker: .15})])
    assert tuple(db.execute("""
        SELECT count(*),count(markout_1m),min(markout_5m),max(markout_5m_observed_at)
        FROM live_fill_markouts
    """).fetchone()) == (3, 0, .05, now.isoformat())
    client.create_order.assert_not_called()
    client.cancel_order.assert_not_called()


@pytest.mark.parametrize("restart", [False, True])
def test_feedback_storage_failure_keeps_hint_unconfirmed_until_retry(account, monkeypatch, restart):
    from kalshi_weather.demo_trader import DemoTrader

    trader, row, *_ = account
    partial(trader, row)
    trader._fill_wakeup = w = FillWakeup()
    w.notify(dict(order_id="o", trade_id="f"))
    db = trader.storage.conn
    with monkeypatch.context() as m:
        m.setattr(trader.storage, "_write_fill_markout", Mock(side_effect=OSError("write failed")))
        with pytest.raises(OSError):
            trader._reconcile_account()
    assert w.pending and not trader._last_reconciliation_ok and trader._account_session is None
    assert db.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == 1
    assert db.execute("SELECT COUNT(*) FROM live_fill_markouts").fetchone()[0] == 0

    def recover(t):
        assert t._reconcile_account()[4] == 0
        assert t._last_reconciliation_ok and not t._fill_wakeup.pending
        assert tuple(db.execute("SELECT fill_id,contracts,markout_5m FROM live_fill_markouts").fetchone()) == (
            "f", .25, None)
        assert t._reconcile_account()[4] == 0
        assert db.execute("SELECT COUNT(*) FROM live_fill_markouts").fetchone()[0] == 1

    if restart:
        with DemoTrader(settings=trader.settings, dry_run=True) as replacement:
            replacement.demo_client = trader.demo_client
            replacement.dry_run = False
            replacement._fill_wakeup = FillWakeup()
            recover(replacement)
    else:
        recover(trader)


@pytest.mark.parametrize("timing", ["clear", "pricing", "repricing", "during_cancel", "confirmed"])
def test_fill_interrupt_preserves_next_passive_close(tmp_path, monkeypatch, timing):
    from kalshi_weather import demo_trader
    from test_post_submit_check import (
        AUSTIN_TICKER, FakeExchange, _configure_austin_demo_trader, _submit_via_storage_and_receipts,
    )

    exchange = FakeExchange(balance="100.00")
    with _configure_austin_demo_trader(tmp_path, monkeypatch, exchange=exchange) as t:
        exchange.seed_short_entry(t.storage, contracts=2)
        for i in range(2):
            _submit_via_storage_and_receipts(
                t.storage, exchange, yes_price=.08, post_only=True, reduce_only=False,
                cycle_bucket=f"resting-{i}",
            )
        t._fill_wakeup = w = FillWakeup()
        event = dict(order_id="other", trade_id="next")
        seen = []

        def price(*args, **kwargs):
            if timing == "pricing":
                w.notify(event)
            return {AUSTIN_TICKER: .30}, {AUSTIN_TICKER: False}, {AUSTIN_TICKER: True}, []

        def target(**kwargs):
            if timing == "repricing":
                w.notify(event)
            return .21

        def cancel(client, ro):
            seen.append(ro["order_id"])
            if timing in ("during_cancel", "confirmed"):
                w.notify(event)
                if timing == "confirmed":
                    return
            raise RuntimeError("Unconfirmed synthetic cancellation")

        monkeypatch.setattr(t, "_price_weather_events", price)
        monkeypatch.setattr(t, "_compute_passive_salvage_yes_price", target)
        monkeypatch.setattr(demo_trader, "_passive_exit_expiry", lambda *_: 1900000000)
        monkeypatch.setattr(demo_trader, "shrink_prob_with_traded_book", lambda **kw: .30)
        monkeypatch.setattr(demo_trader.order_receipts, "cancel_observed", cancel)
        result = t.run_cycle()
        assert t._last_reconciliation_ok
        assert w.pending == (timing != "clear")
        assert len(seen) == {"clear": 2, "pricing": 0, "repricing": 0, "during_cancel": 1, "confirmed": 1}[timing]
        assert result.orders_canceled == int(timing == "confirmed")
        assert not result.orders_submitted and not result.safety_blocks
        assert len(exchange.create_calls) == 2


def test_expired_account_backoff_requires_clean_cycle_without_writes(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(live_trader, "time", clock)
    monkeypatch.setattr(live_trader.signal, "signal", Mock())
    monkeypatch.setattr(FillWakeup, "start", lambda *_: None)
    t = object.__new__(LiveTrader)
    t._full_strategy = t._last_reconciliation_ok = True
    t._stop_requested = t.dry_run = t._incomplete_markets = False
    t._assert_execution_environment = t._send_alert = Mock()
    t._transport_failure = t._exchange_unavailable = False
    t.demo_client = Mock()
    t.demo_client.get_fills.return_value = []
    t.settings = SimpleNamespace(db_path=tmp_path/"bot.sqlite", safety=SimpleNamespace(
        max_open_exposure_dollars=1, max_daily_loss_dollars=1))
    starts = []
    cases = iter([{}, {}, {"orders_submitted": 1}, {"orders_canceled": 1}, {"safety_blocks": 1}, {}])

    def cycle():
        starts.append(clock.now)
        t._snapshot_expired = True
        clock.sleep(70)
        return live_trader.DemoCycleSummary(False, 0, 0, markets_evaluated=676, **next(cases))

    t.run_cycle = cycle
    t.run_loop(interval_minutes=3, max_cycles=6)
    assert starts == [1000, 1085, 1185, 1365, 1545, 1725]
    t.demo_client.create_order.assert_not_called()
    t.demo_client.cancel_order.assert_not_called()


@pytest.mark.parametrize("case", ["catches_up", "history_lag", "persistent", "no_fill", "gap_only",
                                  "extra_order", "expired", "stop", "wrong_price", "missing_receipt"])
def test_cancel_then_partial_fill_must_reread_entire_account(account, monkeypatch, case):
    from kalshi_weather import demo_trader

    trader, row, history, working = account
    trader._full_strategy = True
    trader._fill_wakeup = w = FillWakeup()
    clock = Clock()
    monkeypatch.setattr(demo_trader, "time", clock)
    monkeypatch.setattr(fill_wakeup, "time", clock)
    # A replaced quote and preempted opening disappeared on a different
    # exchange read than the replacement quote's first partial fill.
    stale = []
    for oid in ("old", "preempted"):
        closed = dict(row, order_id=oid, client_order_id="cid-" + oid)
        trader.storage.upsert_demo_order(dict(
            order_id=oid, client_order_id=closed["client_order_id"], market_ticker=row["ticker"],
            side="ask", count=1, price=.20, fill_count=0, remaining_count=0,
            status="canceled", created_at=row["created_time"]))
        history.append(closed)
        stale.append(dict(closed, status="resting", remaining_count_fp="1"))
        w.note_cancel(oid)
    assert not w.pending
    if case == "gap_only":
        w.event(dict(type="subscribed", msg=dict(sid=1, channel="fill")))
    elif case != "no_fill":
        w.notify(dict(order_id="o", trade_id="f"))
    if case == "expired":
        clock.now += 10
    partial(trader, row)
    row.update(status="resting", remaining_count_fp=".75", maker_fill_cost_dollars=".20")
    working.append(dict(row))
    terminal = history[:]
    if case == "history_lag":
        history[1:] = stale
    else:
        working.extend(stale)
    if case == "extra_order":
        working.append(dict(stale[0], order_id="unknown"))
    sleeps = []

    def wait(seconds):
        sleeps.append(seconds)
        assert w.pending and trader._account_session is None
        assert order(trader) == ("resting", 0, 1)
        assert not trader.storage.conn.execute("SELECT 1 FROM demo_fills").fetchall()
        if case == "stop":
            trader._stop_requested = True
        if case != "persistent":
            history[:] = terminal
            working[:] = [dict(row)]
        if case == "wrong_price":
            row["yes_price_dollars"] = ".19"
            working[:] = [dict(row)]
        if case == "missing_receipt":
            trader.demo_client.get_fills.return_value = []

    clock.sleep = wait
    trader._reconcile_account()
    ok = case in ("catches_up", "history_lag")
    reread = ok or case in ("persistent", "wrong_price", "missing_receipt")
    assert sleeps == ([.5] if reread or case == "stop" else [])
    client = trader.demo_client
    for read in (client.is_trading_active, client.get_balance, client.get_positions,
                 client.get_fills, client.get_settlements):
        assert read.call_count == 1 + int(reread)
    assert client.list_orders.call_count == 2 * (1 + int(reread))
    assert trader._last_reconciliation_ok == ok
    assert order(trader) == (("resting", .25, .75) if ok else ("resting", 0, 1))
    assert trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == int(ok)
    assert w.pending == (not ok and case != "no_fill")
    client.create_order.assert_not_called()
    client.cancel_order.assert_not_called()


def test_cancellation_hint_only_covers_working_membership_until_confirmation():
    w = FillWakeup()
    w.note_cancel("old")
    w.notify(dict(order_id="new", trade_id="f"))
    assert w.covers({"old", "new"}, working_set=True)
    assert not w.covers({"old"})
    w.confirm(w.begin(), [dict(order_id="new", trade_id="f")])
    w.notify(dict(order_id="next", trade_id="g"))
    assert not w.covers({"old"}, working_set=True)


def weather_runner(account):
    """Use the temporary demo ledger and synthetic transport with the live scheduler."""
    base, row, *_ = account
    partial(base, row)
    trader = object.__new__(LiveTrader)
    trader.__dict__.update(vars(base))
    trader._fill_wakeup = FillWakeup()
    trader._scan_health = ExecutionHealth(trader.settings.db_path)
    trader._weather_fills = 0
    trader._refresh_highres_conus_forecasts = Mock()
    trader._refresh_live_nws_forecasts = Mock()
    trader._refresh_live_mos_bulletins = Mock()
    return trader


@pytest.mark.parametrize("outage", [False, True])
def test_private_fill_sync_does_not_wait_for_weather_or_reuse_account(account, outage):
    from threading import Event, get_ident

    trader = weather_runner(account)
    wakeup = trader._fill_wakeup
    main = get_ident()
    synced = Event()
    original = trader._reconcile_account
    attempts = []

    def sync():
        attempts.append(get_ident())
        result = original()
        synced.set()
        return result

    def fetch():
        assert get_ident() != main
        wakeup.notify(dict(order_id="o", trade_id="f"))
        assert synced.wait(timeout=3), "Weather request held up a private fill"
        if outage:
            raise httpx.ReadTimeout("station unavailable")
        return ["report"]

    def observations():
        if outage:
            with pytest.raises(httpx.ReadTimeout, match="station unavailable"):
                trader._weather_read(fetch)
        else:
            assert trader._weather_read(fetch) == ["report"]
        assert order(trader) == ("canceled", .25, 0)
        assert trader._account_started is trader._account_session is None
        assert read_execution(trader.settings.db_path)["phase"] == "scanning"

    trader._refresh_live_asos_metars = observations
    trader._reconcile_account = sync
    trader._refresh_cycle_weather()
    assert attempts == [main] and not wakeup.pending and trader._weather_fills == 1
    assert trader._weather_pool is None
    trader._refresh_live_nws_forecasts.assert_called_once()
    # The normal post-weather account read must independently establish authority.
    assert original()[4] == 0
    assert trader.demo_client.get_balance.call_count == 2
    assert trader.storage.conn.execute("SELECT count(*) FROM demo_fills").fetchone()[0] == 1
    trader.demo_client.create_order.assert_not_called()
    trader.demo_client.cancel_order.assert_not_called()


@pytest.mark.parametrize("fault", ["mismatch", "exception", "stop"])
def test_weather_fill_sync_does_not_clear_unverified_hint_or_spin(account, monkeypatch, fault):
    trader = weather_runner(account)
    trader._fill_wakeup.notify(dict(order_id="o", trade_id="f"))
    clock = Clock()
    monkeypatch.setattr(live_trader, "time", clock)
    trader.demo_client.get_positions.return_value = []
    trader._stop_requested = fault == "stop"
    trader._reconcile_account = Mock(wraps=trader._reconcile_account)
    if fault == "exception":
        trader._reconcile_account.side_effect = RuntimeError("disconnected")
    trader._account_started = trader._account_session = None

    def observations():
        for step in range(10):
            assert trader._weather_read(str, step) == str(step)
            clock.sleep(.2)
        assert trader._reconcile_account.call_count == (0 if fault == "stop" else 1)
        clock.sleep(1.1)
        trader._weather_read(str, 1)

    trader._refresh_live_asos_metars = observations
    trader._refresh_cycle_weather()
    assert trader._reconcile_account.call_count == (0 if fault == "stop" else 2)
    assert trader._fill_wakeup.pending and trader._weather_fills == 0
    assert trader._account_started is trader._account_session is None
    if fault != "stop":
        assert not trader._last_reconciliation_ok
    assert order(trader) == ("resting", 0, 1)
    trader.demo_client.create_order.assert_not_called()
    trader.demo_client.cancel_order.assert_not_called()


def test_delayed_nws_batch_retains_weather_rows_after_mid_request_fill(account, monkeypatch):
    from threading import Event, get_ident
    from kalshi_weather import demo_trader

    trader = weather_runner(account)
    trader.storage.conn.execute("""
        INSERT INTO station_mappings
          (target_key, series_ticker, city_name, icao_station, latitude, settlement_source,
           rules_excerpt, is_non_obvious_station, dst_lst_note, verified_at)
        VALUES ('T', 'T', 'Test', 'KTST', 40, 'CLI', 'test', 0, 'LST', '2026-01-01T00:00:00Z')
    """)
    trader.storage.conn.commit()
    report = [{"station_icao": "KTST"}]
    for name in ("fetch_live_asos_metars", "fetch_live_nws_dsm_reports", "fetch_live_nws_cli_reports"):
        monkeypatch.setattr(demo_trader, name, Mock(return_value=report))
    monkeypatch.setattr(trader.storage, "upsert_nws_dsm_reports", Mock(return_value=1))
    owner = get_ident()
    stored = []
    synced = Event()
    original = trader._reconcile_account

    def sync():
        result = original()
        synced.set()
        return result

    def slow_batch(stations, **kwargs):
        trader._fill_wakeup.notify(dict(order_id="o", trade_id="f"))
        if not synced.wait(3):
            raise httpx.ReadTimeout("sync starved")
        return [{"station_icao": stations[0], "temp_f": 41}]

    def store(rows):
        stored.append((get_ident(), rows))
        return len(rows)

    trader._reconcile_account = sync
    monkeypatch.setattr(demo_trader, "fetch_live_nws_5min_observations", slow_batch)
    monkeypatch.setattr(trader.storage, "insert_nws_observations", store)
    trader._refresh_cycle_weather()
    assert stored == [(owner, report), (owner, [{"station_icao": "KTST", "temp_f": 41}])]
    assert order(trader) == ("canceled", .25, 0)
    assert not trader._fill_wakeup.pending and trader._weather_fills == 1
    trader.demo_client.create_order.assert_not_called()
    trader.demo_client.cancel_order.assert_not_called()


@pytest.mark.parametrize("case", [
    "first_read", "replayed_hint", "unmatched_before_retry", "second_fill",
    "second_gap", "second_receipted", "bad_history", "one_read",
])
def test_fill_fence_tracks_the_snapshot_that_was_actually_kept(account, monkeypatch, case):
    from kalshi_weather import demo_trader
    from kalshi_weather.kalshi_demo import DemoBalance

    trader, row, _, working = account
    trader._full_strategy = True
    trader._fill_wakeup = wakeup = FillWakeup()
    partial(trader, row)
    client = trader.demo_client
    if case != "one_read":
        working.append(dict(row, status="resting", remaining_count_fp="1", fill_count_fp="0"))
    clock = Clock()
    monkeypatch.setattr(demo_trader, "time", clock)
    first = dict(order_id="o", trade_id="f")
    second = dict(order_id="o", trade_id="g")
    client.get_balance.side_effect = [DemoBalance(100., 0., 0), DemoBalance(99.80, .2, 0)]

    def read_fills(**kwargs):
        # An alert after the working-order GET means the earlier cash read
        # might be stale even if all other responses already match.
        if client.get_fills.call_count == 1:
            wakeup.notify(first)
        elif case == "replayed_hint":
            wakeup.notify(first)
        elif case == "second_fill":
            wakeup.notify(second)
        elif case == "second_gap":
            subscribe(wakeup)
        elif case == "second_receipted":
            # The second alert races its own balance read. Both receipts are
            # present, but the second one may not yet be reflected in cash.
            wakeup.notify(second)
        return client.get_fills.return_value

    def between_reads(delay):
        assert delay == .5 and wakeup.pending
        assert order(trader) == ("resting", 0, 1)
        assert not trader.storage.conn.execute("SELECT 1 FROM demo_fills").fetchall()
        working.clear()
        if case == "unmatched_before_retry":
            wakeup.notify(second)
        if case == "bad_history":
            row["maker_fees_dollars"] = "1"
        if case == "second_receipted":
            row["fill_count_fp"] = ".5"
            client.get_positions.return_value[0]["position_fp"] = "-.5"
            client.get_fills.return_value.append(dict(client.get_fills.return_value[0], fill_id="g"))

    clock.sleep = between_reads
    client.get_fills.side_effect = read_fills
    result = trader._reconcile_account()
    accepted = case in ("first_read", "replayed_hint")
    assert wakeup.pending is not accepted
    assert trader._last_reconciliation_ok == (case != "bad_history")
    if accepted:
        assert trader._account_session is client.trading_session and result[0] == 99.80
    else:
        assert trader._account_session is None
    reads = 1 if case == "one_read" else 2
    for read in (client.is_trading_active, client.get_balance, client.get_positions,
                 client.get_fills, client.get_settlements):
        assert read.call_count == reads
    assert client.list_orders.call_count == 2 * reads
    expected = {"bad_history": 0, "second_receipted": 2}.get(case, 1)
    for table in ("demo_fills", "live_fill_markouts"):
        assert trader.storage.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == expected
    client.create_order.assert_not_called()
    client.cancel_order.assert_not_called()
