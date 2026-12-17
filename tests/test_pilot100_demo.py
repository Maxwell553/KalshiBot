"""No network or account credentials required."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import MagicMock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
import pytest

from pilot_station_fixture import seed_weather

from kalshi_weather.config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.pilot100.demo import PilotTrader, demo_settings
from kalshi_weather.pilot100.demo_test import PaperExchange
from kalshi_weather.pilot100.repair import reconcile
from kalshi_weather.safety import OrderSafetyContext, SafetyViolationError
from kalshi_weather.storage import WeatherStorage

TK = "KXHIGHNY-26DEC17-T50"
STAMP = "2026-12-16T10:00:00Z"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "test.pem"
    path.write_bytes(Ed25519PrivateKey.generate().private_bytes(
        Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    return BotSettings(_env_file=None, api_key_id="local", private_key_path=path,
                       db_path=tmp_path / "shared.sqlite")


@pytest.fixture
def pilot(settings, tmp_path, monkeypatch):
    cfg = demo_settings(settings, tmp_path / "pilot.sqlite")
    with PilotTrader(cfg) as trader:
        ex = PaperExchange()
        ex.attach(trader)
        trader.storage.conn.execute("""INSERT INTO series(ticker,fee_type,fee_multiplier,updated_at)
                                       VALUES ('KXHIGHNY','quadratic',1,?)""", (STAMP,))
        trader.storage.conn.commit()
        monkeypatch.setattr(trader, "_region", lambda _: "east")
        event = "KXHIGHNY-26DEC17"
        close = (datetime.now(timezone.utc)+timedelta(hours=5)).isoformat()
        markets = {event+"-"+suffix: dict(
            ticker=event+"-"+suffix, event_ticker=event, status="active", yes_bid_dollars=".10",
            yes_ask_dollars=".22", close_time=close, strike_type=kind, floor_strike=lo, cap_strike=hi)
            for suffix,kind,lo,hi in [("T50","less",None,50),("B50.5","between",50,51),("T51","greater",51,None)]}
        seed_weather(trader.storage.conn)
        assert trader._accept_temperature_event("KXHIGHNY", event, "2026-12-17",
            dict(icao_station="KNYC", timezone="America/New_York"), list(markets.values()))
        monkeypatch.setattr(trader.demo_public, "get_market", lambda tk: markets[tk].copy())
        trader._reconcile_account()
        yield trader, ex


def proposal(**updates):
    return dict(dict(ticker=TK, series_ticker="KXHIGHNY", side="ask", contracts=1,
                     yes_price=.2, post_only=True, safety_ctx=OrderSafetyContext(1, .8, 0, 0, 0),
                     cycle_bucket="test"), **updates)


def test_refuse_shared_path_and_armed_settings(settings, tmp_path):
    with pytest.raises(SafetyViolationError, match="isolated"):
        demo_settings(settings, settings.db_path)
    settings.safety.live_production_confirmation = "armed"
    with pytest.raises(SafetyViolationError, match="unarmed"):
        demo_settings(settings, tmp_path / "pilot.sqlite")


def test_order_restart_and_foreign_order_isolation(pilot):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    assert ex.requests[0]["post_only"] and ex.requests[0]["expiration_time"]
    with pytest.raises(SafetyViolationError, match="existing_order"):
        trader._submit_order_idempotent(**proposal())
    with PilotTrader(trader.settings) as restarted:
        ex.attach(restarted)
        restarted._reconcile_account()
        assert restarted._risk == {TK: Decimal(".80")}
        ex.orders["foreign"] = dict(ex.orders["shadow-1"], client_order_id="other", order_id="foreign")
        with pytest.raises(SafetyViolationError, match="Foreign"):
            restarted._reconcile_account()
        restarted.settings.safety.kill_switch = True
        with pytest.raises(SafetyViolationError):
            restarted.run_cycle()
        assert ex.orders["foreign"]["status"] == "resting"
        assert ex.orders["shadow-1"]["status"] == "canceled"


@pytest.mark.parametrize("change", [
    dict(post_only=False), dict(reduce_only=True), dict(contracts=2), dict(side="bid"),
    dict(time_in_force="immediate_or_cancel"), dict(yes_price=.27),
    dict(safety_ctx=OrderSafetyContext(1, .8, 0, 0, 0, data_stale_reason="stale")),
    dict(safety_ctx=OrderSafetyContext(1, .8, 0, 10, 0)),
])
def test_entry_blocks_before_post(pilot, change):
    trader, ex = pilot
    with pytest.raises(SafetyViolationError):
        trader._submit_order_idempotent(**proposal(**change))
    assert not ex.requests


def test_partial_fill_cancel_and_missing_fills_block(pilot):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    order = ex.orders["shadow-1"]
    order.update(fill_count_fp=".25", remaining_count_fp=".75")
    ex.positions = [dict(ticker=TK, position_fp="-.25")]
    with pytest.raises(SafetyViolationError, match="Fill quantity"):
        trader._reconcile_account()
    ex.fills = [dict(order_id="shadow-1", fill_id="fill", book_side="ask", side="no",
                     action="sell", ticker=TK, yes_price_dollars=".20", no_price_dollars=".80",
                     count_fp=".25", fee_cost="0", is_taker=False, created_time=ex.orders["shadow-1"]["created_time"])]
    ex.cash = "99.80"
    trader._reconcile_account()
    assert trader._risk[TK] == Decimal(".80")
    assert trader.cancel_all_resting_orders().canceled == 1
    trader._reconcile_account()
    assert trader._risk[TK] == Decimal(".20")
    ex.positions = []
    with pytest.raises(SafetyViolationError, match="Position"):
        trader._reconcile_account()
    with pytest.raises(SafetyViolationError, match="unavailable"):
        trader._submit_order_idempotent(**proposal())


def test_unknown_ack_blocks_restart(pilot, monkeypatch):
    trader, ex = pilot
    monkeypatch.setattr(trader.demo_client, "create_order", lambda **kw: {})
    with pytest.raises(RuntimeError, match="missing ID"):
        trader._submit_order_idempotent(**proposal())
    with PilotTrader(trader.settings) as restarted:
        ex.attach(restarted)
        with pytest.raises(SafetyViolationError, match="Unresolved"):
            restarted._reconcile_account()
    assert not ex.requests


def test_ioc_ack_precedes_intent_completion(settings):
    with DemoTrader(settings, dry_run=True) as trader:
        trader.demo_client = MagicMock()
        trader.demo_client.create_order.return_value = dict(order_id="ioc", fill_count_fp="1.00", remaining_count_fp="0.00")
        kw = proposal(post_only=False, reduce_only=True, contracts=2,
                      safety_ctx=OrderSafetyContext(2, 0, 0, 0, 0, is_reduce_only=True))
        trader._submit_order_idempotent(**kw)
        row = trader.storage.conn.execute("""SELECT o.status,o.fill_count,o.remaining_count,i.state
                  FROM demo_orders o JOIN order_intents i USING(order_id) WHERE order_id='ioc'""").fetchone()
        assert tuple(row) == ("canceled", 1, 0, "SUBMITTED")
        trader.demo_client.create_order.return_value = dict(order_id="bad", fill_count_fp="nan")
        with pytest.raises(RuntimeError, match="pending"):
            trader._submit_order_idempotent(**dict(kw, cycle_bucket="next"))
        assert len(trader.storage.get_pending_order_intents()) == 1


def test_repair_atomic_accurate_and_repeatable(tmp_path):
    st = WeatherStorage(tmp_path / "repair.sqlite")
    client = MagicMock(base_url=DEFAULT_DEMO_TRADING_BASE_URL)
    fill = dict(fill_id="1", order_id="o", ticker=TK, side="no", action="sell", is_taker=True,
                count_fp="2", book_side="ask", subaccount_number=0, yes_price_dollars=".65",
                fee_cost=".02", created_time=STAMP)
    st.upsert_demo_fills([dict(fill, market_ticker=TK, count=2, yes_price=.65, fee_dollars=.02, raw=fill)])
    client.get_fills.return_value = [fill]
    client.list_orders.return_value = [dict(order_id="o", ticker=TK, book_side="ask",
        initial_count_fp="3", fill_count_fp="2", remaining_count_fp="0", yes_price_dollars=".64",
        taker_fees_dollars=".02", maker_fees_dollars="0", client_order_id="kwb-test",
        status="canceled", subaccount_number=0, created_time=STAMP, last_update_time=STAMP)]
    assert reconcile(st.conn, client)["unmatched"] == 1
    fill["fee_cost"] = ".01"
    with pytest.raises(ValueError, match="mismatch"):
        reconcile(st.conn, client, apply=True)
    assert st.conn.execute("SELECT COUNT(*) FROM demo_orders").fetchone()[0] == 0
    fill["fee_cost"] = ".02"
    assert reconcile(st.conn, client, apply=True)["inserted"] == 1
    assert reconcile(st.conn, client, apply=True)["inserted"] == 0
    st.reconcile_orders_from_fills(live_resting_orders=[])
    assert tuple(st.conn.execute("""SELECT status,avg_fill_price,fee_dollars,remaining_count
                                    FROM demo_orders""").fetchone()) == ("canceled", .65, .02, 0)
    st.upsert_demo_fills([dict(fill_id="2", order_id="b", market_ticker=TK, side="yes", action="buy",
        count=2, yes_price=.45, fee_dollars=.02, created_time="2026-12-16T10:10:00Z",
        raw={"book_side": "bid"})])
    assert st.realized_fill_pnl_today_dollars(today_utc="2026-12-16") == pytest.approx(.36)
    st.close()


def test_filled_loss_settlement_restart_and_cash_mismatch(pilot):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    ex.orders["shadow-1"].update(status="executed", fill_count_fp="1", remaining_count_fp="0")
    ex.fills = [dict(order_id="shadow-1", fill_id="fill", book_side="ask", side="no",
                     action="sell", ticker=TK, yes_price_dollars=".20", no_price_dollars=".80",
                     count_fp="1", fee_cost="0", is_taker=False, created_time=ex.orders["shadow-1"]["created_time"])]
    ex.cash = "99.20"
    ex.settlements = [dict(ticker=TK, market_result="yes", no_count_fp="1", yes_count_fp="0",
                           no_total_cost_dollars=".80", yes_total_cost_dollars="0",
                           revenue_dollars="0", fee_cost="0", settled_time=datetime.now(timezone.utc).isoformat())]
    with PilotTrader(trader.settings) as restarted:
        ex.attach(restarted)
        restarted._reconcile_account()
        assert not restarted._risk and restarted._gross == Decimal(".80")
        assert restarted._settled == Decimal("99.20")
        ex.cash = "105"
        with pytest.raises(SafetyViolationError, match="Cash mismatch"):
            restarted._reconcile_account()


def test_region_budget_across_entries_and_requote(pilot):
    trader, ex = pilot
    for suffix in ["50", "51"]:
        trader._submit_order_idempotent(**proposal(ticker=TK[:-2]+suffix))
    with pytest.raises(SafetyViolationError, match="market_or_region"):
        trader._submit_order_idempotent(**proposal(ticker=TK[:-2]+"52"))
    assert len(ex.requests) == 2


def test_lost_cancel_ack_is_not_confirmation(pilot, monkeypatch):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    monkeypatch.setattr(trader.demo_client, "cancel_order", lambda **kw: {})
    res = trader.cancel_all_resting_orders()
    assert res.failed == 1 and res.canceled == 0
    assert ex.orders["shadow-1"]["status"] == "resting"
    with pytest.raises(SafetyViolationError, match="unavailable"):
        trader._submit_order_idempotent(**proposal())


@pytest.mark.parametrize("status", [400, 409, 500, None])
def test_rejection_conflict_and_invalid_json_cannot_hide_retry(pilot, monkeypatch, status):
    import httpx
    trader, ex = pilot
    if status is None:
        error = ValueError("Invalid JSON after POST")
    else:
        request = httpx.Request("POST", DEFAULT_DEMO_TRADING_BASE_URL + "/portfolio/events/orders")
        error = httpx.HTTPStatusError("Rejected", request=request, response=httpx.Response(status, request=request))
    send = MagicMock(side_effect=error)
    monkeypatch.setattr(trader.demo_client, "create_order", send)
    with pytest.raises(type(error)):
        trader._submit_order_idempotent(**proposal())
    row = trader.storage.conn.execute("SELECT state FROM order_intents").fetchone()
    assert row[0] == ("FAILED" if status == 400 else "PENDING")
    if status == 400:
        trader._reconcile_account()
        with pytest.raises(RuntimeError, match="Duplicate order intent"):
            trader._submit_order_idempotent(**proposal())
    else:
        with pytest.raises(SafetyViolationError, match="Unresolved"):
            trader._reconcile_account()
    assert send.call_count == 1 and not ex.requests


def test_uncertain_intent_survives_time_and_blocks_new_risk_until_proven(settings):
    with DemoTrader(settings, dry_run=True) as trader:
        trader.demo_client = MagicMock()
        trader.demo_client.create_order.return_value = dict(order_id="abc", client_order_id="different")
        with pytest.raises(RuntimeError, match="Mismatched"):
            trader._submit_order_idempotent(**proposal())
        coid = trader.storage.get_pending_order_intents()[0]["client_order_id"]
        with trader.storage.conn:
            trader.storage.conn.execute("UPDATE order_intents SET created_at='2020-01-01T00:00:00Z'")
        for rows in [[], [dict(order_id="other", ticker="different", client_order_id=coid)]]:
            assert trader._reconcile_pending_order_intents(
                resting_orders=[], all_recent_orders=rows, norm_fills=[]) == 0
        with pytest.raises(RuntimeError, match="Unresolved"):
            trader._submit_order_idempotent(**proposal(cycle_bucket="new"))
        assert trader.demo_client.create_order.call_count == 1
        assert len(trader.storage.get_pending_order_intents()) == 1
        match = dict(order_id="order", ticker=TK, client_order_id=coid, book_side="ask",
                     yes_price_dollars=".20", initial_count_fp="1", fill_count_fp="0",
                     remaining_count_fp="1", status="resting")
        assert trader._reconcile_pending_order_intents(
            resting_orders=[match], all_recent_orders=[match], norm_fills=[]) == 1
        assert not trader.storage.get_pending_order_intents()


@pytest.mark.parametrize("mutation", ["absent_fee", "bad_fee", "wrong_cost", "wrong_payout",
                                      "different_result", "changed_fill", "missing_fill", "missing_settlement"])
def test_account_history_cannot_change_silently(pilot, mutation):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    ex.orders["shadow-1"].update(status="executed", fill_count_fp="1", remaining_count_fp="0")
    ex.fills = [dict(order_id="shadow-1", fill_id="fill", book_side="ask", side="no",
                     action="sell", ticker=TK, yes_price_dollars=".20", no_price_dollars=".80",
                     count_fp="1", fee_cost="0", is_taker=False, created_time=ex.orders["shadow-1"]["created_time"])]
    ex.cash = "99.20"
    ex.settlements = [dict(ticker=TK, market_result="yes", no_count_fp="1", yes_count_fp="0",
                           no_total_cost_dollars=".80", yes_total_cost_dollars="0",
                           revenue_dollars="0", fee_cost="0", settled_time=datetime.now(timezone.utc).isoformat())]
    trader._reconcile_account()
    if mutation == "absent_fee":
        del ex.fills[0]["fee_cost"]
    elif mutation == "bad_fee":
        ex.settlements[0]["fee_cost"] = "NaN"
    elif mutation == "wrong_cost":
        ex.settlements[0]["no_total_cost_dollars"] = ".40"
        ex.cash = "99.60"
    elif mutation == "wrong_payout":
        ex.settlements[0]["revenue_dollars"] = "1"
        ex.cash = "100.20"
    elif mutation == "different_result":
        ex.settlements[0].update(revenue_dollars="1", market_result="no")
        ex.cash = "100.20"
    elif mutation == "changed_fill":
        ex.fills[0]["order_id"] = "unrecognized"
    elif mutation == "missing_fill":
        ex.fills = []
    elif mutation == "missing_settlement":
        ex.settlements = []
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()
    assert not trader._ready


def test_unfrozen_demo_mirror_cannot_change_pilot_execution(pilot):
    trader, ex = pilot
    trader.settings.mirror_public_makers = True
    with pytest.raises(SafetyViolationError, match="Demo lock"):
        trader._reconcile_account()
    assert not trader._ready and not ex.requests


def test_unverified_or_changed_market_cannot_reach_transport(pilot, monkeypatch):
    trader, ex = pilot
    market = trader.demo_public.get_market(TK)
    monkeypatch.setattr(trader.demo_public,"get_market",lambda _: dict(market,cap_strike=51))
    with pytest.raises(SafetyViolationError,match="verified temperature"):
        trader._submit_order_idempotent(**proposal())
    trader._cycle_terms.clear()
    monkeypatch.setattr(trader.demo_public,"get_market",lambda _: market)
    with pytest.raises(SafetyViolationError,match="verified temperature"):
        trader._submit_order_idempotent(**proposal())
    assert not ex.requests


def test_refresh_rejects_moved_non_crossing_book(pilot, monkeypatch):
    trader, ex = pilot
    original = trader.demo_public.get_market(TK)
    monkeypatch.setattr(trader.demo_public, "get_market", lambda t: dict(original, yes_bid_dollars=".11"))
    with pytest.raises(SafetyViolationError, match="Quote moved"):
        trader._submit_order_idempotent(**proposal())
    assert not ex.requests and not trader.storage.get_pending_order_intents()


def test_refresh_deadline_starts_before_fetch(pilot, monkeypatch):
    trader, ex = pilot
    ticks = iter([100.0, 102.0])
    monkeypatch.setattr("kalshi_weather.pilot100.demo.monotonic", lambda: next(ticks))
    with pytest.raises(SafetyViolationError, match="expired during refresh"):
        trader._submit_order_idempotent(**proposal())
    assert not ex.requests and not trader.storage.get_pending_order_intents()


@pytest.mark.parametrize("interrupt", ["deadline", "stop"])
def test_dispatch_rechecks_quote_and_stop_after_throttling(pilot, monkeypatch, interrupt):
    trader, ex = pilot
    clock = [100.0]
    monkeypatch.setattr("kalshi_weather.pilot100.demo.monotonic", lambda: clock[0])
    monkeypatch.setattr("kalshi_weather.safety.monotonic", lambda: clock[0])

    def delayed():
        assert len(trader.storage.get_pending_order_intents()) == 1
        if interrupt == "deadline":
            clock[0] += 2.01
        else:
            trader.settings.safety.kill_switch = True

    monkeypatch.setattr(trader.demo_client, "_pace", delayed)
    with pytest.raises(SafetyViolationError, match="expired before order dispatch|Kill switch"):
        trader._submit_order_idempotent(**proposal())
    assert not ex.requests
    assert trader.storage.conn.execute("SELECT state FROM order_intents").fetchone()[0] == "FAILED"


@pytest.mark.parametrize("sql", [
    "UPDATE nws_observations SET station_icao='KBOS'",
    "UPDATE nws_observations SET temp_f=NULL",
    "UPDATE nws_observations SET fetched_at=strftime('%Y-%m-%dT%H:%M:%SZ',obs_time_utc,'+2 minutes')",
    "UPDATE open_meteo_runs SET fetched_at='2099-12-17T00:00:00Z'",
    "UPDATE open_meteo_runs SET availability_time_utc='2026-12-16T00:00:00'",
    "UPDATE open_meteo_daily_members SET target_date_lst='2026-12-18'",
    "UPDATE open_meteo_daily_members SET hours_count=5",
    "DELETE FROM open_meteo_daily_members WHERE member_index=30",
    "UPDATE open_meteo_daily_members SET hours_count=4 WHERE member_index=30",
    "UPDATE open_meteo_daily_members SET min_temp_f=70 WHERE member_index=30",
    "UPDATE station_mappings SET icao_station='KEWR'",
    "UPDATE station_mappings SET timezone='America/Denver'",
])
def test_station_or_forecast_change_after_screen_cannot_open_order(pilot, sql):
    trader, exchange = pilot
    trader.storage.conn.execute(sql)
    with pytest.raises(SafetyViolationError, match="tation"):
        trader._submit_order_idempotent(**proposal())
    assert not exchange.requests
    assert not trader.storage.conn.execute("SELECT 1 FROM order_intents").fetchone()


def test_earlier_station_deadline_bounds_order_even_if_new_forecast_arrives(pilot):
    trader, exchange = pilot
    station, zone, day, _ = trader._cycle_weather[TK]
    expires = datetime.now(timezone.utc) + timedelta(seconds=33)
    trader._cycle_weather[TK] = station, zone, day, expires
    trader._submit_order_idempotent(**proposal())
    assert exchange.requests[0]["expiration_time"] == int(expires.timestamp())


def test_late_input_cannot_resurrect_expired_weather(pilot):
    trader, exchange = pilot
    station, zone, day, _ = trader._cycle_weather[TK]
    trader._cycle_weather[TK] = station, zone, day, datetime.now(timezone.utc)-timedelta(seconds=1)
    with pytest.raises(SafetyViolationError, match="Stale station"):
        trader._submit_order_idempotent(**proposal())
    assert not exchange.requests


def _yesterday_loss(trader,ex):
    trader._submit_order_idempotent(**proposal())
    yesterday = datetime.now(timezone.utc)-timedelta(days=1)
    # Move the entire authorized interval to the historical day, keeping
    # the simulated fill after entry and before the original 15-minute limit.
    end = yesterday.replace(microsecond=0) - timedelta(minutes=15)
    trader.storage.conn.execute("UPDATE order_intents SET created_at=?", ((end-timedelta(minutes=15)).isoformat(),))
    trader.storage.conn.execute("UPDATE pilot100_order_deadlines SET expires=?", (int(end.timestamp()),))
    trader.storage.conn.commit()
    ex.orders["shadow-1"].update(status="executed",fill_count_fp="1",remaining_count_fp="0",
        expiration_time=end.isoformat(),created_time=(end-timedelta(minutes=15)).isoformat())
    ex.fills=[dict(order_id="shadow-1",fill_id="prior",book_side="ask",side="no",
        action="sell",ticker=TK,yes_price_dollars=".20",no_price_dollars=".80",
        count_fp="1",fee_cost="0",is_taker=False,created_time=(end-timedelta(minutes=10)).isoformat())]
    ex.cash="99.20"
    ex.settlements=[dict(ticker=TK,market_result="yes",no_count_fp="1",yes_count_fp="0",
        no_total_cost_dollars=".80",yes_total_cost_dollars="0",revenue_dollars="0",
        fee_cost="0",settled_time=yesterday.isoformat())]


def test_late_settlement_counts_on_first_receipt_even_across_restart(pilot):
    trader,ex=pilot
    _yesterday_loss(trader,ex)
    trader._reconcile_account()
    assert trader._gross==Decimal(".80")
    assert trader._settled==Decimal("99.20")
    with PilotTrader(trader.settings) as recovered:
        ex.attach(recovered)
        recovered._reconcile_account()
        recovered._reconcile_account()
        assert recovered._gross==Decimal(".80")
        assert recovered._settled==Decimal("99.20")


def test_stale_active_book_cannot_reopen_a_settled_market(pilot):
    trader,ex=pilot
    _yesterday_loss(trader,ex)
    trader._reconcile_account()
    with pytest.raises(SafetyViolationError,match="settled"):
        trader._submit_order_idempotent(**proposal(cycle_bucket="reopen"))
    assert len(ex.requests)==1


@pytest.mark.parametrize("mutation", [
    "missing", "duplicate", "later", "earlier", "no-zone", "wrong-account", "pause-disabled",
    "partial", "bad-price", "wrong-client", "bad-quantity", "bad-timestamp",
])
def test_bad_post_readback_blocks_new_risk_and_triggers_owned_cancellation(pilot, monkeypatch, mutation):
    trader, ex = pilot
    real_list = trader.demo_client.list_orders

    def readback(**kw):
        rows = real_list(**kw)
        if kw.get("ticker") != TK:
            return rows
        raw = rows[0]
        if mutation == "missing":
            return []
        if mutation == "duplicate":
            return [raw, raw]
        end = datetime.fromisoformat(raw["expiration_time"])
        raw.update({
            "later": dict(expiration_time=(end+timedelta(seconds=1)).isoformat()),
            "earlier": dict(expiration_time=(end-timedelta(seconds=1)).isoformat()),
            "no-zone": dict(expiration_time=end.replace(tzinfo=None).isoformat()),
            "wrong-account": dict(subaccount_number=1),
            "pause-disabled": dict(cancel_order_on_pause=False),
            "partial": dict(fill_count_fp=".25", remaining_count_fp=".75"),
            "bad-price": dict(yes_price_dollars=".21"),
            "wrong-client": dict(client_order_id="foreign"),
            "bad-quantity": dict(remaining_count_fp="nan"),
            "bad-timestamp": dict(created_time=None),
        }[mutation])
        return rows

    def cycle(self):
        self._reconcile_account()  # The real cycle refreshes its authorization before pricing.
        # Mimic the main loop logging a submission error and moving to the next proposal.
        event = TK.rsplit("-", 1)[0]
        books = [self.demo_public.get_market(event+"-"+suffix) for suffix in ("T50","B50.5","T51")]
        assert self._accept_temperature_event("KXHIGHNY", event, "2026-12-17",
            dict(icao_station="KNYC", timezone="America/New_York"), books)
        with pytest.raises(SafetyViolationError):
            self._submit_order_idempotent(**proposal())
        with pytest.raises(SafetyViolationError, match="unavailable"):
            self._submit_order_idempotent(**proposal(ticker=TK[:-2]+"51"))

    monkeypatch.setattr(trader.demo_client, "list_orders", readback)
    monkeypatch.setattr(DemoTrader, "run_cycle", cycle)
    with pytest.raises(SafetyViolationError, match="uncertain account"):
        trader.run_cycle()
    assert not trader._ready and len(ex.requests)==1
    assert ex.orders["shadow-1"]["status"]=="canceled"


@pytest.mark.parametrize("page", ["history","resting","local","elapsed","shrunk","offset"])
def test_both_order_pages_and_original_expiry_are_required_on_restart(pilot, monkeypatch, page):
    trader, ex = pilot
    trader._submit_order_idempotent(**proposal())
    order = ex.orders["shadow-1"]
    end = datetime.fromisoformat(order["expiration_time"])
    if page == "local":
        with trader.storage.conn as db:
            db.execute("DELETE FROM pilot100_order_deadlines")
    if page == "elapsed":
        past = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(seconds=1)
        order.update(expiration_time=past.isoformat(),created_time=(past-timedelta(seconds=30)).isoformat())
        with trader.storage.conn as db:
            db.execute("UPDATE pilot100_order_deadlines SET expires=?", (int(past.timestamp()),))
    if page == "offset":
        order["expiration_time"] = end.astimezone(timezone(timedelta(hours=-5))).isoformat()
    with PilotTrader(trader.settings) as restarted:
        ex.attach(restarted)
        original = restarted.demo_client.list_orders
        def changed(**kwargs):
            rows = original(**kwargs)
            if page == "history" and kwargs["status"] is None:
                rows[0].pop("expiration_time")
            elif page == "resting" and kwargs["status"] == "resting":
                rows[0]["expiration_time"] = (end+timedelta(seconds=1)).isoformat()
            elif page == "shrunk" and kwargs["status"] == "resting":
                rows[0]["remaining_count_fp"] = ".50"
            return rows
        monkeypatch.setattr(restarted.demo_client, "list_orders", changed)
        if page=="offset":
            restarted._reconcile_account()
            assert restarted._ready and restarted._cash==Decimal("99.20")
            return
        with pytest.raises(SafetyViolationError, match="expiry|deadline|quantity"):
            restarted._reconcile_account()
        assert not restarted._ready


@pytest.mark.parametrize("problem", ["too-early","at-expiry","after-expiry","no-proof","paid-first","changed-time"])
def test_fill_lifetime_checked_before_accounting(pilot, problem):
    trader, ex = pilot
    _yesterday_loss(trader,ex)
    order, fill = ex.orders["shadow-1"], ex.fills[0]
    if problem == "changed-time":
        trader._reconcile_account()
        fill["created_time"] = (datetime.fromisoformat(fill["created_time"])+timedelta(seconds=1)).isoformat()
    elif problem == "too-early":
        fill["created_time"] = (datetime.fromisoformat(order["created_time"])-timedelta(seconds=1)).isoformat()
    elif problem in ("at-expiry", "after-expiry"):
        fill["created_time"] = (datetime.fromisoformat(order["expiration_time"])
                                +timedelta(seconds=int(problem=="after-expiry"))).isoformat()
    elif problem == "paid-first":
        ex.settlements[0]["settled_time"] = order["created_time"]
    else:
        with trader.storage.conn as db:
            db.execute("DELETE FROM pilot100_order_deadlines")
        del order["expiration_time"]
    with pytest.raises(SafetyViolationError, match="lifetime|deadline|settlement|changed pilot fill"):
        trader._reconcile_account()
    assert not trader._ready
    count = trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0]
    assert count == int(problem=="changed-time")


def test_pilot_rejects_hard_link_to_shared_ledger(settings,tmp_path):
    settings.db_path.touch()
    alias = tmp_path/"linked.sqlite"
    alias.hardlink_to(settings.db_path)
    with pytest.raises(SafetyViolationError,match="isolated ledger"):
        demo_settings(settings,alias)


def test_signing_disconnect_cannot_reach_transport(settings):
    from research.dispatch_gap import probe
    result = probe()
    assert result["local_posts_after_disconnect"]==0 and result["states"]==["FAILED"]
    assert "account reconciliation" in result["block"]


def test_guarded_restart_restores_only_verified_watches_and_cancels_on_disconnect(pilot):
    from research.dispatch_gap import ready
    trader, exchange = pilot
    trader._submit_order_idempotent(**proposal())
    with PilotTrader(trader.settings,require_stream=True) as new:
        exchange.attach(new)
        with pytest.raises(SafetyViolationError,match="account reconciliation"):
            new._reconcile_account()
        assert not new._ready
        sup = new.ws_supervisor
        ready(sup,TK)
        new._reconcile_account()
        assert new._risk=={TK:Decimal(".80")}
        assert sup.toxic_watcher.watched_order_ids()=={"shadow-1"}
        sup.ws_client._lose_protection()
        assert not new.demo_client.list_orders() and sup.stats()["confirmed_cancels"]==1
        with pytest.raises(SafetyViolationError,match="account reconciliation"):
            new._reconcile_account()
        ready(sup,TK)
        new._reconcile_account()
        assert not new._risk and not sup.toxic_watcher.watched_order_ids()


def test_corrupt_deadline_prevents_restart_watch(pilot):
    from research.dispatch_gap import ready
    trader,exchange=pilot
    trader._submit_order_idempotent(**proposal())
    exchange.orders["shadow-1"]["expiration_time"] = (datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
    with PilotTrader(trader.settings,require_stream=True) as new:
        exchange.attach(new)
        ready(new.ws_supervisor,TK)
        with pytest.raises(SafetyViolationError,match="deadline"):
            new._reconcile_account()
        assert not new._ready and not new.ws_supervisor.toxic_watcher.watches()


@pytest.mark.parametrize("change",["same_mid","disconnect","kill","settings","fill","ok"])
def test_guarded_live_price_check_after_signing(pilot,change,monkeypatch):
    from research.dispatch_gap import ready
    import asyncio
    import time
    trader,exchange=pilot
    with PilotTrader(trader.settings,require_stream=True) as new:
        exchange.attach(new)
        sup=new.ws_supervisor
        ready(sup,TK)
        new._reconcile_account()
        new._cycle_terms=trader._cycle_terms.copy()
        new._cycle_weather=trader._cycle_weather.copy()
        monkeypatch.setattr(new.demo_public,"get_market",trader.demo_public.get_market)
        sign=new.demo_client._auth_headers
        def race(method,path):
            headers=sign(method,path)
            if method!="POST":
                return headers
            if change=="same_mid":
                asyncio.run(sup.ws_client._dispatch_message(dict(type="orderbook_snapshot",sid=1,seq=2,
                    sending_ts_ms=int(time.time()*1000),msg=dict(market_ticker=TK,yes=[[11,3]],no=[[79,8]]))))
            elif change=="disconnect":
                sup.ws_client._lose_protection()
            elif change=="kill":
                new.settings.safety.kill_switch=True
            elif change=="settings":
                new.settings.strategy.allow_taker=True
            elif change=="fill":
                asyncio.run(sup.ws_client._dispatch_message(dict(type="fill",sid=4,
                    msg=dict(order_id="other",trade_id="fill",market_ticker=TK))))
            return headers
        monkeypatch.setattr(new.demo_client,"_auth_headers",race)
        if change=="ok":
            new._submit_order_idempotent(**proposal())
            assert len(exchange.requests)==1 and sup.stats()["watched_orders"]==1
            sup.ws_client._lose_protection()
            assert not new.demo_client.list_orders() and sup.stats()["confirmed_cancels"]==1
        else:
            with pytest.raises(SafetyViolationError):
                new._submit_order_idempotent(**proposal())
            assert not exchange.requests and not new._ready


@pytest.mark.parametrize("clock",["wall","elapsed","regression"])
def test_stale_account_snapshot_cannot_send_even_with_refreshed_quote(pilot,clock):
    trader,ex=pilot
    mono,wall=trader._account_started
    trader._account_started=(mono-61 if clock=="elapsed" else mono,
                             wall-61 if clock=="wall" else wall+5 if clock=="regression" else wall)
    with pytest.raises(SafetyViolationError,match="Account snapshot expired"):
        trader._submit_order_idempotent(**proposal())
    assert not ex.requests and not trader._ready and trader._account_session is None
    assert not trader.storage.get_pending_order_intents()
    trader._reconcile_account()
    trader._submit_order_idempotent(**proposal(cycle_bucket="fresh"))
    assert len(ex.requests)==1


def test_paused_read_only_reconciliation_cannot_authorize_after_reopening(pilot,monkeypatch):
    trader,ex=pilot
    active=trader.demo_client.is_trading_active
    monkeypatch.setattr(trader.demo_client,"is_trading_active",lambda **kw:False)
    assert trader._reconcile_account()[0]==100
    monkeypatch.setattr(trader.demo_client,"is_trading_active",active)
    with pytest.raises(SafetyViolationError,match="Reconcile account"):
        trader._submit_order_idempotent(**proposal())
    assert not ex.requests
