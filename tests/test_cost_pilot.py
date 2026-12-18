"""Real production branch, disposable ledger, ephemeral key and in-memory transport only."""

import json
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from email.utils import formatdate
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pilot_station_fixture import seed_weather
from test_pilot100_demo import (
    TK,
    proposal,
    settings,  # noqa: F401
)

from kalshi_weather import cli, trial100
from kalshi_weather.config import LIVE_PRODUCTION_CONFIRM_PHRASE, SafetyLimits
from kalshi_weather.demo_trader import _pricing_snapshot
from kalshi_weather.pilot100 import cost_evidence as ev
from kalshi_weather.pilot100 import cost_pilot as cp
from kalshi_weather.pilot100.demo import PilotTrader
from kalshi_weather.pilot100.demo_test import PaperExchange
from kalshi_weather.safety import OrderSafetyContext
from kalshi_weather.safety import SafetyViolationError as Block
from kalshi_weather.storage import WeatherStorage
from kalshi_weather.ws_protection import REQUIRED


@pytest.fixture
def setup(settings, tmp_path, monkeypatch):  # noqa: F811
    settings.private_key_path.chmod(0o600)
    settings.trading_base_url = settings.market_data_base_url = cp.PRODUCTION
    settings.safety = SafetyLimits(_env_file=Path(__file__).resolve().parents[1] / ".env.cost.example")
    settings.safety.trading_env = "production"
    settings.safety.live_production_confirmation = LIVE_PRODUCTION_CONFIRM_PHRASE
    settings.db_path = tmp_path / "experiment.sqlite"
    cfg = cp.profile(settings)
    with WeatherStorage(cfg.db_path) as st:
        st.conn.execute(
            """INSERT INTO series(ticker,fee_type,fee_multiplier,updated_at)
                           VALUES ('KXHIGHNY','quadratic',1,?)""",
            (datetime.now(UTC).isoformat(),),
        )
        seed_weather(st.conn)
    exchange = PaperExchange(max_contracts=133)
    calls = []

    def handle(request):
        calls.append(request.method)
        response = exchange.handle(request)
        response.headers["Date"] = formatdate(usegmt=True)
        return response

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda self, url: transport)
    monkeypatch.setattr(cp.account_review.ReviewClient, "_pace", lambda self: None)
    monkeypatch.setattr(cp, "check_clock_sync", lambda **kw: SimpleNamespace(healthy=True))
    return cfg, exchange, calls


def boot(setup, monkeypatch):
    cfg, _ex, _calls = setup
    t = cp.CostPilotTrader(cfg)
    monkeypatch.setattr(t, "_region", lambda tk: "east")
    sup = t.ws_supervisor
    monkeypatch.setattr(sup, "stats", lambda: {"running": True, "unresolved_cancels": 0})
    t.demo_client._min_interval = 0
    guard = sup.protection
    for sid, ch in enumerate(sorted(REQUIRED), 1):
        guard.before({"type": "subscribed", "msg": {"channel": ch, "sid": sid}})
    guard.before(
        {"type": "orderbook_snapshot", "msg": {"market_ticker": TK}, "seq": 1, "sid": guard.depth_sid()}
    )
    guard.publish(
        SimpleNamespace(
            best_yes_bid=0.10,
            best_yes_ask=0.22,
            market_ticker=TK,
            yes_bids=True,
            no_bids=True,
            mid_price=0.16,
        ),
        int(time.time() * 1000),
    )
    monkeypatch.setattr(t.demo_public, "list_markets", lambda **kw: [{"ticker": TK}])
    monkeypatch.setattr(sup, "start", lambda **kw: None)
    monkeypatch.setattr(t.storage, "get_active_series_tickers", lambda: ["KXHIGHNY"])
    t.subscribe()
    t._reconcile_account()
    event = TK.rsplit("-", 1)[0]
    cutoff = datetime.now(UTC)
    close = (cutoff + timedelta(hours=5)).isoformat()
    mkts = {
        event + "-" + suffix: {
            "ticker": event + "-" + suffix,
            "event_ticker": event,
            "status": "active",
            "yes_bid_dollars": ".10",
            "yes_ask_dollars": ".22",
            "close_time": close,
            "strike_type": kind,
            "floor_strike": lo,
            "cap_strike": hi,
        }
        for suffix, kind, lo, hi in [
            ("T50", "less", None, 50),
            ("B50.5", "between", 50, 51),
            ("T51", "greater", 51, None),
        ]
    }
    monkeypatch.setattr(t.demo_public, "get_market", lambda tk: mkts[tk].copy())
    monkeypatch.setattr(
        t.demo_public._http,
        "get_json",
        lambda path: {"series": {"ticker": "KXHIGHNY", "fee_type": "quadratic", "fee_multiplier": 1}},
    )
    with _pricing_snapshot(t.storage.conn, cutoff) as weather:
        t._price_weather_events(weather, {"KXHIGHNY": list(mkts.values())}, {"KXHIGHNY": ("quadratic", 1)})
    assert TK in json.loads(t._cost_snapshot)["model"]
    return t


def test_no_profit_sample_production_path_with_simulated_exchange(setup, monkeypatch):
    cfg, ex, calls = setup
    assert not cp.issues(cfg)
    assert cp.verify_inventory(cfg)["matching_scans"] == 2
    assert set(calls) == {"GET"}
    with pytest.raises(Block):
        PilotTrader(cfg)
    with boot(setup, monkeypatch) as t:
        t._submit_order_idempotent(**proposal())
        assert len(ex.requests) == 1 and ex.requests[0]["post_only"]
        assert ex.requests[0]["side"] == "ask" and ex.requests[0]["cancel_order_on_pause"]
        assert len(ev.verify(t.storage.conn)) == 1
        assert t.storage.conn.execute("SELECT trading_env FROM demo_orders").fetchone()[0] == "production"
        ex.cash = "99.20"
        t._reconcile_account()
        assert t._risk[TK] == D(".8")
        assert t.cancel_all_resting_orders().canceled == 1
        ex.cash = "100"
        t._reconcile_account()
        assert not t._risk
        cp.verify_inventory(cfg)
        ex.orders.clear()
        with pytest.raises(Block):
            t._reconcile_account()
        assert calls.count("POST") == 1


@pytest.mark.parametrize(
    "reason", ["disconnected", "stale", "cash", "halt", "fee", "terms", "age", "unverified"]
)
def test_dispatch_blocks(setup, monkeypatch, reason):
    cfg, _ex, calls = setup
    with boot(setup, monkeypatch) as t:
        if reason == "disconnected":
            t.ws_supervisor.protection.reset()
        if reason == "stale":
            t._clock_checked = (0, 0)
        if reason == "cash":
            t._cash = D(".79")
        if reason == "halt":
            trial100.record_halt(t.storage.conn, RuntimeError())
        if reason == "fee":
            monkeypatch.setattr(
                t.demo_public._http,
                "get_json",
                lambda path: {
                    "series": {
                        "ticker": "KXHIGHNY",
                        "fee_type": "quadratic_with_maker_fees",
                        "fee_multiplier": 1,
                    }
                },
            )
        if reason == "terms":
            t._cycle_terms.clear()
        if reason == "age":
            cfg.safety.max_obs_age_minutes = 999
        if reason == "unverified":
            t._inventory_verified = False
        with pytest.raises(Block):
            t._submit_order_idempotent(**proposal())
        assert "POST" not in calls


def test_cost_receipts_and_tampering(setup, monkeypatch):
    _cfg, ex, _calls = setup
    with boot(setup, monkeypatch) as t:
        t._submit_order_idempotent(**proposal())
        order = ex.orders["shadow-1"]
        order.update(status="executed", fill_count_fp="1", remaining_count_fp="0")
        ex.positions = [{"ticker": TK, "position_fp": "-1"}]
        ex.cash = "99.20"
        ex.fills = [
            {
                "ticker": TK,
                "order_id": "shadow-1",
                "fill_id": "f1",
                "book_side": "ask",
                "side": "no",
                "action": "buy",
                "yes_price_dollars": ".20",
                "no_price_dollars": ".80",
                "count_fp": "1",
                "fee_cost": "0",
                "is_taker": False,
                "created_time": order["created_time"],
            }
        ]
        t._reconcile_account()
        report = ev.report(t.storage.conn)
        assert D(report["contracts"]) == 1 and D(report["midpoint_shortfall_dollars"]) == D("-.04")
        assert report["five_minute_net_dollars"] is None
        t.storage.conn.execute("UPDATE cost_inputs SET body='{}'")
        with pytest.raises(Block, match="corrupt"):
            t._reconcile_account()


def test_demo_ledger_and_unverified_production_balance_refused(setup):
    cfg, ex, calls = setup
    ex.cash = "99.99"
    with pytest.raises(Block, match="unused"):
        cp.verify_inventory(cfg)
    with WeatherStorage(cfg.db_path) as st:
        st.upsert_demo_order(
            {
                "order_id": "prior",
                "client_order_id": "else",
                "market_ticker": TK,
                "side": "ask",
                "price": 0.2,
                "count": 1,
                "fill_count": 0,
                "remaining_count": 0,
                "status": "canceled",
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
    with pytest.raises(Block, match="Foreign"):
        cp.CostPilotTrader(cfg)
    assert set(calls) == {"GET"}


def test_cli_default_never_trades(setup, monkeypatch, capsys):
    cfg, _ex, calls = setup
    monkeypatch.setattr(cli, "BotSettings", lambda: cfg)
    assert cli.main(["cost-pilot", "--execute"]) == 2
    assert not calls and not json.loads(capsys.readouterr().out)["live_authorized"]


def test_restart_rechecks_order_and_cash_then_drains(setup, monkeypatch):
    _cfg, ex, calls = setup
    with boot(setup, monkeypatch) as t:
        t._submit_order_idempotent(**proposal())
        t.ws_supervisor.unregister_resting_order("shadow-1")  # abrupt host loss
    ex.cash = "99.20"
    with boot(setup, monkeypatch) as restarted:
        assert restarted._risk == {TK: D(".80")}
        assert "shadow-1" in restarted.ws_supervisor.toxic_watcher.watched_order_ids()
        assert restarted.drain().canceled == 1
        assert calls.count("POST") == calls.count("DELETE") == 1
        with pytest.raises(Block):
            restarted._submit_order_idempotent(**proposal(cycle_bucket="again"))


@pytest.mark.parametrize("fault", ["missing", "changed", "race"])
def test_shutdown_cannot_confirm_lost_or_conflicting_cancel(setup, monkeypatch, fault):
    cfg, ex, calls = setup
    with boot(setup, monkeypatch) as t:
        t._submit_order_idempotent(**proposal())
        original = ex.handle

        def cancel(request):
            result = original(request)
            if request.method == "DELETE":
                if fault == "missing":
                    ex.orders.clear()
                elif fault == "changed":
                    ex.orders["shadow-1"]["client_order_id"] = "other"
                else:
                    order = ex.orders["shadow-1"]
                    order.update(fill_count_fp=".25")
                    ex.fills = [
                        {
                            "ticker": TK,
                            "order_id": "shadow-1",
                            "fill_id": "last",
                            "book_side": "ask",
                            "side": "no",
                            "action": "buy",
                            "yes_price_dollars": ".2",
                            "no_price_dollars": ".8",
                            "count_fp": ".25",
                            "fee_cost": ".01",
                            "is_taker": False,
                            "created_time": order["created_time"],
                        }
                    ]
            return result

        monkeypatch.setattr(ex, "handle", cancel)
        with pytest.raises(Block):
            t.drain()
        with pytest.raises(Block, match="Manual review"):
            trial100.require_running(t.storage.conn)
        if fault == "race":
            assert ev.observed(t.storage.conn) == {"observed_fills": 1, "observed_fee_dollars": "0.01"}
            report = cp.offline_report(cfg.db_path)
            assert report["halted"] and report["observed_fee_dollars"] == "0.01"
    with pytest.raises(Block, match="Manual review"):
        cp.CostPilotTrader(cfg)
    assert calls.count("POST") == 1


def test_lost_ack_is_never_reposted(setup, monkeypatch):
    _cfg, ex, calls = setup
    with boot(setup, monkeypatch) as t:
        original = ex.handle

        def drop(request):
            result = original(request)
            if request.method == "POST":
                raise httpx.ReadTimeout("lost", request=request)
            return result

        monkeypatch.setattr(ex, "handle", drop)
        with pytest.raises(httpx.ReadTimeout):
            t._submit_order_idempotent(**proposal())
        assert t.storage.get_pending_order_intents(trading_env="production")
        with pytest.raises(Block):
            t._submit_order_idempotent(**proposal(cycle_bucket="retry"))
        assert t.drain().canceled == 1
        assert calls.count("POST") == 1


def test_hiding_future_records_detects_input_drift_and_restores_connection(setup, monkeypatch):
    _cfg, _ex, calls = setup
    with boot(setup, monkeypatch) as t:
        db = t.storage.conn
        stamp = (datetime.now(UTC) + timedelta(days=1)).isoformat()
        db.execute("UPDATE nws_observations SET fetched_at=?", (stamp,))
        db.commit()

        def leaked(reader, *a):
            return db.execute("SELECT count(*) FROM nws_observations").fetchone()[0], {}, {}, []

        t._cycle_weather.clear()
        t._cycle_terms.clear()
        with (
            _pricing_snapshot(db, datetime.now(UTC)) as weather,
            pytest.raises(Block, match="later receipts"),
        ):
            ev.capture(t, leaked, weather, {}, {})
        assert db.execute("SELECT COUNT(*) FROM nws_observations").fetchone()[0] == 1
        assert not db.execute("SELECT * FROM sqlite_temp_master WHERE type='view'").fetchall()
        assert "POST" not in calls


def test_prepare_copies_no_demo_rows_and_refuses_replacement(setup, tmp_path):
    from kalshi_weather.pilot100.prepare_cost import prepare

    cfg, _ex, _calls = setup
    with WeatherStorage(cfg.db_path) as st:
        st.upsert_demo_order(
            {
                "order_id": "demo",
                "client_order_id": "demo",
                "market_ticker": TK,
                "side": "ask",
                "price": 0.2,
                "count": 1,
                "fill_count": 0,
                "remaining_count": 0,
                "status": "canceled",
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
    destination = tmp_path / "clean.sqlite"
    assert prepare(cfg.db_path, destination)["copied"]["station_mappings"] == 1
    with WeatherStorage(destination, read_only=True) as st:
        cp.check_ledger(st.conn)
        assert not st.conn.execute("SELECT 1 FROM demo_orders").fetchone()
    with pytest.raises(Block):
        prepare(cfg.db_path, destination)
    with WeatherStorage(cfg.db_path, read_only=True) as st:
        assert st.conn.execute("SELECT COUNT(*) FROM demo_orders").fetchone()[0] == 1


def test_read_only_cli_rejects_archived_activity_and_never_dispatches(setup, monkeypatch, capsys):
    cfg, ex, calls = setup
    monkeypatch.setattr(cli, "load_settings", lambda path: cfg)
    args = ["--env-file", "isolated.env", "cost-pilot", "--verify-account"]
    assert cli.main(args) == 0
    review = json.loads(capsys.readouterr().out)
    assert review["account_verified"] and review["inventory"]["matching_scans"] == 2
    assert not review["profitability_required"] and not review["live_authorized"]
    ex.archive["orders"] = [{"order_id": "foreign", "client_order_id": "x", "status": "canceled"}]
    assert cli.main(args) == 2
    assert set(calls) == {"GET"}


@pytest.mark.parametrize("kind", ["kill", "tighter", "overfunded", "depleted"])
def test_funded_boundaries(setup, monkeypatch, kind):
    cfg, ex, _calls = setup
    with boot(setup, monkeypatch) as t:
        if kind == "kill":
            cfg.safety.kill_switch = True
        elif kind == "tighter":
            cfg.safety.max_open_exposure_dollars = 0.50
        elif kind == "depleted":
            t._cash = t._settled = D("79.99")
        n = {"overfunded": 126, "depleted": 100}.get(kind, 1)
        with pytest.raises(Block):
            t._submit_order_idempotent(
                **proposal(contracts=n, safety_ctx=OrderSafetyContext(n, n * 0.8, 0, 0, 0))
            )
        assert not ex.requests


def test_entire_funding_can_rest_and_cancel(setup, monkeypatch):
    cfg, ex, _ = setup
    with boot(setup, monkeypatch) as t:
        t._gross = D(23)
        t._submit_order_idempotent(
            **proposal(contracts=125, safety_ctx=OrderSafetyContext(125, 100, 0, 0, 0))
        )
        assert ex.requests[0]["count"] == "125.00"
        ex.cash = "0"
        t._reconcile_account()
        assert t._risk[TK] == 100 and t._cash == 0
        assert t.drain().canceled == 1
        ex.cash = "100"
        assert len(ev.verify(t.storage.conn)) == 1
    cp.verify_inventory(cfg)


def test_preintent_price_change_skips_only_that_quote_and_stop_never_double_cancels(setup, monkeypatch):
    _, _, calls = setup
    with boot(setup, monkeypatch) as t:
        guard = t.ws_supervisor.protection
        current = guard.require
        monkeypatch.setattr(guard, "require", lambda tk: (0.11, 0.21))
        with pytest.raises(Block, match="disagree"):
            t._submit_order_idempotent(**proposal())
        assert t._ready and t._snapshot and not ev.verify(t.storage.conn)
        assert "POST" not in calls
        monkeypatch.setattr(guard, "require", current)
        t._submit_order_idempotent(**proposal())
        assert t.cancel_all_resting_orders().canceled == 1
        assert not t.ws_supervisor.toxic_watcher.watched_order_ids()
        guard.close()
        t.ws_supervisor._check_watches()
        assert calls.count("DELETE") == 1


def test_large_partial_fill_survives_restart_and_cancel(setup, monkeypatch):
    _, ex, calls = setup
    with boot(setup, monkeypatch) as t:
        t._submit_order_idempotent(**proposal(contracts=100, safety_ctx=OrderSafetyContext(100, 80, 0, 0, 0)))
        order = ex.orders["shadow-1"]
        order.update(fill_count_fp="30", remaining_count_fp="70")
        ex.positions = [{"ticker": TK, "position_fp": "-30"}]
        ex.cash = "20"
        ex.fills = [
            {
                "ticker": TK,
                "order_id": "shadow-1",
                "fill_id": str(i),
                "book_side": "ask",
                "side": "no",
                "action": "buy",
                "yes_price_dollars": ".20",
                "no_price_dollars": ".80",
                "count_fp": str(i),
                "fee_cost": "0",
                "is_taker": False,
                "created_time": order["created_time"],
            }
            for i in (10, 20)
        ]
        t._reconcile_account()
        assert t._risk[TK] == 80
        t.ws_supervisor.unregister_resting_order("shadow-1")
    with boot(setup, monkeypatch) as t:
        assert t._cash == 20 and t._risk[TK] == 80
        assert t.cancel_all_resting_orders().canceled == 1
        ex.cash = "76"
        t._reconcile_account()
        assert t._cash == 76 and t._risk[TK] == 24
        report = ev.report(t.storage.conn)
        assert D(report["contracts"]) == 30 and D(report["midpoint_shortfall_dollars"]) == D("-1.20")
        assert calls.count("POST") == calls.count("DELETE") == 1
        ex.positions = []
        ex.settlements = [
            {
                "ticker": TK,
                "market_result": "yes",
                "no_count_fp": "30",
                "yes_count_fp": "0",
                "no_total_cost_dollars": "24",
                "yes_total_cost_dollars": "0",
                "revenue_dollars": "0",
                "fee_cost": "0",
                "settled_time": datetime.now(UTC).isoformat(),
            }
        ]
        t._reconcile_account()
        assert t._gross == 24 and t._cash == t._settled == 76 and not t._risk
        t._budget(("next", D(76), True))
        with pytest.raises(Block):
            t._budget(("next", D("76.01"), True))


def test_profile_keeps_explicit_operator_limits(setup):
    cfg, _, _ = setup
    cfg.safety.max_open_exposure_dollars = 75
    assert cp.profile(cfg).safety.max_open_exposure_dollars == 75
    cfg.safety.max_open_exposure_dollars = 101
    assert "invalid_max_open_exposure_dollars" in cp.issues(cp.profile(cfg))


def test_production_reconcile_accepts_gross_balance_and_rejects_unexplained_debit(setup, monkeypatch):
    _, ex, _ = setup
    with boot(setup, monkeypatch) as t:
        t._submit_order_idempotent(**proposal())
        # Kalshi V2 /portfolio/balance reports gross settled cash without deducting resting orders.
        ex.cash = "100"
        t._reconcile_account()
        assert t._risk[TK] == D("0.80") and t._cash == D("99.20")
        ex.cash = "99.99"
        with pytest.raises(Block, match="Cash mismatch"):
            t._reconcile_account()
