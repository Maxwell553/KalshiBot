"""Deterministic offline fault-audit tests for PilotTrader and DemoTrader submit/restart risk paths.

No network, no live/demo exchange writes, no real credentials, and no shared DB access.
All tests run against isolated `tmp_path` SQLite databases and in-memory HTTP transports.

Recovered failures now assert that new risk is blocked and owned orders are canceled.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from unittest.mock import MagicMock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
import httpx
import pytest

from pilot_station_fixture import seed_weather

from kalshi_weather.config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.pilot100.demo import PilotTrader, demo_settings
from kalshi_weather.pilot100.demo_test import PaperExchange
from kalshi_weather.safety import OrderSafetyContext, SafetyViolationError
from kalshi_weather.strategy import TradeProposal
from kalshi_weather.weather_open_meteo import DailyMemberSummary

TK = "KXHIGHNY-26DEC17-T50"
TK2 = "KXHIGHNY-26DEC17-T51"
STAMP = "2026-12-16T10:00:00Z"


@pytest.fixture
def base_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pem = tmp_path / "ephemeral.pem"
    pem.write_bytes(
        Ed25519PrivateKey.generate().private_bytes(
            Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()
        )
    )
    return BotSettings(
        _env_file=None,
        api_key_id="offline-audit-key",
        private_key_path=pem,
        db_path=tmp_path / "shared.sqlite",
    )


def _setup_pilot(settings: BotSettings, db_path, monkeypatch, *, min_cash_reserve: float | None = None):
    cfg = demo_settings(settings, db_path)
    if min_cash_reserve is not None:
        cfg = cfg.model_copy(
            update={"safety": cfg.safety.model_copy(update={"min_cash_reserve_dollars": min_cash_reserve})}
        )
    trader = PilotTrader(cfg)
    ex = PaperExchange()
    ex.attach(trader)
    trader.storage.conn.execute(
        """
        INSERT INTO series(ticker, fee_type, fee_multiplier, updated_at)
        VALUES ('KXHIGHNY', 'quadratic', 1, ?)
        """,
        (STAMP,),
    )
    trader.storage.conn.commit()
    monkeypatch.setattr(trader, "_region", lambda _: "NORTHEAST")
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
    return trader, ex


def _proposal(**updates):
    base = dict(
        ticker=TK,
        series_ticker="KXHIGHNY",
        side="ask",
        contracts=1,
        yes_price=0.20,
        post_only=True,
        safety_ctx=OrderSafetyContext(1, 0.80, 0.0, 0, 0.0),
        cycle_bucket="20261216T1200",
    )
    base.update(updates)
    return base


def test_failed_intent_cannot_retry_and_fresh_timeout_is_cancelable(
    base_settings, tmp_path, monkeypatch
):
    trader, ex = _setup_pilot(base_settings, tmp_path / "fault1.sqlite", monkeypatch)
    try:
        # Attempt 1: Exchange rejects with HTTP 400 (e.g. post_only crossed).
        # DemoTrader._submit_order_idempotent marks the order_intents row FAILED.
        orig_handle = ex.handle
        attempt = {"n": 0}

        def flaky_handle(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
                attempt["n"] += 1
                if attempt["n"] == 1:
                    return httpx.Response(400, json={"error": "post_only_rejected"})
                # Attempt 2: Exchange ACCEPTS the order (resting live!) but response times out.
                orig_handle(request)
                raise httpx.ReadTimeout("simulated timeout after exchange accept", request=request)
            return orig_handle(request)

        trader.demo_client._client.close()
        trader.demo_client._client = httpx.Client(transport=httpx.MockTransport(flaky_handle))

        with pytest.raises(httpx.HTTPStatusError):
            trader._submit_order_idempotent(**_proposal())

        row1 = trader.storage.conn.execute(
            "SELECT state, order_id FROM order_intents WHERE trading_env='demo'"
        ).fetchone()
        assert tuple(row1) == ("FAILED", None)

        # Reconcile succeeds (no orders on exchange, no PENDING intents), restoring _ready.
        trader._reconcile_account()

        with pytest.raises(RuntimeError, match="Duplicate order intent"):
            trader._submit_order_idempotent(**_proposal())
        assert attempt["n"] == 1 and not ex.orders
        trader._reconcile_account()
        # A fresh decision is allowed, but its lost response must leave a pending record.
        with pytest.raises(httpx.ReadTimeout):
            trader._submit_order_idempotent(**_proposal(cycle_bucket="fresh"))
        assert ex.orders["shadow-1"]["status"] == "resting"
        assert len(trader.storage.get_pending_order_intents()) == 1
        with PilotTrader(trader.settings) as restarted:
            ex.attach(restarted)
            with pytest.raises(SafetyViolationError, match="Unresolved"):
                restarted._reconcile_account()
            cancel_res = restarted.cancel_all_resting_orders(reason="emergency")
            assert cancel_res.attempted == cancel_res.canceled == 1
            assert ex.orders["shadow-1"]["status"] == "canceled"
            ex.orders["shadow-1"]["fill_count_fp"] = ".25"
            with pytest.raises(SafetyViolationError, match="Unresolved"):
                restarted._reconcile_account()
            assert len(restarted.storage.get_pending_order_intents()) == 1
            ex.orders["shadow-1"]["fill_count_fp"] = "0"
            restarted._reconcile_account()
            assert not restarted.storage.get_pending_order_intents()
            assert restarted._ready and not restarted._risk and restarted._cash == Decimal("100")
            assert len(ex.requests) == 1
    finally:
        trader.close()


def test_unexplained_balance_debit_is_not_assumed_to_be_resting_collateral(
    base_settings, tmp_path, monkeypatch
):
    trader, ex = _setup_pilot(base_settings, tmp_path / "fault2a.sqlite", monkeypatch)
    try:
        trader._submit_order_idempotent(**_proposal())
        # _submit_order_idempotent itself deducted $0.80 resting collateral from _cash:
        assert trader._cash == Decimal("99.20")

        # Simulate a different balance convention. Do not silently accept a missing debit.
        ex.cash = "99.20"
        with PilotTrader(trader.settings) as restarted:
            ex.attach(restarted)
            with pytest.raises(SafetyViolationError, match="Cash mismatch"):
                restarted._reconcile_account()
    finally:
        trader.close()


def test_min_cash_reserve_enforced_after_restart_on_unreserved_cash(
    base_settings, tmp_path, monkeypatch
):
    # config_issues allows 80 <= min_cash_reserve_dollars < 100 (checks.py:34).
    trader, ex = _setup_pilot(
        base_settings, tmp_path / "fault2b.sqlite", monkeypatch, min_cash_reserve=98.50
    )
    try:
        # Order 1 ($0.80 resting) succeeds: in-memory _cash becomes $99.20.
        trader._submit_order_idempotent(**_proposal(ticker=TK))
        assert trader._cash == Decimal("99.20")

        # Order 2 ($0.80 resting) is properly blocked before restart ($99.20 - $0.80 = $98.40 < $98.50).
        with pytest.raises(SafetyViolationError, match="Cash reserve"):
            trader._submit_order_idempotent(**_proposal(ticker=TK2))

        with PilotTrader(trader.settings) as restarted:
            ex.attach(restarted)
            monkeypatch.setattr(restarted, "_region", lambda _: "NORTHEAST")
            monkeypatch.setattr(
                restarted.demo_public,
                "get_market",
                lambda tk: {
                    "ticker": tk,
                    "status": "active",
                    "yes_bid_dollars": "0.10",
                    "yes_ask_dollars": "0.22",
                    "close_time": (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat(),
                },
            )
            restarted._reconcile_account()
            assert restarted._cash == Decimal("99.20")
            with pytest.raises(SafetyViolationError, match="Cash reserve"):
                restarted._submit_order_idempotent(**_proposal(ticker=TK2))
            assert len(ex.orders) == 1
    finally:
        trader.close()


def test_gross_daily_budget_breach_cancels_resting_even_when_net_loss_is_smaller(
    base_settings, tmp_path, monkeypatch
):
    trader, ex = _setup_pilot(base_settings, tmp_path / "fault3.sqlite", monkeypatch)
    try:
        today_iso = datetime.now(timezone.utc).isoformat()
        # Submit 6 orders of $0.85 loss each (settled today -> $5.10 GROSS loss!)
        # plus 2 orders of $0.25 win each (settled today -> +$0.50 gain; NET loss = $4.60 < $5.00)
        # plus 1 LIVE resting order of $0.80 (total worst-case daily loss = $5.90 > $5.00!).
        loss_tickers = [f"KXHIGHNY-26DEC16-T{i}" for i in range(40, 46)]
        win_tickers = [f"KXHIGHNY-26DEC16-T{i}" for i in range(60, 62)]

        # Seed owned intents & exchange state directly via normal submit on separate mock rounds
        for idx, ltk in enumerate(loss_tickers):
            oid = f"loss-{idx}"
            coid = f"kwb-loss-{idx}"
            trader.storage.create_order_intent(
                client_order_id=coid,
                trading_env="demo",
                market_ticker=ltk,
                series_ticker="KXHIGHNY",
                side="ask",
                price=0.15,
                count=1,
                post_only=True,
                reduce_only=False,
                intent_key=f"{ltk}:ask:0.1500:1:L1:O:b-pilot100",
            )
            trader.storage.mark_order_intent_submitted(coid, oid)
            ex.orders[oid] = dict(
                order_id=oid,
                ticker=ltk,
                client_order_id=coid,
                status="executed",
                book_side="ask",
                side="no",
                action="sell",
                created_time=today_iso,
                initial_count_fp="1.00",
                remaining_count_fp="0.00",
                fill_count_fp="1.00",
                yes_price_dollars="0.15",
            )
            ex.fills.append(
                dict(
                    order_id=oid,
                    fill_id=f"fl-{idx}",
                    book_side="ask",
                    side="no",
                    action="sell",
                    ticker=ltk,
                    yes_price_dollars="0.15",
                    no_price_dollars="0.85",
                    count_fp="1.00",
                    fee_cost="0",
                    is_taker=False,
                    created_time=today_iso,
                )
            )
            ex.settlements.append(
                dict(
                    ticker=ltk,
                    market_result="yes",
                    no_count_fp="1.00",
                    yes_count_fp="0.00",
                    no_total_cost_dollars="0.85",
                    yes_total_cost_dollars="0.00",
                    revenue_dollars="0.00",
                    fee_cost="0.00",
                    settled_time=today_iso,
                )
            )

        for idx, wtk in enumerate(win_tickers):
            oid = f"win-{idx}"
            coid = f"kwb-win-{idx}"
            trader.storage.create_order_intent(
                client_order_id=coid,
                trading_env="demo",
                market_ticker=wtk,
                series_ticker="KXHIGHNY",
                side="ask",
                price=0.25,
                count=1,
                post_only=True,
                reduce_only=False,
                intent_key=f"{wtk}:ask:0.2500:1:L1:O:b-pilot100",
            )
            trader.storage.mark_order_intent_submitted(coid, oid)
            ex.orders[oid] = dict(
                order_id=oid,
                ticker=wtk,
                client_order_id=coid,
                status="executed",
                book_side="ask",
                side="no",
                action="sell",
                created_time=today_iso,
                initial_count_fp="1.00",
                remaining_count_fp="0.00",
                fill_count_fp="1.00",
                yes_price_dollars="0.25",
            )
            ex.fills.append(
                dict(
                    order_id=oid,
                    fill_id=f"fw-{idx}",
                    book_side="ask",
                    side="no",
                    action="sell",
                    ticker=wtk,
                    yes_price_dollars="0.25",
                    no_price_dollars="0.75",
                    count_fp="1.00",
                    fee_cost="0",
                    is_taker=False,
                    created_time=today_iso,
                )
            )
            ex.settlements.append(
                dict(
                    ticker=wtk,
                    market_result="no",
                    no_count_fp="1.00",
                    yes_count_fp="0.00",
                    no_total_cost_dollars="0.75",
                    yes_total_cost_dollars="0.00",
                    revenue_dollars="1.00",
                    fee_cost="0.00",
                    settled_time=today_iso,
                )
            )

        # Add one LIVE resting order ($0.80 collateral)
        coid_live = "kwb-live-rest"
        trader.storage.create_order_intent(
            client_order_id=coid_live,
            trading_env="demo",
            market_ticker=TK,
            series_ticker="KXHIGHNY",
            side="ask",
            price=0.20,
            count=1,
            post_only=True,
            reduce_only=False,
            intent_key=f"{TK}:ask:0.2000:1:L1:O:b-pilot100",
        )
        trader.storage.mark_order_intent_submitted(coid_live, "live-1")
        ex.orders["live-1"] = dict(
            order_id="live-1",
            ticker=TK,
            client_order_id=coid_live,
            status="resting",
            book_side="ask",
            side="yes",
            action="sell",
            created_time=datetime.now(timezone.utc).isoformat(),
            initial_count_fp="1.00",
            remaining_count_fp="1.00",
            fill_count_fp="0.00",
            yes_price_dollars="0.20",
        )
        from kalshi_weather.pilot100 import deadlines
        for order in ex.orders.values():
            end = int(datetime.fromisoformat(order["created_time"]).timestamp()) + 900
            deadlines.remember(trader.storage.conn, order["client_order_id"], order["ticker"], end)
            order["expiration_time"] = datetime.fromtimestamp(end, timezone.utc).isoformat()
            order.update(maker_fees_dollars="0", taker_fees_dollars="0", cancel_order_on_pause=True)
            with trader.storage.conn as db:
                db.execute("UPDATE order_intents SET created_at=? WHERE client_order_id=?",
                           (order["created_time"], order["client_order_id"]))
            trader.storage.upsert_demo_order(dict(
                order_id=order["order_id"], client_order_id=order["client_order_id"],
                market_ticker=order["ticker"], series_ticker="KXHIGHNY", side="ask",
                price=order["yes_price_dollars"], count=1, status="resting", remaining_count=1))
        # Net settled PnL = -5.10 + 0.50 = -4.60 -> settled cash = 95.40
        ex.cash = "95.40"

        # Avoid network refreshes in run_cycle; keep DB series active so run_cycle reaches circuit breaker
        monkeypatch.setattr(trader.storage, "get_active_series_tickers", lambda: ["KXHIGHNY"])
        monkeypatch.setattr(trader.demo_public, "list_markets", lambda **kw: [])
        monkeypatch.setattr(trader, "_refresh_live_asos_metars", lambda: 0)
        monkeypatch.setattr(trader, "_refresh_highres_conus_forecasts", lambda: 0)
        monkeypatch.setattr(trader, "_refresh_live_nws_forecasts", lambda: 0)
        monkeypatch.setattr(trader, "_refresh_live_mos_bulletins", lambda: 0)

        with pytest.raises(SafetyViolationError, match="Daily loss budget"):
            trader.run_cycle()
        assert trader._gross == Decimal("5.10")
        assert not trader._ready
        assert ex.orders["live-1"]["status"] == "canceled"
    finally:
        trader.close()


def test_demo_history_error_cannot_expire_pending_intent(base_settings):
    with DemoTrader(base_settings, dry_run=True) as trader:
        mock_client = MagicMock()
        mock_client.base_url = DEFAULT_DEMO_TRADING_BASE_URL
        mock_client.get_balance.return_value = MagicMock(
            balance_dollars=100.0, portfolio_value_dollars=0.0
        )
        mock_client.get_positions.return_value = []
        mock_client.get_fills.return_value = []
        mock_client.get_settlements.return_value = []

        def list_orders_side_effect(*, status="resting", **kw):
            if status is None:
                raise RuntimeError("transient 502 on list_orders(status=None)")
            return []

        mock_client.list_orders.side_effect = list_orders_side_effect
        mock_client.create_order.return_value = {
            "order_id": "dup-order-2",
            "fill_count_fp": "0.00",
            "remaining_count_fp": "1.00",
            "status": "resting",
        }
        trader.demo_client = mock_client

        # Seed a crash-interrupted PENDING intent older than 120s (e.g. filled IOC/maker on exchange)
        coid = trader.storage.make_deterministic_client_order_id(
            trading_env="demo",
            market_ticker=TK,
            side="ask",
            price=0.20,
            contracts=1,
            cycle_bucket="20261216T1200",
        )
        trader.storage.create_order_intent(
            client_order_id=coid,
            trading_env="demo",
            market_ticker=TK,
            series_ticker="KXHIGHNY",
            side="ask",
            price=0.20,
            count=1,
            post_only=True,
            reduce_only=False,
            intent_key="test-key",
        )
        old_ts = (datetime.now(timezone.utc) - timedelta(seconds=180)).strftime("%Y-%m-%dT%H:%M:%SZ")
        trader.storage.conn.execute(
            "UPDATE order_intents SET created_at=? WHERE client_order_id=?",
            (old_ts, coid),
        )
        trader.storage.conn.commit()

        # Run restart reconciliation while list_orders(status=None) fails:
        trader._reconcile_account()

        assert trader._last_reconciliation_ok is False
        assert len(trader.storage.get_pending_order_intents()) == 1
        with pytest.raises(RuntimeError, match="Duplicate order intent"):
            trader._submit_order_idempotent(**_proposal())
        mock_client.create_order.assert_not_called()


def test_pilot_cycle_cancels_ambiguous_order_after_lost_response(
    base_settings, tmp_path, monkeypatch
):
    trader, ex = _setup_pilot(base_settings, tmp_path / "fault5.sqlite", monkeypatch)
    try:
        orig_handle = ex.handle

        def timeout_after_accept(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.endswith("/portfolio/events/orders"):
                orig_handle(request)
                raise httpx.ReadTimeout("timeout after exchange accepted order", request=request)
            return orig_handle(request)

        trader.demo_client._client.close()
        trader.demo_client._client = httpx.Client(transport=httpx.MockTransport(timeout_after_accept))

        # Wire minimal offline data so run_cycle produces 1 actionable maker proposal for TK
        now = datetime.now(timezone.utc)
        now_iso = (now - timedelta(minutes=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        target_day = (now + timedelta(days=1)).strftime("%Y-%m-%d")
        close_iso = (now + timedelta(hours=20)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Replace the generic fixture with this test's specific market and weather.
        for table in ("station_mappings","nws_observations","open_meteo_daily_members","open_meteo_runs"):
            trader.storage.conn.execute(f"DELETE FROM {table}")
        trader.storage.conn.execute(
            """
            INSERT INTO station_mappings(
                target_key, series_ticker, city_name, icao_station, nws_grid_id,
                nws_grid_x, nws_grid_y, latitude, longitude, timezone, settlement_source,
                rules_excerpt, is_non_obvious_station, dst_lst_note, verified_at
            ) VALUES ('KXHIGHNY', 'KXHIGHNY', 'New York', 'KNYC', 'OKX', 33, 37, 40.78, -73.97, 'America/New_York', 'CLI', 'rules', 0, 'LST', ?)
            """,
            (now_iso,),
        )
        trader.storage.conn.execute(
            """
            INSERT INTO nws_observations(station_icao, obs_time_utc, temp_c, temp_f, raw_text, fetched_at)
            VALUES ('KNYC', ?, 5.0, 41.0, '{}', ?)
            """,
            (now_iso, now_iso),
        )
        trader.storage.insert_open_meteo_run(
            station_icao="KNYC",
            model_id="ncep_gefs025",
            init_time_utc=now_iso,
            availability_time_utc=now_iso,
            latitude=40.78,
            longitude=-73.97,
            elevation_m=None,
            member_count=31,
            forecast_days=3,
            hourly_payload={},
            daily_summaries=[
                DailyMemberSummary("KNYC", "ncep_gefs025", now_iso, target_day, i, 40.0, 30.0, 0.0, 24)
                for i in range(31)
            ],
        )
        # Guarantee a complete receipt second before running the simulated cycle.
        trader.storage.conn.execute("UPDATE open_meteo_runs SET fetched_at=?", (now_iso,))
        trader.storage.conn.commit()

        evt = f"KXHIGHNY-{(now + timedelta(days=1)).strftime('%y%b%d').upper()}"
        tk_live = f"{evt}-T50"
        mkt = {
            "ticker": tk_live,
            "event_ticker": evt,
            "series_ticker": "KXHIGHNY",
            "strike_type": "greater",
            "floor_strike": 50.0,
            "cap_strike": None,
            "status": "active",
            "yes_bid_dollars": "0.10",
            "yes_ask_dollars": "0.22",
            "yes_bid_size_fp": "10",
            "yes_ask_size_fp": "10",
            "close_time": close_iso,
        }
        siblings = [dict(mkt, ticker=evt+"-T49",strike_type="less",floor_strike=None,cap_strike=49),
                    dict(mkt, ticker=evt+"-B49.5",strike_type="between",floor_strike=49,cap_strike=50)]
        monkeypatch.setattr(trader.demo_public, "list_markets", lambda **kw: [mkt,*siblings])
        monkeypatch.setattr(trader.demo_public, "get_market", lambda tk: mkt)
        monkeypatch.setattr(trader, "_refresh_live_asos_metars", lambda: 0)
        monkeypatch.setattr(trader, "_refresh_highres_conus_forecasts", lambda: 0)
        monkeypatch.setattr(trader, "_refresh_live_nws_forecasts", lambda: 0)
        monkeypatch.setattr(trader, "_refresh_live_mos_bulletins", lambda: 0)

        monkeypatch.setattr(trader.storage, "get_active_series_tickers", lambda: ["KXHIGHNY"])
        # Force one clean qualifying pilot proposal without depending on model calibration details
        prop = TradeProposal(
            market_ticker=tk_live,
            series_ticker="KXHIGHNY",
            event_ticker=evt,
            station_icao="KNYC",
            region="NORTHEAST",
            target_date_lst=target_day,
            model_prob=0.05,
            yes_bid=0.10,
            yes_ask=0.22,
            action="PLACE_MAKER",
            side="ask",
            is_maker=True,
            limit_price=0.20,
            contracts=1,
            fair_edge=0.15,
            fee_estimate=0.0,
            net_ev_per_contract=0.15,
            max_loss_dollars=0.80,
            reason="synthetic audit proposal",
        )
        monkeypatch.setattr(
            "kalshi_weather.demo_trader.evaluate_market_opportunity", lambda **kw: prop
        )

        with pytest.raises(SafetyViolationError, match="uncertain"):
            trader.run_cycle()
        assert not trader._ready
        assert len(trader.storage.get_pending_order_intents()) == 1
        assert ex.orders["shadow-1"]["status"] == "canceled"
    finally:
        trader.close()


def test_incomplete_pagination_blocks_account_and_rejects_missing_result_key(
    base_settings, tmp_path
):
    cfg = demo_settings(base_settings, tmp_path / "fault6.sqlite")
    with DemoTrader(cfg) as trader:
        page_calls = {"pos": 0}

        def bad_pagination(request: httpx.Request) -> httpx.Response:
            path = request.url.path.removeprefix("/trade-api/v2")
            if path == "/portfolio/balance":
                return httpx.Response(200, json={"balance_dollars": "100.00", "portfolio_value_dollars": "0.00"})
            if path == "/portfolio/positions":
                page_calls["pos"] += 1
                # Page 1 and Page 2 return the same stuck cursor -> silently truncated!
                return httpx.Response(
                    200,
                    json={
                        "market_positions": [{"ticker": f"TK-{page_calls['pos']}", "position_fp": "1"}],
                        "cursor": "stuck-cursor",
                    },
                )
            if path == "/portfolio/orders":
                # Malformed payload omitting "orders" key entirely -> silently treated as []!
                return httpx.Response(200, json={"unexpected": True})
            if path == "/portfolio/fills":
                return httpx.Response(200, json={"fills": [], "cursor": ""})
            if path == "/portfolio/settlements":
                return httpx.Response(200, json={"settlements": [], "cursor": ""})
            return httpx.Response(404, json={})

        trader.demo_client._client.close()
        trader.demo_client._client = httpx.Client(transport=httpx.MockTransport(bad_pagination))
        trader.demo_client._min_interval = 0

        _bal, _pv, positions, resting, _, _ = trader._reconcile_account()
        assert trader._last_reconciliation_ok is False
        assert page_calls["pos"] == 2 and not positions and not resting
        with pytest.raises(RuntimeError, match="Missing or invalid orders"):
            trader.demo_client.list_orders()


def test_regression_pilot_rejects_unverified_fee_moved_quote_and_close_window(
    base_settings, tmp_path, monkeypatch
):
    trader, ex = _setup_pilot(base_settings, tmp_path / "reg1.sqlite", monkeypatch)
    try:
        # Non-standard fee schedule blocked before POST
        trader.storage.conn.execute(
            "UPDATE series SET fee_type='quadratic_with_maker_fees' WHERE ticker='KXHIGHNY'"
        )
        trader.storage.conn.commit()
        with pytest.raises(SafetyViolationError, match="fee schedule"):
            trader._submit_order_idempotent(**_proposal())
        assert not ex.requests

        # Restore quadratic fee=1, test moved quote (bid >= limit -> would cross)
        trader.storage.conn.execute("UPDATE series SET fee_type='quadratic' WHERE ticker='KXHIGHNY'")
        trader.storage.conn.commit()
        monkeypatch.setattr(
            trader.demo_public,
            "get_market",
            lambda tk: {
                "ticker": tk,
                "status": "active",
                "yes_bid_dollars": "0.20",
                "yes_ask_dollars": "0.22",
                "close_time": (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat(),
            },
        )
        with pytest.raises(SafetyViolationError, match="Quote moved"):
            trader._submit_order_idempotent(**_proposal())
        assert not ex.requests

        # Inside 90-minute close window blocked before POST
        monkeypatch.setattr(
            trader.demo_public,
            "get_market",
            lambda tk: {
                "ticker": tk,
                "status": "active",
                "yes_bid_dollars": "0.10",
                "yes_ask_dollars": "0.22",
                "close_time": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
            },
        )
        with pytest.raises(SafetyViolationError, match="close window"):
            trader._submit_order_idempotent(**_proposal())
        assert not ex.requests
    finally:
        trader.close()


def test_regression_pilot_rejects_taker_fill_or_fee_on_reconcile(
    base_settings, tmp_path, monkeypatch
):
    trader, ex = _setup_pilot(base_settings, tmp_path / "reg2.sqlite", monkeypatch)
    try:
        trader._submit_order_idempotent(**_proposal())
        ex.orders["shadow-1"].update(status="executed", fill_count_fp="1.00", remaining_count_fp="0.00")
        ex.positions = [{"ticker": TK, "position_fp": "-1.00"}]
        ex.cash = "99.20"
        ex.fills = [
            dict(
                order_id="shadow-1",
                fill_id="taker-fill",
                book_side="ask",
                side="no",
                action="sell",
                ticker=TK,
                yes_price_dollars="0.20",
                no_price_dollars="0.80",
                count_fp="1.00",
                fee_cost="0.00",
                is_taker=True,
                created_time=STAMP,
            )
        ]
        with pytest.raises(SafetyViolationError, match="Unknown fill or unexpected fee"):
            trader._reconcile_account()
        assert trader._ready is False
    finally:
        trader.close()
