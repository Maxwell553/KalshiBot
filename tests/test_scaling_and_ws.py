"""Comprehensive unit & integration tests for the $50k+ scaling engine, remaining-hours KXRAIN
model, scaled strategy channels, markout auto-throttling, and Kalshi V2 WebSocket client.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path

import pytest

from kalshi_weather.config import SafetyLimits, StrategyConfig
from kalshi_weather.kalshi_ws import (
    WS_GUID,
    KalshiWebSocketClient,
    LiveOrderbookState,
    RestingOrderWatch,
    ToxicFlowWatcher,
    trading_rest_to_ws_url,
)
from kalshi_weather.model import (
    CalibrationParams,
    load_remaining_day_rain_guidance,
    price_rain_probability,
)
from kalshi_weather.safety import SafetyViolationError
from kalshi_weather.scaling import (
    MarkoutMonitor,
    PortfolioScaleAllocator,
    ScalingProfile,
    build_passive_ladder,
    classify_strategy_segment,
    reconcile_ladder_orders,
)
from kalshi_weather.storage import WeatherStorage
from kalshi_weather.strategy import evaluate_market_opportunity


# ---------------------------------------------------------------------------
# 1. Remaining-Hours KXRAIN Model & Guidance Tests (Zero-Lookahead)
# ---------------------------------------------------------------------------


def test_price_rain_probability_logit_blend_and_lockin() -> None:
    # Already rained -> physical lock-in 0.995
    assert (
        price_rain_probability(
            member_precips_in=[0.0, 0.0, 0.0],
            already_rained=True,
            use_logit_blend=True,
        )
        == 0.995
    )

    # Dry day: ECMWF IFS/AIFS dry + low remaining NBS/NWS PoP -> very low probability
    p_dry = price_rain_probability(
        member_precips_in=[0.0] * 30,
        nws_pop_pct=5.0,
        nbs_pop=0.04,
        gfs_pop=0.05,
        ecmwf_ifs_precips_in=[0.0] * 25,
        ecmwf_aifs_precips_in=[0.0] * 25,
        is_same_day=True,
        hours_to_day_end=8.0,
        use_logit_blend=True,
    )
    # Wet day: ECMWF IFS/AIFS wet + high NBS/NWS PoP -> high probability
    p_wet = price_rain_probability(
        member_precips_in=[0.35] * 30,
        nws_pop_pct=85.0,
        nbs_pop=0.88,
        gfs_pop=0.82,
        ecmwf_ifs_precips_in=[0.40] * 25,
        ecmwf_aifs_precips_in=[0.30] * 25,
        is_same_day=True,
        hours_to_day_end=8.0,
        use_logit_blend=True,
    )
    assert 0.005 <= p_dry <= 0.12
    assert 0.78 <= p_wet <= 0.99
    assert p_wet - p_dry >= 0.70

    # Legacy signature (without new kwargs) remains fully backward compatible
    p_legacy = price_rain_probability(
        member_precips_in=[0.0, 0.0, 0.25, 0.30],
        calibration=CalibrationParams(),
        nws_pop_pct=50.0,
    )
    assert 0.05 < p_legacy < 0.95


def test_load_remaining_day_rain_guidance_zero_lookahead(tmp_path: Path) -> None:
    db = tmp_path / "rain.sqlite"
    storage = WeatherStorage(db)
    try:
        # Insert NWS hourly forecasts: one past hour (10:00 LST = 15:00Z, 90% PoP),
        # two remaining hours (20:00Z = 15:00 LST 10%, 23:00Z = 18:00 LST 20%),
        # plus one FUTURE-fetched forecast that must be strictly ignored (zero lookahead!).
        storage.conn.executemany(
            """
            INSERT INTO nws_forecasts (
                station_icao, forecast_type, issued_at, generated_at, fetched_at,
                valid_start, valid_end, is_daytime, temp_f, precip_prob_pct, short_forecast
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KJFK", "hourly", "2026-12-15T15:30:00Z", "2026-12-15T15:30:00Z", "2026-12-15T16:00:00Z", "2026-12-15T15:00:00Z", "2026-12-15T16:00:00Z", 1, 45.0, 90.0, "Rain"),
                ("KJFK", "hourly", "2026-12-15T15:30:00Z", "2026-12-15T15:30:00Z", "2026-12-15T16:00:00Z", "2026-12-15T20:00:00Z", "2026-12-15T21:00:00Z", 1, 46.0, 10.0, "Cloudy"),
                ("KJFK", "hourly", "2026-12-15T15:30:00Z", "2026-12-15T15:30:00Z", "2026-12-15T16:00:00Z", "2026-12-15T23:00:00Z", "2026-12-16T00:00:00Z", 0, 42.0, 20.0, "Partly Cloudy"),
                # Future-fetched leak (fetched_at = 21:00Z > as_of 18:00Z)
                ("KJFK", "hourly", "2026-12-15T20:30:00Z", "2026-12-15T20:30:00Z", "2026-12-15T21:00:00Z", "2026-12-15T23:00:00Z", "2026-12-16T00:00:00Z", 0, 42.0, 100.0, "Heavy Rain"),
            ],
        )
        # Insert NBS MOS p06 guidance for remaining day (24:00Z and 06:00Z next day)
        storage.conn.executemany(
            """
            INSERT INTO mos_forecasts (
                station_icao, model, runtime_utc, available_at_utc, ftime_utc, fetched_at,
                tmp_f, p06_pct, p12_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("KJFK", "NBS", "2026-12-15T12:00:00Z", "2026-12-15T13:30:00Z", "2026-12-16T00:00:00Z", "2026-12-15T14:00:00Z", 44.0, 20.0, None),
                ("KJFK", "NBS", "2026-12-15T12:00:00Z", "2026-12-15T13:30:00Z", "2026-12-16T06:00:00Z", "2026-12-15T14:00:00Z", 40.0, 10.0, None),
            ],
        )
        storage.conn.commit()

        g = load_remaining_day_rain_guidance(
            storage.conn,
            station_icao="KJFK",
            target_date_lst="2026-12-15",
            as_of_utc="2026-12-15T18:00:00Z",
            tz_name="America/New_York",
        )
        assert g.is_same_day is True
        assert g.already_rained is False
        # Must ignore past 90% hour AND future-fetched 100% forecast -> max remaining = 20%
        assert g.nws_rem_pop_pct == pytest.approx(20.0)
        # Survival prob across remaining p06=20% (full 6h overlap) and p06=10% (5h/6h overlap to 05:00Z LST end):
        expected_nbs = 1.0 - (1.0 - 0.20) * ((1.0 - 0.10) ** (5.0 / 6.0))
        assert g.nbs_rem_pop == pytest.approx(expected_nbs, abs=1e-4)
    finally:
        storage.close()


# ---------------------------------------------------------------------------
# 2. PortfolioScaleAllocator, Multi-Level Passive Ladder & Markout Monitor
# ---------------------------------------------------------------------------


def test_portfolio_scale_allocator_and_liquidity_caps() -> None:
    prof50 = ScalingProfile.for_bankroll(50000.0, ladder_levels=3)
    alloc = PortfolioScaleAllocator(
        equity_dollars=50000.0,
        profile=prof50,
        hard_max_open_exposure=45000.0,
        hard_max_single_market_exposure=4000.0,
        hard_max_contracts_per_order=1000,
    )
    assert alloc.market_cap_dollars() == 4000.0
    assert alloc.region_cap_dollars(is_dsm_bond=False) == 15000.0
    assert alloc.region_cap_dollars(is_dsm_bond=True) == 30000.0  # 2x DSM non-correlated headroom

    # Thin temperature book stays tightly capped vs deep KXRAIN book
    temp_cap = alloc.liquidity_clip_cap(displayed_top_size=15.0, level_index=1, series_ticker="KXHIGHNY")
    rain_cap = alloc.liquidity_clip_cap(displayed_top_size=200.0, level_index=1, series_ticker="KXRAIN")
    assert temp_cap == 30  # 15 * 2.0
    assert rain_cap == 600  # capped at rain_max_clip_contracts_per_level (600)

    alloc.reserve(market_ticker="KXRAIN-NYC-T", station_icao="KJFK", dollars=1500.0)
    assert alloc.remaining_budget_dollars(market_ticker="KXRAIN-NYC-T", station_icao="KJFK") == 2500.0
    alloc.release(market_ticker="KXRAIN-NYC-T", station_icao="KJFK", dollars=1500.0)
    assert alloc.remaining_budget_dollars(market_ticker="KXRAIN-NYC-T", station_icao="KJFK") == 4000.0


def test_passive_ladder_builder_and_queue_preserving_reconciliation() -> None:
    cfg = StrategyConfig(_env_file=None, aggressive_longshot_maker=True, enable_scaled_channels=True)
    prop = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC16-T50",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC16",
        station_icao="KJFK",
        target_date_lst="2026-12-16",
        model_prob_yes=0.05,
        yes_bid=0.12,
        yes_ask=0.20,
        close_time_iso="2026-12-17T04:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=50000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=45000.0,
        max_contracts_per_order=500,
        cfg=cfg,
        now=datetime(2026, 12, 15, 22, 0, tzinfo=timezone.utc),
        tz_name="America/New_York",
        raw_model_prob_yes=0.03,
        yes_bid_size=30.0,
        yes_ask_size=30.0,
    )
    assert prop.action == "PLACE_MAKER"
    assert prop.side == "ask"
    assert prop.limit_price == pytest.approx(0.19)

    prof = ScalingProfile.for_bankroll(50000.0, ladder_levels=3)
    alloc = PortfolioScaleAllocator(equity_dollars=50000.0, profile=prof)
    rungs = build_passive_ladder(
        proposal=prop,
        yes_bid=0.12,
        yes_ask=0.20,
        yes_bid_size=30.0,
        yes_ask_size=30.0,
        allocator=alloc,
        profile=prof,
    )
    # 8c spread >= 6c l3_min_spread -> 3 strictly passive rungs: 0.19 (L1), 0.20 (L2), 0.21 (L3)
    assert [r.limit_price for r in rungs] == [0.19, 0.20, 0.21]
    assert all(r.post_only and r.contracts > 0 and r.limit_price > 0.12 for r in rungs)

    # Reconciliation preserves matching L1 order queue priority, cancels stale 0.16, places L2 & L3
    resting = [
        {"order_id": "ord-keep", "market_ticker": prop.market_ticker, "side": "ask", "price": 0.19, "remaining_count": rungs[0].contracts},
        {"order_id": "ord-stale", "market_ticker": prop.market_ticker, "side": "ask", "price": 0.16, "remaining_count": 20},
    ]
    to_cancel, to_place = reconcile_ladder_orders(desired_rungs=rungs, resting_orders=resting)
    assert [o["order_id"] for o in to_cancel] == ["ord-stale"]
    assert [r.limit_price for r in to_place] == [0.20, 0.21]


def test_markout_monitor_auto_throttling() -> None:
    prof = ScalingProfile(markout_min_samples=5, markout_warn_cents=-0.01, markout_severe_cents=-0.025)
    mon = MarkoutMonitor(profile=prof)

    # Simulate 6 losing adverse fills on KXRAIN_SELL (-0.04/ct 5m markout)
    for i in range(6):
        tk = f"KXRAIN-M{i}"
        mon.record_fill(
            market_ticker=tk,
            segment="KXRAIN_SELL",
            side="ask",
            fill_price=0.30,
            contracts=50.0,
            model_prob=0.15,
        )
        mon.update_mid_markout(market_ticker=tk, new_mid=0.34, horizon="5m")

    th = mon.get_segment_throttle("KXRAIN_SELL")
    assert th.status == "DEFENSIVE"
    assert th.size_multiplier == pytest.approx(0.25)
    assert th.extra_margin_dollars == pytest.approx(0.02)

    # Healthy segment stays at 1.0x
    assert mon.get_segment_throttle("TEMP_LONGSHOT_SELL").status == "HEALTHY"
    assert classify_strategy_segment(
        series_ticker="KXHIGHNY", side="bid", limit_price=0.95, obs_is_dsm_confirmed=True, obs_physically_locked=True
    ) == "DSM_BOND"


# ---------------------------------------------------------------------------
# 3. Scaled Strategy Channels (KXRAIN, Favorite BUY, DSM Bond, Backward Compat)
# ---------------------------------------------------------------------------


def test_scaled_strategy_channels_and_backward_compatibility() -> None:
    # Default config keeps enable_scaled_channels=False -> KXRAIN skipped
    cfg_default = StrategyConfig(_env_file=None, trade_rain_markets=False, enable_scaled_channels=False)
    p_skip = evaluate_market_opportunity(
        market_ticker="KXRAIN-NYC-26DEC16",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-NYC-26DEC16",
        station_icao="KJFK",
        target_date_lst="2026-12-16",
        model_prob_yes=0.14,
        yes_bid=0.33,
        yes_ask=0.35,
        close_time_iso="2026-12-17T04:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=50000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40000.0,
        max_contracts_per_order=500,
        cfg=cfg_default,
        now=datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc),
        tz_name="America/New_York",
        raw_model_prob_yes=0.10,
    )
    assert p_skip.action == "SKIP"

    # Scaled config enables remaining-hours KXRAIN SELL YES (<= 45c & 46-65c), Favorite BUY, DSM Bond
    cfg_scaled = StrategyConfig(
        _env_file=None,
        trade_rain_markets=True,
        enable_scaled_channels=True,
        enable_favorite_buy_maker=True,
        enable_dsm_bond_channel=True,
    )
    p_rain = evaluate_market_opportunity(
        market_ticker="KXRAIN-NYC-26DEC16",
        series_ticker="KXRAIN",
        event_ticker="KXRAIN-NYC-26DEC16",
        station_icao="KJFK",
        target_date_lst="2026-12-16",
        model_prob_yes=0.16,
        yes_bid=0.33,
        yes_ask=0.35,
        close_time_iso="2026-12-17T04:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=50000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40000.0,
        max_contracts_per_order=500,
        cfg=cfg_scaled,
        now=datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc),
        tz_name="America/New_York",
        raw_model_prob_yes=0.10,
        max_clip_contracts=200,
    )
    assert p_rain.action == "PLACE_MAKER"
    assert p_rain.side == "ask"
    assert p_rain.limit_price == pytest.approx(0.34)
    assert p_rain.contracts <= 200

    # High-certainty Favorite BUY YES on D0
    p_fav = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC16-B52.5",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC16",
        station_icao="KJFK",
        target_date_lst="2026-12-16",
        model_prob_yes=0.88,
        yes_bid=0.74,
        yes_ask=0.78,
        close_time_iso="2026-12-17T04:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=50000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40000.0,
        max_contracts_per_order=500,
        cfg=cfg_scaled,
        now=datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc),
        tz_name="America/New_York",
        raw_model_prob_yes=0.90,
    )
    assert p_fav.action == "PLACE_MAKER"
    assert p_fav.side == "bid"
    assert p_fav.limit_price == pytest.approx(0.75)

    # DSM-confirmed physical lock-in bond
    p_dsm = evaluate_market_opportunity(
        market_ticker="KXHIGHNY-26DEC16-T55",
        series_ticker="KXHIGHNY",
        event_ticker="KXHIGHNY-26DEC16",
        station_icao="KJFK",
        target_date_lst="2026-12-16",
        model_prob_yes=0.99,
        yes_bid=0.93,
        yes_ask=0.96,
        close_time_iso="2026-12-17T04:59:00Z",
        fee_type="quadratic",
        fee_multiplier=1.0,
        bankroll_dollars=50000.0,
        current_region_exposure=0.0,
        current_total_exposure=0.0,
        max_open_exposure_dollars=40000.0,
        max_contracts_per_order=500,
        cfg=cfg_scaled,
        now=datetime(2026, 12, 16, 21, 0, tzinfo=timezone.utc),
        tz_name="America/New_York",
        obs_physically_locked=True,
        obs_is_dsm_confirmed=True,
        raw_model_prob_yes=0.99,
    )
    assert p_dsm.action == "PLACE_MAKER"
    assert p_dsm.side == "bid"
    assert p_dsm.limit_price == pytest.approx(0.94)


# ---------------------------------------------------------------------------
# 4. Kalshi V2 WebSocket Safety Lock, Book Reconstruction & Loopback Stream
# ---------------------------------------------------------------------------


def test_ws_url_enforces_safety_host_lock() -> None:
    demo_limits = SafetyLimits(_env_file=None, trading_env="demo")
    ws_demo = trading_rest_to_ws_url("https://external-api.demo.kalshi.co/trade-api/v2", demo_limits)
    assert ws_demo == "wss://external-api-ws.demo.kalshi.co/trade-api/ws/v2"

    # Unauthorized production URL MUST be blocked by SafetyGuard!
    with pytest.raises(SafetyViolationError):
        trading_rest_to_ws_url("https://external-api.kalshi.com/trade-api/v2", demo_limits)


def test_live_orderbook_state_and_toxic_flow_watcher() -> None:
    book = LiveOrderbookState(market_ticker="KXRAIN-NYC-T")
    book.apply_snapshot(
        {"yes": [[20, 40], [18, 100]], "no": [[75, 50], [70, 80]]},
        now_mono=100.0,
    )
    # YES bid = 0.20, YES ask = 1 - 0.75 = 0.25
    assert book.best_yes_bid == pytest.approx(0.20)
    assert book.best_yes_ask == pytest.approx(0.25)
    assert book.mid_price == pytest.approx(0.225)

    watcher = ToxicFlowWatcher(max_adverse_mid_delta=0.012, max_toxic_imbalance=0.45)
    watcher.register(
        RestingOrderWatch(
            order_id="oid-1",
            market_ticker="KXRAIN-NYC-T",
            side="ask",
            limit_price=0.24,
            fair_prob_yes=0.14,
            min_net_ev=0.015,
        )
    )
    assert watcher.evaluate_book(book, now_mono=101.0) == []

    # Toxic jump upward: new aggressive YES bid at 23c (mid jumps 0.225 -> 0.240, +1.5c >= 1.2c!)
    book.apply_delta({"side": "yes", "price": 23, "delta": 200}, now_mono=105.0)
    triggers = watcher.evaluate_book(book, now_mono=105.0)
    assert len(triggers) == 1
    assert triggers[0].order_id == "oid-1"
    watcher.unregister("oid-1")

    # Fair-prob update evaporating edge immediately emits cancel trigger
    watcher.register(
        RestingOrderWatch(
            order_id="oid-2",
            market_ticker="KXRAIN-NYC-T",
            side="ask",
            limit_price=0.24,
            fair_prob_yes=0.14,
            min_net_ev=0.02,
        )
    )
    ev_trigs = watcher.update_fair_prob("KXRAIN-NYC-T", 0.23)
    assert len(ev_trigs) == 1
    assert ev_trigs[0].order_id == "oid-2"

    # A small 1c-improved resting ask creates high top-of-book imbalance on a stationary
    # book (md == 0.0) and must NOT self-cancel until actual upward mid pressure arrives.
    small_book = LiveOrderbookState(market_ticker="KXHIGHTDC-26DEC18-B53.5")
    small_book.apply_snapshot(
        {"yes": [[8, 50]], "no": [[88, 3], [87, 40]]},
        now_mono=200.0,
    )
    assert small_book.book_imbalance > 0.80
    watcher.register(
        RestingOrderWatch(
            order_id="oid-small",
            market_ticker="KXHIGHTDC-26DEC18-B53.5",
            side="ask",
            limit_price=0.12,
            fair_prob_yes=0.05,
            min_net_ev=0.02,
        )
    )
    assert watcher.evaluate_book(small_book, now_mono=205.0) == []
    # A single 1c bid tick (md = +0.005) does not false-trigger imbalance self-cancel,
    # whereas a 2c upward bid move (md = +0.010 > 0.005) paired with high bid-wall imbalance DOES cancel.
    small_book.apply_delta({"side": "yes", "price": 9, "delta": 50}, now_mono=208.0)
    assert watcher.evaluate_book(small_book, now_mono=208.0) == []
    small_book.apply_delta({"side": "yes", "price": 10, "delta": 50}, now_mono=210.0)
    up_trigs = watcher.evaluate_book(small_book, now_mono=210.0)
    assert len(up_trigs) == 1
    assert up_trigs[0].order_id == "oid-small"


def _encode_server_text_frame(payload: bytes) -> bytes:
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


def test_kalshi_websocket_client_loopback_end_to_end() -> None:
    """Full RFC 6455 loopback asyncio test: handshake, subscribe, snapshot + delta -> ToxicFlow trigger."""

    async def _run() -> tuple[list[dict], list[str], LiveOrderbookState | None]:
        received_subs: list[dict] = []
        cancel_ids: list[str] = []

        async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                raw = await reader.readuntil(b"\r\n\r\n")
                ws_key = ""
                for line in raw.decode("ascii").split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        ws_key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()).decode("ascii")
                resp = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
                writer.write(resp)
                await writer.drain()

                # Read masked subscribe frame from client
                h = await reader.readexactly(2)
                length = h[1] & 0x7F
                if length == 126:
                    length = struct.unpack("!H", await reader.readexactly(2))[0]
                mask = await reader.readexactly(4)
                masked_body = await reader.readexactly(length)
                body = bytes(b ^ mask[i % 4] for i, b in enumerate(masked_body))
                received_subs.append(json.loads(body.decode("utf-8")))

                # Push snapshot followed by toxic upward delta
                snap = json.dumps(
                    {
                        "type": "orderbook_snapshot",
                        "msg": {"market_ticker": "KXRAIN-TEST", "yes": [[20, 30]], "no": [[75, 40]]},
                    }
                ).encode("utf-8")
                delta = json.dumps(
                    {
                        "type": "orderbook_delta",
                        "msg": {"market_ticker": "KXRAIN-TEST", "side": "yes", "price": 23, "delta": 300},
                    }
                ).encode("utf-8")
                writer.write(_encode_server_text_frame(snap))
                writer.write(_encode_server_text_frame(delta))
                # Close frame
                writer.write(b"\x88\x00")
                await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_server(_handle_client, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        watcher = ToxicFlowWatcher(max_adverse_mid_delta=0.01)
        watcher.register(
            RestingOrderWatch(
                order_id="oid-live-1",
                market_ticker="KXRAIN-TEST",
                side="ask",
                limit_price=0.24,
                fair_prob_yes=0.14,
            )
        )

        async def _on_cancel(trig) -> None:
            cancel_ids.append(trig.order_id)

        client = KalshiWebSocketClient(
            trading_base_url="https://external-api.demo.kalshi.co/trade-api/v2",
            safety_limits=SafetyLimits(_env_file=None),
            ws_url_override=f"ws://127.0.0.1:{port}/trade-api/ws/v2",
            toxic_watcher=watcher,
            on_cancel_trigger=_on_cancel,
        )
        async with server:
            await client.stream_once(market_tickers=["KXRAIN-TEST"], max_seconds=5.0)
        return received_subs, cancel_ids, client.books.get("KXRAIN-TEST")

    subs, cancels, book = asyncio.run(_run())
    assert len(subs) == 1
    assert subs[0]["cmd"] == "subscribe"
    assert "KXRAIN-TEST" in subs[0]["params"]["market_tickers"]
    assert book is not None
    assert book.best_yes_bid == pytest.approx(0.23)
    assert book.best_yes_ask == pytest.approx(0.25)
    assert cancels == ["oid-live-1"]
