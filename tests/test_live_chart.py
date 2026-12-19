"""Tests for the read-only live animated balance & trade chart server."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from urllib.request import urlopen

import pytest

from kalshi_weather.cli import build_parser
from kalshi_weather.live_chart import LiveChartServer, load_live_chart_payload
from kalshi_weather.storage import WeatherStorage


def _seed_sample_db(db_path: Path) -> None:
    with WeatherStorage(db_path) as st:
        conn = st.conn
        conn.execute(
            """
            INSERT INTO markets (ticker, series_ticker, event_ticker, title, yes_sub_title, status, updated_at)
            VALUES (?, ?, ?, ?, ?, 'open', '2026-12-18T19:00:00Z')
            """,
            (
                "KXLOWTCHI-26DEC19-B19.5",
                "KXLOWTCHI",
                "KXLOWTCHI-26DEC19",
                "Will the minimum temperature be 19-20° on Dec 19, 2026?",
                "19° to 20°",
            ),
        )
        conn.execute(
            """
            INSERT INTO demo_account_snapshots (
                snapshot_ts, balance_dollars, portfolio_value_dollars,
                open_positions_count, resting_orders_count,
                estimated_open_exposure_dollars, realized_daily_loss_dollars,
                trading_env, intraday_drawdown_dollars, high_water_equity_dollars
            ) VALUES
                ('2026-12-18T19:00:00Z', 100.0, 0.0, 0, 0, 0.0, 0.0, 'production', 0.0, 100.0),
                ('2026-12-18T19:10:00Z', 90.0, 8.0, 1, 2, 10.0, 0.0, 'production', 2.0, 100.0),
                ('2026-12-18T19:20:00Z', 82.0, 20.0, 2, 1, 18.0, 0.0, 'production', 0.0, 102.0)
            """
        )
        conn.execute(
            """
            INSERT INTO demo_orders (
                order_id, client_order_id, market_ticker, series_ticker, side,
                price, count, fill_count, remaining_count, status, post_only,
                created_at, updated_at, trading_env
            ) VALUES
                ('ord-1', 'cid-1', 'KXLOWTCHI-26DEC19-B19.5', 'KXLOWTCHI', 'bid',
                 0.28, 12.0, 12.0, 0.0, 'executed', 0, '2026-12-18T19:05:00Z', '2026-12-18T19:05:00Z', 'production'),
                ('ord-2', 'cid-2', 'KXLOWTCHI-26DEC19-B19.5', 'KXLOWTCHI', 'ask',
                 0.44, 5.0, 5.0, 0.0, 'executed', 1, '2026-12-18T19:15:00Z', '2026-12-18T19:15:00Z', 'production')
            """
        )
        conn.execute(
            """
            INSERT INTO demo_fills (
                fill_id, order_id, market_ticker, side, action, count,
                yes_price, no_price, fee_dollars, is_taker, created_time, raw_json, trading_env
            ) VALUES
                ('f-1', 'ord-1', 'KXLOWTCHI-26DEC19-B19.5', 'yes', 'buy', 5.0,
                 0.28, 0.72, 0.07, 1, '2026-12-18T19:05:00Z', '{"book_side":"bid"}', 'production'),
                ('f-2', 'ord-1', 'KXLOWTCHI-26DEC19-B19.5', 'yes', 'buy', 7.0,
                 0.28, 0.72, 0.10, 1, '2026-12-18T19:05:01Z', '{"book_side":"bid"}', 'production'),
                ('f-3', 'ord-2', 'KXLOWTCHI-26DEC19-B19.5', 'no', 'sell', 5.0,
                 0.44, 0.56, 0.0, 0, '2026-12-18T19:15:00Z', '{"book_side":"ask"}', 'production')
            """
        )
        conn.execute(
            """
            INSERT INTO demo_settlements (
                market_ticker, event_ticker, market_result, yes_count, no_count,
                yes_total_cost_dollars, no_total_cost_dollars, revenue_dollars,
                fee_cost_dollars, net_pnl_dollars, settled_time, raw_json, trading_env
            ) VALUES (
                'KXLOWTCHI-26DEC19-B19.5', 'KXLOWTCHI-26DEC19', 'yes', 7.0, 0.0,
                1.96, 0.0, 7.0, 0.17, 4.87, '2026-12-18T19:18:00Z', '{}', 'production'
            )
            """
        )
        conn.commit()


def test_load_payload_interpolates_trades_and_clusters(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite"
    _seed_sample_db(db)

    payload = load_live_chart_payload(db, trading_env="production", start_balance=100.0)
    summary = payload["summary"]

    assert summary["start_balance"] == 100.0
    assert summary["current_equity"] == 102.0
    assert summary["pnl_dollars"] == 2.0
    assert summary["pnl_pct"] == 2.0
    assert summary["total_fills"] == 3
    assert summary["total_orders"] == 2
    assert summary["maker_fills"] == 1
    assert summary["taker_fills"] == 2
    assert summary["settlements_count"] == 1

    # No synthetic anchor needed when first snapshot is already $100.00
    assert len(payload["snapshots"]) == 3
    assert payload["snapshots"][0]["synthetic"] is False

    fills = payload["fills"]
    # f-1 at 19:05:00 is halfway between 19:00 ($100) and 19:10 ($98) -> $99.00
    assert fills[0]["equity_at_trade"] == pytest.approx(99.0, abs=0.01)
    assert fills[0]["display_action"] == "BUY YES"
    assert fills[0]["liquidity"] == "TAKER"
    # f-1 and f-2 are 1s apart -> clustered together
    assert fills[0]["stack_size"] == 2
    assert fills[1]["stack_size"] == 2
    assert fills[0]["stack_index"] == 0
    assert fills[1]["stack_index"] == 1
    # f-3 at 19:15:00 is halfway between 19:10 ($98) and 19:20 ($102) -> $100.00
    assert fills[2]["equity_at_trade"] == pytest.approx(100.0, abs=0.01)
    assert fills[2]["display_action"] == "SELL YES"
    assert fills[2]["liquidity"] == "MAKER"
    assert fills[2]["stack_size"] == 1

    # Grouped orders combine f-1 + f-2 into one 12-contract order
    orders = payload["orders"]
    assert len(orders) == 2
    assert orders[0]["count"] == pytest.approx(12.0)
    assert orders[0]["fill_count_in_order"] == 2


def test_load_payload_prepends_synthetic_start_anchor_when_needed(tmp_path: Path) -> None:
    db = tmp_path / "shifted.sqlite"
    with WeatherStorage(db) as st:
        st.conn.execute(
            """
            INSERT INTO demo_account_snapshots (
                snapshot_ts, balance_dollars, portfolio_value_dollars,
                open_positions_count, resting_orders_count,
                estimated_open_exposure_dollars, realized_daily_loss_dollars,
                trading_env
            ) VALUES ('2026-12-18T20:00:00Z', 95.0, 2.0, 1, 0, 2.0, 0.0, 'production')
            """
        )
        st.conn.commit()

    payload = load_live_chart_payload(db, trading_env="production", start_balance=100.0)
    assert len(payload["snapshots"]) == 2
    assert payload["snapshots"][0]["synthetic"] is True
    assert payload["snapshots"][0]["equity"] == 100.0
    assert payload["snapshots"][1]["equity"] == 97.0


def test_live_chart_server_serves_live_updates_and_rejects_non_loopback(tmp_path: Path) -> None:
    db = tmp_path / "live.sqlite"
    _seed_sample_db(db)

    with pytest.raises(ValueError, match="non-loopback"):
        LiveChartServer(db, host="0.0.0.0", port=0)

    server = LiveChartServer(db, trading_env="production", host="127.0.0.1", port=0, poll_seconds=2.0)
    server.start_in_background()
    try:
        with urlopen(f"{server.url}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Live Balance" in html
            assert "chartCanvas" in html

        with urlopen(f"{server.url}/api/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["ok"] is True
            assert health["fills"] == 3

        with urlopen(f"{server.url}/api/data") as resp:
            d1 = json.loads(resp.read().decode("utf-8"))
            assert d1["summary"]["current_equity"] == 102.0

        # Append a brand-new snapshot + fill while server is running and verify live poll picks it up
        conn = sqlite3.connect(db)
        conn.execute(
            """
            INSERT INTO demo_account_snapshots (
                snapshot_ts, balance_dollars, portfolio_value_dollars,
                open_positions_count, resting_orders_count,
                estimated_open_exposure_dollars, realized_daily_loss_dollars,
                trading_env
            ) VALUES ('2026-12-18T19:25:00Z', 84.0, 21.5, 2, 1, 18.0, 0.0, 'production')
            """
        )
        conn.execute(
            """
            INSERT INTO demo_fills (
                fill_id, order_id, market_ticker, side, action, count,
                yes_price, no_price, fee_dollars, is_taker, created_time, raw_json, trading_env
            ) VALUES (
                'f-4', 'ord-3', 'KXLOWTCHI-26DEC19-B19.5', 'yes', 'buy', 4.0,
                0.30, 0.70, 0.05, 1, '2026-12-18T19:24:00Z', '{"book_side":"bid"}', 'production'
            )
            """
        )
        conn.commit()
        conn.close()

        with urlopen(f"{server.url}/api/data") as resp:
            d2 = json.loads(resp.read().decode("utf-8"))
            assert d2["summary"]["current_equity"] == 105.5
            assert d2["summary"]["total_fills"] == 4
    finally:
        server.close()


def test_load_payload_merges_live_api_overlay_ticks_and_fills(tmp_path: Path) -> None:
    db = tmp_path / "overlay.sqlite"
    _seed_sample_db(db)

    overlay = {
        "active": True,
        "last_poll_ms": 1797622860000,
        "last_error": None,
        "open_positions": 4,
        "resting_orders": 2,
        "ticks": [
            {
                "ts_ms": 1797622860000,  # 2026-12-18T19:41:00Z (after last snapshot)
                "ts_iso": "2026-12-18T19:41:00Z",
                "cash": 80.5,
                "portfolio": 24.0,
                "equity": 104.5,
                "open_positions": 4,
                "resting_orders": 2,
                "exposure": 24.0,
                "high_water": 104.5,
                "synthetic": False,
                "source": "kalshi_live_api",
            }
        ],
        "fills": [
            {
                "fill_id": "live-f-99",
                "order_id": "live-ord-99",
                "market_ticker": "KXLOWTCHI-26DEC19-B19.5",
                "series_ticker": "",
                "market_title": "",
                "yes_sub_title": "",
                "book_side": "bid",
                "display_action": "BUY YES",
                "raw_side": "yes",
                "raw_action": "buy",
                "count": 3.0,
                "yes_price": 0.35,
                "no_price": 0.65,
                "exec_price": 0.35,
                "notional_dollars": 1.05,
                "fee_dollars": 0.04,
                "is_taker": False,
                "liquidity": "MAKER",
                "ts_ms": 1797622855000,
                "ts_iso": "2026-12-18T19:40:55Z",
                "source": "kalshi_live_api",
            }
        ],
    }

    payload = load_live_chart_payload(
        db, trading_env="production", start_balance=100.0, live_overlay=overlay
    )
    assert payload["summary"]["live_api_active"] is True
    assert payload["summary"]["current_equity"] == 104.5
    assert payload["summary"]["open_positions"] == 4
    assert payload["summary"]["resting_orders"] == 2
    assert payload["summary"]["total_fills"] == 4
    # Market title enriched from SQLite markets table even for brand-new live API fill
    newest_fill = payload["fills"][-1]
    assert newest_fill["fill_id"] == "live-f-99"
    assert "minimum temperature" in newest_fill["market_title"]


def test_sse_stream_pushes_initial_live_event(tmp_path: Path) -> None:
    db = tmp_path / "sse.sqlite"
    _seed_sample_db(db)
    server = LiveChartServer(db, trading_env="production", host="127.0.0.1", port=0)
    server.start_in_background()
    try:
        with urlopen(f"{server.url}/api/stream", timeout=5.0) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            ev_line = resp.readline().decode("utf-8").strip()
            data_line = resp.readline().decode("utf-8").strip()
            assert ev_line == "event: update"
            assert data_line.startswith("data: ")
            parsed = json.loads(data_line[len("data: "):])
            assert parsed["summary"]["current_equity"] == 102.0
            assert parsed["summary"]["total_fills"] == 3
    finally:
        server.close()


def test_cli_parses_live_chart_subcommand() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["live-chart", "--db", "data/live_prod/ledger.sqlite", "--port", "8765", "--no-open"]
    )
    assert args.command == "live-chart"
    assert args.db == Path("data/live_prod/ledger.sqlite")
    assert args.port == 8765
    assert args.no_open is True
    assert args.start_balance == 100.0

    from live_chart.__main__ import build_parser as standalone_parser

    s_args = standalone_parser().parse_args(["--port", "8765", "--no-open"])
    assert s_args.port == 8765
    assert s_args.no_open is True
    assert s_args.kalshi_poll_seconds == 5.0
