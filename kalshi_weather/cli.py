"""Command-line interface for the Kalshi weather bot (Stage 1: read-only collector)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from kalshi_weather.backtest import (
    _precompute_portfolio_replay,
    format_backtest_markdown,
    format_scaled_backtest_markdown,
    run_portfolio_backtest,
    run_scaled_portfolio_backtest,
    run_stage2_backtest,
)
from kalshi_weather.collector import Stage1Collector
from kalshi_weather.config import BotSettings
from kalshi_weather.demo_trader import (
    DemoTrader,
    format_demo_report_markdown,
    generate_demo_daily_report,
    run_production_readiness_audit,
)
from kalshi_weather.report import format_report_markdown, generate_stage1_report
from kalshi_weather.safety import SafetyGuard


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalshi-weather",
        description="Kalshi weather-market Stage 1 read-only data collector & safety utilities.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # discover
    p_disc = sub.add_parser(
        "discover",
        help="Discover open daily weather series and build verified station mappings.",
    )
    p_disc.add_argument(
        "--include-single-date-rain",
        action="store_true",
        help="Also include one-off future single-date rain series (KXRAIND*).",
    )

    # collect
    p_col = sub.add_parser(
        "collect",
        help="Run Stage 1 read-only data collection (single pass or continuous N-minute loop).",
    )
    p_col.add_argument(
        "--loop",
        action="store_true",
        help="Run continuously every N minutes instead of a single pass.",
    )
    p_col.add_argument(
        "--interval-minutes",
        type=int,
        default=None,
        help="Override polling interval in minutes (default from config: 5).",
    )
    p_col.add_argument(
        "--no-orderbooks",
        action="store_true",
        help="Skip per-market orderbook depth fetches (still logs top-of-book bid/ask/sizes).",
    )
    p_col.add_argument(
        "--skip-forecasts",
        action="store_true",
        help="Skip NWS and Open-Meteo forecast polling during this run.",
    )
    p_col.add_argument(
        "--skip-observations",
        action="store_true",
        help="Skip NWS intraday observations and CLI report polling.",
    )
    p_col.add_argument(
        "--skip-settlements",
        action="store_true",
        help="Skip settled market ingestion.",
    )

    # report
    p_rep = sub.add_parser(
        "report",
        help="Generate Stage 1 summary of discovered series, stations, and orderbook depth.",
    )
    p_rep.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    p_rep.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the report.",
    )

    # check-safety
    sub.add_parser(
        "check-safety",
        help="Verify demo-only trading base URL, kill switch status, and configured hard limits.",
    )

    # backtest (Stage 2)
    p_bt = sub.add_parser(
        "backtest",
        help="Run Stage 2 model evaluation & backtest strictly on collected, settled data.",
    )
    p_bt.add_argument(
        "--safety-margin",
        type=float,
        default=0.03,
        help="Minimum net-of-fee EV per contract in dollars (default: 0.03).",
    )
    p_bt.add_argument(
        "--contracts",
        type=int,
        default=5,
        help="Simulated contracts per trade (default: 5).",
    )
    p_bt.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )

    # demo-trade (Stage 3)
    p_dt = sub.add_parser(
        "demo-trade",
        help="Run Stage 3 strategy against Kalshi DEMO environment (strictly demo-only).",
    )
    p_dt.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate live DEMO books & audit-log decisions without submitting orders or requiring API keys.",
    )
    p_dt.add_argument(
        "--loop",
        action="store_true",
        help="Run demo trading continuously on an interval.",
    )
    p_dt.add_argument(
        "--interval-minutes",
        type=int,
        default=10,
        help="Minutes between demo trading cycles in --loop mode (default: 10).",
    )

    # demo-report (Stage 3)
    p_dr = sub.add_parser(
        "demo-report",
        help="Generate Stage 3 daily demo trading report (orders, fills, PnL, calibration).",
    )
    p_dr.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )

    # prod-readiness
    sub.add_parser(
        "prod-readiness",
        help="Run end-to-end Go/No-Go production-readiness audit (safety, API, freshness, risk limits).",
    )

    # scale-backtest ($50k+ scaling benchmark)
    p_sb = sub.add_parser(
        "scale-backtest",
        help="Run zero-lookahead $50k+ scaled portfolio backtest vs baseline Production replay.",
    )
    p_sb.add_argument(
        "--bankroll",
        type=float,
        default=50000.0,
        help="Starting bankroll in dollars (default: 50000.0).",
    )
    p_sb.add_argument(
        "--ladder-levels",
        type=int,
        default=3,
        choices=(1, 2, 3),
        help="Number of passive maker ladder levels (default: 3).",
    )
    p_sb.add_argument(
        "--volume-capture",
        type=float,
        default=0.50,
        help="Assumed share of observed trade volume captured passively (default: 0.50).",
    )
    p_sb.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )

    # ws-stream (real-time WebSocket orderbook & toxic-flow monitor)
    p_ws = sub.add_parser(
        "ws-stream",
        help="Connect to Kalshi authenticated WebSocket for sub-second orderbook & toxic-flow monitoring.",
    )
    p_ws.add_argument(
        "--tickers",
        type=str,
        required=True,
        help="Comma-separated Kalshi market tickers to subscribe to.",
    )
    p_ws.add_argument(
        "--duration-seconds",
        type=float,
        default=30.0,
        help="Seconds to stream before disconnecting cleanly (default: 30.0).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    settings = BotSettings()

    if args.command == "check-safety":
        guard = SafetyGuard(settings.trading_base_url, settings.safety)
        guard.assert_startup_safe()
        env_label = settings.safety.trading_env.strip().upper()
        print(f"Safety check PASSED ({env_label} host lock enforced, kill switch disengaged).")
        print(json.dumps(settings.redacted_summary(), indent=2))
        return 0

    if args.command == "prod-readiness":
        audit = run_production_readiness_audit(settings)
        print(json.dumps(audit, indent=2))
        return 0 if audit["production_ready_engineering"] else 2

    if args.command == "discover":
        with Stage1Collector(settings) as collector:
            discovered, mapped = collector.discover_and_map_stations(
                include_single_date_rain=args.include_single_date_rain,
                refresh_nws_metadata=True,
            )
            print(
                f"Discovered {len(discovered)} open daily weather series and "
                f"mapped {mapped} station targets into {settings.db_path}."
            )
        return 0

    if args.command == "collect":
        with Stage1Collector(settings) as collector:
            if args.loop:
                collector.run_loop(
                    interval_minutes=args.interval_minutes,
                    fetch_orderbooks=False if args.no_orderbooks else None,
                )
            else:
                stats = collector.run_once(
                    discover=True,
                    fetch_orderbooks=False if args.no_orderbooks else None,
                    collect_forecasts=not args.skip_forecasts,
                    collect_observations=not args.skip_observations,
                    collect_settlements=not args.skip_settlements,
                )
                print(json.dumps(stats.__dict__, indent=2))
        return 0

    if args.command == "report":
        report = generate_stage1_report(settings.db_path)
        text = (
            json.dumps(report, indent=2)
            if args.format == "json"
            else format_report_markdown(report)
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"Report written to {args.output}")
        else:
            print(text)
        return 0

    if args.command == "backtest":
        res = run_stage2_backtest(
            settings.db_path,
            safety_margin=args.safety_margin,
            contracts_per_trade=args.contracts,
        )
        print(
            json.dumps(res, indent=2)
            if args.format == "json"
            else format_backtest_markdown(res)
        )
        return 0

    if args.command == "demo-trade":
        with DemoTrader(settings, dry_run=args.dry_run) as trader:
            if args.loop:
                trader.run_loop(interval_minutes=args.interval_minutes)
            else:
                summary = trader.run_cycle()
                print(json.dumps(summary.__dict__, indent=2))
        return 0

    if args.command == "demo-report":
        rep = generate_demo_daily_report(settings.db_path)
        print(
            json.dumps(rep, indent=2)
            if args.format == "json"
            else format_demo_report_markdown(rep)
        )
        return 0

    if args.command == "scale-backtest":
        pre = _precompute_portfolio_replay(settings.db_path)
        baseline = run_portfolio_backtest(
            settings.db_path,
            initial_bankroll=args.bankroll,
            volume_capture_frac=args.volume_capture,
            precomputed=pre,
        )
        scaled = run_scaled_portfolio_backtest(
            settings.db_path,
            initial_bankroll=args.bankroll,
            ladder_levels=args.ladder_levels,
            volume_capture_frac=args.volume_capture,
            precomputed=pre,
        )
        if args.format == "json":
            print(json.dumps({"scaled": scaled, "baseline": baseline}, indent=2))
        else:
            print(format_scaled_backtest_markdown(scaled, baseline))
        return 0

    if args.command == "ws-stream":
        import asyncio
        from kalshi_weather.kalshi_ws import KalshiWebSocketClient

        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
        guard = SafetyGuard(settings.trading_base_url, settings.safety)
        guard.assert_startup_safe()

        async def _run_ws() -> None:
            client = KalshiWebSocketClient(
                trading_base_url=settings.trading_base_url,
                safety_limits=settings.safety,
                api_key_id=settings.api_key_id,
                private_key_path=settings.private_key_path,
            )
            await client.stream_once(
                market_tickers=tickers,
                channels=("orderbook_delta", "ticker"),
                max_seconds=max(1.0, float(args.duration_seconds)),
            )
            summary = {
                "tickers": tickers,
                "messages_received": client.messages_received,
                "books": {
                    tk: {
                        "best_bid": bk.best_yes_bid,
                        "best_ask": bk.best_yes_ask,
                        "imbalance": bk.book_imbalance,
                        "recent_mid_delta": bk.recent_mid_delta(),
                    }
                    for tk, bk in client.books.items()
                },
            }
            print(json.dumps(summary, indent=2))

        asyncio.run(_run_ws())
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
