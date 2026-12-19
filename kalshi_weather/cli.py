"""Command-line interface for the Kalshi weather bot (Stage 1: read-only collector)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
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
from kalshi_weather.config import BotSettings, load_settings
from kalshi_weather.demo_trader import (
    DemoTrader,
    format_demo_report_markdown,
    generate_demo_daily_report,
    run_production_readiness_audit,
)
from kalshi_weather.live_trader import (
    LiveTrader,
    assert_production_execution,
    run_live_smoke_test,
)
from kalshi_weather.report import format_report_markdown, generate_stage1_report
from kalshi_weather.safety import SafetyGuard, SafetyViolationError, assert_demo_execution


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    # Apply UTC only to the CLI's own handler. The default converter is local time.
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s",
                                  datefmt="%Y-%m-%dT%H:%M:%SZ")
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    logging.basicConfig(level=level, handlers=[handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalshi-weather",
        description="Kalshi weather research and execution. Demo is the default. Production commands can place real orders.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional explicit .env file (e.g. .env.live) isolating production config from demo .env.",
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
        help="Check the configured venue, kill switch and hard limits locally.",
    )

    # cancel-all (Phase 1 emergency fail-safe)
    p_ca = sub.add_parser(
        "cancel-all",
        help="Immediately cancel all resting orders on Kalshi (works even when kill switch is engaged).",
    )
    p_ca.add_argument(
        "--reason",
        type=str,
        default="manual CLI cancel-all",
        help="Audit reason recorded on canceled orders.",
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

    p_cost = sub.add_parser("cost-pilot", allow_abbrev=False,
        help="Review the isolated $100 cost experiment locally. No profitability gate or scaling.")
    mode = p_cost.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true", help="Read local cost receipts, including halted sessions.")
    mode.add_argument("--verify-account", action="store_true", help="Read-only production inventory check.")
    mode.add_argument("--execute", action="store_true", help="Explicitly start protected REAL MONEY trading.")

    # live-trade (Production real-money runner, strictly two-key locked)
    p_lt = sub.add_parser(
        "live-trade",
        help="Run strategy against Kalshi PRODUCTION environment (strictly requires two-key prod lock).",
    )
    p_lt.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate live PRODUCTION books & audit-log decisions without submitting orders.",
    )
    p_lt.add_argument(
        "--loop",
        action="store_true",
        help="Run live production trading continuously on an interval.",
    )
    p_lt.add_argument(
        "--interval-minutes",
        type=int,
        default=3,
        help="Minutes between live production trading cycles in --loop mode (default: 3).",
    )
    p_lt.add_argument(
        "--skip-clock-check",
        action="store_true",
        help="Skip clock sync for dry runs only.",
    )
    p_lt.add_argument(
        "--full-strategy",
        action="store_true",
        help="Opt into DemoTrader-equivalent full maker strategy (all price bands, active exits) while keeping all hard safety guards, clock sync, and risk caps. Real-world taker entries remain disabled unless --allow-real-world-taker is also passed.",
    )
    p_lt.add_argument(
        "--allow-real-world-taker",
        action="store_true",
        help="Explicitly opt into real-world taker entries under --full-strategy (disabled by default).",
    )

    # live-smoke-test (Production preflight + optional $0.01 1-contract order/cancel round-trip)
    p_ls = sub.add_parser(
        "live-smoke-test",
        help="Read-only production connectivity check. Cannot authorize trading.",
    )
    p_ls.add_argument(
        "--skip-ws",
        action="store_true",
        help="Legacy option. Skipping WebSocket verification is refused.",
    )
    p_ls.add_argument(
        "--ws-seconds",
        type=float,
        default=5.0,
        help="Seconds to stream during the production WebSocket check (default: 5.0).",
    )
    p_ls.add_argument(
        "--execute-order-test",
        action="store_true",
        help="Legacy option. The pilot rejects real-money smoke orders.",
    )
    p_ls.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Optional explicit US Fahrenheit market ticker for the smoke test.",
    )

    # live-report (Production account report)
    p_lr = sub.add_parser(
        "live-report",
        help="Generate live PRODUCTION trading report (orders, fills, PnL, calibration).",
    )
    p_lr.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )

    # prod-readiness
    sub.add_parser(
        "prod-readiness",
        help="Read-only engineering checks for the configured environment. Never authorizes trading.",
    )

    # scale-backtest ($50k+ scaling benchmark)
    p_sb = sub.add_parser(
        "scale-backtest",
        help="Compare scaled and baseline research replays using settled markets and aggregate volume estimates.",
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

    # record-tape (Phase 3 continuous read-only public WS tape recorder)
    p_tape = sub.add_parser(
        "record-tape",
        help="Record real-time public WebSocket orderbook deltas & trade prints to daily-partitioned JSONL.",
    )
    p_tape.add_argument(
        "--tickers",
        type=str,
        default="",
        help="Optional comma-separated market tickers (auto-discovers open weather markets if omitted).",
    )
    p_tape.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/tape"),
        help="Directory for daily-partitioned tape files (default: ./data/tape).",
    )
    p_tape.add_argument(
        "--depth",
        type=int,
        default=5,
        help="Top-N book levels captured alongside deltas (default: 5).",
    )
    p_tape.add_argument(
        "--duration-seconds",
        type=float,
        default=None,
        help="Optional duration in seconds (runs continuously if omitted).",
    )

    # lockbox (Phase 3 immutable forward shadow ledger)
    p_lb = sub.add_parser(
        "lockbox",
        help="Manage immutable forward Lockbox shadow experiments (freeze, grade, verify, list).",
    )
    p_lb.add_argument(
        "lockbox_action",
        choices=("freeze", "grade", "verify", "list"),
        help="Lockbox action to run.",
    )
    p_lb.add_argument("--name", type=str, default="candidate", help="Strategy name for `freeze`.")
    p_lb.add_argument("--lockbox-id", type=str, default="", help="Lockbox ID for `grade` or `verify`.")
    p_lb.add_argument("--target-days", type=int, default=30, help="Required forward calendar days (default: 30).")
    p_lb.add_argument("--target-city-days", type=int, default=1068, help="Statistical power city-day target (default: 1068).")

    # audit-settlements (Phase 3 settlement-source discrepancy auditor & station quarantine)
    sub.add_parser(
        "audit-settlements",
        help="Cross-check Kalshi settled expiration_value against NWS CLI/DSM and auto-quarantine discrepant stations.",
    )

    # archive-research (Phase 5 hot/cold storage split)
    p_arch = sub.add_parser(
        "archive-research",
        help="Split hot operational state and export heavy historical tables to daily-partitioned Parquet/NDJSON.",
    )
    p_arch.add_argument(
        "--ops-db",
        type=Path,
        default=Path("./data/ops_live.sqlite"),
        help="Path for lean hot operational SQLite DB (default: ./data/ops_live.sqlite).",
    )
    p_arch.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("./data/archive"),
        help="Directory for daily-partitioned Parquet/NDJSON archive (default: ./data/archive).",
    )

    # backup-db (Phase 5 online encrypted SQLite backup)
    p_bak = sub.add_parser(
        "backup-db",
        help="Create a WAL-safe gzip-compressed Fernet-encrypted SQLite backup.",
    )
    p_bak.add_argument(
        "--backup-dir",
        type=Path,
        default=Path("./data/backups"),
        help="Backup destination directory (default: ./data/backups).",
    )
    p_bak.add_argument(
        "--passphrase-env",
        type=str,
        default="KALSHI_BACKUP_PASSPHRASE",
        help="Environment variable containing the encryption passphrase.",
    )

    # check-clock (Phase 5 NTP/chrony clock sync guard for Kalshi ±30s auth window)
    sub.add_parser(
        "check-clock",
        help="Verify host clock drift against chrony/NTP or HTTPS Date (Kalshi ±30s auth window).",
    )

    # ops-status (Phase 5 lightweight operational status dashboard)
    p_stat = sub.add_parser(
        "ops-status",
        help="Generate operational status dashboard (JSON or standalone HTML).",
    )
    p_stat.add_argument(
        "--format",
        choices=("json", "html"),
        default="json",
        help="Output format (default: json).",
    )
    p_stat.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for HTML/JSON dashboard.",
    )

    # graduation-status (Phase 5 3-gate real-money graduation audit)
    p_grad = sub.add_parser(
        "graduation-status",
        help="Evaluate 3-Gate Real-Money Graduation Protocol (Shadow -> Micro-Live -> Segmented Scaling).",
    )
    p_grad.add_argument(
        "--lockbox-id",
        type=str,
        default="",
        help="Optional Lockbox ID to evaluate for Gate 1.",
    )

    p_grad.add_argument("--lockbox-db", type=Path,
                        help="Read the frozen experiment from a separate existing ledger.")
    p_grad.add_argument("--verify-account", choices=("demo", "production"),
                        help="Compare both account history tiers using signed GETs only. Must match configured venue.")

    # live-chart (read-only live animated balance & trade marker dashboard)
    p_lc = sub.add_parser(
        "live-chart",
        help="Serve a live-updating animated balance chart from SQLite (read-only, localhost only).",
    )
    p_lc.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Explicit SQLite ledger path (defaults to configured settings.db_path).",
    )
    p_lc.add_argument(
        "--env",
        choices=("production", "demo"),
        default=None,
        help="Trading environment filter (defaults to DB/settings environment).",
    )
    p_lc.add_argument(
        "--start-balance",
        type=float,
        default=100.0,
        help="Starting balance baseline in dollars (default: 100.0).",
    )
    p_lc.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Loopback bind host (default: 127.0.0.1).",
    )
    p_lc.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local HTTP port (default: 8765; 0 picks an available port).",
    )
    p_lc.add_argument(
        "--poll-seconds",
        type=float,
        default=3.0,
        help="Frontend fallback polling interval in seconds (default: 3.0).",
    )
    p_lc.add_argument(
        "--kalshi-poll-seconds",
        type=float,
        default=5.0,
        help="Read-only Kalshi GET balance poll interval when --env-file is provided (default: 5.0).",
    )
    p_lc.add_argument(
        "--no-live-api",
        action="store_true",
        help="Disable direct Kalshi read-only GET polling and use SQLite only.",
    )
    p_lc.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the chart in the default web browser.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    settings = load_settings(args.env_file) if args.env_file is not None else BotSettings()

    if args.command == "cost-pilot":
        from kalshi_weather.pilot100 import cost_pilot
        try:
            if args.report:
                print(json.dumps(cost_pilot.offline_report(settings.db_path), indent=2))
                return 0
            settings = cost_pilot.profile(settings)
            review = cost_pilot.check_local(settings)
            if args.verify_account or args.execute:
                if not args.env_file:
                    review["blockers"].append("Dedicated --env-file required")
                if not review["blockers"]:
                    if args.execute:
                        cost_pilot.execute(settings)
                        return 0
                    review["inventory"] = cost_pilot.verify_inventory(settings)
                    review["account_verified"] = True
            print(json.dumps(review, indent=2))
            return 2 if review["blockers"] else 0
        except Exception as exc:
            print(json.dumps(dict(error=str(exc) if isinstance(exc, SafetyViolationError) else type(exc).__name__,
                                  live_authorized=False)))
            return 2

    if args.command == "check-safety":
        guard = SafetyGuard(settings.trading_base_url, settings.safety)
        guard.assert_startup_safe()
        env_label = settings.safety.trading_env.strip().upper()
        print(f"Safety check PASSED ({env_label} host lock enforced, kill switch disengaged).")
        print(json.dumps(dict(settings.redacted_summary(), scope="configuration_only",
                              live_authorized=False), indent=2))
        return 0

    if args.command == "cancel-all":
        from kalshi_weather.kalshi_demo import KalshiDemoClient
        from kalshi_weather.safety import cancel_all_resting_orders
        from kalshi_weather.storage import WeatherStorage

        # Enforce host lock via SafetyGuard, intentionally bypassing kill-switch startup refusal
        # so operators can always pull resting orders even after engaging KILL_SWITCH!
        guard = SafetyGuard(settings.trading_base_url, settings.safety)
        api_key = settings.api_key_id.get_secret_value().strip() if settings.api_key_id else ""
        if not api_key or settings.private_key_path is None:
            print(json.dumps({"error": "KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH are required for cancel-all"}, indent=2))
            return 2
        env = settings.safety.trading_env.strip().lower()
        with WeatherStorage(settings.db_path) as st, KalshiDemoClient(
            trading_base_url=settings.trading_base_url,
            api_key_id=api_key,
            private_key_path=settings.private_key_path,
            safety_guard=guard,
        ) as client:
            res = cancel_all_resting_orders(
                client,
                storage=st,
                trading_env=env,
                reason=args.reason,
            )
        print(
            json.dumps(
                {
                    "trading_env": env,
                    "reason": res.reason,
                    "attempted": res.attempted,
                    "canceled": res.canceled,
                    "failed": res.failed,
                    "order_ids_canceled": list(res.order_ids_canceled),
                    "errors": list(res.errors),
                },
                indent=2,
            )
        )
        return 0 if res.failed == 0 else 2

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
        try:
            assert_demo_execution(settings.trading_base_url, settings.safety)
        except SafetyViolationError as exc:
            print(json.dumps({"error": str(exc), "live_authorized": False}))
            return 2
        with DemoTrader(settings, dry_run=args.dry_run) as trader:
            if args.loop:
                trader.run_loop(interval_minutes=args.interval_minutes)
            else:
                summary = trader.run_cycle()
                print(json.dumps(summary.__dict__, indent=2))
        return 0

    if args.command == "demo-report":
        rep = generate_demo_daily_report(settings.db_path, trading_env="demo")
        print(
            json.dumps(rep, indent=2)
            if args.format == "json"
            else format_demo_report_markdown(rep)
        )
        return 0

    if args.command == "live-trade":
        from kalshi_weather.pilot100.launch_review import require_launch
        from kalshi_weather.safety import ProcessLock

        try:
            assert_production_execution(settings, dry_run=args.dry_run)
            if not args.dry_run:
                if args.skip_clock_check:
                    raise SafetyViolationError("Clock sync is mandatory for live trading")
                if not args.full_strategy:
                    require_launch(settings)
            with LiveTrader(
                settings,
                dry_run=args.dry_run,
                verify_clock=not args.skip_clock_check,
                full_strategy=args.full_strategy,
                allow_real_world_taker=args.allow_real_world_taker,
            ) as trader:
                if args.loop:
                    trader.run_loop(interval_minutes=args.interval_minutes)
                else:
                    with ProcessLock(settings.db_path.parent / ".trader_production.lock"):
                        summary = trader.run_cycle()
                    print(json.dumps(summary.__dict__, indent=2))
        except SafetyViolationError as exc:
            print(json.dumps({"error": str(exc), "trading_env": settings.safety.trading_env,
                              "live_authorized": False}, indent=2))
            return 2
        return 0

    if args.command == "live-smoke-test":
        try:
            result = run_live_smoke_test(
                settings,
                check_ws=not args.skip_ws,
                execute_order_test=args.execute_order_test,
                test_ticker=args.ticker,
                ws_seconds=args.ws_seconds,
            )
        except SafetyViolationError as exc:
            print(json.dumps({"error": str(exc), "ready_to_trade_live": False}, indent=2))
            return 2
        print(json.dumps(result, indent=2))
        return 0 if result["checks_passed"] else 2

    if args.command == "live-report":
        rep = generate_demo_daily_report(settings.db_path, trading_env="production")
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

    if args.command == "record-tape":
        import asyncio
        from kalshi_weather.storage import WeatherStorage
        from kalshi_weather.tape_recorder import PublicTapeRecorder

        rec = PublicTapeRecorder(
            output_dir=args.output_dir,
            market_data_base_url=settings.market_data_base_url,
            depth=args.depth,
        )
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
        if not tickers:
            with WeatherStorage(settings.db_path) as st:
                series = st.get_active_series_tickers()
            tickers = rec.discover_active_weather_tickers(series)
        res = asyncio.run(
            rec.record(market_tickers=tickers, duration_seconds=args.duration_seconds)
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "lockbox":
        from kalshi_weather.lockbox import LockboxLedger

        with LockboxLedger(settings.db_path) as lb:
            if args.lockbox_action == "freeze":
                cfg_dict = settings.strategy.model_dump()
                run = lb.freeze_candidate(
                    strategy_name=args.name,
                    config_dict=cfg_dict,
                    target_forward_days=args.target_days,
                    target_city_days=args.target_city_days,
                )
                print(json.dumps(run, indent=2))
                return 0
            if args.lockbox_action == "list":
                print(json.dumps(lb.list_runs(), indent=2))
                return 0
            if args.lockbox_action == "verify":
                ok = lb.verify_integrity(args.lockbox_id)
                print(json.dumps({"lockbox_id": args.lockbox_id, "integrity_valid": ok}, indent=2))
                return 0 if ok else 2
            if args.lockbox_action == "grade":
                g = lb.grade(args.lockbox_id)
                print(json.dumps(g.__dict__, indent=2))
                return 0 if g.ready_for_promotion else 2

    if args.command == "audit-settlements":
        from kalshi_weather.settlement_auditor import audit_settlement_discrepancies
        from kalshi_weather.storage import WeatherStorage

        with WeatherStorage(settings.db_path) as st:
            summary = audit_settlement_discrepancies(st.conn)
        print(json.dumps(summary.__dict__, indent=2))
        return 0

    if args.command == "archive-research":
        from kalshi_weather.storage_split import (
            ARCHIVE_TABLE_DATE_COLS,
            OperationalStore,
            ResearchArchive,
        )

        with OperationalStore(args.ops_db) as ops:
            copied = ops.migrate_from_monolith(settings.db_path)
        arch = ResearchArchive(args.archive_dir)
        exported = [
            arch.export_table_daily_partitions(db_path=settings.db_path, table_name=tbl)
            for tbl in ARCHIVE_TABLE_DATE_COLS
        ]
        print(json.dumps({"hot_ops_migrated": copied, "cold_archives": exported}, indent=2))
        return 0

    if args.command == "backup-db":
        import os
        from kalshi_weather.ops import create_encrypted_backup

        pw = os.getenv(args.passphrase_env, "").strip()
        if not pw:
            print(json.dumps({"error": f"Environment variable {args.passphrase_env} is not set"}, indent=2))
            return 2
        res = create_encrypted_backup(
            db_path=settings.db_path,
            backup_dir=args.backup_dir,
            passphrase=pw,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "check-clock":
        from kalshi_weather.ops import check_clock_sync

        st_clk = check_clock_sync(allow_http_fallback=True)
        print(json.dumps(st_clk.__dict__, indent=2))
        return 0 if st_clk.healthy else 2

    if args.command == "ops-status":
        from kalshi_weather.ops import generate_status_dashboard, render_status_html

        dash = generate_status_dashboard(
            settings.db_path,
            trading_env=settings.safety.trading_env,
            check_clock=False,
        )
        out_txt = render_status_html(dash) if args.format == "html" else json.dumps(dash, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(out_txt, encoding="utf-8")
            print(f"Dashboard written to {args.output}")
        else:
            print(out_txt)
        return 0

    if args.command == "graduation-status":
        from math import fsum, isfinite

        from kalshi_weather.account_review import verify_account
        from kalshi_weather.graduation import evaluate_graduation_protocol
        from kalshi_weather.settlement_queue import backlog
        from kalshi_weather.lockbox import LockboxLedger
        from kalshi_weather.scaling import MarkoutMonitor
        from kalshi_weather.settlement_auditor import audit_settlement_discrepancies
        from kalshi_weather.storage import WeatherStorage

        env = settings.safety.trading_env.strip().lower()

        lb_grade = proof = account_review = None
        mon = MarkoutMonitor()
        if args.verify_account == "production" and not args.lockbox_id:
            print(json.dumps({"live_authorized": False, "error": "Explicit lockbox ID required for production review"}))
            return 2
        with (LockboxLedger(args.lockbox_db or settings.db_path, read_only=True) as lb,
              WeatherStorage(settings.db_path, read_only=True) as st):
            exists = lb.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lockbox_runs'"
            ).fetchone()
            runs = lb.list_runs() if exists else []
            lid = args.lockbox_id or (runs[0]["lockbox_id"] if runs else "")
            if lid and not any(r["lockbox_id"] == lid for r in runs):
                print(json.dumps({"live_authorized": False, "error": "Unknown lockbox ID"}))
                return 2
            if lid:
                lb_grade = lb.grade(lid)

            # Simulated markouts can inform research, never the live-fill gates.
            # Review the whole dedicated account. The rolling throttle's recent
            # sample can omit old fills and is unsuitable for promotion.
            rows = st.load_live_fill_markouts(trading_env=env, limit=-1) if env == "production" else []
            for row in rows:
                rec = mon.record_fill(
                    market_ticker=str(row["market_ticker"]),
                    segment=str(row["segment"]),
                    side=str(row["side"]),
                    fill_price=float(row["fill_price"]),
                    contracts=float(row["contracts"]),
                    model_prob=float(row["model_prob"]) if row["model_prob"] is not None else None,
                    fill_ts=str(row["fill_ts"]),
                    station_icao=str(row.get("station_icao") or ""),
                    fill_id=str(row["fill_id"]),
                    fee_dollars=row.get("fee_dollars"),
                )
                rec.markout_1m = row.get("markout_1m")
                rec.markout_5m = row.get("markout_5m")
                rec.markout_5m_started_at = row.get("markout_5m_started_at")
                rec.markout_5m_observed_at = row.get("markout_5m_observed_at")
                rec.markout_30m = row.get("markout_30m")
                rec.settlement_pnl_pc = row.get("settlement_pnl_pc")
            audit_sum = audit_settlement_discrepancies(st.conn, persist=False)
            pending_settlements = backlog(st.conn)
            if args.verify_account:
                account_review, proof = verify_account(settings, args.verify_account, st, lb, lb_grade, mon)

        sample = mon.records
        measured = None
        if sample and all(type(r.markout_5m) in (int, float) and isfinite(r.markout_5m) for r in sample):
            measured = fsum(r.markout_5m*r.contracts for r in sample) / fsum(r.contracts for r in sample)
        gstat = evaluate_graduation_protocol(
            settings=settings,
            lockbox_grade=lb_grade,
            markout_monitor=mon,
            execution_proof=proof,
            live_mean_markout_dollars=measured if measured is not None else 0.,
            # A successful REST account audit cannot verify WebSocket protection.
            ws_toxic_guard_verified=False,
            live_fills_count=len(mon.records),
            live_settled_markets=len({r.market_ticker for r in mon.records if r.settlement_pnl_pc is not None}),
            settlement_discrepancies=(audit_sum.unresolved_checks + len(audit_sum.active_quarantined_stations)
                                      + pending_settlements["blocking_contracts"]),
        )
        print(
            json.dumps(
                {
                    "current_stage": gstat.current_stage,
                    "account_review": account_review,
                    "measured_five_minute_gross_per_contract": measured,
                    "weather_source_audit": {
                        "pending_settlements": pending_settlements,
                        "series_days_checked": audit_sum.station_days_audited,
                        "contracts_checked": audit_sum.contracts_checked,
                        "binary_rain_checks": audit_sum.binary_rain_checks,
                        "incomplete_contracts": audit_sum.incomplete_contracts,
                        "affected_payouts": audit_sum.affected_payouts,
                        "value_mismatches": audit_sum.discrepancies_found,
                        "reviewed_corrections": audit_sum.reviewed_corrections,
                        "unresolved_checks": audit_sum.unresolved_checks,
                        "missing_reports": audit_sum.missing_official_reports,
                        "findings": audit_sum.findings,
                        "active_quarantines": audit_sum.active_quarantined_stations,
                    },
                    "environment": env,
                    "ws_guard_enabled": settings.strategy.enable_ws_toxic_guard,
                    "ws_guard_verified": False,
                    "live_authorized": False,
                    "recommended_max_bankroll_dollars": gstat.recommended_max_bankroll_dollars,
                    "recommended_ladder_levels": gstat.recommended_ladder_levels,
                    "unlocked_segments": list(gstat.unlocked_segments),
                    "gate1": gstat.gate1.__dict__,
                    "gate2": gstat.gate2.__dict__,
                    "gate3": gstat.gate3.__dict__,
                },
                indent=2,
            )
        )
        return 2 if account_review is not None and not account_review["completed"] else 0

    if args.command == "live-chart":
        from live_chart.server import LiveChartServer

        db_path = args.db if args.db is not None else settings.db_path
        env_filter = args.env if args.env is not None else (
            None if args.db is not None else settings.safety.trading_env
        )
        enable_live_api = bool(args.env_file is not None and not args.no_live_api)
        server = LiveChartServer(
            db_path,
            trading_env=env_filter,
            start_balance=args.start_balance,
            host=args.host,
            port=args.port,
            poll_seconds=args.poll_seconds,
            env_file=args.env_file,
            enable_live_api=enable_live_api,
            kalshi_poll_seconds=args.kalshi_poll_seconds,
        )
        print(
            f"Live balance chart serving at {server.url} "
            f"(db={server.db_path}, env={env_filter or 'auto'}, start=${args.start_balance:.2f}, "
            f"live_api={enable_live_api}, read-only)"
        )
        server.serve_forever(open_browser=not args.no_open)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
