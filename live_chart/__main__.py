"""CLI entrypoint for `python -m live_chart`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from live_chart.server import DEFAULT_STATE_DIR, LiveChartServer

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="live-chart",
        description="Always-on read-only live animated balance & trade chart for Kalshi Weather Bot.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=REPO_ROOT / "data" / "live_prod" / "ledger.sqlite",
        help="SQLite ledger path (read-only; default: data/live_prod/ledger.sqlite).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file (e.g. .env.live) to enable real-time read-only Kalshi GET polling.",
    )
    parser.add_argument(
        "--env",
        choices=("production", "demo"),
        default=None,
        help="Trading environment filter (auto-detected from DB if omitted).",
    )
    parser.add_argument(
        "--start-balance",
        type=float,
        default=100.0,
        help="Starting balance baseline in dollars (default: 100.0).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Loopback bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local HTTP port (default: 8765).",
    )
    parser.add_argument(
        "--kalshi-poll-seconds",
        type=float,
        default=5.0,
        help="Read-only Kalshi balance poll cadence in seconds when --env-file is given (default: 5.0).",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=3.0,
        help="Browser fallback poll interval in seconds if SSE disconnects (default: 3.0).",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_STATE_DIR,
        help="Directory for live_ticks.jsonl cache (default: live_chart/state).",
    )
    parser.add_argument(
        "--no-live-api",
        action="store_true",
        help="Disable direct Kalshi read-only GET polling and use SQLite only.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open a browser tab on startup.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    env_file = args.env_file
    enable_live_api = bool(env_file is not None and not args.no_live_api)
    server = LiveChartServer(
        args.db,
        trading_env=args.env,
        start_balance=args.start_balance,
        host=args.host,
        port=args.port,
        poll_seconds=args.poll_seconds,
        env_file=env_file,
        enable_live_api=enable_live_api,
        kalshi_poll_seconds=args.kalshi_poll_seconds,
        state_dir=args.state_dir,
    )
    mode_label = f"real-time Kalshi GET ({args.kalshi_poll_seconds:.0f}s) + SQLite" if enable_live_api else "SQLite read-only"
    print(
        f"Live balance chart serving at {server.url} "
        f"(db={server.db_path}, mode={mode_label}, start=${args.start_balance:.2f})",
        flush=True,
    )
    server.serve_forever(open_browser=not args.no_open)
    return 0


if __name__ == "__main__":
    sys.exit(main())
