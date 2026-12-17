"""python -m kalshi_weather.pilot100 {prepare,fetch,replay,check,rehearse}"""
import argparse
import json
from pathlib import Path

from kalshi_weather.config import BotSettings
from .checks import check, rehearse
from .inputs import build, fingerprint, source_hashes
from .replay import PAPER, SCENARIOS, replay
from .tape import backfill, book_windows, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only $100 pilot research. No order endpoints.")
    parser.add_argument("action", choices=["prepare", "fetch", "replay", "check", "rehearse"])
    parser.add_argument("--run", default="first", help="New directory name under data/pilot100")
    args = parser.parse_args()
    if args.action == "rehearse":
        result = rehearse()
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 2
    if args.action == "check":
        result = check(BotSettings())
        print(json.dumps(result, indent=2))
        return 2 if result["rehearsal_issues"] else 0
    if not args.run or args.run in (".", "..", "cache") or Path(args.run).name != args.run:
        parser.error("Supply a simple run name")
    root = Path("data/pilot100")
    folder = root / args.run
    inputs, prints = folder/"signals.json", folder/"tape.json"
    if args.action == "prepare":
        if folder.exists():
            parser.error("Run already exists. Use another --run name.")
        before = source_hashes()
        data = build(BotSettings().db_path)
        if before != data["sources"]:
            parser.error("Research code changed during preparation. Retry with a stable snapshot.")
        if not (data.get("point_in_time_audit") or {}).get("counts"):
            parser.error("Missing forecast timing audit. Cannot freeze a new pilot run.")
        if not data["quotes"]:
            parser.error("No eligible signals. Check collection times, fees and settlement data.")
        folder.mkdir(parents=True, exist_ok=False)
        write_json(inputs, data)
        print(f"{len(data['quotes'])} signals across {len(data['books'])} tickers.")
        return 0
    if not inputs.exists():
        parser.error("Run prepare first.")
    data = json.loads(inputs.read_text())
    if data.get("max_ttl", 0) < max(case.ttl for case in SCENARIOS):
        parser.error("Insufficient tape window. Prepare a new run.")
    digest = fingerprint(data)
    if args.action == "fetch":
        if prints.exists():
            parser.error("This run already has a tape. Use replay.")
        tape = backfill(data, root/"cache", include_book=True)
        spans = book_windows(data)
        write_json(prints, dict(signals_sha256=digest, trades=tape, tape_sha256=fingerprint(tape),
                   book_windows=spans, coverage_sha256=fingerprint([digest,spans,tape])))
        print(f"{sum(map(len, tape.values()))} public trades in {len(tape)} ticker windows.")
        return 0
    if not prints.exists():
        parser.error("Run fetch first.")
    raw = json.loads(prints.read_text())
    if raw["signals_sha256"] != digest or raw["tape_sha256"] != fingerprint(raw["trades"]):
        parser.error("Inputs have changed. Create a new run.")
    sources = source_hashes()
    summary = dict(signals_sha256=digest, tape_sha256=raw["tape_sha256"], sources=sources,
                   signal_sources=data.get("sources"), point_in_time_audit=data.get("point_in_time_audit"),
                   signals=len(data["quotes"]), tickers=len(data["books"]),
                   excluded_sweeps=data["excluded_sweeps"], sweeps=data["sweeps"],
                   profile=data["profile"], results=[], live_authorized=False)
    extended = "book_windows" in raw or "coverage_sha256" in raw
    summary["paper_timing_available"] = extended
    if not extended:
        print("Legacy tape lacks pre-entry coverage. Paper timing unavailable.")
    for case in ((PAPER,) if extended else ()) + SCENARIOS:
        result = replay(data, raw["trades"], case, archive=raw if case==PAPER else None)
        result.update(signals_sha256=digest, tape_sha256=raw["tape_sha256"])
        write_json(folder/(case.name+".json"), result)
        result.pop("ledger")
        summary["results"].append(result)
        print(f"{case.name:>18}   {result['fills']}/{result['orders']} orders filled, "
              f"{result['contracts']:.2f} contracts, net ${result['net_dollars']:+.2f}, "
              f"peak reserved ${result['max_reserved_dollars']:.2f}")
    summary["public_trades_in_windows"] = sum(map(len, raw["trades"].values()))
    write_json(folder/"summary.json", summary)
    print("Historical diagnostics only. No live authorization.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
