"""Compare one predeclared volume limit with the original simulation.

History extends only the sizing input. Execution always uses the original tape.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

from . import capacity_study as cap
from . import liquidity_study as liq
from .pilot100.inputs import fingerprint
from .pilot100.tape import windows
from .prior_tape import LOOKBACK, load_prefixes


def with_volume_limit(data, full_tape, coverage, delay):
    """For a quote at t use [t-900, t-delay). Never shift actual order timing."""
    if not 0 <= delay < LOOKBACK:
        raise ValueError("Invalid feed delay")
    # The sizing function only sees tickers, clocks and historical trade records.
    signals = {"quotes": [dict(ticker=q["ticker"], ready=q["ready"] - delay) for q in data["quotes"]]}
    _, diagnostics = liq.annotate_quotes_for_tracks(
        signals, full_tape, covered_segments=coverage, lookback_seconds=LOOKBACK-delay)
    if not all(d.full_coverage for d in diagnostics):
        raise ValueError("Incomplete preceding trade coverage")
    result = [dict(q, liquidity_clip=d.liquidity_clip)
              for q, d in zip(data["quotes"], diagnostics, strict=True)]
    return dict(data, quotes=result)


def traded_away(q, trades, delay=2):
    """Conservative stale-book diagnostic using only pre-submission prints."""
    if not 0 <= q["ready"] - q["snapshot"] <= LOOKBACK or not 0 <= delay < LOOKBACK:
        raise ValueError("Insufficient quote history")
    # A taker already reaching the proposed level means queue and price
    # may have changed. Never inspect the latency period when deciding to skip.
    since = q.get("book_received", q["snapshot"])
    if not q["snapshot"] <= q.get("book_requested", since) <= since <= q["ready"]:
        raise ValueError("Invalid receipt times")
    return any(since <= ts < q["ready"]-delay and cap._compatible(q, side, price)
               for ts, side, price, _, _ in trades)


def stress_variants(data, history, coverage):
    limited = with_volume_limit(data, history, coverage, 2)
    stale = [traded_away(q, history[q["ticker"]]) for q in data["quotes"]]
    for name in ("baseline", "active", "limited"):
        for reject in (False, True):
            quotes = []
            for q, was_traded in zip(limited["quotes"], stale, strict=True):
                signal = dict(q)
                if name == "baseline" or (name == "active" and signal["liquidity_clip"] > 0):
                    signal.pop("liquidity_clip")
                if reject and was_traded:
                    signal["liquidity_clip"] = 0
                quotes.append(signal)
            yield name + (" + stale filter" if reject else ""), dict(data, quotes=quotes)


def run(folder, supplements, *, checks=False):
    data, tape, hashes = cap.load_pilot_artifacts(folder, verify_profile=False)
    prefix = load_prefixes(folder, supplements)
    history = {tk: prefix[tk] + rows for tk, rows in tape.items()}
    coverage = {tk: [(start-LOOKBACK, end)] for tk, (start, end) in windows(data).items()}
    cases = [s for s in cap.STUDY_EXECUTION_SCENARIOS if s.name in ("displayed_queue", "slow_and_costly")]
    if len(cases) != 2 or not data["profile"]["research_only"] or data["profile"]["live_authorized"]:
        raise ValueError("Incorrect scenarios or profile")
    results = []
    if checks:
        cases = cap.STUDY_EXECUTION_SCENARIOS[:4]
        variants = stress_variants(data, history, coverage)
    else:
        variants = ((delay, data if delay is None else with_volume_limit(data, history, coverage, delay))
                    for delay in (None, 0, 2, 30))
    for delay, signals in variants:
        eligible = sum(q.get("liquidity_clip", 1) > 0 for q in signals["quotes"])
        for case in cases:
            for bank in (100, 5000, 50000):
                policy = liq.build_study_policy(bank)
                sim = cap.simulate_capacity(signals, tape, policy, case,
                                            calendar_days=data["target_calendar"],
                                            verify_profile=False, include_ledger=True)
                ledger = sim.pop("ledger")
                liq.verify_ledger_budget_accounting(result=sim, ledger=ledger, policy=policy, case=case)
                results.append(dict(delay=2 if checks else delay, rule=delay if checks else None,
                                    eligible=eligible, **sim))
    return dict(hashes=hashes, prefix_sha256=fingerprint(prefix), prefix_records=sum(map(len, prefix.values())),
                active_markets=len(prefix), signals=len(data["quotes"]), calendar=data["target_calendar"],
                live_authorized=False, validated=False, checks=checks, results=results)


def report(result):
    lines = ["# Order size and recent trading volume", "",
             f"The study added {result['prefix_records']:,} earlier trades across {result['active_markets']} "
             f"markets to cover all {result['signals']:,} candidates. Only the original prints can fill orders.",
             "", "The limit is 10% of same-market contract volume over the preceding 15 minutes, rounded down. "
             "The delay excludes the last 0, 2 or 30 seconds of that window. A zero limit skips the quote. "
             "Every case uses the same capital, loss and hourly limits as the broader replay.",
             "", "| Account | Execution | Volume limit | Eligible | Filled / sent | Net | Daily | Daily % | Worst drawdown | Net if largest win flips |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    if result["checks"]:
        lines[4] = ("Active requires at least 10 contracts of volume over the preceding 15 minutes. "
                    "Limited additionally caps order size at 10% of volume, rounded down. "
                    "Both exclude the final two seconds. The stale filter skips a proposed ask if a YES taker "
                    "already traded at or above it, or a bid if a NO taker already traded at or below it, "
                    "from the snapshot minute through two seconds before submission. "
                    "This can exclude valid quotes because the archive lacks exact per-book receipt times.")
    for r in sorted(result["results"], key=lambda r: (r["bankroll_dollars"], r["scenario"]["name"])):
        label = r["rule"] or ("None" if r["delay"] is None else f"10%, {r['delay']}s delay")
        lines.append(f"| ${r['bankroll_dollars']:,.0f} | {r['scenario']['name']} | {label} | {r['eligible']} "
                     f"| {r['fills']} / {r['orders']} | ${r['net_dollars']:+,.2f} "
                     f"| ${r['mean_daily_dollars']:+,.2f} | {r['mean_daily_return_pct']:+.4f}% "
                     f"| ${r['settled_drawdown_dollars']:,.2f} | ${r['net_dollars_if_largest_win_flips']:+,.2f} |")
    lines.extend(["", "Development sample only. The public trade clock is not a feed receipt timestamp. "
                  "Exact queue position, acceptance, fees and market impact remain unverified. "
                  "Results include zero-trade dates. No live trading authorization."])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("supplements", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--checks", action="store_true", help="Compare stale quotes and market selection")
    args = parser.parse_args()
    result = run(args.folder, args.supplements, checks=args.checks)
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else report(result))
