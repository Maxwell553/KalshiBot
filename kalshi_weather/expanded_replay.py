"""Offline maker research across temperature and rain using actual public trades.

Run prepare (read-only database snapshot), fetch (anonymous public GETs) and
replay (offline) with a fresh run directory. No orders or credential access.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from . import capacity_study as cap
from .pilot100.inputs import build, fingerprint, source_hashes
from .pilot100.tape import backfill, write_json
from .scaling import classify_strategy_segment


def prepare(db: Path, folder: Path):
    if folder.exists():
        raise FileExistsError("Choose a fresh research directory")
    before = source_hashes()
    data = build(db, research_channels=True)
    if before != data["sources"] or not data["point_in_time_audit"]["counts"] or not data["quotes"]:
        raise ValueError("Changed source files, missing timing evidence or empty signals")
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "signals.json", data)


def fetch(folder: Path):
    path = folder / "tape.json"
    if path.exists():
        raise FileExistsError("A tape already exists for this experiment")
    data = json.loads((folder / "signals.json").read_text())
    if data["profile"].get("research_only") is not True:
        raise ValueError("Use a separate expanded research run")
    tape = backfill(data, folder.parent / "cache")
    write_json(path, dict(signals_sha256=fingerprint(data), trades=tape, tape_sha256=fingerprint(tape)))


def segment(q):
    return classify_strategy_segment(series_ticker=q["series"], side=q["side"], limit_price=q["limit"],
                                     obs_is_dsm_confirmed=q["dsm"], obs_physically_locked=q["locked"])


def summarize_ledger(ledger):
    parts = defaultdict(Counter)
    for order in ledger:
        row = parts[segment(order)]
        row["orders"] += 1
        row["fills"] += int(order["filled"] > 0)
        row["contracts"] += order["filled"]
        row["net"] += order["net"]
    return {k: {name: round(v, 6) for name, v in counts.items()} for k, counts in parts.items()}


def sensitivity(data, tape, case):
    """One factor at a time, on the original calendar. Do not select parameters from these rows."""
    rows = []
    for max_age, clip in [(60, None), (120, None), (300, None), (600, 25), (600, 100), (600, 200)]:
        quotes = [q for q in data["quotes"] if 0 <= q["ready"] - q["snapshot"] <= max_age]
        tickers = {q["ticker"] for q in quotes}
        params = dict(age_limit=max_age, clip=clip, candidates=len(quotes))
        if not quotes:
            rows.append(dict(params, fills=0, mean_daily_dollars=0, net_dollars_if_largest_win_flips=0))
            continue
        policy = replace(cap.build_hypothetical_proportional_policy(50000), max_contracts_per_order=clip)
        row = cap.simulate_capacity(dict(data, quotes=quotes), {t: tape[t] for t in tickers},
                                    policy, case, calendar_days=data["target_calendar"], verify_profile=False)
        rows.append(dict(params, **{k: row[k] for k in ("fills", "mean_daily_dollars",
                                                       "net_dollars_if_largest_win_flips")}))
    return rows


def study(data, tape, *, bankrolls=cap.DEFAULT_BANKROLLS, cases=cap.STUDY_EXECUTION_SCENARIOS):
    """One shared account per scenario. Report decomposition without choosing winning segments."""
    if (data["profile"].get("research_only") is not True or data["profile"].get("live_authorized") is not False
            or not data.get("point_in_time_audit", {}).get("counts") or not data.get("target_calendar")):
        raise ValueError("Missing research-only profile, audit or frozen calendar")
    calendar = data["target_calendar"]
    if calendar != cap.contiguous_calendar_days(calendar):
        raise ValueError("Calendar must include zero-signal days")
    for q in data["quotes"]:
        if (q["day"] not in calendar or q["side"] not in ("bid", "ask")
                or not 0 <= q["ready"] - q["snapshot"] <= 601
                or not q["ready"] < q["expires"] <= q["settle"]
                or not 0 <= q["bid"] < q["ask"] <= 1
                or not (q["bid"] < q["limit"] <= q["ask"] if q["side"] == "ask"
                        else q["bid"] <= q["limit"] < q["ask"])):
            raise ValueError("Invalid research quote")
    options = dict(calendar_days=calendar, verify_profile=False)
    rows, bounds = [], {}
    for case in cases:
        if case.ttl > data["max_ttl"]:
            raise ValueError("Insufficient tape coverage")
        bounds[case.name] = cap.compute_tape_liquidity_ceiling(data, tape, case, **options)
        for bank in bankrolls:
            # The $100 row keeps a single-contract limit even for inexpensive bids.
            policy = cap.build_hypothetical_proportional_policy(bank)
            policy = replace(policy, name="expanded_maker", max_contracts_per_order=1 if bank == 100 else None,
                             description="Research only. 1% market, 2% region, 5% open and daily, "
                                         "80% floor, 10 orders/hour. One contract maximum at $100.")
            row = cap.simulate_capacity(data, tape, policy, case, include_ledger=True, **options)
            ledger = row.pop("ledger")
            row["segments"] = summarize_ledger(ledger)
            if abs(sum(s["net"] for s in row["segments"].values()) - row["net_dollars"]) > .00001:
                raise AssertionError("Segment attribution disagrees with settled portfolio")
            if case.name == "displayed_queue" and bank in (100, 50000):
                row["ledger"] = ledger
            rows.append(row)
    return dict(validated=False, live_authorized=False, calendar=calendar,
                signals=Counter(map(segment, data["quotes"])), markets=len(tape),
                prints=sum(map(len, tape.values())), results=rows, uncapped=bounds)


def report(result):
    days = result["calendar"]
    lines = ["# Rain and temperature maker replay", "",
             f"Weather dates {days[0]} through {days[-1]} including zero-trade dates. "
             f"{sum(result['signals'].values()):,} candidate quotes, {result['markets']} markets and "
             f"{result['prints']:,} recorded public trades. Historical research only. No trading authorization.", "",
             "One portfolio per row, both sides, 10 orders per hour, 1% per market, 2% per region, "
             "5% total open and daily risk, 80% equity floor. The $100 case permits one contract per order. "
             "The primary case rests for 15 minutes after collection with two seconds of latency. "
             "Stress cases vary quote lifetime, queue, latency or per-contract costs.", "",
             "| Scenario | Account | Orders with fills / sent | Contracts | Net | Daily mean | Daily return | 95% t interval | Worst settled drawdown |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["results"]:
        lo, hi = r["mean_daily_return_pct_t_ci95"]
        ci = f"[{lo:+.3f}%, {hi:+.3f}%]" if lo is not None else "insufficient dates"
        lines.append(f"| {r['scenario']['name']} | ${r['bankroll_dollars']:,.0f} | {r['fills']} / {r['orders']} "
                     f"| {r['filled_contracts']:,.2f} | ${r['net_dollars']:+,.2f} | ${r['mean_daily_dollars']:+,.2f} "
                     f"| {r['mean_daily_return_pct']:+.4f}% | {ci} | ${r['settled_drawdown_dollars']:,.2f} |")
    lines += ["", "## Attribution within the primary portfolio", "",
              "| Account | Segment | Candidates | Orders | Fills | Contracts | Net |", "|---:|---|---:|---:|---:|---:|---:|"]
    for r in result["results"]:
        if "ledger" in r:
            for seg, count in sorted(result["signals"].items()):
                a = Counter(r["segments"].get(seg, {}))
                lines.append(f"| ${r['bankroll_dollars']:,.0f} | {seg} | {count} | {a['orders']} | {a['fills']} "
                             f"| {a['contracts']:,.2f} | ${a['net']:+,.2f} |")
    if "sensitivity" in result:
        lines += ["", "## Sensitivity at $50,000", "",
                  "Exploratory changes to one limit at a time. Quote age runs from the start of the "
                  "recorded minute to the end of collection. Exact per-market receipt times are unknown.", "",
                  "| Age limit (s) | Contracts per order | Candidates | Fills | Net/day | Total if largest winner loses |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for row in result["sensitivity"]:
            lines.append(f"| {row['age_limit']} | {row['clip'] or 'Risk limits only'} | {row['candidates']} "
                         f"| {row['fills']} | ${row['mean_daily_dollars']:+,.2f} "
                         f"| ${row['net_dollars_if_largest_win_flips']:+,.2f} |")
    lines += ["", "## Limits of the recorded opportunities", "",
              "| Scenario | Uncapped net/day | All wins, free queue and no costs per day |",
              "|---|---:|---:|"]
    for name, b in result["uncapped"].items():
        lines.append(f"| {name} | ${b['mean_daily_dollars']:+,.2f} | ${b['all_wins_free_queue_bound_per_day']:,.2f} |")
    lines += ["", "The upper bound uses each eligible trade once and the most favorable compatible quote. "
              "It applies only to these frozen windows. All scenarios use the same historical signals. "
              "Each order reserves full collateral before fills. No leverage, stacking on one ticker, or volume extrapolation.",
              "", "The forecast inputs are time-filtered. Historical coverage still depends on settled markets, "
              "current metadata and overwritten records. Standard quadratic maker fees are assumed zero. "
              "Prints cannot establish order acceptance, actual queue rank, impact, or cancellation latency. "
              "Dates overlap development and can be correlated. Intervals are exploratory. No independent forward performance has been established."]
    return "\n".join(lines) + "\n"


def replay(folder: Path):
    data, tape, hashes = cap.load_pilot_artifacts(folder, verify_profile=False)
    result = study(data, tape)
    result["sensitivity"] = sensitivity(data, tape, cap.STUDY_EXECUTION_SCENARIOS[0])
    result.update(hashes=hashes, signal_sources=data["sources"], timing=data["point_in_time_audit"],
                  replay_sources={p.name: sha256(p.read_bytes()).hexdigest()
                                  for p in (Path(__file__), Path(cap.__file__))})
    write_json(folder / "results.json", result)
    (folder / "report.md").write_text(report(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fetch", "replay"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/kalshi_weather.sqlite"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.db, args.folder)
    elif args.action == "fetch":
        fetch(args.folder)
    else:
        replay(args.folder)
