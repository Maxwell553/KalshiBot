"""Isolate the effect of waiting for local receipts on two frozen development replays.

Run against the old archive and a new signal build. Do not edit or rebind
the original public trade tape. No settings, account access or order calls.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json

from . import capacity_study as cap
from .liquidity_study import build_study_policy, verify_ledger_budget_accounting
from .pilot100.inputs import fingerprint, build
from .pilot100.replay import replay
from .pilot100.settlement_clock import LEGACY, RECEIPT_CLOCK, validate_clock
from .pilot100.tape import windows, write_json
from .prior_tape import load_prefixes, LOOKBACK
from .volume_replay import stress_variants


def paired(old, new):
    """Only local settlement availability may differ between comparison arms."""
    if (validate_clock(old) != LEGACY or validate_clock(new) != RECEIPT_CLOCK
            or any(fingerprint(old[k]) != fingerprint(new[k]) for k in
                   ("target_calendar", "profile", "books", "max_ttl"))
            or fingerprint(old["quotes"]) != fingerprint([
                {k: v for k, v in q.items() if k != "available_at"} for q in new["quotes"]])):
        raise ValueError("Unpaired study. Rebuild and verify the signal universe.")
    return {q["ticker"]: q["available_at"] - q["settle"] for q in new["quotes"]}


def run(folder, rebuilt, supplement=None):
    expanded = supplement is not None
    old, tape, hashes = cap.load_pilot_artifacts(folder, verify_profile=not expanded)
    delays = paired(old, rebuilt)
    variants = [("unfiltered", old)]
    if expanded:
        if old["profile"].get("live_authorized") is not False or not old["profile"]["research_only"]:
            raise ValueError("Expected a research-only archive")
        prefix = load_prefixes(folder, supplement)
        hashes["prefix_sha256"] = fingerprint(prefix)
        coverage = {tk: [(start-LOOKBACK, end)] for tk, (start, end) in windows(old).items()}
        full = {tk: prefix[tk]+tape[tk] for tk in tape}
        variants.extend((k, v) for k, v in stress_variants(old, full, coverage) if k.startswith("limited"))
    info = dict(live_authorized=False, validated=False, hashes=hashes, rebuilt_sha256=fingerprint(rebuilt),
                quotes=len(old["quotes"]), markets=len(delays), median_delay_hours=median(delays.values())/3600,
                calendar=old["target_calendar"], results=[])
    available = {q["ticker"]: q["available_at"] for q in rebuilt["quotes"]}
    last_decision = max(q["ready"] for q in old["quotes"])
    info["markets_received_after_last_decision"] = sum(t > last_decision for t in available.values())
    for name, original in variants:
        received = dict(original, settlement_clock=RECEIPT_CLOCK,
                        quotes=[dict(q, available_at=available[q["ticker"]]) for q in original["quotes"]])
        for bank in ((100, 5000, 50000) if expanded else (100,)):
            policy = build_study_policy(bank) if expanded else cap.build_unchanged_pilot_policy(bank)
            for case in cap.STUDY_EXECUTION_SCENARIOS[:3]:
                rows = []
                for data in (original, received):
                    sim = cap.simulate_capacity(data, tape, policy, case, verify_profile=not expanded,
                                                include_ledger=True, calendar_days=info["calendar"])
                    orders = sim.pop("ledger")
                    verify_ledger_budget_accounting(result=sim, ledger=orders, policy=policy, case=case)
                    if not expanded:
                        pilot = replay(data, tape, case)
                        if ([(r["ticker"], r["ready"], r["filled"], r["net"]) for r in orders] !=
                                [(r["ticker"], r["ready"], r["filled"], r["net"]) for r in pilot["ledger"]]):
                            raise ValueError("Disagreement between pilot and capacity engines")
                    rows.append(dict(clock=sim["settlement_clock"], orders=len(orders), fills=sim["fills"],
                                     net=sim["net_dollars"], daily=sim["mean_daily_dollars"],
                                     pct=sim["mean_daily_return_pct"], drawdown=sim["settled_drawdown_dollars"],
                                     flip=sim["net_dollars_if_largest_win_flips"],
                                     held_past_last_decision=sum(r["filled"] > 0 and
                                         r.get("available_at", r["settle"]) > last_decision for r in orders),
                                     ledger_sha256=fingerprint(orders)))
                info["results"].append(dict(variant=name, bank=bank, case=case.name, comparison=rows))
    return info


def report(studies):
    lines = ["# Settlement timing in the historical replay", "",
             "The two simulations have identical signals, trade prints and weather dates. The first assumes "
             "immediate knowledge of exchange settlement. The second holds collateral until both exchange "
             "settlement and the end of the recorded local receipt second. Gross losses still belong to the "
             "exchange settlement day in UTC. The local timestamp can reflect a refresh or backfill. "
             "It is not a measurement of account update latency.", ""]
    for name, info in studies.items():
        lines += [f"## {name}", "", f"{info['quotes']:,} quotes and {info['markets']} markets over "
                  f"{len(info['calendar'])} weather dates. Median delay by market was {info['median_delay_hours']:.2f} hours. "
                  f"{info['markets_received_after_last_decision']} markets had receipts later than the last proposal.",
                  "", "| Account | Sizing | Execution | Exchange only, daily | With receipt, daily | Daily % | Fills before → after | Drawdown after | Net if best win flips |",
                  "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
        for row in info["results"]:
            a, b = row["comparison"]
            lines.append(f"| ${row['bank']:,} | {row['variant']} | {row['case']} | ${a['daily']:+.2f} "
                         f"| ${b['daily']:+.2f} | {b['pct']:+.4f}% | {a['fills']} → {b['fills']} "
                         f"| ${b['drawdown']:.2f} | ${b['flip']:+.2f} |")
        lines.append("")
    return "\n".join(lines+["Limited sizes are capped at 10% of the previous 15 minutes of volume, "
        "excluding the last two seconds. The stale filter also skips prices already reached by compatible "
        "trades during collection. These eight dates overlap model development. No real orders or validation."])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--rebuild-from", type=Path)
    args = p.parse_args()
    research = args.root/"research"
    studies = {}
    for name, folder, expanded in (("Temperature pilot", "asof_calendar_dec16", False),
                                    ("Broader research", "expanded_dec16", True)):
        path = research/f"with-receipts-{folder}.json"
        if args.rebuild_from:
            if path.exists():
                raise FileExistsError("Keep existing receipts. Use a fresh study directory.")
            write_json(path, build(args.rebuild_from, research_channels=expanded))
        studies[name] = run(args.root/folder, json.loads(path.read_text()),
                            research/"prefix-15m.json" if expanded else None)
    write_json(research/"settlement-timing.json", studies)
    print(report(studies))
