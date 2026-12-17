"""Limits on the frozen maker strategy. Offline analysis only, outside the pilot package.

For each ticker, allow a clairvoyant choice of one non-empty maker order.
The replay keeps a filled ticker busy until settlement, even on partial fills.
All prints are granted free queue priority. Cross-market risk, order budgets,
fees and losses are ignored. Thus these results cannot be used to choose orders.
"""
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path
import argparse
import json
import math

from kalshi_weather.capacity_study import _compatible, _cost, contiguous_calendar_days, load_pilot_artifacts
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.tape import windows
from kalshi_weather.prior_tape import LOOKBACK, load_prefixes
from kalshi_weather.settlement_study import paired
from kalshi_weather.volume_replay import stress_variants


def opportunities(quotes, tape, *, ttl=900, latency=2):
    """Project only order terms and amounts. No result, edge or forecast is read."""
    if not 0 <= latency < ttl <= 3600:
        raise ValueError("Window outside recorded tape")
    seen = set()
    for tk, trades in tape.items():
        for t, side, px, qty, uid in trades:
            if (not uid or uid in seen or side not in ("yes", "no") or not math.isfinite(t)
                    or not 0 <= px <= 1 or not 0 < qty < math.inf):
                raise ValueError("Invalid or duplicate print")
            seen.add(uid)
    days, offers = {}, defaultdict(list)
    for q in quotes:
        tk = q["ticker"]
        clip = q.get("liquidity_clip")
        if (tk not in tape or days.setdefault(tk, q["day"]) != q["day"]
                or q.get("side", "ask") not in ("bid", "ask")
                or not 0 < q["limit"] < 1 or not 0 < q["ready"] < q["expires"] < math.inf
                or ("liquidity_clip" in q and (type(clip) is not int or clip < 0))):
            raise ValueError("Inconsistent quote")
        start, end = q["ready"]+latency, min(q["ready"]+ttl, q["expires"])
        size = sum((D(str(n)) for t, side, p, n, _ in tape[tk]
                    if start < t < end and _compatible(q, side, p)), D(0))
        if clip is not None:
            size = min(size, D(clip))
        if size:
            offers[tk].append((_cost(q), size))
    return days, offers


def ceiling(days, offers, calendar, bank, *, one_contract=False):
    """An upper bound conditional on the frozen proposals, tape and one-fill-per-ticker rule."""
    if (not days or not calendar or calendar != contiguous_calendar_days(calendar)
            or not set(days.values()) <= set(calendar) or set(offers)-set(days)
            or type(bank) is not int or bank <= 0):
        raise ValueError("Missing calendar, ticker identity or capital")
    market_cap = D(bank) / 100
    by_date = dict.fromkeys(calendar, D(0))
    by_family = Counter()
    for tk, rows in offers.items():
        best = D(0)
        for cost, size in rows:
            if not 0 < cost < 1 or not size.is_finite() or size <= 0:
                raise ValueError("Invalid price or volume")
            limit = market_cap // cost  # whole contracts posted, fractional fills permitted
            if one_contract:
                limit = min(limit, D(1))
            best = max(best, min(size, limit) * (1-cost))
        by_date[days[tk]] += best
        family = "rain" if tk.startswith("KXRAIN-") else "high" if tk.startswith("KXHIGH") else "low"
        by_family[family] += best
    target = D(bank)*D(".03")
    average = sum(by_date.values()) / len(calendar)
    return dict(bank=bank, target=float(target), tickers_with_volume=len(offers),
                daily_bound=float(average), daily_pct=float(100*average/bank),
                mean_target_possible_under_bound=average >= target,
                dates_below_target=sum(v < target for v in by_date.values()),
                by_date={k: float(v) for k,v in by_date.items()},
                by_family_daily={k: float(v/len(calendar)) for k,v in by_family.items()})


def study(root):
    result = {"live_authorized": False, "validated": False, "samples": {}}
    for folder, expanded in [("asof_calendar_dec16", False), ("expanded_dec16", True)]:
        data, tape, hashes = load_pilot_artifacts(root/folder, verify_profile=not expanded)
        strict = json.loads((root/"research"/f"strict-calibration-{folder}.json").read_text())
        paired(data, strict)
        hashes["strict_signals_sha256"] = fingerprint(strict)
        # This is a precondition for the one-positive-order relaxation. Do not
        # use the method for intraday exits or requoting after settlement.
        if not all(q["ready"] < q["expires"] <= q["settle"] <= q["available_at"]
                   for q in strict["quotes"]):
            raise ValueError("Invalid settlement horizon")
        calendar = data["target_calendar"]
        variants = [("temperature only", data)]
        if expanded:
            prefix = load_prefixes(root/folder, root/"research"/"prefix-15m.json")
            hashes["prefix_sha256"] = fingerprint(prefix)
            history = {tk: prefix[tk]+trades for tk,trades in tape.items()}
            coverage = {tk: [(lo-LOOKBACK,hi)] for tk,(lo,hi) in windows(data).items()}
            variants = [(n, x) for n,x in stress_variants(data,history,coverage)
                        if not n.startswith("active")]
        rows = []
        for rule, variant in variants:
            for ttl in (900,3600):
                if ttl > data["max_ttl"]:
                    raise ValueError("Missing coverage")
                days, offers = opportunities(variant["quotes"], tape, ttl=ttl)
                for bank in (100,1000,5000,10000,25000,50000):
                    row = ceiling(days, offers, calendar, bank, one_contract=bank==100)
                    rows.append(dict(rule=rule, minutes=ttl//60, **row))
        result["samples"][folder] = dict(hashes=hashes, calendar=calendar, quotes=len(data["quotes"]), rows=rows)
    return result


def render(report):
    lines = ["# How much profit could the recorded quotes support?", "",
             "This is an optimistic upper bound. Each ticker gets its most profitable possible single order "
             "with a guaranteed win, free queue priority and no fees. Only compatible public trades after "
             "two seconds and before expiry count. The order can use 1% of starting capital, with one "
             "contract at $100. All regional, total, hourly and loss limits are ignored.", "",
             "The settlement-only replay prevents a second filled order on the same ticker. Each public "
             "trade belongs to one ticker, so choosing a single order per ticker cannot reuse a print. "
             "The procedure looks at future volume to compute a bound and must never select actual orders. "
             "It ignores which side won. Daily averages include all eight weather dates, December 8–15.", "",
             "| Rule | Minutes | Capital | Markets with volume | Best possible daily mean | Daily % | Target | Dates below target |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for sample in report["samples"].values():
        for r in sample["rows"]:
            if r["bank"] not in (100,5000,50000):
                continue
            lines.append(f"| {r['rule']} | {r['minutes']} | ${r['bank']:,} | {r['tickers_with_volume']} | "
                         f"${r['daily_bound']:,.2f} | {r['daily_pct']:.3f}% | ${r['target']:,.0f} | "
                         f"{r['dates_below_target']} / {len(sample['calendar'])} |")
    return "\n".join(lines+["", "Limited caps order size at 10% of volume in the preceding 15 minutes, "
         "excluding the last two seconds. The stale filter rejects prices already reached during collection. "
         "The 60-minute case is a sensitivity test outside the pilot. Temperature above $100 uses hypothetical "
         "proportional sizing. Coverage is limited to recorded candidates and tape windows. These figures "
         "do not bound other strategies or future market activity."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = study(args.root)
    (args.root/"research"/"quote-capacity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(render(result))
