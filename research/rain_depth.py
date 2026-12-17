"""Optimistic historical depth check, never an order path or a claim of execution."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime
from decimal import Decimal as D
from pathlib import Path

from kalshi_weather.backtest import _open_readonly_sqlite
from kalshi_weather.fees import compute_fee
from kalshi_weather.observation_index import ObservationIndex
from kalshi_weather.pilot100.inputs import fingerprint, epoch
from kalshi_weather.pilot100.tape import write_json
from kalshi_weather.stations import lst_day_utc_bounds
from research.inventory_audit import inventory
from research.prepare_inventory import dates


def select(db, calendar):
    meta, sweeps, _ = inventory(db, calendar)
    weather = ObservationIndex(db)
    seen, wet, pending, picks = set(), set(), {}, {}
    post_rain = Counter()
    for stamp in sorted(sweeps, key=epoch):
        at = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        for tk, bid, ask, _, size, _ in sweeps[stamp]:
            m = meta[tk]
            if m["series_ticker"] != "KXRAIN":
                continue
            if m["strike_type"] != "greater" or m["floor_strike"] != 0 or m["cap_strike"] is not None:
                raise ValueError("Unexpected rain terms")
            day, station, tz = m["target_date_lst"], m["station_icao"], m["timezone"]
            start, end = lst_day_utc_bounds(date.fromisoformat(day), tz)
            if not start <= at < end:
                continue
            seen.add(tk)
            qty = max(0, int(size or 0)) if 0 <= bid < ask < 1 else 0
            if tk in pending:
                first = pending.pop(tk)
                first["next"] = stamp
                first["persistent_qty"] = min(first["qty"], qty) if ask <= first["ask"] else 0
            if not weather.load_intraday_observed_extremes_detailed(
                    station_icao=station, target_date_lst=day, tz_name=tz, as_of_dt=at)[2]:
                continue
            wet.add(tk)
            post_rain[f"{bid}/{ask}/{size}"] += 1
            if qty and tk not in picks:
                picks[tk] = pending[tk] = dict(day=day, station=station, stamp=stamp, ask=ask,
                                                qty=qty, next=None, persistent_qty=0)
    return dict(calendar=calendar, same_day=len(seen), wet=sorted(wet), picks=picks, post_rain=dict(post_rain),
                live_authorized=False, validated=False)


def summarize(selection, outcomes, size):
    totals = dict.fromkeys(("cost", "if_all_yes", "lower", "upper"), D(0))
    counts = defaultdict(int)
    daily = defaultdict(D)
    for tk, row in selection["picks"].items():
        n = row[size]
        if n <= 0:
            continue
        price = D(str(row["ask"]))
        cost = price*n + compute_fee(n, price, is_maker=False)
        counts[outcomes.get(tk, "unknown")] += 1
        totals["cost"] += cost
        totals["if_all_yes"] += n-cost
        daily[row["day"]] += n-cost
        for key, default in (("lower", "no"), ("upper", "yes")):
            totals[key] += (n if outcomes.get(tk, default) == "yes" else 0) - cost
    return dict(outcomes=dict(counts), daily_all_yes={k:float(daily[k]) for k in selection["calendar"]},
                **{k:float(v) for k,v in totals.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    with closing(_open_readonly_sqlite(args.db)) as db:
        db.execute("BEGIN")
        selected = select(db, dates("2026-12-08", "2026-12-15"))
        key = fingerprint(selected)
        write_json(args.folder/("rain-"+key+".json"), selected)
        outcomes = dict(db.execute("SELECT market_ticker, result FROM settlements WHERE result IN ('yes','no')"))
    report = dict(selection=key, same_day=selected["same_day"], wet=len(selected["wet"]),
                  wet_outcomes=dict(Counter(outcomes.get(tk, "unknown") for tk in selected["wet"])),
                  post_rain=selected["post_rain"], quotes=len(selected["picks"]), live_authorized=False, validated=False,
                  first=summarize(selected, outcomes, "qty"),
                  persistent=summarize(selected, outcomes, "persistent_qty"))
    write_json(args.folder/"rain-depth.json", report)
    print(report)
