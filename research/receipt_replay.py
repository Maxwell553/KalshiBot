"""Rescore a sealed replacement selection with independently checked historical tape windows.

The earlier order ledger remains unchanged. Reuse its execution data only where
coverage is complete. For any extended window, download the entire new interval
including the lookback, then check every overlapping print against the prior tape.
"""
import argparse
from contextlib import closing
from pathlib import Path

from kalshi_weather.backtest import _open_readonly_sqlite
from kalshi_weather.pilot100.inputs import epoch, fingerprint
from kalshi_weather.pilot100.tape import backfill, windows, write_json
from kalshi_weather.pilot100.settlement_clock import validate_clock
from research import arrival_study as ar, inventory_replay as inv


def prepare(root, path):
    selected = inv.read(path)
    _, original, receipts, extra = inv.inputs(root)
    if (path.stem != fingerprint(selected) or selected["live_authorized"] is not False
            or selected["markets"] != original["markets"] or selected["calendar"] != original["calendar"]):
        raise ValueError("Unexpected selection, market universe or calendar")
    quotes = selected["pilot"] + selected["expanded"]
    if any(set(q) & {"result", "settle", "available_at", "pending_stress"} for q in quotes):
        raise ValueError("Found outcomes in signal stage")
    (_, _, pilot, small), (name, _, expanded, full) = inv.samples(root, original, receipts, extra)
    prefix = ar.load_prefixes(root/name, root/"research/prefix-15m.json")
    history, prior = ar.verified_history(pilot, small, expanded, full, prefix)
    old = inv.read(root/"arrival-study/results.json")["history"]
    if fingerprint(history) != old["history_sha256"] or original["calendar"] != old["calendar"]:
        raise ValueError("Prior tape changed")
    bounds = windows(dict(quotes=[dict(q, ready=q["ready"]-ar.LOOKBACK) for q in quotes]))
    need = {tk: (a,b) for tk,(a,b) in bounds.items()
            if tk not in prior or prior[tk][0] > a or prior[tk][1] < b}
    return selected, original, pilot, expanded, history, prior, bounds, need, old


def collect(root, path, output, db_path):
    new, _, pilot, expanded, _, _, _, need, _ = prepare(root, path)
    query = dict(quotes=[dict(ticker=tk, ready=a, expires=b) for tk,(a,b) in need.items()])
    more = backfill(query, output/"cache") if need else {}
    known = {q["ticker"] for q in pilot["quotes"] + expanded["quotes"]}
    labels = {}
    with closing(_open_readonly_sqlite(db_path)) as db:
        db.execute("BEGIN")
        for tk in set(need) - known:
            row = db.execute("""SELECT result, settlement_value_dollars, settlement_ts, fetched_at, target_date,
                              event_ticker, close_time FROM settlements WHERE market_ticker=?""", (tk,)).fetchone()
            if row is None:
                raise ValueError("New market lacks an observed settlement. Record its unresolved state first.")
            labels[tk] = dict(row)
    payload = dict(selection=fingerprint(new), trades=more, labels=labels, live_authorized=False)
    dest = output / (fingerprint(payload)+".json")
    write_json(dest, payload)
    print(dest, len(more), "windows,", sum(map(len, more.values())), "public trades,", len(labels), "new outcomes")
    return dest


def check_tape(history, prior, bounds, need, more, folder):
    if set(need) != set(more):
        raise ValueError("Missing or extraneous public trade window")
    tape = {}
    for tk, (a, b) in bounds.items():
        if tk in need:
            rows = more[tk]
            cached = inv.read(folder/"cache"/(fingerprint([tk,a,b])+".json"))
            if (cached != dict(ticker=tk, start=a, end=b, trades=rows)
                    or any(not a <= row[0] <= b for row in rows)):
                raise ValueError("Trade window mismatch")
            if tk in prior:
                lo, hi = max(a,prior[tk][0]), min(b,prior[tk][1])
                if ([r for r in history[tk] if lo <= r[0] <= hi]
                        != [r for r in rows if lo <= r[0] <= hi]):
                    raise ValueError("Overlapping trade record changed")
            tape[tk] = rows
        else:
            if tk not in prior or prior[tk][0] > a or prior[tk][1] < b:
                raise ValueError("Missing tape coverage")
            tape[tk] = [r for r in history[tk] if a <= r[0] <= b]
    return tape


def attach(new, pilot, expanded, extra):
    known = {}
    for q in pilot["quotes"] + expanded["quotes"]:
        label = {k:q[k] for k in ("day","settle","available_at","result","pending_stress") if k in q}
        if label.get("pending_stress"):
            label["direction"] = q.get("side","ask")
        if known.setdefault(q["ticker"], label) != label:
            raise ValueError("Conflicting recorded outcomes")
    if set(extra) != {q["ticker"] for q in new["pilot"]+new["expanded"]} - set(known):
        raise ValueError("Missing or unexpected extra label")
    for tk, row in extra.items():
        result = row["result"]
        settled = epoch(row["settlement_ts"])
        if (result not in ("yes","no") or row["settlement_value_dollars"] != int(result == "yes")
                or not tk.startswith(row["event_ticker"]+"-") or epoch(row["close_time"]) > settled):
            raise ValueError("Invalid payout or market identity")
        known[tk] = dict(day=row["target_date"], result=result, settle=settled,
                         available_at=max(settled,epoch(row["fetched_at"])+1))
    out = []
    for key, base in [("pilot",pilot), ("expanded",expanded)]:
        updated = []
        for q in new[key]:
            info = dict(known[q["ticker"]])
            if (info.pop("day") != q["day"] or info["settle"] < q["expires"]
                    or info.pop("direction", q.get("side","ask")) != q.get("side","ask")):
                raise ValueError("Label does not apply to this trade")
            updated.append(dict(q, **info))
        data = dict(base, quotes=updated, books={}, sources=new["sources"])
        validate_clock(data)
        out.append(data)
    return out


def run(root, path, supplement, dest):
    new, old, pilot, expanded, history, prior, bounds, need, ref = prepare(root, path)
    more = inv.read(supplement)
    if (supplement.stem != fingerprint(more) or more["selection"] != fingerprint(new)
            or more["live_authorized"] is not False):
        raise ValueError("Supplement does not match proposed orders")
    tape = check_tape(history, prior, bounds, need, more["trades"], supplement.parent)
    p, e = attach(new, pilot, expanded, more["labels"])
    variants = {"pilot": p, **dict(ar.stress_variants(e, tape, {tk:[v] for tk,v in bounds.items()}))}
    cases = {c.name:c for c in ar.cap.STUDY_EXECUTION_SCENARIOS[:3]}
    rows = []
    for prev in ref["rows"]:
        name, bank, mode, scenario = (prev[k] for k in ("strategy","bank","mode","scenario"))
        is_pilot = name == "pilot"
        policy = ar.cap.build_unchanged_pilot_policy(bank) if is_pilot else ar.build_study_policy(bank)
        data = variants[name]
        result = ar.score(data, {tk:tape[tk] for tk in windows(data)}, bounds, policy,
                          cases[scenario], None if mode == "original" else mode, is_pilot)
        rows.append(dict(strategy=name, bank=bank, mode=mode, scenario=scenario,
                         order_changes=prev["decisions"] != result["decisions"],
                         previous_net=[prev["net"],prev["high"]], **result))
    changes = {}
    for k, prior_key in [("pilot","asof_calendar_dec16"),("expanded","expanded_dec16")]:
        def ids(qs):
            return {(q["ticker"], q["snapshot"], q.get("side", "ask")) for q in qs}
        before, after = ids(old[prior_key]), ids(new[k])
        changes[k] = dict(original=len(before), updated=len(after),
                          dropped=len(before-after), added=len(after-before))
    report = dict(selection=path.stem, supplement=supplement.stem, original=fingerprint(old),
                  live_authorized=False, validated=False, actual_fills=False, changes=changes,
                  trades=sum(map(len,tape.values())), total_scenarios=len(rows),
                  modified_scenarios=sum(r["order_changes"] for r in rows), rows=rows)
    write_json(dest, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/kalshi_weather.sqlite"))
    args = parser.parse_args()
    root = Path("data/pilot100")
    supplement = args.supplement or collect(root, args.selection, args.dest/"supplement", args.db)
    out = run(root, args.selection, supplement, args.dest/"revised.json")
    print(out["changes"], out["modified_scenarios"], "of", out["total_scenarios"])
