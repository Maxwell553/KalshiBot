"""Recheck submitted order economics when every later signal and print disappears."""
from pathlib import Path

from kalshi_weather import capacity_study as cap
from kalshi_weather.liquidity_study import build_study_policy
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.tape import write_json, windows
from kalshi_weather.prior_tape import load_prefixes
from kalshi_weather.volume_replay import stress_variants
from research import inventory_replay as inv
from research.arrival_study import verified_history, LIMITED


def before(data, tape, cutoff):
    # Alter outcomes only while they are still unavailable. Keep timestamps,
    # quantities and observed outcomes that could legitimately affect spending.
    quotes = [dict(q, result="no" if q["result"] == "yes" else "yes")
              if q["available_at"] > cutoff else q.copy()
              for q in data["quotes"] if q["ready"] <= cutoff]
    names = {q["ticker"] for q in quotes}
    rows = {tk:[r for r in tape[tk] if r[0] < cutoff] for tk in names}
    return dict(data, quotes=quotes, books={tk:[] for tk in names}), rows


def rules(data, history, bounds, is_pilot):
    if is_pilot:
        return {"pilot": data}
    return {k:v for k,v in stress_variants(data, history, {t:[bounds[t]] for t in history})
            if k in ("baseline", LIMITED)}


def orders(data, history, bounds, pilot, case, mode):
    sim = cap.simulate_capacity(data, history,
        cap.build_unchanged_pilot_policy(100) if pilot else build_study_policy(50000), case,
        calendar_days=data["target_calendar"], verify_profile=pilot, include_ledger=True,
        arrival_stress=mode, coverage=bounds)
    # Future fill details and diagnostic flags cannot be part of a submission.
    return [(r["ready"],r["ticker"],r.get("side","ask"),r["limit"],r["requested_contracts"],
             r["risk_reserved"],r["cancel_at"],r.get("liquidity_clip")) for r in sim["ledger"]]


def check(root):
    origin, frozen, receipt, extra = inv.inputs(root)
    (_, _, small, st), (key, _, large, lt) = inv.samples(root, frozen, receipt, extra)
    history, bounds = verified_history(small, st, large, lt,
        load_prefixes(root/key, root/"research/prefix-15m.json"))
    original = inv.read(root/"arrival-study/results.json")
    if (fingerprint(history) != original["history"]["history_sha256"]
            or original["history"]["selection"] != origin["selection"]):
        raise ValueError("Different historical inputs")
    return check_sequences(small, large, history, bounds, fingerprint(original))


def check_sequences(small, large, history, bounds, study_hash):
    checks = []
    for pilot, sample in [(True,small),(False,large)]:
        tape = {tk:history[tk] for tk in windows(sample)}
        baseline = rules(sample, tape, bounds, pilot)
        all_orders = {(key, case, mode):orders(data,tape,bounds,pilot,case,mode)
                      for key,data in baseline.items()
                      for case in cap.STUDY_EXECUTION_SCENARIOS[:3]
                      for mode in ("transit", "feed_gap", "after_minute", "book")}
        times = sorted({r["ready"] for r in sample["quotes"]})
        for i in (1,2,3,4):
            cutoff = times[i*len(times)//5]
            partial, trades = before(sample, tape, cutoff)
            variants = rules(partial, trades, bounds, pilot)
            for name, data in variants.items():
                expected = [(q["ticker"], q["ready"], q.get("liquidity_clip"))
                            for q in baseline[name]["quotes"] if q["ready"] <= cutoff]
                if expected != [(q["ticker"], q["ready"], q.get("liquidity_clip")) for q in data["quotes"]]:
                    raise AssertionError("A future record changed candidate participation")
            for (name,case,mode), ledger in all_orders.items():
                expected = [r for r in ledger if r[0] <= cutoff]
                trial = orders(variants[name], trades, bounds, pilot, case, mode)
                if trial != expected:
                    raise AssertionError((name,case.name,mode,cutoff,"order decisions changed"))
                checks.append(dict(cutoff=cutoff, strategy=name, mode=mode, scenario=case.name,
                    compared=len(expected), order_hash=fingerprint(expected),
                    labels_flipped=sum(q["available_at"]>cutoff for q in partial["quotes"]),
                    prints_removed=sum(len(rows) for rows in tape.values())-sum(len(rows) for rows in trades.values())))
    return dict(live_authorized=False, eligible_for_promotion=False, study_hash=study_hash,
                scope="post_selection_order_decisions_only", comparisons=checks)


if __name__ == "__main__":
    root = Path("data/pilot100")
    results = check(root)
    write_json(root/"arrival-study/causality.json", results)
    print(len(results["comparisons"]), "unchanged submission sequences")
