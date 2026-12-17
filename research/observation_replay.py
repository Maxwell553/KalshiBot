"""Recompute archived order ledgers after a weather change on unchanged execution windows."""
import argparse
from pathlib import Path

from research import arrival_study as arrival, inventory_replay as inv
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.tape import windows, write_json

MODEL_FIELDS = {"edge", "fair", "raw"}


def refresh(old, new, data):
    """Only allow revised forecasts. The tape must cover the identical proposal in order."""
    changes = []
    updated = []
    for original, fresh, labeled in zip(old, new, data["quotes"], strict=True):
        if (set(original) != set(fresh) or any(labeled[k] != v for k, v in original.items())
                or any(fresh[k] != v for k, v in original.items() if k not in MODEL_FIELDS)):
            raise ValueError("Window or proposal changed. New execution evidence required.")
        if fresh != original:
            changes.append(dict(before=original, after=fresh))
        updated.append(dict(labeled, **fresh))
    return dict(data, quotes=updated), changes


def run(root, path):
    new = inv.read(path)
    if fingerprint(new) != path.stem or new["live_authorized"] is not False:
        raise ValueError("Invalid research selection")
    _, old, receipt, extra = inv.inputs(root)
    if new["calendar"] != old["calendar"] or new["markets"] != old["markets"]:
        raise ValueError("Weather dates or market coverage changed")
    prior = inv.read(root/"arrival-study/results.json")["history"]
    (a, _, pilot, small), (b, _, expanded, full) = inv.samples(root, old, receipt, extra)
    pilot, changes_a = refresh(old[a], new["pilot"], pilot)
    expanded, changes_b = refresh(old[b], new["expanded"], expanded)
    prefix = arrival.load_prefixes(root/b, root/"research/prefix-15m.json")
    tape, bounds = arrival.verified_history(pilot, small, expanded, full, prefix)
    if prior["history_sha256"] != fingerprint(tape) or prior["selection"] != fingerprint(old):
        raise ValueError("Prior evidence differs")
    variants = {"pilot": pilot, **dict(arrival.stress_variants(
        expanded, tape, {tk: [r] for tk, r in bounds.items()}))}
    cases = {c.name: c for c in arrival.cap.STUDY_EXECUTION_SCENARIOS[:3]}
    changed = []
    for ref in prior["rows"]:
        key, bank = ref["strategy"], ref["bank"]
        is_pilot = key == "pilot"
        policy = (arrival.cap.build_unchanged_pilot_policy(bank) if is_pilot
                  else arrival.build_study_policy(bank))
        data = variants[key]
        result = arrival.score(data, {tk: tape[tk] for tk in windows(data)}, bounds,
                               policy, cases[ref["scenario"]],
                               None if ref["mode"] == "original" else ref["mode"], is_pilot)
        if any(ref[k] != v for k, v in result.items()):
            changed.append(dict(before=ref, after=result))
    return dict(live_authorized=False, validated=False, selection=path.stem, original=fingerprint(old),
                pilot=changes_a, expanded=changes_b, cases=len(prior["rows"]), changed=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(Path("data/pilot100"), args.selection)
    write_json(args.output, report)
    print(report["cases"], "cases,", len(report["changed"]), "changes")
