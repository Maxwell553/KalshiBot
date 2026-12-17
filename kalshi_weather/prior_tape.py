"""Fetch and verify the 15 minutes before each frozen replay tape begins.

Supplemental public history is used for sizing only. Original execution prints
and the signal set are never rewritten.
"""
import argparse
import json
import math
from pathlib import Path

from .capacity_study import load_pilot_artifacts
from .pilot100.inputs import fingerprint
from .pilot100.tape import backfill, windows

LOOKBACK = 900


def fetch_prefixes(folder, dest):
    data, _, hashes = load_pilot_artifacts(folder, verify_profile=False)
    bounds = windows(data)
    request = {"quotes": [dict(ticker=tk, ready=start-LOOKBACK, expires=start)
                          for tk, (start, _) in bounds.items()]}
    # Fetch the entire last fractional second as well. The boundary itself
    # belongs to the original tape and must not appear in both datasets.
    tape = backfill(request, dest.parent / "prior-cache")
    rows = {tk: [r for r in prints if r[0] < bounds[tk][0]] for tk, prints in tape.items()}
    payload = dict(hashes=hashes, seconds=LOOKBACK, history=rows, live_authorized=False)
    result = dict(payload=payload, sha256=fingerprint(payload))
    with dest.open("x") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True)
    return load_prefixes(folder, dest)


def load_prefixes(folder, dest):
    data, tape, hashes = load_pilot_artifacts(folder, verify_profile=False)
    doc = json.loads(dest.read_text())
    payload = doc["payload"]
    history = payload["history"]
    if (doc["sha256"] != fingerprint(payload) or payload["hashes"] != hashes
            or payload["seconds"] != LOOKBACK or payload["live_authorized"] is not False
            or set(history) != set(tape)):
        raise ValueError("Unverified supplemental tape")
    seen = {r[4] for rows in tape.values() for r in rows}
    bounds = windows(data)
    for tk, prefix in history.items():
        start = bounds[tk][0]
        if prefix != sorted(prefix):
            raise ValueError("Unordered supplemental tape")
        for ts, direction, px, qty, uid in prefix:
            if (not start-LOOKBACK <= ts < start or not uid or uid in seen
                    or direction not in ("yes", "no") or not 0 <= px <= 1
                    or not math.isfinite(qty) or qty <= 0):
                raise ValueError("Invalid supplemental trade")
            seen.add(uid)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    rows = (fetch_prefixes if args.fetch else load_prefixes)(args.folder, args.dest)
    print(json.dumps(dict(markets=len(rows), trades=sum(map(len, rows.values())),
                          markets_with_trades=sum(bool(v) for v in rows.values()), live_authorized=False)))
