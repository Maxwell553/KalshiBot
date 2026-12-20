"""Build the long-sample replay cache from the research snapshot and full tape.

Read-only. Does not touch live trading, credentials, or account endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time

from kalshi_weather.backtest import _precompute_portfolio_replay
from kalshi_weather.tape_backtest import prepare_enriched_sweeps

SNAPSHOT = Path("data/research/live_snapshot_long.sqlite")
TAPE = Path("data/research/long_public_tape.json")
CACHE = Path("data/research/live_alpha_long_cache.pkl")


def main() -> None:
    t0 = time.time()
    payload = json.loads(TAPE.read_text(encoding="utf-8"))
    tape = payload["trades"]
    pre = _precompute_portfolio_replay(SNAPSHOT)
    sweeps, days = prepare_enriched_sweeps(pre, use_parametric_model=True, collection_delay_seconds=60.0)
    sweeps_eval = [(r, t, [dict(it, avail_ts=it["settle_ts"]) for it in items]) for r, t, items in sweeps]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("wb") as fh:
        pickle.dump(
            {
                "db": str(SNAPSHOT),
                "db_mtime": SNAPSHOT.stat().st_mtime,
                "sweeps": sweeps_eval,
                "days": days,
                "tape": tape,
                "tape_tickers": payload["tickers"],
                "tape_prints": payload["prints"],
                "start_date": payload["start_date"],
                "end_date": payload["end_date"],
            },
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(
        f"built {CACHE} in {time.time() - t0:.1f}s sweeps={len(sweeps_eval)} "
        f"days={days} tape_tickers={len(tape)} prints={payload['prints']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
