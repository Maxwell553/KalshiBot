"""Build or validate the long-sample tape replay without touching live accounts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time

from kalshi_weather import (
    backtest, market_receipts, model, observation_index, stations, tape_backtest, weather_mos, weather_nws,
)
from kalshi_weather.pilot100 import inputs as pilot_inputs

SNAPSHOT = Path("data/research/live_snapshot_long.sqlite")
TAPE = Path("data/research/long_public_tape.json")
CACHE = Path("data/research/live_alpha_long_cache.json")
PRICING_MODULES = (
    backtest, market_receipts, model, observation_index, pilot_inputs, stations, tape_backtest,
    weather_mos, weather_nws,
)
SOURCES = (Path(__file__), *(Path(module.__file__) for module in PRICING_MODULES))
REBUILD = "Rebuild with python -m research.scale_alpha_long_cache"


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _inputs() -> dict[str, str]:
    # The research DB must be a standalone snapshot. A nonempty WAL can
    # change query results without changing a byte of the main file.
    wal = SNAPSHOT.with_name(SNAPSHOT.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Use a standalone SQLite snapshot without pending WAL content")
    return {p.name: _digest(p) for p in (SNAPSHOT, TAPE, *SOURCES)}


def load_cache():
    """Reject old prices if the source data or pricing implementation changed."""
    try:
        with CACHE.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict) or payload.get("inputs") != _inputs():
            raise ValueError(f"Replay inputs changed. {REBUILD}")
        return payload["sweeps"], payload["days"], payload["tape"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"Missing or incomplete replay data. {REBUILD}") from exc


def main() -> None:
    t0 = time.monotonic()
    inputs = _inputs()
    payload = json.loads(TAPE.read_text(encoding="utf-8"))
    pre = backtest._precompute_portfolio_replay(SNAPSHOT)
    sweeps, days = tape_backtest.prepare_enriched_sweeps(
        pre, use_parametric_model=True, collection_delay_seconds=60.0,
    )
    # Preserve the actual availability timestamp separately from settlement.
    # Each simulation selects which one releases its capital.
    data = {
        "inputs": inputs,
        "sweeps": sweeps,
        "days": days,
        "tape": payload["trades"],
        "tape_tickers": payload["tickers"],
        "tape_prints": payload["prints"],
        "start_date": payload["start_date"],
        "end_date": payload["end_date"],
    }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as scratch:
        temp = Path(scratch) / CACHE.name
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        if _inputs() != inputs:
            raise ValueError(f"Replay inputs changed during pricing. {REBUILD}")
        temp.replace(CACHE)
    print(
        f"built {CACHE} in {time.monotonic() - t0:.1f}s sweeps={len(sweeps)} "
        f"days={days} tape_tickers={len(data['tape'])} prints={payload['prints']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
