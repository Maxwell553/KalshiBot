"""Long replay readers must reject stale prices and preserve receipt times."""
import importlib
import json
import os
from pathlib import Path

import pytest

from research import scale_alpha_long_cache as cache


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    for name in ("SNAPSHOT", "TAPE", "CACHE"):
        monkeypatch.setattr(cache, name, tmp_path / getattr(cache, name).name)
    cache.SNAPSHOT.write_bytes(b"synthetic")
    cache.TAPE.write_text(json.dumps(dict(trades={"fake": []}, tickers=1, prints=0,
                                          start_date="day", end_date="day")))
    source = tmp_path / "model.py"
    source.write_text("v1")
    monkeypatch.setattr(cache, "SOURCES", (source,))
    monkeypatch.setattr(cache.backtest, "_precompute_portfolio_replay", lambda db: {})
    sweeps = [[100, 40, [dict(settle_ts=200, avail_ts=300)]]]
    monkeypatch.setattr(cache.tape_backtest, "prepare_enriched_sweeps",
                        lambda *args, **kwargs: (sweeps, ["day"]))
    cache.main()
    return sweeps


@pytest.mark.parametrize("name", [
    "candidate", "guard_curve", "guard_neighborhood", "guard_transition", "search_topup_guard",
])
def test_reader_checks_prices_and_keeps_delayed_receipt(isolated, name):
    reader = importlib.import_module("research.scale_alpha_" + name)
    assert reader._load() == (isolated, ["day"], {"fake": []})
    source, = cache.SOURCES
    old = source.stat()
    source.write_text("v2")
    os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns))
    with pytest.raises(ValueError, match="inputs changed"):
        reader._load()


@pytest.mark.parametrize("name", ["SNAPSHOT", "TAPE"])
def test_new_input_bytes_invalidate_replay(isolated, name):
    path = getattr(cache, name)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="inputs changed"):
        cache.load_cache()


@pytest.mark.parametrize("payload", [None, "{", "{}", "[]"])
def test_incomplete_or_missing_cache_requires_rebuild(isolated, payload):
    if payload is None:
        cache.CACHE.unlink()
    else:
        cache.CACHE.write_text(payload)
    with pytest.raises(ValueError, match="python -m research.scale_alpha_long_cache"):
        cache.load_cache()


def test_uncheckpointed_snapshot_is_not_accepted(isolated):
    Path(str(cache.SNAPSHOT) + "-wal").write_bytes(b"pending")
    with pytest.raises(ValueError, match="WAL"):
        cache.load_cache()


def test_source_change_during_build_preserves_previous_output(isolated, monkeypatch):
    before = cache.CACHE.read_bytes()
    files = set(cache.CACHE.parent.iterdir())

    def changed(db):
        cache.SOURCES[0].write_text("v3")
        return {}

    monkeypatch.setattr(cache.backtest, "_precompute_portfolio_replay", changed)
    with pytest.raises(ValueError, match="during pricing"):
        cache.main()
    assert cache.CACHE.read_bytes() == before
    assert set(cache.CACHE.parent.iterdir()) == files
