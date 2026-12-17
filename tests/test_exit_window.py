from datetime import datetime, timedelta, timezone

import pytest

from kalshi_weather import demo_trader


@pytest.mark.parametrize("close", [None, "", "bad", "2026-12-17T05:00:00"])
def test_no_passive_exit_without_reliable_close(close):
    assert demo_trader._passive_exit_expiry(close, 90) is None


def test_no_passive_repost_after_crossing_close_window(monkeypatch):
    close = datetime(2026, 12, 17, 4, 59, tzinfo=timezone.utc)
    cutoff = close - timedelta(minutes=90)
    for seconds in (-6, -5, 0, 120, 5400):
        monkeypatch.setattr(demo_trader.time, "time", lambda: cutoff.timestamp() + seconds)
        expiry = demo_trader._passive_exit_expiry(close.isoformat(), 90)
        if seconds < -5:
            assert expiry == int(cutoff.timestamp())
        else:
            assert expiry is None
