"""The short query is only a fast path. It cannot relax evidence checks."""
from datetime import datetime, timedelta, timezone

import pytest

from kalshi_weather.observation_index import latest_usable_temperature
from kalshi_weather.storage import WeatherStorage


@pytest.mark.parametrize("station", [None, "KSYN"])
@pytest.mark.parametrize("age,receipt,temp,winner", [
    (10, 1, 70, 10), (120, 1, 70, 120), (121, 1, 70, 121),
    (1, 1, 70, 201), (5, 0, 70, 201), (10, 1, 500, 201), (12, 10, 70, 201),
])
def test_recent_lookup_falls_back_on_missing_or_ineligible_evidence(station, age, receipt, temp, winner):
    at = datetime(2026, 12, 1, 18, tzinfo=timezone.utc)
    db = WeatherStorage(":memory:").conn
    for minutes, lag, value in [(201, 180, 71), (age, receipt, temp)]:
        stamp = (at - timedelta(minutes=minutes)).astimezone(timezone(timedelta(hours=-5)))
        received = at - timedelta(minutes=lag)
        db.execute("""INSERT INTO nws_observations (station_icao,obs_time_utc,fetched_at,temp_f)
            VALUES ('KSYN',?,?,?)""", (stamp.isoformat(), received.isoformat(), value))
    assert latest_usable_temperature(db, at, station) == at - timedelta(minutes=winner)
    db.close()
