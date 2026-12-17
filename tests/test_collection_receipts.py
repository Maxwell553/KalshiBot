"""The effective values a replay sees must never predate their collection."""
from kalshi_weather.storage import WeatherStorage


def test_repeat_polls_preserve_receipts_but_corrections_do_not(tmp_path, monkeypatch):
    early, late = "2026-12-10T14:00:00Z", "2026-12-10T16:00:00Z"
    now = early
    monkeypatch.setattr("kalshi_weather.storage.utc_now_iso", lambda: now)
    observation = dict(station_icao="KLAX", obs_time_utc="2026-12-10T13:55:00Z",
                       temp_f=60, raw_text="KLAX RMK first")
    outcome = dict(market_ticker="T", series_ticker="KXHIGHLAX", event_ticker="E",
                   result="no", expiration_value="60", settlement_value_dollars=0,
                   settlement_ts="2026-12-10T13:00:00Z")
    with WeatherStorage(tmp_path / "collector.sqlite") as db:
        def receipts():
            return tuple(db.conn.execute(f"SELECT fetched_at FROM {table}").fetchone()[0]
                         for table in ("nws_observations", "settlements"))

        db.insert_nws_observations([observation])
        db.upsert_settlements([outcome])
        now = late
        db.insert_nws_observations([observation])
        db.upsert_settlements([outcome, dict(outcome, result="", expiration_value=None)])
        assert receipts() == (early, early)
        db.insert_nws_observations([dict(observation, temp_f=61)])
        db.upsert_settlements([dict(outcome, expiration_value="61")])
        assert receipts() == (late, late)
