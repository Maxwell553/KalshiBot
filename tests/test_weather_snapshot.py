"""Prospective weather replay without a collector, an account, or later data."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from kalshi_weather import public_shadow as shadow
from kalshi_weather.model import CalibrationParams, RemainingRainGuidance
from kalshi_weather.weather_mos import MosGuidance
from kalshi_weather.weather_snapshot import WeatherSnapshot


T = datetime(2026, 12, 17, 1, 56, tzinfo=timezone.utc)


def test_freeze_preserves_calibrations_and_rejects_future_or_missing_inputs():
    args = dict(as_of_dt=T, station_icao="KXYZ")
    source = SimpleNamespace(
        load_empirical_calibrations=lambda *a: {"high": CalibrationParams(bias_f=1.2)},
        load_station_bias_adjustments=lambda *a: {("KXYZ", "high"): 2.1},
        load_mos_guidance=lambda **kw: MosGuidance(nbs_temp_f=72),
    )
    live = WeatherSnapshot(T, reader=source)
    cal = live.load_empirical_calibrations(T)
    assert live.load_station_bias_adjustments(cal, T)[("KXYZ", "high")] == 2.1
    assert live.load_mos_guidance(**args).nbs_temp_f == 72
    source.load_mos_guidance = lambda **kw: MosGuidance(nbs_temp_f=80)
    frozen = WeatherSnapshot(T, records=json.loads(json.dumps(live.records, sort_keys=True)))
    assert frozen.load_empirical_calibrations(T)["high"].bias_f == 1.2
    assert frozen.load_station_bias_adjustments(cal, T)[("KXYZ", "high")] == 2.1
    assert frozen.load_mos_guidance(**args).nbs_temp_f == 72
    with pytest.raises(ValueError, match="cutoff"):
        frozen.load_mos_guidance(as_of_dt=T+timedelta(seconds=1))
    with pytest.raises(ValueError, match="Missing frozen"):
        frozen.load_mos_guidance(as_of_dt=T, station_icao="KNEW")


def sample():
    tk = "KXRAIN-26DEC16-MIA"
    meta = {tk: dict(series_ticker="KXRAIN", event_ticker="KXRAIN-26DEC16",
                     station_icao="KMIA", target_date_lst="2026-12-16", timezone="America/New_York",
                     fee_type="quadratic", fee_multiplier=1, strike_type="greater",
                     floor_strike=0, cap_strike=None)}
    book = dict(ticker=tk, status="active", close_time="2026-12-17T05:00:00Z",
                yes_bid_dollars=".27", yes_ask_dollars=".30", yes_bid_size_fp="4", yes_ask_size_fp="115")
    reader = SimpleNamespace(
        load_ensemble_members=lambda **kw: {"precip_in": [0.0]*80, "precip_by_model": {}},
        load_remaining_day_rain_guidance=lambda **kw: RemainingRainGuidance(
            nws_rem_pop_pct=11, nbs_rem_pop=.06, gfs_rem_pop=.17, is_same_day=True, hours_to_day_end=3),
    )
    weather = WeatherSnapshot(T, reader=reader)
    screen, ready = T+timedelta(seconds=10), T+timedelta(seconds=14)
    books = {tk: book}
    refreshed = {tk: dict(book, yes_bid_dollars=".28", yes_ask_dollars=".29", yes_ask_size_fp="19")}
    first, count = shadow._score(weather, meta, books, {}, screen)
    final = shadow._confirmed(weather, meta, {}, first, refreshed, ready)
    def batches(at):
        return [dict(tickers=[tk], request_at=(at-timedelta(seconds=1)).isoformat(),
                     server_at=at.isoformat(), received_at=at.isoformat())]
    return json.loads(json.dumps(dict(
        version=2, live_authorized=False, input_cutoff=T.isoformat(), screen_at=screen.isoformat(),
        prior_snapshot=(T-timedelta(minutes=10)).isoformat(), ready=ready.isoformat(),
        sources=shadow.evidence_sources(), profile=shadow.signal_profile(True)[2],
        metadata=meta, prior_midpoints={}, weather=weather.records, observed_books=count,
        quote_batches=batches(T+timedelta(seconds=3)), books=books, screened=first,
        refresh_batches=batches(ready-timedelta(seconds=2)), refreshed_books=refreshed, quotes=final,
    ), sort_keys=True))


def test_repricing_uses_new_queue_and_frozen_inputs():
    data = sample()
    assert shadow.reproduce(data)["confirmed"] == 1
    assert data["screened"][0]["ahead"] == 0
    assert data["quotes"][0]["ahead"] == 19
    data["quotes"][0]["ahead"] = 0
    with pytest.raises(ValueError, match="disagree"):
        shadow.reproduce(data)


def test_repricing_rejects_stale_clock_missing_refresh_and_feature_drift():
    data = sample()
    data["refresh_batches"][0]["server_at"] = (T+timedelta(seconds=8)).isoformat()
    with pytest.raises(ValueError, match="Stale"):
        shadow.reproduce(data)
    data = sample()
    data["refresh_batches"] = []
    with pytest.raises(ValueError, match="inventory"):
        shadow.reproduce(data)
    data = sample()
    data["weather"].clear()
    with pytest.raises(ValueError, match="Missing frozen"):
        shadow.reproduce(data)


def test_strict_research_profile_cannot_change_types_or_drop_settings():
    expected = shadow.signal_profile(True)[2]
    saved = json.loads(json.dumps(expected))
    assert shadow.matches_profile(saved, expected)
    saved["strategy"]["allow_taker"] = 0
    assert not shadow.matches_profile(saved, expected)
    saved["strategy"].pop("allow_taker")
    assert not shadow.matches_profile(saved, expected)


def test_incomplete_temperature_brackets_cannot_change_normalization():
    tickers = ("KXHIGH-A", "KXHIGH-B")
    meta = {tk: dict(series_ticker="KXHIGH", event_ticker="KXHIGH-E") for tk in tickers}
    book = dict(ticker=tickers[0], status="active", close_time="2026-12-17T05:00:00Z",
                yes_bid_dollars=".27", yes_ask_dollars=".30", yes_bid_size_fp="4", yes_ask_size_fp="115")
    assert shadow._score(WeatherSnapshot(T, records={}), meta, {tickers[0]: book}, {}, T) == ([], 0)
