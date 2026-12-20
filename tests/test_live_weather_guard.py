"""Synthetic observation evidence and order deadlines. No exchange client or account."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from kalshi_weather import live_trader, storage, weather_nws
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.safety import SafetyViolationError

NOW = datetime(2025, 12, 20, 11, 38, tzinfo=timezone.utc)
TICKER = "KXLOWTDAL-25DEC20-B39.5"


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def trader(monkeypatch):
    bot = object.__new__(live_trader.LiveTrader)
    bot.storage = storage.WeatherStorage(":memory:")
    bot._full_strategy = True
    bot._pricing_observations = {}
    bot.settings = SimpleNamespace(
        d0_max_obs_age_minutes=45,
        strategy=SimpleNamespace(
            enable_live_informed_alpha=True, stale_order_minutes=60, min_minutes_to_close=30
        ),
    )
    bot._live_close_by_ticker = {TICKER: iso(NOW + timedelta(hours=12))}
    monkeypatch.setattr(bot.storage, "get_station_mapping_by_target",
                        lambda series: {"icao_station": "KDFW", "timezone": "America/Chicago"})
    monkeypatch.setattr(storage, "utc_now_iso", lambda: iso(NOW - timedelta(seconds=1)))
    monkeypatch.setattr(live_trader, "time", SimpleNamespace(time=NOW.timestamp))
    # Stub both sides of the submission wrapper. No client or key exists.
    bot.dry_run = False
    bot._assert_execution_environment = Mock()
    bot.dispatch = Mock(return_value={})
    monkeypatch.setattr(DemoTrader, "_submit_order_idempotent", bot.dispatch)
    yield bot
    bot.storage.close()


def observe(bot, age, cadence=5, cutoff=NOW):
    bot.storage.insert_nws_observations([
        {"station_icao": "KDFW", "obs_time_utc": iso(cutoff - timedelta(minutes=age + i * cadence)),
         "temp_f": 41.0, "temp_c": 5.0, "raw_text": "Clear"}
        for i in range(5)
    ])
    assert bot._get_latest_station_obs_age_minutes("KDFW", cutoff) == age


def test_quote_deadline_is_observation_time_plus_limit_not_poll_time(trader):
    observe(trader, 26)
    trader._submit_order_idempotent(ticker=TICKER, post_only=True)
    assert trader.dispatch.call_args.kwargs["expiration_time"] == int(NOW.timestamp()) + 240
    sooner = int(NOW.timestamp()) + 90
    trader._submit_order_idempotent(ticker=TICKER, post_only=True, expiration_time=sooner)
    assert trader.dispatch.call_args.kwargs["expiration_time"] == sooner


@pytest.mark.parametrize("age", [33, 30, 29.5])
def test_stale_or_expiring_five_minute_print_stops_opening_before_intent(trader, age):
    observe(trader, age)
    with pytest.raises(SafetyViolationError, match="freshness deadline"):
        trader._submit_order_idempotent(ticker=TICKER, post_only=True)
    trader.dispatch.assert_not_called()


def test_hourly_station_uses_its_own_deadline(trader):
    observe(trader, 55, cadence=60)
    trader._submit_order_idempotent(ticker=TICKER, post_only=True)
    assert trader.dispatch.call_args.kwargs["expiration_time"] == int(NOW.timestamp()) + 1200


@pytest.mark.parametrize("change", ["missing", "late", "same_second", "revision", "newer", "different_value"])
def test_receipt_must_match_pricing_snapshot_at_dispatch(trader, change):
    observe(trader, 20)
    conn = trader.storage.conn
    if change == "missing":
        conn.execute("DELETE FROM nws_observation_receipts")
    elif change == "late":
        conn.execute("UPDATE nws_observation_receipts SET recorded_at=?", (iso(NOW + timedelta(seconds=1)),))
    elif change == "same_second":
        conn.execute("UPDATE nws_observation_receipts SET recorded_at=?", (iso(NOW),))
    elif change == "revision":
        conn.execute("UPDATE nws_observations SET raw_text='COR'")
    elif change == "different_value":
        conn.execute("UPDATE nws_observation_receipts SET temp_f=42")
    else:
        trader.storage.insert_nws_observations([{
            "station_icao": "KDFW", "obs_time_utc": iso(NOW - timedelta(minutes=5)), "temp_f": 39.2
        }])
    with pytest.raises(SafetyViolationError, match="matching receipt"):
        trader._submit_order_idempotent(ticker=TICKER, post_only=True)
    trader.dispatch.assert_not_called()


def test_gate_crossing_forces_repricing_in_local_standard_time(trader, monkeypatch):
    cutoff = NOW.replace(hour=9, minute=55)
    monkeypatch.setattr(storage, "utc_now_iso", lambda: iso(cutoff - timedelta(seconds=1)))
    observe(trader, 33, cutoff=cutoff)
    deadline = int(cutoff.timestamp()) + 3900
    assert trader._temperature_opening_expiry(TICKER, deadline) == int(cutoff.timestamp()) + 300
    assert trader._temperature_opening_expiry("KXHIGHDAL-25DEC20-T60", deadline) == deadline
    assert trader._temperature_opening_expiry("KXLOWTDAL-25DEC21-T35", deadline) == deadline
    assert trader._temperature_opening_expiry("KXRAIN-25DEC20-DAL", deadline) == deadline


def test_no_unbounded_entry_or_missing_evidence_and_preserve_closes(trader):
    with pytest.raises(SafetyViolationError, match="Missing temperature observation"):
        trader._submit_order_idempotent(ticker=TICKER)
    with pytest.raises(SafetyViolationError, match="opening order deadline"):
        trader._submit_order_idempotent(ticker="UNKNOWN")
    trader.dispatch.assert_not_called()
    trader._submit_order_idempotent(ticker=TICKER, cycle_bucket="test-passivetp", post_only=True)
    assert trader.dispatch.call_args.kwargs["expiration_time"] == int(NOW.timestamp()) + 14400
    trader._submit_order_idempotent(ticker=TICKER, reduce_only=True, post_only=False)
    assert "expiration_time" not in trader.dispatch.call_args.kwargs


def feature(**fields):
    return {"properties": {"timestamp": "2025-12-20T05:15:00-06:00", **fields}}


def test_station_fault_does_not_drop_other_stations_or_good_sibling_rows(monkeypatch):
    def get(self, url, params):
        if "/KATL/" in url:
            return httpx.Response(200, json={"features": [None, {"properties": []}]})
        return httpx.Response(200, json={"features": [
            feature(timestamp="bad"), feature(station="https://api.weather.gov/stations/KATL"),
            feature(timestamp="2099-12-20T11:15:00Z"),
            feature(timestamp="2025-12-20T11:15:00"),
            feature(temperature={"value": 39, "unitCode": "wmoUnit:degF"}),
            feature(rawMessage="KATL 201115Z RMK T00300020"),
            feature(rawMessage="KDFW 201110Z RMK T00300020"),
            feature(temperature={"value": "NaN"}, windSpeed="bad", dewpoint={"value": []},
                    rawMessage="KDFW 201115Z RMK T00400020"),
        ]})

    monkeypatch.setattr(httpx.Client, "get", get)
    failed = {}
    rows = weather_nws.fetch_live_nws_5min_observations(
        ["KATL", "KDFW"], failures_out=failed, max_retries=0
    )
    assert list(failed) == ["KATL"]
    assert len(rows) == 1
    assert rows[0]["obs_time_utc"] == "2025-12-20T11:15:00Z"
    assert rows[0]["temp_f"] == 39.2
    assert rows[0]["wind_speed_kmh"] is rows[0]["dewpoint_c"] is None


@pytest.mark.parametrize("recovered", [True, False])
def test_empty_temperature_response_retries_without_losing_rain(monkeypatch, recovered):
    rain = feature(temperature={"value": None}, precipitationLastHour={"value": 1.2})
    responses = [[rain], [feature(temperature={"value": 4.0})] if recovered else []]
    monkeypatch.setattr(httpx.Client, "get", lambda *a, **kw: httpx.Response(
        200, json={"features": responses.pop(0)}
    ))
    monkeypatch.setattr(weather_nws.time, "sleep", lambda s: None)
    failed = {}
    rows = weather_nws.fetch_live_nws_5min_observations(["KDFW"], failures_out=failed)
    assert not responses
    assert bool(failed) is not recovered
    if recovered:
        assert rows[0]["temp_f"] == 39.2
    else:
        assert rows[0]["precip_last_hour_mm"] == 1.2


def test_aviation_metar_malformed_record_does_not_kill_refresh(monkeypatch):
    results = [None, {"icaoId": "KDFW", "obsTime": 1e50},
               {"icaoId": "KATL", "obsTime": NOW.timestamp(), "temp": 2},
               {"icaoId": "KDFW", "obsTime": NOW.timestamp(), "dewp": "bad",
                "temp": 3.0, "precip": "NaN", "rawOb": "METAR KDFW 201138Z RMK T00310020"}]
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: httpx.Response(200, json=results))
    rows = weather_nws.fetch_live_asos_metars(["KDFW"])
    assert len(rows) == 1
    assert rows[0]["temp_f"] == 37.58
    assert rows[0]["precip_last_hour_mm"] is None


def test_revision_during_http_pacing_blocks_dispatch_and_resets_guard(trader, monkeypatch):
    observe(trader, 15)
    monkeypatch.setattr(DemoTrader, "_check_opening_dispatch", lambda self, ticker: None)

    def while_waiting(**kwargs):
        trader.storage.conn.execute("UPDATE nws_observations SET temp_f=38")
        trader._check_opening_dispatch(kwargs["ticker"])

    trader.dispatch.side_effect = while_waiting
    with pytest.raises(SafetyViolationError, match="matching receipt"):
        trader._submit_order_idempotent(ticker=TICKER)
    assert live_trader._opening_deadline.get() is None


def test_clock_crossing_deadline_before_post_is_blocked(trader, monkeypatch):
    observe(trader, 25)
    monkeypatch.setattr(DemoTrader, "_check_opening_dispatch", lambda self, ticker: None)

    def while_waiting(**kwargs):
        monkeypatch.setattr(live_trader.time, "time", lambda: NOW.timestamp() + 300)
        trader._check_opening_dispatch(kwargs["ticker"])

    trader.dispatch.side_effect = while_waiting
    with pytest.raises(SafetyViolationError, match="expired before dispatch"):
        trader._submit_order_idempotent(ticker=TICKER)


def test_http_success_with_lagging_temperature_is_visible(monkeypatch, caplog):
    limits = []

    def get(self, url, params):
        limits.append(params["limit"])
        rows = [feature(temperature={"value": 4})] if params["limit"] == 12 else []
        return httpx.Response(200, json={"features": rows})

    monkeypatch.setattr(httpx.Client, "get", get)
    monkeypatch.setattr(weather_nws.time, "sleep", lambda s: None)
    failed = {}
    rows = weather_nws.fetch_live_nws_5min_observations(["KDFW"], failures_out=failed)
    assert limits == [6, 12]
    assert len(rows) == 1 and not failed
    assert "older than 30m at 1/1 responding stations: KDFW" in caplog.text


def test_temperature_added_to_five_minute_report_is_not_backdated(trader, monkeypatch):
    db = trader.storage
    obs = {"station_icao": "KDFW", "obs_time_utc": iso(NOW - timedelta(minutes=10)),
           "raw_text": "Clear", "precip_last_hour_mm": 0.0}
    assert db.insert_nws_observations([obs]) == 1
    monkeypatch.setattr(storage, "utc_now_iso", lambda: iso(NOW))
    complete = dict(obs, temp_f=41.0, temp_c=5.0)
    assert db.insert_nws_observations([dict(complete, precip_last_hour_mm=None)]) == 0
    assert db.insert_nws_observations([complete]) == 1
    assert db.insert_nws_observations([complete]) == 0
    assert trader._get_latest_station_obs_age_minutes("KDFW", NOW) is None
    after = NOW + timedelta(seconds=1)
    assert trader._get_latest_station_obs_age_minutes("KDFW", after) == pytest.approx(10 + 1/60)
    assert db.conn.execute("SELECT count(*) FROM nws_observation_revisions").fetchone()[0] == 1


@pytest.mark.parametrize("close", [None, "invalid", iso(NOW + timedelta(minutes=30))])
def test_passive_exit_cannot_override_unsafe_market_deadline(trader, close):
    trader._live_close_by_ticker[TICKER] = close
    with pytest.raises(SafetyViolationError, match="closing order deadline"):
        trader._submit_order_idempotent(ticker=TICKER, cycle_bucket="test-passivetp", post_only=True,
                                        expiration_time=int(NOW.timestamp()) + 3600)
    trader.dispatch.assert_not_called()


def test_passive_exit_preserves_shorter_market_cutoff(trader):
    trader._observe_market_close(TICKER, iso(NOW + timedelta(minutes=30, seconds=20)))
    trader._submit_order_idempotent(ticker=TICKER, cycle_bucket="test-passivetp", post_only=True,
                                    expiration_time=int(NOW.timestamp()) + 3600)
    assert trader.dispatch.call_args.kwargs["expiration_time"] == int(NOW.timestamp()) + 20


def test_explicit_gtc_has_a_deadline_even_without_post_only(trader):
    trader._submit_order_idempotent(ticker="KXRAIN-TEST", post_only=False,
                                    time_in_force="immediate_or_cancel", reduce_only=True)
    assert "expiration_time" not in trader.dispatch.call_args.kwargs
    with pytest.raises(SafetyViolationError, match="opening order deadline"):
        trader._submit_order_idempotent(ticker="UNKNOWN", post_only=False, time_in_force="good_till_canceled")
    assert trader.dispatch.call_count == 1


def _candidate(ticker=TICKER):
    from kalshi_weather.strategy import TradeProposal

    return TradeProposal(
        market_ticker=ticker, series_ticker=ticker.split("-")[0], event_ticker="KXLOWTDAL-25DEC20",
        station_icao="KDFW", region="south", target_date_lst="2025-12-20", model_prob=.04,
        yes_bid=.15, yes_ask=.19, action="PLACE_MAKER", side="ask", is_maker=True,
        limit_price=.18, contracts=4, fair_edge=.14, fee_estimate=.02,
        net_ev_per_contract=.135, max_loss_dollars=3.28, reason="DSM lock",
    )


@pytest.mark.parametrize("age,cadence,eligible", [
    (33, 5, False), (29.5, 5, False), (29, 5, True), (33, 20, False),
    (55, 60, True), (74.5, 60, False),
])
def test_live_entry_deadline_before_ranking_agrees_with_dispatch(trader, age, cadence, eligible):
    observe(trader, age, cadence)
    p = _candidate()
    result = trader._screen_alpha_entry(p)
    trader.dispatch.assert_not_called()
    if eligible:
        assert result is p
        trader._submit_order_idempotent(ticker=TICKER, post_only=True)
        trader.dispatch.assert_called_once()
    else:
        assert result.action == "SKIP" and "freshness deadline" in result.reason
        assert result.contracts == result.max_loss_dollars == result.fee_estimate == 0
        assert not [item for item in [result] if item.action != "SKIP"]
        with pytest.raises(SafetyViolationError, match="freshness deadline"):
            trader._submit_order_idempotent(ticker=TICKER, post_only=True)
        trader.dispatch.assert_not_called()


def test_early_check_cannot_authorize_later_dispatch(trader, monkeypatch):
    observe(trader, 29)
    p = _candidate()
    assert trader._screen_alpha_entry(p) is p
    monkeypatch.setattr(live_trader.time, "time", lambda: NOW.timestamp() + 31)
    with pytest.raises(SafetyViolationError, match="freshness deadline"):
        trader._submit_order_idempotent(ticker=TICKER, post_only=True)
    trader.dispatch.assert_not_called()


def test_stale_lock_does_not_displace_fresh_candidate_or_hide_missing_receipt(trader):
    observe(trader, 33)
    tomorrow = "KXLOWTDAL-25DEC21-B39.5"
    trader._live_close_by_ticker[tomorrow] = iso(NOW + timedelta(hours=36))
    fresh = _candidate(tomorrow)
    stale = _candidate()
    screened = [trader._screen_alpha_entry(p) for p in (stale, fresh)]
    assert [p for p in screened if p.action != "SKIP"] == [fresh]
    assert trader._screen_alpha_entry(screened[0]) is screened[0]
    trader.storage.conn.execute("DELETE FROM nws_observation_receipts")
    result = trader._screen_alpha_entry(stale)
    assert result.action == "SKIP" and "matching receipt" in result.reason
    assert DemoTrader._screen_alpha_entry(trader, stale) is stale
    trader.dispatch.assert_not_called()
