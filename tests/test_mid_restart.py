"""Offline restart checks. No trading client or real account is required."""
from datetime import datetime, timedelta, timezone
import sqlite3
from types import SimpleNamespace

import pytest

from kalshi_weather.alpha_strategy import AlphaStrategyConfig, evaluate_alpha_opportunity
from kalshi_weather.config import StrategyConfig
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.storage import WeatherStorage

NOW = datetime(2026, 1, 10, 20, 30, tzinfo=timezone.utc)
TK = "KXHIGHTEST-26JAN10-B65.5"


def stamp(seconds):
    return (NOW + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def trader(tmp_path):
    with WeatherStorage(tmp_path / "test.sqlite") as store:
        obj = object.__new__(DemoTrader)
        obj.storage = store
        obj.settings = SimpleNamespace(mid_lookback_minutes=30)
        obj._trading_env = "production"
        obj._prev_mids = {}
        obj._mid_history = {}
        obj._mid_history_hydrated = False
        store.conn.execute("""
            INSERT INTO market_snapshots
                (snapshot_ts,market_ticker,series_ticker,event_ticker,status,yes_bid_dollars,yes_ask_dollars)
            VALUES (?,?,'KXHIGHTEST','TEST','active',.61,.68)
        """, (stamp(-900), TK))
        store.conn.execute("INSERT INTO demo_account_snapshots(snapshot_ts,trading_env) VALUES (?, 'production')",
                           (stamp(-100),))
        yield obj


def sample(obj, seconds, bid, ask, *, dry=0, ticker=TK, action="SKIP"):
    obj.storage.conn.execute("""
        INSERT INTO trade_decisions
            (decision_ts,market_ticker,series_ticker,yes_bid,yes_ask,action,reason,dry_run)
        VALUES (?,?,'KXHIGHTEST',?,?,?,'test',?)
    """, (stamp(seconds), ticker, bid, ask, action, dry))


def favorite(high):
    return evaluate_alpha_opportunity(
        market_ticker=TK, series_ticker="KXHIGHTEST", event_ticker="TEST", station_icao="KSFO",
        target_date_lst="2026-01-10", model_prob_yes=.647, raw_model_prob_yes=.79,
        yes_bid=.58, yes_ask=.70, yes_bid_size=28, yes_ask_size=1,
        close_time_iso=stamp(36000), fee_type="quadratic", fee_multiplier=1,
        bankroll_dollars=100, current_region_exposure=0, current_total_exposure=0,
        max_open_exposure_dollars=95, max_contracts_per_order=100, now=NOW,
        cfg=StrategyConfig(_env_file=None, max_dollars_per_trade=24),
        alpha_cfg=AlphaStrategyConfig(enable_temp_favorite_buy=True, max_maker_spread=.15,
                                      liquidity_clip_mult=2, require_displayed_depth=True),
        window_max_mid_price=high,
    )[0]


def test_restart_retains_adverse_move_from_skipped_scan(trader):
    sample(trader, -67, .62, .76)
    trader._hydrate_mid_history(NOW)
    low, high = trader._get_mid_window_bounds(TK, NOW)
    assert favorite(.645).action == "PLACE_MAKER"
    assert favorite(high).action == "SKIP"
    assert (low, high) == pytest.approx((.645, .69))
    assert trader._prev_mids[TK] == pytest.approx(.69)
    trader._hydrate_mid_history(NOW)
    assert len(trader._mid_history[TK]) == 2


def test_restore_only_eligible_samples_and_expire_at_original_times(trader):
    sample(trader, -1800, .1, .2, action="PLACE_MAKER")
    sample(trader, -1801, .01, .02)
    sample(trader, -70, .67, .69)
    sample(trader, -60, .95, .96, dry=1)
    sample(trader, -55, .01, .02, ticker="OTHER")
    sample(trader, -50, .9, .7)
    sample(trader, -45, None, .99)
    sample(trader, -40, 0, 1)
    sample(trader, 1, .95, .96)
    trader._hydrate_mid_history(NOW)
    assert trader._get_mid_window_bounds(TK, NOW) == pytest.approx((.15, .68))
    assert trader._prev_mids[TK] == pytest.approx(.68)
    assert trader._get_mid_window_bounds(TK, NOW + timedelta(seconds=1)) == pytest.approx((.645, .68))
    assert trader._get_mid_window_bounds(TK, NOW + timedelta(minutes=31)) == (None, None)


@pytest.mark.parametrize("env", ["mixed", "demo"])
def test_no_cross_venue_midpoints(trader, env):
    if env == "demo":
        trader._trading_env = "demo"
    else:
        trader.storage.conn.execute("INSERT INTO demo_account_snapshots(snapshot_ts,trading_env) VALUES (?, 'demo')",
                                    (stamp(-90),))
    sample(trader, -67, .62, .76)
    trader._hydrate_mid_history(NOW)
    assert trader._get_mid_window_bounds(TK, NOW) == pytest.approx((.645, .645))
    assert TK not in trader._prev_mids


def test_failed_read_cannot_silently_disable_guard(trader):
    trader.storage.conn.execute("ALTER TABLE trade_decisions RENAME TO hidden")
    with pytest.raises(sqlite3.OperationalError):
        trader._hydrate_mid_history(NOW)
    assert not trader._mid_history_hydrated
    trader.storage.conn.execute("ALTER TABLE hidden RENAME TO trade_decisions")
    sample(trader, -67, .62, .76)
    trader._hydrate_mid_history(NOW)
    assert trader._get_mid_window_bounds(TK, NOW) == pytest.approx((.645, .69))
