from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import sqlite3
from types import SimpleNamespace

import pytest

from kalshi_weather.config import BotSettings
from kalshi_weather.safety import SafetyViolationError
from kalshi_weather.trial100 import (
    LIMITS, TrialControls, check_budget, losses, profile, record_halt, require_running,
)


def test_profile_is_detached_unarmed_and_preserves_stricter_limits():
    s = BotSettings(_env_file=None)
    s.safety.max_open_exposure_dollars = 4
    s.safety.min_cash_reserve_dollars = 89
    before = s.model_dump()
    trial = profile(s)
    assert s.model_dump() == before
    assert trial.safety.max_open_exposure_dollars == 4
    assert trial.safety.min_cash_reserve_dollars == 89
    assert trial.safety.max_daily_loss_dollars <= 3
    assert trial.safety.max_single_market_exposure_dollars <= 1
    assert trial.safety.max_contracts_per_order == 1 and not trial.strategy.allow_taker
    assert (LIMITS.bankroll, LIMITS.market, LIMITS.simultaneous, LIMITS.daily_loss,
            LIMITS.cumulative_loss) == (100, 1, 10, 3, 15)


@pytest.mark.parametrize("key,value", [("trading_env","production"), ("live_production_confirmation","yes"),
                                        ("kill_switch",True), ("max_daily_loss_dollars",float('nan'))])
def test_refuses_live_or_invalid_settings(key, value):
    s = BotSettings(_env_file=None)
    setattr(s.safety, key, value)
    with pytest.raises(SafetyViolationError):
        profile(s)


def test_boundary_reserves_resting_positions_and_pending_cost_together():
    risk = {"partial": D(".8"), "resting": D(".9"), "pending": D(".5")}
    assert check_budget(risk, D(0), D(12), proposal=("new",D(".8"),True)) == 3
    for candidate in [("partial",D(".1"),True), ("new",D(".81"),True), ("new",D(".8"),False),
                      ("new",D("NaN"),True), ("new",D(".8"),1)]:
        with pytest.raises(SafetyViolationError):
            check_budget(risk, D(0), D(12), proposal=candidate)
    assert len(risk) == 3
    with pytest.raises(SafetyViolationError, match="Cumulative"):
        check_budget({},D(0),D("14.21"),proposal=("new",D(".8"),True))
    with pytest.raises(SafetyViolationError, match="Simultaneous"):
        check_budget({str(i):D(1) for i in range(11)}, D(0), D(0))


@pytest.mark.parametrize("daily,total", [("3","3"),("0","15"),("1","0"),("-1","0"),("0","Infinity")])
def test_stop_and_corrupt_counters_fail_closed(daily, total):
    with pytest.raises(SafetyViolationError):
        check_budget({}, D(daily), D(total))


def test_gross_loss_survives_midnight_and_winners_and_late_receipts():
    now = datetime(2026,12,17,0,1,tzinfo=timezone.utc)
    before = (now-timedelta(minutes=3)).isoformat()
    earlier = (now-timedelta(days=2)).isoformat()
    rows = [("old",earlier,earlier,"-0.7"), ("late",earlier,before,"-0.9"),
            ("recent",before,before,"-0.8"), ("win",before,before,"1.2")]
    assert losses(rows, now) == (D("1.7"), D("2.4"))
    assert losses(rows, now+timedelta(hours=25)) == (0, D("2.4"))
    with pytest.raises(SafetyViolationError):
        losses(rows + rows, now)


def test_cycle_failure_latches_and_prevents_restart(tmp_path):
    class Failed:
        def run_cycle(self):
            raise SafetyViolationError("Account mismatch")

    class Trial(TrialControls, Failed):
        pass

    path = tmp_path/"disposable.sqlite"
    t = Trial()
    t.storage = SimpleNamespace(conn=sqlite3.connect(path))
    with pytest.raises(SafetyViolationError, match="Account mismatch"):
        t.run_cycle()
    assert t._ready is False
    t.storage.conn.close()
    with sqlite3.connect(path) as db:
        record_halt(db, RuntimeError())
        assert db.execute("SELECT cause FROM trial100_halt").fetchall() == [("SafetyViolationError",)]
        with pytest.raises(SafetyViolationError, match="Manual review"):
            require_running(db)


def test_dispatch_rechecks_pending_liability_and_reconciliation(tmp_path):
    class Pilot:
        def _check_opening_dispatch(self, ticker):
            if not self._ready:
                raise SafetyViolationError("Reconciliation required")

    class Trial(TrialControls, Pilot):
        pass

    trial = Trial()
    trial.settings = profile(BotSettings(_env_file=None))
    trial.demo_client = SimpleNamespace(base_url=trial.settings.trading_base_url, _api_key_id="local-only")
    trial.storage = SimpleNamespace(conn=sqlite3.connect(tmp_path/"test.sqlite"))
    db = trial.storage.conn
    db.execute("CREATE TABLE pilot100_settlement_receipts(market_ticker,settled_at,first_received_at,net_dollars)")
    trial._risk = {"held": D(".90")}
    trial._trial_candidate = ("new",D(".80"),True)
    trial._ready = True
    trial._check_opening_dispatch("new")
    trial._ready = False
    with pytest.raises(SafetyViolationError, match="Reconciliation"):
        trial._check_opening_dispatch("new")
    trial._ready = True
    now = datetime.now(timezone.utc).isoformat()
    for tk in ("a","b"):
        db.execute("INSERT INTO pilot100_settlement_receipts VALUES(?,?,?,?)", (tk,now,now,"-.80"))
    with pytest.raises(SafetyViolationError, match="Daily"):
        trial._check_opening_dispatch("new")
    trial.demo_client._api_key_id = "real-key-forbidden"
    with pytest.raises(SafetyViolationError, match="Simulation only"):
        trial._check_opening_dispatch("new")
    db.close()
