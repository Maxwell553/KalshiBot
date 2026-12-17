"""Offline, side-effect-free tests for `kalshi_weather.pilot100.candidate_review`."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from unittest.mock import MagicMock

import httpx
import pytest

from kalshi_weather.config import (
    BotSettings,
    DEFAULT_DEMO_TRADING_BASE_URL as DEMO_URL,
    DEFAULT_PUBLIC_MARKET_DATA_BASE_URL as PROD_URL,
    LIVE_PRODUCTION_CONFIRM_PHRASE,
    SafetyLimits,
)
from kalshi_weather.graduation import GateEvaluation, GraduationStatus
from kalshi_weather.pilot100 import candidate_review as cr
from kalshi_weather.pilot100.policy import strategy as pilot_strategy
from kalshi_weather.storage import WeatherStorage


@pytest.fixture(autouse=True)
def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    blocked = MagicMock(side_effect=AssertionError("Network calls are forbidden in offline tests"))
    monkeypatch.setattr(httpx.Client, "send", blocked)
    monkeypatch.setattr(httpx, "head", blocked)
    monkeypatch.setattr(httpx, "get", blocked)


def _compliant_prod_settings(tmp_path: Path, *, strict_trial: bool = False, ws_guard: bool = True) -> BotSettings:
    strat = pilot_strategy().model_copy(update={"enable_ws_toxic_guard": ws_guard})
    return BotSettings(
        _env_file=None,
        db_path=tmp_path / "pilot_prod.sqlite",
        trading_base_url=PROD_URL,
        market_data_base_url=PROD_URL,
        mirror_public_makers=False,
        safety=SafetyLimits(
            _env_file=None,
            trading_env="production",
            live_production_confirmation=LIVE_PRODUCTION_CONFIRM_PHRASE,
            kill_switch=False,
            kill_switch_file=tmp_path / "KILL_SWITCH",
            max_contracts_per_order=1,
            max_single_market_exposure_dollars=1.0,
            max_open_exposure_dollars=5.0,
            max_orders_per_hour=10,
            max_daily_loss_dollars=3.0 if strict_trial else 5.0,
            min_cash_reserve_dollars=85.0 if strict_trial else 80.0,
            max_obs_age_minutes=120,
            max_forecast_age_hours=24,
        ),
        strategy=strat,
    )


def _passing_graduation() -> GraduationStatus:
    return GraduationStatus(
        current_stage="MICRO_LIVE_ELIGIBLE",
        recommended_max_bankroll_dollars=100.0,
        recommended_ladder_levels=1,
        unlocked_segments=(),
        gate1=GateEvaluation(
            gate="GATE_1_PRODUCTION_SHADOW",
            passed=True,
            blockers=(),
            metrics={"forward_calendar_days": 30},
        ),
        gate2=GateEvaluation(
            gate="GATE_2_MICRO_LIVE_PILOT",
            passed=False,
            blockers=("Live pilot fills 0 < required 25.",),
            metrics={"operational_ok": True, "settlement_discrepancies": 0},
        ),
        gate3=GateEvaluation(
            gate="GATE_3_SEGMENTED_SCALING",
            passed=False,
            blockers=("Awaiting pilot fills.",),
            metrics={},
        ),
    )


def _clean_ledger(tmp_path: Path, name: str = "clean.sqlite") -> Path:
    db = tmp_path / name
    with WeatherStorage(db):
        pass
    return db


def _write_synthetic_compliant_sources(tmp_path: Path) -> tuple[Path, Path, Path, type]:
    lt = tmp_path / "live_trader.py"
    lt.write_text(
        """
class SafetyViolationError(RuntimeError):
    pass

def assert_production_execution(settings, *, dry_run=False):
    if settings.strategy.allow_taker or settings.strategy.ladder_levels != 1:
        raise SafetyViolationError("pilot")
    if settings.safety.max_contracts_per_order != 1:
        raise SafetyViolationError("pilot")
    if settings.safety.max_open_exposure_dollars > 5:
        raise SafetyViolationError("pilot")
    if settings.safety.max_daily_loss_dollars > 5:
        raise SafetyViolationError("pilot")
    if settings.safety.min_cash_reserve_dollars < 80:
        raise SafetyViolationError("pilot")
    if settings.strategy.enable_ws_toxic_guard is not True:
        raise SafetyViolationError("ws")
    if 0o077:
        raise SafetyViolationError("key perms")
    evaluate_graduation_protocol()

class LiveTrader:
    settlement_only = True

    def __init__(self, settings, *, require_stream=True):
        self.require_stream = require_stream

    def _compute_deadman_expiry(self, ticker):
        return 1234567890

    def _submit_order_idempotent(self, **kw):
        _ = ("KXHIGH", "KXLOWT", "ask", "quote_deadline_monotonic")
        get_pending_order_intents()
        get_market()
        station_valid_until()
        entry_block()
        check_readback()
        return {}

    def run_cycle(self):
        with ProcessLock():
            if not self._last_reconciliation_ok:
                self.cancel_all_resting_orders()
                raise SafetyViolationError("reconcile")

    def run_loop(self):
        if self._last_reconciliation_ok:
            self._consecutive_cycle_failures = 0
        res = self.cancel_all_resting_orders()
        if res.failed:
            record_halt()
            raise SafetyViolationError("cancel failed")

def _pick_smoke_test_market(pub, storage, *, explicit_ticker=None):
    if explicit_ticker:
        _ = ("KXHIGH", "KXLOWT", "yes_bid_dollars", "yes_ask_dollars")
        is_celsius_contract(explicit_ticker, {})
        return None
    return None

def _run_ws_smoke_check(settings, ticker):
    _ = ("orderbook_delta", "ticker", "trade", "fill", "user_orders")
    p = ProtectedStream()
    return {"passed": bool(p and bk.has_snapshot and bk.messages_received > 0)}

def run_live_smoke_test(settings, *, execute_order_test=False):
    evaluate_graduation_protocol()
    if execute_order_test:
        if cash < settings.safety.min_cash_reserve_dollars:
            return {"passed": False}
    return {"checks_passed": True, "live_authorized": False}

def _execute_penny_order_roundtrip(settings, market):
    with ProcessLock():
        client.before_opening_dispatch = lambda tk: None
        current_exp = resting_principal({})
        ctx = OrderSafetyContext(
            realized_daily_loss_dollars=realized_loss,
            current_market_exposure_dollars=market_exp,
        )
        intent, created = storage.create_order_intent()
        return client.create_order(
            side="ask",
            yes_price=0.20,
            expiration_time=9999999999,
        )
""",
        encoding="utf-8",
    )

    c = tmp_path / "cli.py"
    c.write_text(
        """
def build_parser():
    p.add_argument("--dry-run")
    return p

def main(argv=None):
    if args.command == "live-trade":
        try:
            evaluate_graduation_protocol()
            with LiveTrader(settings) as trader:
                trader.run_cycle()
        except SafetyViolationError:
            return 2
    if args.command == "live-smoke-test":
        return 0 if result["ready_to_trade_live"] else 2
    return 0
""",
        encoding="utf-8",
    )

    dt = tmp_path / "demo_trader.py"
    dt.write_text(
        """
class DemoTrader:
    def _cancel_stale_orders(self, resting, close_map, now):
        opening_stale_mins = 15.0
        return 0, resting

    def _reconcile_pending_order_intents(self):
        return "canceled"

    def run_cycle(self):
        self._watch_verified_order()
        def _refine_taker_l2():
            try:
                return None
            except Exception:
                return None
        return None
""",
        encoding="utf-8",
    )

    class SyntheticLiveTrader:
        settlement_only = True

    return lt, c, dt, SyntheticLiveTrader


FIXED = {
    "settlement_only_disabled",
    "permissive_private_key_not_blocked",
    "smoke_test_bypasses_cash_reserve",
    "cli_live_trade_unhandled_safety_violation_after_preflight",
}


def test_unsafe_candidate_regressions_are_detected(tmp_path):
    lt, cli, dt, cls = _write_synthetic_compliant_sources(tmp_path)
    lt.write_text(lt.read_text().replace("settlement_only = True", "settlement_only = False")
                  .replace('raise SafetyViolationError("key perms")', "pass")
                  .replace("cash < settings.safety.min_cash_reserve_dollars", "cash < 1.0"))
    cli.write_text("""
def build_parser():
    return None

def main(argv=None):
    if args.command == "live-trade":
        with LiveTrader(settings) as trader:
            trader.run_cycle()
""")
    findings = cr.audit_live_runner_and_cli(live_trader_path=lt, cli_path=cli, demo_trader_path=dt,
                                             live_trader_cls=cls)
    assert FIXED <= {f.code for f in findings if f.blocking}


def test_real_repo_audit_tracks_fixes_and_reports_exact_lines() -> None:
    findings = cr.audit_live_runner_and_cli()
    assert not FIXED.intersection(f.code for f in findings)
    assert all(f.category in cr.CATEGORIES and f.blocking for f in findings)
    assert all(isinstance(f.line, int) and f.line > 0 for f in findings)

    # Verify reported line numbers point to real lines in each file
    repo_root = Path(cr.__file__).resolve().parents[2]
    for f in findings:
        src_lines = (repo_root / f.file).read_text(encoding="utf-8").splitlines()
        assert 1 <= f.line <= len(src_lines)


def test_review_live_candidate_against_real_repo_fails_closed_without_side_effects(tmp_path: Path) -> None:
    settings = _compliant_prod_settings(tmp_path, strict_trial=False, ws_guard=True)
    before_dump = settings.model_dump()
    db = _clean_ledger(tmp_path)
    before_bytes = db.read_bytes()

    report = cr.review_live_candidate(
        settings=settings,
        graduation_status=_passing_graduation(),
        db_path=db,
        allow_ws_guard_override=True,
    )

    assert report.compatible is False
    assert report.live_authorized is False
    assert report.forward_credit_granted is False
    assert report.checks["pilot_settings_compatible"] is True
    assert report.checks["graduation_gates_compatible"] is True
    assert report.checks["ledger_compatible"] is True
    assert report.checks["runner_and_cli_compatible"] is False
    assert settings.model_dump() == before_dump
    assert db.read_bytes() == before_bytes
    payload = report.to_dict()
    assert payload["live_authorized"] is False
    assert payload["forward_credit_granted"] is False
    assert payload["finding_count"] == len(report.findings) > 0


def test_review_live_candidate_missing_inputs_and_omitted_audit_fail_closed() -> None:
    report = cr.review_live_candidate(include_code_audit=False)
    codes = {f.code for f in report.findings}
    assert report.compatible is False
    assert report.live_authorized is False
    assert report.forward_credit_granted is False
    assert "missing_or_invalid_settings" in codes
    assert "missing_graduation_status" in codes
    assert "missing_ledger_path" in codes
    assert "code_audit_omitted" in codes
    assert all(v is False for v in report.checks.values())


def test_settings_compatibility_checks_policy_trial_and_ws_profile_conflict(tmp_path: Path) -> None:
    # Compliant with explicit decoupled WS override
    cfg = _compliant_prod_settings(tmp_path, strict_trial=True, ws_guard=True)
    assert cr.check_pilot_policy_settings(cfg, strict_trial=True, allow_ws_guard_override=True) == []

    # Without decoupled WS override, enable_ws_toxic_guard=True flags replay-profile conflict
    conflict = cr.check_pilot_policy_settings(cfg, strict_trial=True, allow_ws_guard_override=False)
    assert {f.code for f in conflict} == {"ws_guard_conflicts_with_frozen_replay_profile"}

    # With ws_guard=False, stream protection fails closed
    no_ws = _compliant_prod_settings(tmp_path, strict_trial=False, ws_guard=False)
    assert {f.code for f in cr.check_pilot_policy_settings(no_ws)} == {"ws_toxic_guard_disabled"}

    # Strict trial ($3 daily / $85 reserve) rejects looser $5 / $80 pilot limits
    loose_pilot = _compliant_prod_settings(tmp_path, strict_trial=False, ws_guard=True)
    strict_codes = {
        f.code
        for f in cr.check_pilot_policy_settings(loose_pilot, strict_trial=True, allow_ws_guard_override=True)
    }
    assert strict_codes == {"invalid_max_daily_loss_dollars", "invalid_min_cash_reserve_dollars"}

    # Demo profile validation works with require_production_venue=False
    demo_cfg = _compliant_prod_settings(tmp_path, ws_guard=True).model_copy(
        update={
            "trading_base_url": DEMO_URL,
            "safety": _compliant_prod_settings(tmp_path).safety.model_copy(
                update={"trading_env": "demo", "live_production_confirmation": ""}
            ),
        }
    )
    assert cr.check_pilot_policy_settings(
        demo_cfg, require_production_venue=False, allow_ws_guard_override=True
    ) == []


@pytest.mark.parametrize(
    "mutation,expected_code",
    [
        ("bad_env", "venue_lock_violation"),
        ("bad_path", "venue_lock_violation"),
        ("kill_flag", "kill_switch_engaged"),
        ("kill_file", "kill_switch_engaged"),
        ("mirror", "mirror_public_makers_enabled"),
        ("oracle", "prod_reference_oracle_enabled"),
        ("taker", "strategy_mismatch_allow_taker"),
        ("ladder", "strategy_mismatch_ladder_levels"),
        ("rain", "strategy_mismatch_trade_rain_markets"),
        ("contracts_bool", "invalid_max_contracts_per_order"),
        ("nan_daily", "invalid_max_daily_loss_dollars"),
        ("inf_open", "invalid_max_open_exposure_dollars"),
        ("high_reserve", "invalid_min_cash_reserve_dollars"),
        ("obs_age", "invalid_max_obs_age_minutes"),
        ("fc_age", "invalid_max_forecast_age_hours"),
    ],
)
def test_settings_mutations_fail_closed(tmp_path: Path, mutation: str, expected_code: str) -> None:
    cfg = _compliant_prod_settings(tmp_path, ws_guard=True)
    if mutation == "bad_env":
        cfg.safety.trading_env = "demo"
    elif mutation == "bad_path":
        cfg.trading_base_url = "https://external-api.kalshi.com/trade-api/v1"
    elif mutation == "kill_flag":
        cfg.safety.kill_switch = True
    elif mutation == "kill_file":
        cfg.safety.kill_switch_file.write_text("STOP", encoding="utf-8")
    elif mutation == "mirror":
        cfg.mirror_public_makers = True
    elif mutation == "oracle":
        cfg.strategy.use_prod_reference_oracle = True
    elif mutation == "taker":
        cfg.strategy.allow_taker = True
    elif mutation == "ladder":
        cfg.strategy.ladder_levels = 2
    elif mutation == "rain":
        cfg.strategy.trade_rain_markets = True
    elif mutation == "contracts_bool":
        object.__setattr__(cfg.safety, "max_contracts_per_order", True)
    elif mutation == "nan_daily":
        cfg.safety.max_daily_loss_dollars = float("nan")
    elif mutation == "inf_open":
        cfg.safety.max_open_exposure_dollars = float("inf")
    elif mutation == "high_reserve":
        cfg.safety.min_cash_reserve_dollars = 100.0
    elif mutation == "obs_age":
        cfg.safety.max_obs_age_minutes = 180
    elif mutation == "fc_age":
        cfg.safety.max_forecast_age_hours = 48

    codes = {f.code for f in cr.check_pilot_policy_settings(cfg, allow_ws_guard_override=True)}
    assert expected_code in codes


def test_graduation_compatibility_rejects_shadow_and_discrepancies() -> None:
    assert cr.check_graduation_compatibility(_passing_graduation()) == []

    shadow = GraduationStatus(
        current_stage="SHADOW_ONLY",
        recommended_max_bankroll_dollars=0.0,
        recommended_ladder_levels=2,
        unlocked_segments=(),
        gate1=GateEvaluation("GATE_1_PRODUCTION_SHADOW", False, ("WS unverified.",), {}),
        gate2=GateEvaluation(
            "GATE_2_MICRO_LIVE_PILOT",
            False,
            ("Unresolved discrepancies.",),
            {"operational_ok": False, "settlement_discrepancies": 3},
        ),
        gate3=GateEvaluation("GATE_3_SEGMENTED_SCALING", False, (), {}),
    )
    codes = {f.code for f in cr.check_graduation_compatibility(shadow)}
    assert {
        "gate1_shadow_not_passed",
        "gate2_operational_not_ok",
        "unresolved_settlement_discrepancies",
        "stage_shadow_only",
        "insufficient_recommended_bankroll",
        "non_l1_recommended_ladder",
    } <= codes


def test_ledger_compatibility_blocks_halts_pending_smoke_contamination_and_fees(tmp_path: Path) -> None:
    # Missing & corrupt ledgers fail closed
    assert {f.code for f in cr.check_ledger_compatibility(tmp_path / "missing.sqlite")} == {"ledger_file_missing"}
    corrupt = tmp_path / "corrupt.sqlite"
    corrupt.write_bytes(b"not a sqlite db")
    assert {f.code for f in cr.check_ledger_compatibility(corrupt)} == {"ledger_unreadable"}
    assert {f.code for f in cr.check_ledger_compatibility(_clean_ledger(tmp_path), trading_env="staging")} == {
        "invalid_ledger_environment"
    }

    # Valid clean pilot ledger passes
    valid_db = _clean_ledger(tmp_path, "valid_pilot.sqlite")
    with WeatherStorage(valid_db) as st:
        st.create_order_intent(
            client_order_id="kwb-valid-1",
            trading_env="production",
            market_ticker="KXHIGHNY-26DEC17-B50.5",
            series_ticker="KXHIGHNY",
            side="ask",
            price=0.18,
            count=1,
            post_only=True,
            reduce_only=False,
            intent_key="KXHIGHNY-26DEC17-B50.5:ask:0.1800:1:L1:O:20261217T1400-pilot100",
        )
        st.mark_order_intent_reconciled("kwb-valid-1", "ord-valid-1", state="RECONCILED")
        st.upsert_demo_order(
            {
                "order_id": "ord-valid-1",
                "client_order_id": "kwb-valid-1",
                "market_ticker": "KXHIGHNY-26DEC17-B50.5",
                "series_ticker": "KXHIGHNY",
                "side": "ask",
                "price": 0.18,
                "count": 1.0,
                "fill_count": 1.0,
                "remaining_count": 0.0,
                "status": "executed",
                "post_only": True,
                "fee_dollars": 0.0,
            },
            trading_env="production",
        )
        st.upsert_demo_fills(
            [
                {
                    "fill_id": "fill-valid-1",
                    "order_id": "ord-valid-1",
                    "market_ticker": "KXHIGHNY-26DEC17-B50.5",
                    "side": "no",
                    "action": "buy",
                    "count": 1.0,
                    "yes_price": 0.18,
                    "no_price": 0.82,
                    "fee_dollars": 0.0,
                    "is_taker": False,
                    "created_time": "2026-12-17T14:01:00Z",
                    "raw": {},
                }
            ],
            trading_env="production",
        )
    assert cr.check_ledger_compatibility(valid_db, trading_env="production") == []

    # Dirty ledger with halt, PENDING smoke-test $0.01 bid, and unmatched taker/fee fill
    dirty_db = _clean_ledger(tmp_path, "dirty.sqlite")
    with sqlite3.connect(dirty_db) as conn:
        conn.execute("CREATE TABLE trial100_halt(id INTEGER PRIMARY KEY, stopped_utc TEXT, cause TEXT)")
        conn.execute("INSERT INTO trial100_halt VALUES(1, '2026-12-17T14:00:00+00:00', 'SafetyViolationError')")
    with WeatherStorage(dirty_db) as st:
        st.create_order_intent(
            client_order_id="kwb-smoke-bid",
            trading_env="production",
            market_ticker="KXHIGHNY-26DEC17-B50.5",
            series_ticker="KXHIGHNY",
            side="bid",
            price=0.01,
            count=1,
            post_only=True,
            reduce_only=False,
            intent_key="KXHIGHNY-26DEC17-B50.5:bid:0.0100:1:L1:O:smoke-20261217T140000",
        )
        st.upsert_demo_order(
            {
                "order_id": "ord-smoke-1",
                "client_order_id": "kwb-smoke-bid",
                "market_ticker": "KXHIGHNY-26DEC17-B50.5",
                "series_ticker": "KXHIGHNY",
                "side": "bid",
                "price": 0.01,
                "count": 1.0,
                "fill_count": 0.0,
                "remaining_count": 0.0,
                "status": "canceled",
                "post_only": True,
                "fee_dollars": 0.0,
            },
            trading_env="production",
        )
        st.upsert_demo_fills(
            [
                {
                    "fill_id": "fill-unmatched-taker",
                    "order_id": "ord-foreign",
                    "market_ticker": "KXHIGHNY-26DEC17-B50.5",
                    "side": "no",
                    "action": "buy",
                    "count": 1.0,
                    "yes_price": 0.20,
                    "no_price": 0.80,
                    "fee_dollars": 0.02,
                    "is_taker": True,
                    "created_time": "2026-12-17T14:02:00Z",
                    "raw": {},
                }
            ],
            trading_env="production",
        )

    dirty_codes = {f.code for f in cr.check_ledger_compatibility(dirty_db, trading_env="production")}
    assert dirty_codes == {
        "manual_review_halt_latched",
        "unresolved_pending_order_intents",
        "non_pilot_order_intents",
        "non_pilot_orders_in_ledger",
        "unmatched_or_fee_bearing_fills",
    }

    # Separate ledger with an unreconciled non-passive SUBMITTED intent
    ioc_db = _clean_ledger(tmp_path, "ioc.sqlite")
    with WeatherStorage(ioc_db) as st:
        st.create_order_intent(
            client_order_id="kwb-ioc",
            trading_env="production",
            market_ticker="KXHIGHNY-26DEC17-B50.5",
            series_ticker="KXHIGHNY",
            side="ask",
            price=0.20,
            count=1,
            post_only=False,
            reduce_only=False,
            intent_key="KXHIGHNY-26DEC17-B50.5:ask:0.2000:1:L1:O:20261217T1400-pilot100",
        )
        st.mark_order_intent_submitted("kwb-ioc", "ord-ioc-1")
    ioc_codes = {f.code for f in cr.check_ledger_compatibility(ioc_db, trading_env="production")}
    assert ioc_codes == {"unreconciled_immediate_order_intents", "non_pilot_order_intents"}


def test_static_audit_fails_closed_on_missing_or_corrupt_source_and_passes_compliant_fixture(
    tmp_path: Path,
) -> None:
    bad = tmp_path / "broken.py"
    bad.write_text("def broken(:\n", encoding="utf-8")
    err_codes = {
        f.code
        for f in cr.audit_live_runner_and_cli(
            live_trader_path=bad,
            cli_path=tmp_path / "missing_cli.py",
            demo_trader_path=tmp_path / "missing_dt.py",
        )
    }
    assert err_codes == {
        "live_trader_source_unreadable",
        "cli_source_unreadable",
        "demo_trader_source_unreadable",
    }

    lt, c, dt, synth_cls = _write_synthetic_compliant_sources(tmp_path)
    assert cr.audit_live_runner_and_cli(
        live_trader_path=lt,
        cli_path=c,
        demo_trader_path=dt,
        live_trader_cls=synth_cls,
    ) == []

    report = cr.review_live_candidate(
        settings=_compliant_prod_settings(tmp_path, strict_trial=True, ws_guard=True),
        graduation_status=_passing_graduation(),
        db_path=_clean_ledger(tmp_path),
        strict_trial=True,
        allow_ws_guard_override=True,
        live_trader_path=lt,
        cli_path=c,
        demo_trader_path=dt,
        live_trader_cls=synth_cls,
    )
    assert report.compatible is True
    assert report.findings == ()
    assert all(report.checks.values())
    # Even a fully compatible synthetic candidate NEVER receives trading authorization or forward credit.
    assert report.live_authorized is False
    assert report.forward_credit_granted is False
