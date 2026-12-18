"""Isolated production cost measurement. No graduation, promotion or scaling authority."""

import json
import logging
import signal
import sqlite3
import time
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path

logger = logging.getLogger(__name__)

from kalshi_weather import account_review, trial100
from kalshi_weather.config import DEFAULT_PUBLIC_MARKET_DATA_BASE_URL as PRODUCTION
from kalshi_weather.live_trader import assert_production_execution
from kalshi_weather.ops import check_clock_sync
from kalshi_weather.safety import (
    ProcessLock,
    SafetyViolationError,
    is_kill_switch_engaged,
)
from kalshi_weather.storage import WeatherStorage

from . import candidate_review, cost_evidence, order_history
from .demo import PilotTrader, require
from .policy import FUNDED_CONTRACTS, LIMITS, funded_strategy


def profile(settings):
    """Freeze signal settings while retaining operator-specified safety limits."""
    return settings.model_copy(update={"safety": settings.safety.model_copy(), "strategy": funded_strategy()})


def issues(settings):
    findings = candidate_review.check_pilot_policy_settings(
        settings, require_production_venue=True, funded_cost=True, allow_ws_guard_override=True
    )
    errors = [f.code for f in findings]
    if settings.trading_base_url != PRODUCTION or settings.market_data_base_url != PRODUCTION:
        errors.append("official_production_urls_required")
    if settings.safety.trading_env != "production":
        errors.append("production_environment_required")
    return errors


def check_file(path):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
        "Separate, initialized pilot ledger required",
    )
    require(path.resolve() != Path("data/kalshi_weather.sqlite").resolve(), "Shared ledger prohibited")


def check_ledger(db):
    trial100.require_running(db)
    for name in (
        "demo_orders",
        "demo_fills",
        "demo_settlements",
        "order_intents",
        "demo_account_snapshots",
        "live_fill_markouts",
    ):
        require(
            not db.execute(f"SELECT 1 FROM {name} WHERE trading_env IS NOT 'production' LIMIT 1").fetchone(),
            "Foreign account history in cost ledger",
        )
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for name in ("demo_cancel_receipts", "lockbox_runs", "demo_mirror_inputs"):
        if name in tables:
            require(not db.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone(), "Foreign pilot ledger")
    if "cost_owner" not in tables:
        for name in (
            "demo_orders",
            "order_intents",
            "demo_fills",
            "demo_settlements",
            "demo_account_snapshots",
            "live_fill_markouts",
            "pilot100_order_deadlines",
            "pilot100_settlement_receipts",
            "cost_decisions",
            "cost_inputs",
            "cost_receipts",
        ):
            if name in tables:
                require(not db.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone(), "Unbound trading history")
    else:
        cost_evidence.verify(db)


def offline_report(path):
    """Available even on a durable halt. Never open the trading client."""
    check_file(path)
    with WeatherStorage(path, read_only=True) as st:
        db = st.conn
        require(
            db.execute("SELECT 1 FROM sqlite_master WHERE name='cost_owner'").fetchone(),
            "No cost experiment at this path",
        )
        try:
            trial100.require_running(db)
            halted = False
        except SafetyViolationError:
            halted = True
        return dict(cost_evidence.report(db), halted=halted, exchange_writes=0)


def check_local(settings):
    result = {
        "mode": "cost_measurement_only",
        "funding_dollars": LIMITS.bankroll,
        "safety_limits": {
            name: getattr(settings.safety, name)
            for name in (
                "max_contracts_per_order",
                "max_open_exposure_dollars",
                "max_single_market_exposure_dollars",
                "max_daily_loss_dollars",
                "min_cash_reserve_dollars",
                "max_orders_per_hour",
            )
        },
        "profitability_required": False,
        "live_authorized": False,
        "account_verified": False,
        "exchange_writes": 0,
        "blockers": issues(settings),
    }
    try:
        assert_production_execution(settings)
        check_file(settings.db_path)
        with WeatherStorage(settings.db_path, read_only=True) as st:
            check_ledger(st.conn)
            require(st.get_active_series_tickers(), "No weather series")
            if st.conn.execute("SELECT 1 FROM sqlite_master WHERE name='cost_owner'").fetchone():
                result["measurement"] = cost_evidence.report(st.conn)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        result["blockers"].append(str(exc))
    result["local_checks_passed"] = not result["blockers"]
    return result


class Review(account_review.ReviewClient):
    _paths = account_review.ReviewClient._paths | {"/portfolio/balance"}


def verify_inventory(settings):
    """GET-only account check. Reject one-sided cancellations and foreign archived orders."""
    assert_production_execution(settings)
    require(not issues(settings), "Cost pilot profile required")
    check_file(settings.db_path)
    with WeatherStorage(settings.db_path, read_only=True) as st, Review(settings, "production") as client:
        check_ledger(st.conn)
        before = client.get_balance()
        account, tiers = account_review.stable_history(client)
        after = client.get_balance()
        require(before.balance_dollars == after.balance_dollars, "Cash changed during verification")
        if not st.conn.execute("SELECT 1 FROM order_intents").fetchone():
            require(
                not any(
                    (account.orders, account.positions, account.resting, account.fills, account.settlements)
                )
                and after.balance_dollars == LIMITS.bankroll
                and after.portfolio_value_dollars == 0,
                "Dedicated unused account with exactly $100 required",
            )
        else:
            order_history.validate(
                st.conn,
                account.orders,
                account.resting,
                account.fills,
                account.settlements,
                datetime.now(UTC),
                env="production",
            )
        return {"matching_scans": 2, "tiers": tiers, "exchange_writes": 0, "live_authorized": False}


class CostPilotTrader(cost_evidence.VerifiedPricing, PilotTrader):
    """Same receipt, budget and readback path as rehearsal, with mandatory production checks."""

    _environment = "production"
    _venue = PRODUCTION
    _profile_issues = staticmethod(issues)

    def __init__(self, settings):
        assert_production_execution(settings)
        require(not issues(settings), "Cost pilot profile required")
        check_file(settings.db_path)
        with WeatherStorage(settings.db_path, read_only=True) as st:
            check_ledger(st.conn)
        self._clock_checked = None
        self._clock()
        self._stop_requested = False
        self._inventory_verified = False
        self._candidate = None
        self._cost_snapshot = None
        super().__init__(settings, require_stream=True)
        try:
            db = self.storage.conn
            check_ledger(db)
            # Bind this dedicated database to the signing public key across restarts.
            self._identity = self._worker_path.stem
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS cost_owner(
                    id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT NOT NULL)""")
                db.execute("INSERT OR IGNORE INTO cost_owner VALUES(1,?)", (self._identity,))
            self._owner()
            cost_evidence.initialize(db)
        except BaseException:
            self.close()
            raise

    def _owner(self):
        row = self.storage.conn.execute("SELECT identity FROM cost_owner WHERE id=1").fetchone()
        require(row and row[0] == self._identity, "Different pilot signing identity")

    def _assert_execution_environment(self):
        assert_production_execution(self.settings)
        require(not issues(self.settings), "Unsafe cost pilot profile")

    def _clock(self):
        stamp = time.monotonic(), time.time()
        require(check_clock_sync(allow_http_fallback=True).healthy is True, "Clock sync unavailable")
        self._clock_checked = stamp

    def _guard(self):
        self._owner()
        trial100.require_running(self.storage.conn)
        self._assert_execution_environment()
        require(
            self._bound_client() and self._stream_required and self.ws_supervisor is not None,
            "Missing protected production connection",
        )
        stats = self.ws_supervisor.stats()
        require(stats["running"] and not stats["unresolved_cancels"], "Stream or cancellation unavailable")
        mono, wall = self._clock_checked
        elapsed = time.monotonic() - mono
        require(0 <= elapsed < 120 and abs((time.time() - wall) - elapsed) < 1, "Clock verification expired")

    def _budget(self, proposal=None):
        reserved = sum(self._risk.values(), D(0))
        require(all(v.is_finite() and v > 0 for v in self._risk.values()), "Invalid reserved risk")
        additional = D(0)
        if proposal:
            ticker, additional, maker = proposal
            require(
                maker is True and ticker not in self._risk and additional.is_finite() and additional > 0,
                "Duplicate or invalid funded order",
            )
        require(
            reserved + additional <= min(D(LIMITS.bankroll), self._settled) and additional <= self._cash,
            "Insufficient available pilot cash",
        )

    def _validate_account_rows(self, positions, resting, fills, settlements):
        cost_evidence.observe_charges(self.storage.conn, fills)
        return super()._validate_account_rows(positions, resting, fills, settlements)

    def drain(self):
        """No new entries. Validate both tiers after cancellation, including any racing fill."""
        self._stop_requested = True
        self._ready = False
        try:
            result = self.cancel_all_resting_orders(reason="End of cost pilot")
            account, _ = account_review.stable_history(self.demo_client)
            cost_evidence.observe_charges(self.storage.conn, account.fills)
            require(not account.resting, "Resting orders remain")
            require(
                all(not f["is_taker"] and D(str(f["fee_cost"])) == 0 for f in account.fills),
                "Unexpected execution charge or taker fill. Manual review required",
            )
            verified, _ = order_history.validate(
                self.storage.conn,
                account.orders,
                account.resting,
                account.fills,
                account.settlements,
                datetime.now(UTC),
                env="production",
            )
            require(
                not result.failed
                and not result.errors
                and all(verified[oid]["status"] == "canceled" for oid in result.order_ids_canceled),
                "Manual cancellation review required",
            )
            # A cancel acknowledgment cannot account for an unrecorded fill.
            local = {
                row[0]
                for row in self.storage.conn.execute(
                    "SELECT fill_id FROM demo_fills WHERE trading_env='production'"
                )
            }
            require(
                local == {f["fill_id"] for f in account.fills},
                "Fill history changed during shutdown. Manual review required",
            )
            for oid in self.ws_supervisor.toxic_watcher.watched_order_ids():
                require(
                    oid in verified and verified[oid]["status"] in ("executed", "canceled"),
                    "Missing terminal receipt for watched order",
                )
                self.ws_supervisor.unregister_resting_order(oid)
            return result
        except BaseException as exc:
            trial100.record_halt(self.storage.conn, exc)
            if isinstance(exc, Exception) and not isinstance(exc, SafetyViolationError):
                raise SafetyViolationError("Shutdown receipt mismatch. Manual review required") from exc
            raise

    def _read_pilot_account(self):
        self._guard()
        check_ledger(self.storage.conn)
        result = super()._read_pilot_account()
        require(self._account_session is not None, "Inactive trading session")
        self._budget()
        return result

    def _submit_order_idempotent(self, **kw):
        self._guard()
        require(self._inventory_verified and not self._stop_requested, "Unverified or stopping account")
        require(
            type(kw["contracts"]) is int
            and 1 <= kw["contracts"] <= FUNDED_CONTRACTS
            and kw["side"] == "ask"
            and kw["post_only"] is True
            and not kw.get("reduce_only"),
            "Invalid funded maker order",
        )
        tk = kw["ticker"]
        proposal = (tk, kw["contracts"] * (1 - D(str(kw["yes_price"]))), True)
        self._budget(proposal)
        require(tk in self._cycle_terms and tk in self._cycle_weather, "Unpriced contract")
        series = tk.partition("-")[0]
        require(series.isascii() and series.isalpha() and series.isupper(), "Invalid series")
        # Re-read the fee schedule. Any unexpected execution fee halts subsequent exposure.
        terms = self.demo_public._http.get_json(f"{PRODUCTION}/series/{series}")["series"]
        require(
            terms["ticker"] == series
            and terms["fee_type"] == "quadratic"
            and type(terms["fee_multiplier"]) in (float, int)
            and terms["fee_multiplier"] == 1,
            "Unexpected fee schedule",
        )
        self._candidate = proposal
        try:
            return super()._submit_order_idempotent(**kw)
        finally:
            self._candidate = None

    def _check_opening_dispatch(self, ticker):
        self._guard()
        require(self._inventory_verified and not self._stop_requested, "Unverified or stopping account")
        require(self._candidate and self._candidate[0] == ticker, "Missing guarded decision")
        self._budget(self._candidate)
        super()._check_opening_dispatch(ticker)

    def run_cycle(self):
        try:
            self._clock()
            self._guard()
            return super().run_cycle()
        except BaseException as exc:
            logger.error("Cost pilot cycle halted (%s): %s (cause=%r)", type(exc).__name__, exc, exc.__cause__)
            self._ready = False
            trial100.record_halt(self.storage.conn, exc)
            raise

    def run_loop(self, *args, **kwargs):
        raise SafetyViolationError("Use the protected cost pilot session")

    def subscribe(self):
        verify_inventory(self.settings)
        self._inventory_verified = True
        names = set()
        for series in self.storage.get_active_series_tickers():
            if series.startswith(("KXHIGH", "KXLOWT")):
                names.update(
                    m["ticker"]
                    for m in self.demo_public.list_markets(
                        series_ticker=series, status="open", limit=200, max_pages=1
                    )
                )
        require(names, "No temperature markets")
        self.ws_supervisor.start(market_tickers=sorted(names))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.ws_supervisor.get_live_mids():
                return
            time.sleep(0.1)
        raise SafetyViolationError("Stream unavailable")


def execute(settings):
    """Only called after explicit CLI opt-in. Stop and drain owned orders on every exit."""
    requested = False

    def stop(*_):
        nonlocal requested
        requested = True
        trader._stop_requested = True

    with (
        ProcessLock(settings.db_path.parent / ".trader_production.lock"),
        CostPilotTrader(settings) as trader,
    ):
        old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            trader.subscribe()
            while not requested:
                summary = trader.run_cycle()
                print(
                    json.dumps({"cycle": vars(summary), "costs": cost_evidence.report(trader.storage.conn)}),
                    flush=True,
                )
                for _ in range(30):
                    if requested:
                        break
                    require(not is_kill_switch_engaged(settings.safety)[0], "Kill switch engaged")
                    stats = trader.ws_supervisor.stats()
                    require(stats["running"] and not stats["unresolved_cancels"], "Stream failed")
                    time.sleep(1)
        except BaseException as exc:
            trial100.record_halt(trader.storage.conn, exc)
            raise
        finally:
            try:
                trader.drain()
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
