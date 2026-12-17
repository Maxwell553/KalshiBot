"""Risk controls for the isolated $100 rehearsal. There is no live switch.

Run with no options for offline checks. --demo-books also requires the local
pilot100 stack. That path uses a disposable ledger, key and order transport.
"""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D
import json
from importlib.util import find_spec

from .config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL
from .safety import SafetyGuard, SafetyViolationError


@dataclass(frozen=True)
class TrialLimits:
    bankroll: int = 100
    market: int = 1
    simultaneous: int = 10
    daily_loss: int = 3
    cumulative_loss: int = 15


LIMITS = TrialLimits()
ZERO = D(0)


def require(ok, reason):
    if not ok:
        raise SafetyViolationError(reason)


def profile(settings):
    """Tighten the existing caps without changing the caller or its environment."""
    old = settings.safety
    require(old.trading_env == "demo" and settings.trading_base_url == DEFAULT_DEMO_TRADING_BASE_URL
            and not old.live_production_confirmation.strip(), "Unarmed demo required")
    SafetyGuard(settings.trading_base_url, old).assert_startup_safe()
    caps = dict(max_contracts_per_order=1, max_single_market_exposure_dollars=LIMITS.market,
                max_open_exposure_dollars=LIMITS.simultaneous, max_daily_loss_dollars=LIMITS.daily_loss)
    for key, cap in caps.items():
        value = getattr(old, key)
        require(type(value) in (int, float) and D(str(value)).is_finite() and value >= 0, "Invalid cap")
        if value == 0 and key == "max_single_market_exposure_dollars":
            continue  # Zero disables this limit in the general bot. Enable it here.
        require(value > 0, "Invalid zero cap")
        caps[key] = min(value, cap)
    reserve = max(old.min_cash_reserve_dollars, LIMITS.bankroll-LIMITS.cumulative_loss)
    require(85 <= reserve < 100, "Invalid cash reserve")
    safety = old.model_copy(update={**caps, "min_cash_reserve_dollars": reserve})
    strategy = settings.strategy.model_copy(update=dict(
        allow_taker=False, ladder_levels=1, max_clip_contracts_per_level=1,
        enable_scaled_channels=False, trade_rain_markets=False, enable_dsm_bond_channel=False,
        enable_favorite_buy_maker=False, use_prod_reference_oracle=False))
    return settings.model_copy(update=dict(safety=safety, strategy=strategy))


def losses(receipts, now):
    """Non-offsetting losses. Late receipts consume today's budget as well.

    Use a trailing 24 hours, which also covers the entire current UTC day.
    The input is the pilot's validated, immutable first-receipt history.
    """
    daily = total = ZERO
    require(now.tzinfo is not None, "Missing reference timezone")
    seen = set()
    for ticker, settled_at, first_received, net in receipts:
        settled, received = map(datetime.fromisoformat, (settled_at, first_received))
        pnl = D(str(net))
        require(ticker and ticker not in seen and pnl.is_finite()
                and settled.tzinfo and received.tzinfo and settled <= received <= now,
                "Invalid settlement receipt")
        seen.add(ticker)
        loss = max(ZERO, -pnl)
        total += loss
        if received >= now - timedelta(hours=24):
            daily += loss
    return daily, total


def check_budget(risk, daily, total, *, proposal=None):
    """Reserve the worst case on every pending, resting and filled commitment."""
    amounts = [daily, total, *risk.values()]
    require(all(isinstance(x, D) and x.is_finite() and x >= 0 for x in amounts)
            and daily <= total and all(risk), "Invalid trial exposure")
    require(daily < LIMITS.daily_loss and total < LIMITS.cumulative_loss, "Loss stop reached")
    exposure = dict(risk)
    if proposal is not None:
        ticker, cost, post_only = proposal
        require(post_only is True, "Maker orders only")
        require(ticker and ticker not in risk, "Duplicate market")
        require(isinstance(cost, D) and cost.is_finite() and cost > 0, "Invalid liability")
        exposure[ticker] = cost
    require(all(0 < v <= LIMITS.market for v in exposure.values()), "Market cap")
    reserved = sum(exposure.values(), ZERO)
    require(reserved <= LIMITS.simultaneous, "Simultaneous exposure cap")
    require(daily + reserved <= LIMITS.daily_loss, "Daily risk budget")
    require(total + reserved <= LIMITS.cumulative_loss, "Cumulative risk budget")
    return reserved


def record_halt(db, cause):
    # No automatic resume. Do not persist raw exception messages or credentials.
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS trial100_halt(
            id INTEGER PRIMARY KEY CHECK(id=1), stopped_utc TEXT NOT NULL, cause TEXT NOT NULL)""")
        db.execute("INSERT OR IGNORE INTO trial100_halt VALUES(1,?,?)",
                   (datetime.now(timezone.utc).isoformat(), type(cause).__name__))


def require_running(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trial100_halt'").fetchone():
        require(not db.execute("SELECT 1 FROM trial100_halt").fetchone(), "Manual review required")


class TrialControls:
    """Additional gates for PilotTrader. Keep all inherited reconciliation checks."""

    def _trial_check(self, proposal=None):
        db = self.storage.conn
        require_running(db)
        require(self.settings.safety.trading_env == "demo" and
                self.demo_client.base_url == DEFAULT_DEMO_TRADING_BASE_URL and
                self.demo_client._api_key_id == "local-only" and not self.settings.strategy.allow_taker
                and not self.settings.safety.live_production_confirmation.strip(), "Simulation only")
        rows = db.execute("""SELECT market_ticker,settled_at,first_received_at,net_dollars
                             FROM pilot100_settlement_receipts""")
        daily, total = losses(rows, datetime.now(timezone.utc))
        return check_budget(self._risk, daily, total, proposal=proposal)

    def _read_pilot_account(self):
        require_running(self.storage.conn)
        result = super()._read_pilot_account()
        self._trial_check()
        return result

    def _submit_order_idempotent(self, **kw):
        require(kw["contracts"] == 1 and kw["side"] == "ask" and not kw.get("reduce_only"),
                "One passive temperature contract only")
        self._trial_candidate = (kw["ticker"], 1 - D(str(kw["yes_price"])), kw["post_only"])
        try:
            self._trial_check(self._trial_candidate)
            return super()._submit_order_idempotent(**kw)
        finally:
            self._trial_candidate = None

    def _check_opening_dispatch(self, ticker):
        super()._check_opening_dispatch(ticker)
        candidate = getattr(self, "_trial_candidate", None)
        require(candidate and candidate[0] == ticker, "Unverified dispatch")
        self._trial_check(candidate)

    def run_cycle(self):
        # The inherited pilot cancels only owned orders before propagating a
        # failed reconciliation. Persist its stop across process restarts.
        try:
            try:
                require_running(self.storage.conn)
            except SafetyViolationError:
                # A prior emergency cancellation may itself have timed out.
                stop = self.cancel_all_resting_orders(reason="Trial awaiting review")
                require(not stop.failed, "Manual review required, cancellation unconfirmed")
                raise
            return super().run_cycle()
        except Exception as exc:
            self._ready = False
            record_halt(self.storage.conn, exc)
            raise


def offline():
    limits = profile(BotSettings()).safety
    cases = [
        ("maker", {}, ZERO, ZERO, ("a", D(".80"), True), True),
        ("taker", {}, ZERO, ZERO, ("a", D(".80"), False), False),
        ("market", {}, ZERO, ZERO, ("a", D("1.01"), True), False),
        ("daily", {"a": D(".90")}, D("1.50"), D("2"), ("b", D(".80"), True), False),
        ("lifetime", {}, ZERO, D("14.30"), ("b", D(".80"), True), False),
        ("aggregate", {str(i): D("1") for i in range(11)}, ZERO, ZERO, None, False),
    ]
    passed = []
    for name, risk, daily, total, order, expected in cases:
        try:
            check_budget(risk, daily, total, proposal=order)
            allowed = True
        except SafetyViolationError:
            allowed = False
        require(allowed == expected, "Failed rehearsal: " + name)
        passed.append(name)
    return dict(limits=asdict(LIMITS), cash_reserve=limits.min_cash_reserve_dollars, checks=passed,
                exchange_writes=0, live_authorized=False)


def demo_books():
    require(find_spec("kalshi_weather.pilot100") is not None,
            "The optional pilot100 demo engine is unavailable. No orders can be sent.")
    from .pilot100.demo import PilotTrader
    from .pilot100.demo_test import PaperExchange, isolated, preflight, verify_isolation
    from .pilot100.guarded_demo import start_feed

    class Rehearsal(TrialControls, PilotTrader):
        pass

    settings = BotSettings()
    report, working = preflight(settings)
    with isolated(settings) as disposable:
        cfg = profile(disposable)
        require(cfg.api_key_id.get_secret_value() == "local-only", "Disposable credentials required")
        exchange = PaperExchange()
        with Rehearsal(cfg, require_stream=True) as trader:
            report["shared_account_block"] = verify_isolation(trader, exchange, working)
            report["feed"] = start_feed(trader, settings, exchange)
            # Respect the optional provider's reported backoff. Station and
            # forecast freshness checks still run against the copied cache.
            trader._highres_retry_at = float("inf")
            report["cycle"] = asdict(trader.run_cycle())
            require(report["cycle"]["markets_evaluated"] > 0, "No markets evaluated")
            report["reserved"] = str(trader._trial_check())
            report["resting_before_disconnect"] = len(trader.demo_client.list_orders())
            guard = trader.ws_supervisor
            guard.stop(join_timeout=6.)
            report["resting_after_disconnect"] = len(trader.demo_client.list_orders())
            require(not report["resting_after_disconnect"] and not guard.stats()["unresolved_cancels"],
                    "Simulated orders left resting")
            try:
                guard.protection.require_account()
            except SafetyViolationError:
                report["disconnected_account_blocked"] = True
            else:
                raise SafetyViolationError("Disconnected pilot did not stop")
            report.update(simulated_only=True, limits=asdict(LIMITS),
                          effective_open_cap=cfg.safety.max_open_exposure_dollars,
                          cash_reserve=cfg.safety.min_cash_reserve_dollars,
                          simulated_orders=len(exchange.requests), live_authorized=False)
        # Reopen the same isolated ledger and prove missing cash cannot be
        # ignored. No weather fetch or order dispatch is needed for this fault.
        with Rehearsal(cfg) as restarted:
            exchange.attach(restarted)
            restarted._reconcile_account()
            require(not restarted._risk, "Canceled collateral remained reserved")
            exchange.cash = "99.99"
            try:
                restarted.run_cycle()
            except SafetyViolationError as exc:
                require("Cash mismatch" in str(exc) or "flat $100" in str(exc),
                        "Unexpected reconciliation failure")
                report["cash_mismatch_stopped"] = True
            else:
                raise SafetyViolationError("Cash mismatch did not stop the pilot")
        with Rehearsal(cfg) as stopped:
            exchange.attach(stopped)
            exchange.cash = "100.00"
            try:
                stopped.run_cycle()
            except SafetyViolationError as exc:
                require("Manual review required" in str(exc), "Unexpected restart failure")
                report["restart_blocked"] = True
            else:
                raise SafetyViolationError("Restart cleared the review stop")
            require(len(exchange.requests) == report["simulated_orders"], "Unexpected extra submission")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo-books", action="store_true")
    args = parser.parse_args()
    print(json.dumps(demo_books() if args.demo_books else offline(), indent=2))
