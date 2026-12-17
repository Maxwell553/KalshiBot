"""Decomposed, unit-tested production trading services (cleanly parameterized for Demo vs Production).

Breaks the monolithic `DemoTrader.run_cycle()` workflow into six focused, composable services:
1. `ExecutionClient`: environment-parameterized Kalshi V2 authenticated client wrapper.
2. `MarketDataService`: active weather market discovery, fee schedules, and feed freshness.
3. `AccountReconciler`: fail-closed balance/position/order/fill/settlement & intent reconciliation.
4. `PricingEngine`: physical meteorology pricing with Kolmogorov CDF coherence & quarantine filtering.
5. `RiskManager`: SafetyGuard + intraday MTM drawdown + MarkoutMonitor + emergency cancel-all.
6. `OrderManager`: crash-safe deterministic order intents + queue-preserving ladder reconciliation.
Plus `TradingOrchestrator` tying all six services together for Demo or Production execution.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

from kalshi_weather import order_changes, order_receipts, order_transitions
from kalshi_weather.config import BotSettings
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.kalshi_public import KalshiPublicClient, parse_float
from kalshi_weather.portfolio_math import EventBracketQuote, enforce_event_probability_coherence
from kalshi_weather.safety import (
    EmergencyCancelResult,
    OrderSafetyContext,
    SafetyGuard,
    SafetyViolationError,
    assert_order_matches_context,
    resting_principal,
    cancel_all_resting_orders,
    is_kill_switch_engaged,
)
from kalshi_weather.scaling import (
    LadderOrderSpec,
    MarkoutMonitor,
    ScalingProfile,
    classify_strategy_segment,
    plan_queue_preserving_ladder_actions,
)
from kalshi_weather.settlement_auditor import get_quarantined_stations
from kalshi_weather.stations import build_target_key
from kalshi_weather.storage import WeatherStorage, utc_now_iso
from kalshi_weather.strategy import TradeProposal, get_station_region

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# 1. ExecutionClient (Environment-Parameterized: Demo or Production)
# ----------------------------------------------------------------------
class ExecutionClient:
    """Thin, environment-parameterized facade over `KalshiDemoClient` for Demo or Production."""

    def __init__(
        self,
        *,
        trading_env: str,
        client: KalshiDemoClient | None,
        dry_run: bool = False,
    ) -> None:
        self.trading_env = (trading_env or "demo").strip().lower()
        self.client = client
        self.dry_run = bool(dry_run) or (client is None)

    def is_trading_active(self) -> bool:
        if self.dry_run or self.client is None:
            return True
        return self.client.is_trading_active()

    def get_balance(self, *, subaccount: int = 0) -> tuple[float, float]:
        if self.dry_run or self.client is None:
            return 0.0, 0.0
        b = self.client.get_balance(subaccount=subaccount)
        return float(b.balance_dollars), float(b.portfolio_value_dollars)

    def get_positions(self) -> list[dict[str, Any]]:
        if self.dry_run or self.client is None:
            return []
        return self.client.get_positions(count_filter="position")

    def list_orders(self, *, status: str | None = "resting") -> list[dict[str, Any]]:
        if self.dry_run or self.client is None:
            return []
        return self.client.list_orders(status=status)

    def get_fills(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if self.dry_run or self.client is None:
            return []
        return self.client.get_fills(limit=limit)

    def get_settlements(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if self.dry_run or self.client is None:
            return []
        return self.client.get_settlements(limit=limit)

    def create_order(self, **kwargs: Any) -> dict[str, Any]:
        if self.dry_run or self.client is None:
            raise RuntimeError("Cannot call create_order in dry_run mode.")
        return self.client.create_order(**kwargs)

    def cancel_order(self, *, order_id: str, market_ticker: str) -> dict[str, Any]:
        if self.dry_run or self.client is None:
            return {"status": "dry_run"}
        return self.client.cancel_order(order_id=order_id, market_ticker=market_ticker)

    def cancel_orders_batch(self, order_ids: list[str], **kwargs: Any) -> list[str]:
        if self.dry_run or self.client is None:
            return []
        return self.client.cancel_orders_batch(order_ids, **kwargs)

    def amend_order(self, **kwargs: Any) -> dict[str, Any]:
        if self.dry_run or self.client is None:
            return {"status": "dry_run"}
        return self.client.amend_order(**kwargs)

    def emergency_cancel_all(
        self,
        *,
        storage: WeatherStorage | None = None,
        reason: str = "emergency",
    ) -> EmergencyCancelResult:
        if self.dry_run or self.client is None:
            return EmergencyCancelResult(reason=reason)
        return cancel_all_resting_orders(
            self.client,
            storage=storage,
            trading_env=self.trading_env,
            reason=reason,
        )


# ----------------------------------------------------------------------
# 2. MarketDataService
# ----------------------------------------------------------------------
@dataclass
class MarketUniverse:
    markets_by_series: dict[str, list[dict[str, Any]]]
    markets_by_ticker: dict[str, dict[str, Any]]
    close_by_ticker: dict[str, str | None]
    fee_by_series: dict[str, tuple[str, float]]
    mids_by_ticker: dict[str, float]
    data_stale_reason: str | None


class MarketDataService:
    """Fetches active weather markets, series fee metadata, and meteorological freshness status."""

    def __init__(
        self,
        storage: WeatherStorage,
        public_client: KalshiPublicClient,
        settings: BotSettings,
    ) -> None:
        self.storage = storage
        self.public_client = public_client
        self.settings = settings

    def check_freshness(self, *, now: datetime | None = None) -> str | None:
        fresh = self.storage.get_latest_data_freshness(now=now)
        reasons: list[str] = []
        obs_m = fresh.get("obs_age_minutes")
        fc_h = fresh.get("forecast_age_hours")
        if obs_m is None or obs_m > self.settings.safety.max_obs_age_minutes:
            reasons.append(f"ASOS obs age={obs_m}m > {self.settings.safety.max_obs_age_minutes}m")
        if fc_h is None or fc_h > self.settings.safety.max_forecast_age_hours:
            reasons.append(f"Ensemble forecast age={fc_h}h > {self.settings.safety.max_forecast_age_hours}h")
        return "; ".join(reasons) if reasons else None

    def load_market_universe(self, *, now: datetime | None = None) -> MarketUniverse:
        series_tickers = self.storage.get_active_series_tickers()
        fee_map: dict[str, tuple[str, float]] = {}
        for r in self.storage.conn.execute("SELECT ticker, fee_type, fee_multiplier FROM series").fetchall():
            fee_map[str(r["ticker"])] = (str(r["fee_type"] or "quadratic"), float(r["fee_multiplier"] or 1.0))

        by_series: dict[str, list[dict[str, Any]]] = {}
        by_ticker: dict[str, dict[str, Any]] = {}
        close_map: dict[str, str | None] = {}
        mids: dict[str, float] = {}

        for st in series_tickers:
            if st == "KXRAIN" and not self.settings.strategy.trade_rain_markets:
                continue
            try:
                mkts = self.public_client.list_markets(series_ticker=st, status="open", limit=200, max_pages=1)
            except Exception as exc:
                logger.warning("MarketDataService fetch failed for %s: %s", st, exc)
                continue
            if not mkts:
                continue
            by_series[st] = mkts
            for m in mkts:
                tk = str(m.get("ticker") or "")
                if not tk:
                    continue
                by_ticker[tk] = m
                close_map[tk] = m.get("close_time")
                b = parse_float(m.get("yes_bid_dollars"))
                a = parse_float(m.get("yes_ask_dollars"))
                if b is not None and a is not None and 0.0 <= b <= a <= 1.0:
                    mids[tk] = round(0.5 * (b + a), 4)

        return MarketUniverse(
            markets_by_series=by_series,
            markets_by_ticker=by_ticker,
            close_by_ticker=close_map,
            fee_by_series=fee_map,
            mids_by_ticker=mids,
            data_stale_reason=self.check_freshness(now=now),
        )


# ----------------------------------------------------------------------
# 3. AccountReconciler
# ----------------------------------------------------------------------
@dataclass
class AccountState:
    trading_env: str
    dry_run: bool
    reconciliation_ok: bool
    reconciliation_error: str | None
    balance_dollars: float
    portfolio_value_dollars: float
    positions: list[dict[str, Any]] = field(default_factory=list)
    resting_orders: list[dict[str, Any]] = field(default_factory=list)
    fills_new: int = 0
    settlements_new: int = 0
    total_exposure_dollars: float = 0.0
    exposure_by_ticker: dict[str, float] = field(default_factory=dict)
    exposure_by_region: dict[str, float] = field(default_factory=dict)
    loss_info: dict[str, float] = field(default_factory=dict)


class AccountReconciler:
    """Fail-closed account synchronizer: balance, positions, resting orders, fills, settlements & intents."""

    def __init__(
        self,
        storage: WeatherStorage,
        execution: ExecutionClient,
        settings: BotSettings,
    ) -> None:
        self.storage = storage
        self.execution = execution
        self.settings = settings
        self.trading_env = execution.trading_env

    def _ticker_region(self, ticker: str) -> str:
        series_part = ticker.split("-", 1)[0]
        tkey = build_target_key(series_part, {"ticker": ticker})
        mp = self.storage.get_station_mapping_by_target(tkey)
        return get_station_region(mp["icao_station"] if mp else None)

    def reconcile(self, *, now_iso: str | None = None) -> AccountState:
        ts = now_iso or utc_now_iso()
        if self.execution.dry_run:
            bal = self.settings.safety.max_open_exposure_dollars * 4.0
            snap = {
                "snapshot_ts": ts,
                "balance_dollars": bal,
                "portfolio_value_dollars": 0.0,
                "open_positions_count": 0,
                "resting_orders_count": 0,
                "estimated_open_exposure_dollars": 0.0,
                "realized_daily_loss_dollars": 0.0,
            }
            self.storage.insert_shadow_account_snapshot(snap, mode="dry_run", trading_env=self.trading_env)
            return AccountState(
                trading_env=self.trading_env,
                dry_run=True,
                reconciliation_ok=True,
                reconciliation_error=None,
                balance_dollars=bal,
                portfolio_value_dollars=0.0,
                loss_info={"effective_daily_loss_dollars": 0.0, "combined_realized_loss_dollars": 0.0, "intraday_mtm_drawdown_dollars": 0.0},
            )

        try:
            waiting = order_transitions.awaiting_account(self.storage.conn, self.trading_env)
            bal, pv = self.execution.get_balance(subaccount=0)
            positions = self.execution.get_positions()
            resting = self.execution.list_orders(status="resting")
            fills_raw = self.execution.get_fills(limit=100)
            settles_raw = self.execution.get_settlements(limit=100)
            fills_raw = order_transitions.fill_history(
                self.execution.client, self.storage.conn, self.trading_env, fills_raw)
            orders = order_transitions.check_account(self.execution.client, self.storage.conn, self.trading_env,
                                                     resting, fills_raw, positions, settles_raw)
            if self.storage.get_pending_order_intents(trading_env=self.trading_env):
                raise order_receipts.UncertainOrder("Unresolved order intents")
            if waiting:
                after, pv = self.execution.get_balance(subaccount=0)
                order_transitions.confirm_cash(self.storage.conn, self.trading_env, waiting, bal, after)
            from .cash_observations import observe
            observe(self.storage.conn, self.trading_env, orders, settles_raw)
        except Exception as exc:
            return AccountState(
                trading_env=self.trading_env,
                dry_run=False,
                reconciliation_ok=False,
                reconciliation_error=f"Account reconciliation failed: {exc}",
                balance_dollars=0.0,
                portfolio_value_dollars=0.0,
            )

        norm_fills = []
        for f in fills_raw:
            fid = f.get("fill_id") or f.get("trade_id")
            if not fid:
                continue
            yp = parse_float(f.get("yes_price_dollars"))
            if yp is None and f.get("yes_price") is not None:
                yp = float(f["yes_price"]) / 100.0
            np = parse_float(f.get("no_price_dollars"))
            if np is None and f.get("no_price") is not None:
                np = float(f["no_price"]) / 100.0
            cnt = parse_float(f.get("count_fp") or f.get("count"))
            fee = parse_float(f.get("fee_cost"))
            if fee is None:
                fee = parse_float(f.get("fee_dollars"))
            norm_fills.append(
                {
                    "fill_id": str(fid),
                    "order_id": f.get("order_id"),
                    "market_ticker": f.get("ticker") or f.get("market_ticker") or "",
                    "side": f.get("side"),
                    "action": f.get("action"),
                    "count": cnt,
                    "yes_price": yp,
                    "no_price": np,
                    "fee_dollars": fee,
                    "is_taker": bool(f.get("is_taker")),
                    "created_time": f.get("created_time"),
                    "raw": f,
                }
            )
        fills_new = self.storage.upsert_demo_fills(norm_fills, trading_env=self.trading_env)

        norm_settles = []
        for s in settles_raw:
            tk = s.get("ticker")
            if not tk:
                continue
            yc = parse_float(s.get("yes_count_fp") or s.get("yes_count")) or 0.0
            nc = parse_float(s.get("no_count_fp") or s.get("no_count")) or 0.0
            ycost = parse_float(s.get("yes_total_cost_dollars")) or 0.0
            ncost = parse_float(s.get("no_total_cost_dollars")) or 0.0
            rev = parse_float(s.get("revenue_dollars"))
            if rev is None and s.get("revenue") is not None:
                rev = float(s["revenue"]) / 100.0
            rev = rev or 0.0
            feec = parse_float(s.get("fee_cost")) or 0.0
            net_pnl = round(rev + min(yc, nc) - ycost - ncost - feec, 4)
            norm_settles.append(
                {
                    "market_ticker": tk,
                    "event_ticker": s.get("event_ticker"),
                    "market_result": s.get("market_result"),
                    "yes_count": yc,
                    "no_count": nc,
                    "yes_total_cost_dollars": ycost,
                    "no_total_cost_dollars": ncost,
                    "revenue_dollars": rev,
                    "fee_cost_dollars": feec,
                    "net_pnl_dollars": net_pnl,
                    "settled_time": s.get("settled_time"),
                    "raw": s,
                }
            )
        settles_new = self.storage.upsert_demo_settlements(norm_settles, trading_env=self.trading_env)
        self.storage.reconcile_orders_from_fills(
            trading_env=self.trading_env,
            live_resting_orders=resting,
        )

        exp_by_tk: dict[str, float] = defaultdict(float)
        exp_by_reg: dict[str, float] = defaultdict(float)
        tot_exp = 0.0
        for p in positions:
            tk = str(p.get("ticker") or "")
            if not tk:
                continue
            e = order_transitions.position_risk(p)
            tot_exp += e
            exp_by_tk[tk] += e
            exp_by_reg[self._ticker_region(tk)] += e
        for o in resting:
            tk = str(o.get("ticker") or "")
            if not tk:
                raise SafetyViolationError("Resting order missing ticker")
            e = resting_principal(o)
            tot_exp += e
            exp_by_tk[tk] += e
            exp_by_reg[self._ticker_region(tk)] += e

        live_eq = round(bal + pv, 4)
        loss_info = self.storage.effective_daily_loss_today_dollars(
            current_equity_dollars=live_eq,
            trading_env=self.trading_env,
        )
        self.storage.insert_demo_account_snapshot(
            {
                "snapshot_ts": ts,
                "balance_dollars": bal,
                "portfolio_value_dollars": pv,
                "open_positions_count": len(positions),
                "resting_orders_count": len(resting),
                "estimated_open_exposure_dollars": round(tot_exp, 2),
                "realized_daily_loss_dollars": round(loss_info["effective_daily_loss_dollars"], 2),
                "intraday_drawdown_dollars": round(loss_info["intraday_mtm_drawdown_dollars"], 2),
                "high_water_equity_dollars": loss_info["high_water_equity_dollars"],
            },
            trading_env=self.trading_env,
        )

        order_transitions.finish_scan(self.storage.conn, self.trading_env, waiting)
        pending = (self.storage.get_pending_order_intents(trading_env=self.trading_env)
                   or order_transitions.awaiting_account(self.storage.conn, self.trading_env))
        return AccountState(
            trading_env=self.trading_env,
            dry_run=False,
            reconciliation_ok=not pending,
            reconciliation_error="Pending orders require exchange reconciliation" if pending else None,
            balance_dollars=bal,
            portfolio_value_dollars=pv,
            positions=positions,
            resting_orders=resting,
            fills_new=fills_new,
            settlements_new=settles_new,
            total_exposure_dollars=round(tot_exp, 4),
            exposure_by_ticker=dict(exp_by_tk),
            exposure_by_region=dict(exp_by_reg),
            loss_info=loss_info,
        )


# ----------------------------------------------------------------------
# 4. PricingEngine
# ----------------------------------------------------------------------
class PricingEngine:
    """Applies station quarantine filtering and strict cross-bracket CDF coherence over raw model probs."""

    def __init__(self, storage: WeatherStorage) -> None:
        self.storage = storage

    def filter_quarantined(self, records: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
        quarantined = get_quarantined_stations(self.storage.conn)
        kept: list[dict[str, Any]] = []
        blocked: list[str] = []
        for r in records:
            icao = str(r.get("station_icao") or "").upper()
            if icao in quarantined:
                blocked.append(icao)
            else:
                kept.append(r)
        return kept, sorted(set(blocked))

    def enforce_event_coherence(self, event_quotes: Sequence[EventBracketQuote]) -> dict[str, float]:
        return enforce_event_probability_coherence(event_quotes)


# ----------------------------------------------------------------------
# 5. RiskManager
# ----------------------------------------------------------------------
class RiskManager:
    """Unifies SafetyGuard, kill-switch/daily-loss cancel-all triggers, and MarkoutMonitor throttling."""

    def __init__(
        self,
        *,
        safety_guard: SafetyGuard,
        execution: ExecutionClient,
        storage: WeatherStorage,
        markout_monitor: MarkoutMonitor | None = None,
    ) -> None:
        self.safety_guard = safety_guard
        self.execution = execution
        self.storage = storage
        self.markout_monitor = markout_monitor or MarkoutMonitor(profile=ScalingProfile())

    def enforce_pre_cycle_safety(self, account: AccountState) -> None:
        engaged, ks_reason = is_kill_switch_engaged(self.safety_guard.limits)
        if engaged:
            self.execution.emergency_cancel_all(storage=self.storage, reason=f"Kill switch: {ks_reason}")
            raise SafetyViolationError(f"Kill switch engaged: {ks_reason}")
        self.safety_guard.assert_startup_safe()

        if not account.reconciliation_ok:
            raise SafetyViolationError(
                f"Fail-closed reconciliation block: {account.reconciliation_error}"
            )

        eff_loss = float(account.loss_info.get("effective_daily_loss_dollars") or 0.0)
        if not account.dry_run and eff_loss >= self.safety_guard.limits.max_daily_loss_dollars - 1e-9:
            reason = f"Daily loss cap breached (${eff_loss:.2f} >= ${self.safety_guard.limits.max_daily_loss_dollars:.2f})"
            self.execution.emergency_cancel_all(storage=self.storage, reason=reason)
            raise SafetyViolationError(f"{reason}; max_daily_loss_dollars tripped.")

    def check_proposal_allowed(
        self,
        *,
        proposal: TradeProposal,
        account: AccountState,
        hourly_orders_used: int,
        data_stale_reason: str | None,
        is_reduce_only: bool = False,
    ) -> tuple[bool, int, str]:
        """Validate hard safety limits + live segment markout throttle. Returns `(allowed, adj_contracts, reason)`."""
        seg = classify_strategy_segment(
            series_ticker=proposal.series_ticker,
            side=str(proposal.side or "bid"),
            limit_price=float(proposal.limit_price or 0.5),
        )
        throttle = self.markout_monitor.get_segment_throttle(seg)
        if not is_reduce_only and (throttle.status == "DISABLED" or throttle.size_multiplier <= 0.0):
            return False, 0, f"Segment {seg} auto-disabled by live MarkoutMonitor ({throttle.mean_markout_dollars:+.4f}/ct)"

        adj_cts = max(1, int(proposal.contracts * throttle.size_multiplier)) if not is_reduce_only else proposal.contracts
        ratio = adj_cts / max(proposal.contracts, 1)
        adj_loss = round(proposal.max_loss_dollars * ratio, 4)

        ctx = OrderSafetyContext(
            contracts=adj_cts,
            order_max_loss_dollars=0.0 if is_reduce_only else adj_loss,
            current_open_exposure_dollars=account.total_exposure_dollars,
            orders_placed_last_hour=hourly_orders_used,
            realized_daily_loss_dollars=float(account.loss_info.get("combined_realized_loss_dollars") or 0.0),
            current_market_exposure_dollars=float(account.exposure_by_ticker.get(proposal.market_ticker, 0.0)),
            is_reduce_only=is_reduce_only,
            data_stale_reason=data_stale_reason,
            intraday_drawdown_dollars=float(account.loss_info.get("intraday_mtm_drawdown_dollars") or 0.0),
            reconciliation_failed_reason=account.reconciliation_error,
        )
        try:
            self.safety_guard.check_order_allowed(ctx)
            return True, adj_cts, "OK"
        except SafetyViolationError as exc:
            return False, 0, str(exc)


# ----------------------------------------------------------------------
# 6. OrderManager & TradingOrchestrator
# ----------------------------------------------------------------------
class OrderManager:
    """Handles crash-safe idempotent submissions and queue-priority-preserving ladder reconciliation."""

    def __init__(
        self,
        *,
        storage: WeatherStorage,
        execution: ExecutionClient,
        safety_guard: SafetyGuard,
    ) -> None:
        self.storage = storage
        self.execution = execution
        self.safety_guard = safety_guard
        self.trading_env = execution.trading_env

    def submit_idempotent(
        self,
        *,
        ticker: str,
        series_ticker: str | None,
        side: str,
        contracts: int,
        yes_price: float,
        post_only: bool,
        safety_ctx: OrderSafetyContext,
        cycle_bucket: str,
        reduce_only: bool = False,
        level_index: int = 1,
    ) -> dict[str, Any]:
        assert_order_matches_context(safety_ctx, side=side, contracts=contracts, yes_price=yes_price,
                                     post_only=post_only, reduce_only=reduce_only)
        self.safety_guard.check_order_allowed(safety_ctx)
        coid = self.storage.make_deterministic_client_order_id(
            trading_env=self.trading_env,
            market_ticker=ticker,
            side=side,
            price=yes_price,
            contracts=contracts,
            cycle_bucket=cycle_bucket,
            reduce_only=reduce_only,
            level_index=level_index,
        )
        intent, created = self.storage.create_order_intent(
            client_order_id=coid,
            trading_env=self.trading_env,
            market_ticker=ticker,
            series_ticker=series_ticker,
            side=side,
            price=yes_price,
            count=contracts,
            post_only=post_only,
            reduce_only=reduce_only,
            intent_key=f"{ticker}:{side}:{yes_price:.4f}:{contracts}:L{level_index}:{cycle_bucket}",
        )
        if not created:
            raise RuntimeError(f"Duplicate order intent suppressed ({coid}, state={intent.get('state')})")
        if self.execution.dry_run:
            self.storage.mark_order_intent_reconciled(coid, f"dry-{coid[-8:]}", state="RECONCILED")
            return {"order_id": f"dry-{coid[-8:]}", "client_order_id": coid, "status": "dry_run"}
        resp = self.execution.create_order(
            ticker=ticker,
            side=side,
            contracts=contracts,
            yes_price=yes_price,
            post_only=post_only,
            reduce_only=reduce_only,
            client_order_id=coid,
            safety_ctx=safety_ctx,
        )
        return order_receipts.record_create(
            self.storage, resp, trading_env=self.trading_env, ticker=ticker,
            series_ticker=series_ticker, client_id=coid, side=side, price=yes_price,
            contracts=contracts, post_only=post_only, immediate=not post_only, now=utc_now_iso(),
        )

    def reconcile_ladder(
        self,
        *,
        desired_rungs: Sequence[LadderOrderSpec],
        resting_orders: Sequence[dict[str, Any]],
        account: AccountState,
        hourly_orders_used: int,
        data_stale_reason: str | None,
        cycle_bucket: str,
    ) -> dict[str, int]:
        if (account.trading_env != self.trading_env or account.dry_run != self.execution.dry_run
                or self.safety_guard.limits.trading_env != self.trading_env):
            raise SafetyViolationError("Account snapshot and execution environment disagree")
        if (not account.reconciliation_ok or account.reconciliation_error
                or not math.isfinite(account.balance_dollars) or account.balance_dollars < 0):
            raise SafetyViolationError("Cannot quote an unreconciled account")
        to_cancel, to_amend, to_submit = plan_queue_preserving_ladder_actions(
            desired_rungs=desired_rungs,
            resting_orders=resting_orders,
        )
        canceled = 0
        amended = 0
        submitted = 0

        if to_cancel and not self.execution.dry_run:
            batch_ok = order_receipts.cancel_batch(self.execution, to_cancel) if len(to_cancel) > 1 else set()
            for o in to_cancel:
                if o["order_id"] not in batch_ok:
                    order_receipts.cancel_observed(self.execution, o)
                canceled += 1

        if (self.storage.get_pending_order_intents(trading_env=self.trading_env)
                or order_transitions.awaiting_account(self.storage.conn, self.trading_env)):
            raise order_receipts.UncertainOrder("Reconcile pending intents before quoting")
        exposure_delta = 0.0
        reserve = self.safety_guard.limits.min_cash_reserve_dollars
        for am in to_amend:
            r = am.rung
            original = next(o for o in resting_orders if o["order_id"] == am.order_id)
            extra = max(0.0, r.max_loss_dollars - resting_principal(original))
            if account.balance_dollars - exposure_delta - extra < reserve:
                continue
            ctx = OrderSafetyContext(
                contracts=r.contracts,
                order_max_loss_dollars=r.max_loss_dollars,
                current_open_exposure_dollars=account.total_exposure_dollars + exposure_delta,
                orders_placed_last_hour=hourly_orders_used + submitted + amended,
                realized_daily_loss_dollars=float(account.loss_info.get("combined_realized_loss_dollars") or 0.0),
                current_market_exposure_dollars=float(account.exposure_by_ticker.get(r.market_ticker, 0.0)) + exposure_delta,
                data_stale_reason=data_stale_reason,
                intraday_drawdown_dollars=float(account.loss_info.get("intraday_mtm_drawdown_dollars") or 0.0),
                reconciliation_failed_reason=account.reconciliation_error,
            )
            try:
                self.safety_guard.check_order_allowed(ctx)
                ack = self.execution.amend_order(
                    order_id=am.order_id,
                    ticker=r.market_ticker,
                    side=r.side,
                    contracts=r.contracts,
                    yes_price=r.limit_price,
                    client_order_id=am.client_order_id,
                    safety_ctx=ctx,
                )
                if not self.execution.dry_run:
                    order_receipts.amended(ack, ticker=r.market_ticker, order_id=am.order_id,
                                           contracts=r.contracts, client_id=am.client_order_id)
                    order_changes.record(self.storage.conn, self.trading_env, original, r, ack)
                amended += 1
                exposure_delta += extra
            except Exception as exc:
                raise order_receipts.UncertainOrder("Stop ladder until amendment reconciles") from exc

        for r in to_submit:
            if account.balance_dollars - exposure_delta - r.max_loss_dollars < reserve:
                continue
            ctx = OrderSafetyContext(
                contracts=r.contracts,
                order_max_loss_dollars=r.max_loss_dollars,
                current_open_exposure_dollars=account.total_exposure_dollars + exposure_delta,
                orders_placed_last_hour=hourly_orders_used + submitted + amended,
                realized_daily_loss_dollars=float(account.loss_info.get("combined_realized_loss_dollars") or 0.0),
                current_market_exposure_dollars=float(account.exposure_by_ticker.get(r.market_ticker, 0.0)) + exposure_delta,
                data_stale_reason=data_stale_reason,
                intraday_drawdown_dollars=float(account.loss_info.get("intraday_mtm_drawdown_dollars") or 0.0),
                reconciliation_failed_reason=account.reconciliation_error,
            )
            self.submit_idempotent(
                ticker=r.market_ticker,
                series_ticker=r.series_ticker,
                side=r.side,
                contracts=r.contracts,
                yes_price=r.limit_price,
                post_only=True,
                safety_ctx=ctx,
                cycle_bucket=cycle_bucket,
                level_index=r.level_index,
            )
            submitted += 1
            exposure_delta += r.max_loss_dollars

        return {"canceled": canceled, "amended": amended, "submitted": submitted}


class TradingOrchestrator:
    """Modular, environment-parameterized cycle runner composing all six production services."""

    def __init__(
        self,
        *,
        market_data: MarketDataService,
        reconciler: AccountReconciler,
        pricing: PricingEngine,
        risk: RiskManager,
        orders: OrderManager,
        execution: ExecutionClient,
    ) -> None:
        self.market_data = market_data
        self.reconciler = reconciler
        self.pricing = pricing
        self.risk = risk
        self.orders = orders
        self.execution = execution

    def run_health_and_reconcile_cycle(self, *, now: datetime | None = None) -> dict[str, Any]:
        ref = now or datetime.now(timezone.utc)
        now_iso = ref.strftime("%Y-%m-%dT%H:%M:%SZ")
        account = self.reconciler.reconcile(now_iso=now_iso)
        self.risk.enforce_pre_cycle_safety(account)
        trading_active = self.execution.is_trading_active()
        universe = self.market_data.load_market_universe(now=ref)
        return {
            "trading_env": account.trading_env,
            "dry_run": account.dry_run,
            "trading_active": trading_active,
            "balance_dollars": account.balance_dollars,
            "portfolio_value_dollars": account.portfolio_value_dollars,
            "total_exposure_dollars": account.total_exposure_dollars,
            "markets_discovered": len(universe.markets_by_ticker),
            "data_stale_reason": universe.data_stale_reason,
            "effective_daily_loss_dollars": float(account.loss_info.get("effective_daily_loss_dollars") or 0.0),
        }
