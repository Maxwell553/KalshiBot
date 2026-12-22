"""Stage 3 Demo Trading Runner: reconcile account, cancel stale orders, evaluate, trade, and report."""

from __future__ import annotations

import json
import logging
import math
import signal
import sqlite3
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

import httpx

from kalshi_weather.alpha_strategy import (
    AlphaStrategyConfig,
    _local_standard_hours,
    build_live_alpha_config,
    compute_alpha_market_budget,
    evaluate_alpha_opportunity,
    recalibrate_rain_flb,
    score_alpha_proposal,
)
from kalshi_weather.backtest import _AsOfDataIndex, _PointInTimeAudit, log_loss
from kalshi_weather.weather_snapshot import WeatherSnapshot
from kalshi_weather.collector import parse_event_target_date
from kalshi_weather import order_receipts, order_transitions, post_submit_check
from kalshi_weather.bulletin_backup import BulletinBackup
from kalshi_weather.entry_book import EntryBookCheck, EntryBookMoved
from kalshi_weather.config import BotSettings
from kalshi_weather import maker_feedback, mirror_evidence, public_makers
from kalshi_weather.fees import compute_fee, net_ev_per_contract
from kalshi_weather.read_budget import ReadBudget
from kalshi_weather.http_client import RateLimitedHttpClient
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.kalshi_public import KalshiPublicClient, parse_float
from kalshi_weather.model import (
    BracketSpec,
    CalibrationParams,
    build_temp_distribution,
    is_temp_physically_locked,
    load_empirical_calibrations,
    price_rain_probability,
    price_temperature_brackets,
    shrink_event_probs_with_traded_books,
    shrink_prob_with_traded_book,
)
from kalshi_weather.weather_mos import fetch_live_mos_bulletins
from kalshi_weather.weather_nws import (
    NWSClient,
    fetch_live_asos_metars,
    fetch_live_nws_5min_observations,
    fetch_live_nws_cli_reports,
    fetch_live_nws_dsm_reports,
)
from kalshi_weather.weather_open_meteo import OpenMeteoEnsembleClient
from kalshi_weather.safety import (
    EmergencyCancelResult,
    OrderSafetyContext,
    ProcessLock,
    SafetyGuard,
    SafetyViolationError,
    assert_demo_execution,
    assert_order_matches_context,
    cancel_all_resting_orders,
    is_kill_switch_engaged,
    resting_principal,
)
from kalshi_weather.settlement_auditor import get_quarantined_stations
from kalshi_weather.kalshi_ws import (
    LiveExecutionSupervisor,
    RestingOrderWatch,
)
from kalshi_weather.scaling import (
    FillMarkoutRecord,
    MarkoutMonitor,
    PortfolioScaleAllocator,
    ScalingProfile,
    build_passive_ladder,
    classify_strategy_segment,
    plan_queue_preserving_ladder_actions,
)
from kalshi_weather.stations import build_target_key, is_celsius_contract, lst_day_utc_bounds
from kalshi_weather.storage import WeatherStorage, utc_now_iso
from kalshi_weather.strategy import (
    TradeProposal,
    evaluate_market_opportunity,
    get_station_region,
    minutes_until_close,
)

logger = logging.getLogger(__name__)


@contextmanager
def _pricing_snapshot(conn: sqlite3.Connection, cutoff: datetime):
    """Keep lazy reads on the same SQLite vintage as the forecast receipt index.

    SAVEPOINT also works inside an existing transaction without committing it.
    Only weather queries and pure pricing may run inside this scope.
    """
    conn.execute("SAVEPOINT pricing_weather")
    try:
        reader = _AsOfDataIndex(conn, _PointInTimeAudit())
        yield WeatherSnapshot(cutoff, reader=reader)
    finally:
        conn.execute("RELEASE pricing_weather")



_mirror_check = ContextVar("demo_mirror_check", default=None)


@dataclass(frozen=True)
class AlphaPolicy:
    """Select one policy for exits, new quotes and resting maker feedback."""

    enabled: bool
    overnight: bool
    expanded: bool

    @classmethod
    def select(cls, settings: BotSettings, *, production_full: bool) -> "AlphaPolicy":
        strategy = settings.strategy
        enabled = bool(
            strategy.enable_live_informed_alpha and not strategy.use_prod_reference_oracle
            and not settings.mirror_public_makers
        )
        overnight = enabled and strategy.enable_overnight_alpha
        return cls(enabled, overnight, enabled and production_full and not overnight)

    @property
    def pooled_feedback(self) -> bool:
        # The Dec 19 strategy used independent price segments and additional
        # EV hurdles on throttled entries, even in full production mode.
        return self.enabled and not self.overnight

    def quote_config(self, settings: BotSettings, equity: float) -> AlphaStrategyConfig:
        strategy = settings.strategy
        config = build_live_alpha_config(
            full_alpha=self.expanded,
            account_equity=equity,
            include_rain=strategy.trade_rain_markets,
            enable_temp_favorite_buy=strategy.enable_favorite_buy_maker,
            ladder_levels=1 if self.enabled else strategy.ladder_levels,
            min_minutes_to_close=strategy.min_minutes_to_close,
            enable_scaled_capacity=self.enabled and strategy.enable_scaled_capacity,
        )
        if not self.overnight or strategy.overnight_entry_filter == "original":
            return config
        config = replace(config, max_maker_spread=0.15)
        if strategy.overnight_entry_filter == "spread_depth":
            config = replace(
                config, liquidity_clip_mult=2.0, rain_liquidity_clip_mult=4.0,
                min_liquidity_clip_contracts=3, require_displayed_depth=True,
            )
        return config


class MakerWouldCross(Exception):
    """A fresh opposite quote would immediately match this post-only order."""


@dataclass
class DemoCycleSummary:
    dry_run: bool
    balance_dollars: float
    portfolio_value_dollars: float
    markets_evaluated: int = 0
    orders_canceled: int = 0
    orders_proposed: int = 0
    orders_submitted: int = 0
    orders_filled_immediately: int = 0
    fills_reconciled: int = 0
    settlements_reconciled: int = 0
    safety_blocks: int = 0


def _estimate_position_exposure(pos: dict[str, Any]) -> float:
    """Conservatively estimate dollar max-loss exposure of an open Kalshi position."""
    exp = parse_float(pos.get("market_exposure_dollars"))
    if exp is not None:
        return abs(exp)
    exp_cents = pos.get("market_exposure")
    if exp_cents is not None:
        try:
            return abs(float(exp_cents)) / 100.0
        except (TypeError, ValueError):
            pass
    qty = parse_float(pos.get("position_fp"))
    if qty is None and pos.get("position") is not None:
        qty = float(pos["position"])
    return abs(qty or 0.0) * 0.50


def select_capital_recycle_candidates(
    recycle_pool: list[dict[str, Any]],
    *,
    target_ticker: str,
    target_roi: float,
    max_hold_roi: float = 0.12,
    min_roi_spread: float = 0.40,
    locked_bond_prob_floor: float = 0.96,
    locked_bond_max_hold_roi: float = 0.04,
    min_cash_reclaim: float = 1.00,
    max_contracts_per_order: int = 25,
) -> list[dict[str, Any]]:
    """Select low-remaining-ROI open positions worth liquidating to fund a much higher-ROI live TAKER.

    Strict protections:
    - Never liquidates the same ticker being targeted.
    - Protects >=96%-locked near-riskless bonds unless remaining hold ROI <= 4%.
    - Requires BOTH pure-model and shrunk hold ROI to be <= `max_hold_roi` (default +12%)
      by taking `eff_hold = max(pure_hold_val, shrunk_hold_val)`.
    - Requires `target_roi >= roi_hold + min_roi_spread` (default +40 percentage points higher ROI).
    - Requires liquid top-of-book cash reclaim >= `min_cash_reclaim` ($1.00) to avoid dust churn.
    - Returns candidates sorted by lowest `roi_hold` first (highest opportunity-cost gain first).
    """
    candidates: list[dict[str, Any]] = []
    for item in recycle_pool:
        tk = str(item.get("ticker") or "")
        if not tk or tk == target_ticker:
            continue
        net_exit = float(item.get("net_exit_val") or 0.0)
        if net_exit < 0.20:
            continue
        pure_hold = float(item.get("pure_hold_val") or 0.0)
        shrunk_hold = item.get("shrunk_hold_val")
        eff_hold = max(pure_hold, float(shrunk_hold)) if shrunk_hold is not None else pure_hold
        roi_hold = (eff_hold - net_exit) / net_exit
        if eff_hold >= locked_bond_prob_floor and roi_hold > locked_bond_max_hold_roi:
            continue
        if roi_hold > max_hold_roi:
            continue
        if target_roi < roi_hold + min_roi_spread:
            continue
        qty = int(
            min(
                float(item.get("qty") or 0.0),
                float(item.get("top_liq") or 0.0),
                float(max_contracts_per_order),
            )
        )
        if qty <= 0:
            continue
        reclaim_cash = qty * net_exit
        if reclaim_cash < min_cash_reclaim:
            continue
        enriched = dict(item)
        enriched["sell_qty"] = qty
        enriched["eff_hold_val"] = eff_hold
        enriched["roi_hold"] = roi_hold
        enriched["reclaim_cash"] = reclaim_cash
        candidates.append(enriched)
    candidates.sort(key=lambda c: (c["roi_hold"], -c["reclaim_cash"]))
    return candidates


def _passive_exit_expiry(close_iso: str | None, buffer_minutes: int) -> int | None:
    """Don't re-post canceled exits. Measure from submission, not cycle start."""
    try:
        close = datetime.fromisoformat(close_iso or "")
        if close.tzinfo is None:
            return None
        cutoff = int(close.timestamp()) - 60 * buffer_minutes
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    return cutoff if cutoff > time.time() + 5 else None


def _order_age_minutes(created_iso: str | None, now: datetime) -> float:
    if not created_iso:
        return 0.0
    try:
        dt = datetime.fromisoformat(created_iso.replace("Z", "+00:00"))
        return max(0.0, (now - dt).total_seconds() / 60.0)
    except ValueError:
        return 0.0


class DemoTrader:
    """Orchestrates Stage 3 weather trading strictly against Kalshi's DEMO environment."""

    settlement_only = False
    _enforce_d0_obs_freshness = True
    _enforce_rolling_mid_window = True

    def _assert_execution_environment(self) -> None:
        """Validate execution venue lock (strictly demo on `DemoTrader`; overridden by `LiveTrader`)."""
        assert_demo_execution(self.settings.trading_base_url, self.settings.safety)

    def __init__(
        self,
        settings: BotSettings,
        *,
        dry_run: bool = False,
        calibration: CalibrationParams | None = None,
    ) -> None:
        self.settings = settings
        self.dry_run = dry_run
        self._assert_execution_environment()
        if settings.mirror_public_makers:
            public_makers.require_demo_profile(settings)
        self._explicit_calibration = calibration
        self.calibration = calibration or CalibrationParams()
        self.safety_guard = SafetyGuard(settings.trading_base_url, settings.safety)
        # Always assert demo host & kill switch on startup
        self.safety_guard.assert_startup_safe()

        self.storage = WeatherStorage(settings.db_path)
        self.read_budget = ReadBudget(settings.db_path, role="trader") if settings.coordinated_reads else None
        # Read open demo books via public DEMO read-only client
        self.demo_public = KalshiPublicClient(base_url=settings.trading_base_url, budget=self.read_budget)
        # Strictly read-only public Production market data client for fresh Bayesian reference priors
        self.prod_public = KalshiPublicClient(base_url=settings.market_data_base_url, budget=self.read_budget)
        self.demo_client: KalshiDemoClient | None = None
        if not dry_run:
            api_key = (
                settings.api_key_id.get_secret_value()
                if settings.api_key_id is not None
                else ""
            )
            if not api_key or settings.private_key_path is None:
                raise RuntimeError(
                    "Demo credentials missing. Set KALSHI_API_KEY_ID and "
                    "KALSHI_PRIVATE_KEY_PATH in `.env` (see README.md), or run with --dry-run."
                )
            self.demo_client = KalshiDemoClient(
                trading_base_url=settings.trading_base_url,
                api_key_id=api_key,
                private_key_path=settings.private_key_path,
                safety_guard=self.safety_guard,
                budget=self.read_budget,
            )
        self._stop_requested = False
        self._trading_env = (settings.safety.trading_env or "demo").strip().lower()
        self._last_mos_refresh_monotonic: float = 0.0
        self._last_highres_refresh_monotonic: float = 0.0
        self._last_nws_forecast_refresh_monotonic: float = 0.0
        self._last_5min_obs_refresh_monotonic: float = 0.0
        self._highres_retry_at = 0.0
        self._highres_failures = 0
        self._prev_mids: dict[str, float] = {}
        self._mid_history: dict[str, list[tuple[datetime, float]]] = {}
        self._mid_history_hydrated: bool = False
        self._autoexit_cooldown_until: dict[str, datetime] = {}
        self._prev_vols: dict[str, float] = {}
        self._allow_real_world_taker: bool = False
        self._fill_wakeup = None
        self._pending_feedback: list[FillMarkoutRecord] = []
        self._last_reconciliation_ok: bool = True
        self._last_reconciliation_error: str | None = None
        self._account_session: object | None = None
        self._account_started: tuple[float, float] | None = None
        self._consecutive_cycle_failures: int = 0
        self.markout_monitor = MarkoutMonitor(profile=ScalingProfile())
        self._hydrate_markout_monitor()
        self.ws_supervisor: LiveExecutionSupervisor | None = None
        self._stream_required = settings.strategy.enable_ws_toxic_guard
        if self.demo_client is not None:
            self.demo_client.before_opening_dispatch = self._check_opening_dispatch
            self.demo_client.stop_requested = lambda: self._stop_requested
            if self._stream_required:
                self._init_ws_supervisor()

    def _hydrate_markout_monitor(self) -> None:
        """Load persisted live fill markouts from SQLite so throttling survives restarts."""
        forecasts = self.storage.fill_forecasts(trading_env=self._trading_env)
        # A global tail can omit an entire segment's measured sample and
        # older executions still waiting for settlement.
        for row in self.storage.load_live_fill_markouts(trading_env=self._trading_env, limit=-1):
            forecast = forecasts.get(row["fill_id"])
            if forecast is not None and row["model_prob"] != forecast:
                raise ValueError("Persisted forecast differs from the original order intent")
            rec = self.markout_monitor.record_fill(
                market_ticker=str(row["market_ticker"]),
                segment=str(row["segment"]),
                side=str(row["side"]),
                fill_price=float(row["fill_price"]),
                contracts=float(row["contracts"]),
                model_prob=forecast,
                fill_ts=str(row["fill_ts"]),
                station_icao=str(row.get("station_icao") or ""),
                fill_id=str(row["fill_id"]),
                fee_dollars=row.get("fee_dollars"),
            )
            rec.markout_1m = row.get("markout_1m")
            rec.markout_5m = row.get("markout_5m")
            rec.markout_5m_started_at = row.get("markout_5m_started_at")
            rec.markout_5m_observed_at = row.get("markout_5m_observed_at")
            rec.markout_30m = row.get("markout_30m")
            rec.settlement_pnl_pc = row.get("settlement_pnl_pc")

    def _init_ws_supervisor(self) -> None:
        assert self.demo_client is not None
        api_key = self.settings.api_key_id.get_secret_value() if self.settings.api_key_id else None

        def _cancel_immediate(order_id: str, market_ticker: str) -> dict[str, Any]:
            if self.demo_client is None:
                raise SafetyViolationError("Cancellation client unavailable")
            return self.demo_client.cancel_order(order_id=order_id, market_ticker=market_ticker)

        self.ws_supervisor = LiveExecutionSupervisor(
            trading_base_url=self.settings.trading_base_url,
            safety_limits=self.settings.safety,
            api_key_id=api_key,
            private_key_path=self.settings.private_key_path,
            cancel_order_fn=_cancel_immediate,
        )

    @staticmethod
    def _markout_side(fill: dict[str, Any]) -> str | None:
        """Use exchange YES book direction, falling back to legacy outcome/action."""
        book = fill.get("book_side")
        if book is not None:
            return book if book in ("bid", "ask") else None
        side = str(fill.get("side") or "").lower()
        if side in ("ask", "bid"):
            return side
        action = str(fill.get("action") or "").lower()
        if side not in ("yes", "no") or action not in ("buy", "sell"):
            return None
        return "bid" if (side == "yes") == (action == "buy") else "ask"

    def _snapshot_too_old(self) -> bool:
        """Use the same clock bounds before reserving an intent and at dispatch."""
        if getattr(self, "_snapshot_expired", False):
            return True
        started = getattr(self, "_account_started", None)
        if started is None:
            return False  # Missing sessions are rejected separately at dispatch.
        mono, wall = started
        if 0 <= time.monotonic() - mono < 60 and 0 <= time.time() - wall < 60:
            return False
        self._account_session = None
        self._snapshot_expired = True
        return True

    def _check_opening_dispatch(self, ticker: str) -> None:
        self._check_opening_stream(ticker)
        if (not self._last_reconciliation_ok or self._account_session is None or self._account_started is None
                or self.demo_client is None or self._account_session is not self.demo_client.trading_session):
            raise SafetyViolationError("Reconcile account after exchange interruption before opening")
        if order_transitions.awaiting_account(self.storage.conn, self._trading_env):
            raise SafetyViolationError("Reconcile non-passive submissions before dispatch")
        if self._snapshot_too_old():
            raise SafetyViolationError("Account snapshot expired before order dispatch. Reconcile again.")
        if (pair := _mirror_check.get()) is not None:
            mirror_evidence.dispatch(self.storage.conn, pair, ticker, datetime.now(timezone.utc))

    def _check_opening_stream(self, ticker: str) -> None:
        if (getattr(self, "_stream_required", False)
                or getattr(getattr(self.settings, "strategy", None), "enable_ws_toxic_guard", False)):
            if self.ws_supervisor is None:
                raise SafetyViolationError("Configured WebSocket protection is unavailable")
            self.ws_supervisor.require_healthy(ticker)

    def _sync_markouts_and_persist(
        self,
        *,
        quote_batches: list[tuple[datetime, datetime, dict[str, float]]],
    ) -> None:
        """Update 1m/5m/30m & settlement markouts on live fills and persist to SQLite."""
        # Use receipt order, never a later decision clock for an earlier book.
        batches = list(quote_batches)
        if self.ws_supervisor is not None:
            for ticker, (observed, mid) in self.ws_supervisor.protection.quotes().items():
                batches.append((observed, observed, {ticker: mid}))
        for started, received, mids in sorted(batches, key=lambda batch: batch[1]):
            self.markout_monitor.update_markouts_from_live_mids(mids, now=received, started_at=started)

        # Ingest settled outcomes from demo_settlements
        settle_rows = self.storage.conn.execute(
            """
            SELECT market_ticker, market_result
            FROM demo_settlements
            WHERE trading_env = ? AND market_result IN ('yes', 'no')
            """,
            (self._trading_env,),
        ).fetchall()
        for r in settle_rows:
            self.markout_monitor.record_settlement(
                market_ticker=str(r["market_ticker"]),
                outcome_yes=(1 if str(r["market_result"]).lower() == "yes" else 0),
            )

        self.storage.sync_fill_markouts(self.markout_monitor.records, trading_env=self._trading_env)

    def _reconcile_market_ladder(
        self,
        *,
        proposal: TradeProposal,
        desired_rungs: list[Any],
        existing_resting: list[dict[str, Any]],
        cycle_bucket: str,
        now_iso: str,
        total_exposure: float,
        market_exposure: float,
        hourly_orders_used: int,
        realized_loss_today: float,
        intraday_drawdown_today: float,
        data_stale_reason: str | None,
        balance: float,
    ) -> dict[str, Any]:
        """Queue-priority-preserving live ladder reconciliation using amend + batch cancel + idempotent submit.

        Keeps existing resting orders that match desired rungs within 0.5c (preserving FIFO queue priority!),
        attempts in-place `amend_order` for small shifts, batch-cancels stale leftovers, and submits missing rungs.
        """
        assert self.demo_client is not None
        to_cancel, to_amend, to_submit = plan_queue_preserving_ladder_actions(
            desired_rungs=desired_rungs,
            resting_orders=existing_resting,
        )
        canceled = 0
        amended = 0
        submitted = 0
        filled = 0
        exposure_delta = 0.0
        cash_delta = 0.0

        # 1. Batch-cancel stale/mismatched rungs first (with per-order fallback)
        if to_cancel:
            cancel_ids = [str(o.get("order_id") or "") for o in to_cancel if o.get("order_id")]
            batch_ok: set[str] = set()
            if len(cancel_ids) > 1 and hasattr(self.demo_client, "cancel_orders_batch"):
                try:
                    batch_ok = order_receipts.cancel_batch(self.demo_client, to_cancel)
                except order_receipts.UncertainOrder:
                    raise
                except Exception as exc:
                    logger.debug("Batch cancel unavailable, falling back to single cancels: %s", exc)
            for o in to_cancel:
                oid = str(o.get("order_id") or "")
                tk = str(o.get("ticker") or o.get("market_ticker") or proposal.market_ticker)
                if not oid:
                    continue
                ok = oid in batch_ok
                if not ok:
                    try:
                        order_receipts.cancel_observed(self.demo_client, o)
                        ok = True
                    except Exception as exc:
                        raise order_receipts.UncertainOrder(f"Unverified ladder cancel {oid}") from exc
                if ok:
                    canceled += 1
                    if self.ws_supervisor is not None:
                        self.ws_supervisor.unregister_resting_order(oid)
                    self.storage.upsert_demo_order(
                        {
                            "order_id": oid,
                            "client_order_id": o.get("client_order_id"),
                            "market_ticker": tk,
                            "side": str(o.get("book_side") or o.get("side") or proposal.side or "bid"),
                            "price": parse_float(o.get("yes_price_dollars") or o.get("price")) or 0.0,
                            "count": parse_float(o.get("initial_count_fp") or o.get("count")) or 0.0,
                            "fill_count": parse_float(o.get("fill_count_fp") or o.get("fill_count")) or 0.0,
                            "remaining_count": 0.0,
                            "status": "canceled",
                            "canceled_reason": "Ladder queue-preserving reconciliation",
                        },
                        trading_env=self._trading_env,
                    )

        # Never convert an ambiguous amendment into a second exposure.
        if (self.storage.get_pending_order_intents(trading_env=self._trading_env)
                or order_transitions.awaiting_account(self.storage.conn, self._trading_env)):
            raise order_receipts.UncertainOrder("Reconcile pending intents before quoting")
        for am in to_amend:
            rung = am.rung
            original = next(o for o in existing_resting if o["order_id"] == am.order_id)
            extra = max(0.0, rung.max_loss_dollars - resting_principal(original))
            if balance - cash_delta - extra < self.settings.safety.min_cash_reserve_dollars:
                continue
            am_ctx = OrderSafetyContext(
                contracts=rung.contracts,
                order_max_loss_dollars=rung.max_loss_dollars,
                current_open_exposure_dollars=total_exposure + exposure_delta,
                orders_placed_last_hour=hourly_orders_used + submitted + amended,
                realized_daily_loss_dollars=realized_loss_today,
                current_market_exposure_dollars=market_exposure + exposure_delta,
                is_reduce_only=False,
                data_stale_reason=data_stale_reason,
                intraday_drawdown_dollars=intraday_drawdown_today,
                reconciliation_failed_reason=self._last_reconciliation_error,
            )
            try:
                self.safety_guard.check_order_allowed(am_ctx)
                self._check_opening_stream(rung.market_ticker)
                ack = self.demo_client.amend_order(
                    order_id=am.order_id,
                    ticker=rung.market_ticker,
                    side=rung.side,
                    contracts=rung.contracts,
                    yes_price=rung.limit_price,
                    client_order_id=am.client_order_id,
                    safety_ctx=am_ctx,
                )
                order_receipts.amended(ack, ticker=rung.market_ticker, order_id=am.order_id,
                                       contracts=rung.contracts, client_id=am.client_order_id)
                from kalshi_weather.order_changes import record
                record(self.storage.conn, self._trading_env, original, rung, ack)
                exposure_delta += extra
                cash_delta += extra
                amended += 1
                if self.ws_supervisor is not None:
                    self.ws_supervisor.register_resting_order(
                        RestingOrderWatch(
                            order_id=am.order_id,
                            remaining_contracts=rung.contracts,
                            market_ticker=rung.market_ticker,
                            side=rung.side,
                            limit_price=rung.limit_price,
                            fair_prob_yes=proposal.model_prob,
                            station_icao=proposal.station_icao,
                        )
                    )
            except Exception as exc:
                raise order_receipts.UncertainOrder("Stop ladder until amendment reconciles") from exc

        for rung in to_submit:
            if (balance - cash_delta) - rung.max_loss_dollars < self.settings.safety.min_cash_reserve_dollars:
                continue
            rung_ctx = OrderSafetyContext(
                contracts=rung.contracts,
                order_max_loss_dollars=rung.max_loss_dollars,
                current_open_exposure_dollars=total_exposure + exposure_delta,
                orders_placed_last_hour=hourly_orders_used + submitted + amended,
                realized_daily_loss_dollars=realized_loss_today,
                current_market_exposure_dollars=market_exposure + exposure_delta,
                is_reduce_only=False,
                data_stale_reason=data_stale_reason,
                intraday_drawdown_dollars=intraday_drawdown_today,
                reconciliation_failed_reason=self._last_reconciliation_error,
            )
            try:
                r_resp = self._submit_order_idempotent(
                    ticker=rung.market_ticker,
                    series_ticker=rung.series_ticker,
                    side=rung.side,
                    contracts=rung.contracts,
                    yes_price=rung.limit_price,
                    post_only=True,
                    safety_ctx=rung_ctx,
                    cycle_bucket=cycle_bucket,
                    reduce_only=False,
                    level_index=rung.level_index,
                    model_prob=proposal.model_prob,
                )
                r_oid = str(r_resp.get("order_id") or "")
                r_fill = parse_float(r_resp.get("fill_count_fp") or r_resp.get("fill_count")) or 0.0
                r_rem = parse_float(r_resp.get("remaining_count_fp") or r_resp.get("remaining_count")) or 0.0
                submitted += 1
                if r_fill > 0:
                    filled += 1
                r_eff = r_fill + r_rem
                if r_eff > 0:
                    r_cpc = rung.limit_price if rung.side == "bid" else (1.0 - rung.limit_price)
                    r_exp = round(r_eff * r_cpc, 4)
                    exposure_delta += r_exp
                    cash_delta += r_exp
                if r_rem > 0 and r_oid and self.ws_supervisor is not None:
                    self.ws_supervisor.register_resting_order(
                        RestingOrderWatch(
                            order_id=r_oid,
                            remaining_contracts=order_receipts.quantity(r_resp, "remaining_count"),
                            market_ticker=rung.market_ticker,
                            side=rung.side,
                            limit_price=rung.limit_price,
                            fair_prob_yes=proposal.model_prob,
                            station_icao=proposal.station_icao,
                        )
                    )
            except SafetyViolationError as exc:
                logger.debug("Ladder rung L%d blocked by SafetyGuard on %s: %s", rung.level_index, rung.market_ticker, exc)
                break
            except Exception as exc:
                raise order_receipts.UncertainOrder("Stop ladder until create reconciles") from exc

        return {
            "canceled": canceled,
            "amended": amended,
            "submitted": submitted,
            "filled": filled,
            "exposure_delta": exposure_delta,
            "cash_delta": cash_delta,
        }

    def cancel_all_resting_orders(self, *, reason: str = "emergency") -> EmergencyCancelResult:
        """Fail-safe cancel-all hook for all resting orders on Kalshi's book."""
        if self.dry_run or self.demo_client is None:
            return EmergencyCancelResult(reason=reason)
        # A stop can interrupt a cycle before the final drain. In both paths
        # defer terminal status to the full strategy's verified account scan.
        draining = getattr(self, "_full_strategy", False) and self._stop_requested
        res = cancel_all_resting_orders(
            self.demo_client,
            storage=None if draining else self.storage,
            trading_env=self._trading_env,
            reason=reason,
        )
        if res.attempted > 0 or res.failed > 0:
            logger.warning(
                "EMERGENCY CANCEL-ALL (%s): attempted=%d canceled=%d failed=%d",
                reason,
                res.attempted,
                res.canceled,
                res.failed,
            )
        return res

    def _check_intent_interrupt(self) -> None:
        if getattr(self, "_stop_requested", False):
            raise SafetyViolationError("Shutdown requested before order submission")
        if getattr(self, "_fill_wakeup", None) and self._fill_wakeup.pending:
            raise SafetyViolationError("Reconcile private fills before creating an order intent")

    def _submit_order_idempotent(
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
        time_in_force: str | None = None,
        expiration_time: int | None = None,
        model_prob: float | None = None,
        mirror_inputs: dict[str, Any] | None = None,
        entry_book: EntryBookCheck | None = None,
    ) -> dict[str, Any]:
        """Crash-safe order submission: persist deterministic `client_order_id` BEFORE calling Kalshi API.

        Prevents double-submission if the process crashes or a network timeout occurs mid-POST.
        """
        assert self.demo_client is not None
        self._check_intent_interrupt()
        coid = self.storage.make_deterministic_client_order_id(
            trading_env=self._trading_env,
            market_ticker=ticker,
            side=side,
            price=yes_price,
            contracts=contracts,
            cycle_bucket=cycle_bucket,
            reduce_only=reduce_only,
            level_index=level_index,
        )
        intent_key = f"{ticker}:{side}:{yes_price:.4f}:{contracts}:L{level_index}:{'R' if reduce_only else 'O'}:{cycle_bucket}"
        # Validate hard safety invariants BEFORE creating intent so blocked orders never pollute intent table
        assert_order_matches_context(safety_ctx, side=side, contracts=contracts, yes_price=yes_price,
                                     post_only=post_only, reduce_only=reduce_only, time_in_force=time_in_force)
        self.safety_guard.check_order_allowed(safety_ctx)
        if not reduce_only:
            self._check_opening_stream(ticker)
            if getattr(self, "_full_strategy", False) and self._snapshot_too_old():
                raise SafetyViolationError("Account snapshot expired before book recheck")
        if (post_only and getattr(self, "_full_strategy", False)
                and self.settings.strategy.enable_live_informed_alpha):
            # Recheck both entries and passive exits before reserving an intent.
            # Never chase a moved quote, weaken post-only, or extend an earlier deadline.
            deadline = time.monotonic() + 5
            if safety_ctx.quote_deadline_monotonic is not None:
                deadline = min(deadline, safety_ctx.quote_deadline_monotonic)
            verify_top = None
            if entry_book is not None and not reduce_only and not cycle_bucket.endswith("-passivetp"):
                verify_top = partial(entry_book.verify, side=side, series=series_ticker or "", contracts=contracts)
            try:
                crossed = self.demo_public.maker_would_cross(
                    ticker, side, yes_price, deadline=deadline, verify_top=verify_top,
                )
            except (httpx.HTTPError, ValueError, TimeoutError) as exc:
                raise SafetyViolationError(f"Maker book recheck failed ({type(exc).__name__})") from exc
            if crossed:
                raise MakerWouldCross("Live book moved through the proposed maker price")
            safety_ctx = replace(safety_ctx, quote_deadline_monotonic=deadline)
            self.safety_guard.check_order_allowed(safety_ctx)

        mirrored = getattr(self.settings, "mirror_public_makers", False)
        if mirrored and not reduce_only and not cycle_bucket.endswith("-passivetp") and mirror_inputs is None:
            raise SafetyViolationError("Missing mirrored entry evidence")
        if mirror_inputs is not None:
            public_makers.require_demo_profile(self.settings)
            if not mirrored or expiration_time != mirror_inputs["expires"]:
                raise SafetyViolationError("Invalid mirrored entry profile or expiry")
        if not reduce_only and getattr(self, "_full_strategy", False) and self._snapshot_too_old():
            raise SafetyViolationError("Account snapshot expired before intent creation")
        # The book GET can race a private fill, a stream gap or shutdown.
        # Keep the final dispatch guard for events after the reservation.
        self._check_intent_interrupt()
        intent, created = self.storage.create_order_intent(
            client_order_id=coid,
            trading_env=self._trading_env,
            market_ticker=ticker,
            series_ticker=series_ticker,
            side=side,
            price=yes_price,
            count=contracts,
            post_only=post_only,
            reduce_only=reduce_only,
            intent_key=intent_key,
            model_prob=model_prob,
            **({"mirror_inputs": mirror_inputs} if mirror_inputs is not None else {}),
        )
        if not created:
            raise RuntimeError(
                f"Duplicate order intent suppressed for {ticker} (client_order_id={coid}, state={intent.get('state')})"
            )

        pair = (coid, mirror_evidence.digest(mirror_inputs)) if mirror_inputs is not None else None
        token = _mirror_check.set(pair)
        try:
            if not reduce_only:
                self._check_opening_stream(ticker)
            if pair is not None:
                mirror_evidence.dispatch(self.storage.conn, pair, ticker, datetime.now(timezone.utc))
            resp = self.demo_client.create_order(
                ticker=ticker,
                side=side,
                contracts=contracts,
                yes_price=yes_price,
                post_only=post_only,
                reduce_only=reduce_only,
                time_in_force=time_in_force,
                client_order_id=coid,
                safety_ctx=safety_ctx,
                **({"expiration_time": expiration_time} if expiration_time is not None else {}),
            )
            tif = time_in_force or ("good_till_canceled" if post_only else "immediate_or_cancel")
            acknowledged = order_receipts.record_create(
                self.storage, resp, trading_env=self._trading_env, ticker=ticker,
                series_ticker=series_ticker, client_id=coid, side=side, price=yes_price,
                contracts=contracts, post_only=post_only, immediate=tif == "immediate_or_cancel",
                now=utc_now_iso(),
            )
        except Exception as exc:
            # A malformed success response can raise ValueError after acceptance.
            # A conflict can indicate an existing order. Neither proves rejection.
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(exc, SafetyViolationError) or status_code in (400, 401, 403, 404, 422):
                self.storage.mark_order_intent_failed(coid, str(exc))
            else:
                self._account_session = self._account_started = None
                self._last_reconciliation_ok = False
                self._last_reconciliation_error = "Order submission outcome unknown"
            raise
        finally:
            _mirror_check.reset(token)

        # Never classify a readback error after acceptance as a rejected POST.
        if post_submit_check.should_reconcile_post_submit(
            post_only=post_only, reduce_only=reduce_only, submit_ack=acknowledged,
        ):
            self._reconcile_submission(acknowledged)
        return acknowledged

    def _reconcile_submission(self, acknowledged):
        # Even a successful readback cannot refresh the caller's pre-trade risk
        # snapshot. Require the next full cycle for new opening exposure.
        self._account_session = self._account_started = None
        self._last_reconciliation_ok = False
        self._last_reconciliation_error = "Unverified submission receipt"
        result = post_submit_check.reconcile_post_submit(
            self.storage, self.demo_client, trading_env=self._trading_env,
            submit_ack=acknowledged, safety_guard=self.safety_guard,
            bounds=post_submit_check.PostSubmitBounds(
                max_attempts=4, retry_delay_seconds=0.4, max_duration_seconds=10.0,
            ),
        )
        if result.exposure_blocked or not result.reconciled or not result.audit_matched:
            detail = result.error or (str(result.audit_errors) if result.audit_errors else "")
            self._last_reconciliation_error = (
                f"Post-submit reconciliation blocked: {result.status}"
                + (f" ({detail})" if detail else "")
            )
            logger.warning("%s", self._last_reconciliation_error)
            return
        self._register_receipt_fills(result.normalized_fills)
        self._last_reconciliation_ok = True
        self._last_reconciliation_error = None
        self._post_submit_fills = getattr(self, "_post_submit_fills", 0) + result.fills_new

    def _register_receipt_fills(self, norm_fills):
        forecasts = self.storage.fill_forecasts(trading_env=self._trading_env)
        for nf in norm_fills:
            tk_f = str(nf.get("market_ticker") or "")
            yp_f = nf.get("yes_price")
            cnt_f = float(nf.get("count") or 0.0)
            if not tk_f or yp_f is None or cnt_f <= 0.0:
                continue
            m_side = self._markout_side(nf["raw"])
            if not m_side or not nf.get("created_time"):
                continue
            st_f = tk_f.split("-", 1)[0]
            tkey_f = build_target_key(st_f, {"ticker": tk_f})
            mp_f = self.storage.get_station_mapping_by_target(tkey_f)
            icao_f = str(mp_f["icao_station"]) if mp_f else ""
            prior_rec = self.markout_monitor._by_fill.get(str(nf["fill_id"]))
            if prior_rec is not None:
                seg_f = prior_rec.segment
            else:
                seg_f = classify_strategy_segment(
                    series_ticker=st_f,
                    side=m_side,
                    limit_price=float(yp_f),
                    is_taker=bool(nf.get("is_taker")),
                )
            record = self.markout_monitor.record_fill(
                market_ticker=tk_f,
                segment=seg_f,
                side=m_side,
                fill_price=float(yp_f),
                contracts=cnt_f,
                model_prob=forecasts.get(nf["fill_id"]),
                fill_ts=str(nf.get("created_time") or utc_now_iso()),
                station_icao=icao_f,
                fill_id=str(nf["fill_id"]),
                fee_dollars=nf["fee_dollars"],
            )
            if prior_rec is None and self._fill_wakeup:
                self._pending_feedback.append(record)

    def _reconcile_pending_order_intents(
        self,
        *,
        resting_orders: list[dict[str, Any]],
        all_recent_orders: list[dict[str, Any]],
        norm_fills: list[dict[str, Any]],
    ) -> int:
        """Safely reconcile crash-interrupted PENDING order intents against live exchange state."""
        pending = self.storage.get_pending_order_intents(trading_env=self._trading_env)
        if not pending:
            return 0

        by_coid: dict[str, dict[str, Any]] = {}
        owners: dict[str, str] = {}
        for records in (all_recent_orders, resting_orders):
            seen = set()
            for o in records:
                c, oid = o.get("client_order_id"), o.get("order_id")
                if not isinstance(oid, str) or not oid.strip() or oid in seen:
                    return 0
                seen.add(oid)
                if owners.setdefault(oid, c) != c:
                    return 0
                # One identical row can legitimately appear in both responses.
                if c and (not isinstance(c, str) or by_coid.setdefault(c, o) != o):
                    return 0

        reconciled = 0
        for intent in pending:
            coid = str(intent["client_order_id"])
            matched = by_coid.get(coid)
            if matched is not None:
                oid = matched.get("order_id")
                if (not isinstance(oid, str) or not oid.strip()
                        or matched.get("ticker") != intent["market_ticker"]
                        or matched.get("book_side", matched.get("side")) != intent["side"]
                        or parse_float(matched.get("yes_price_dollars")) != float(intent["price"])
                        or parse_float(matched.get("initial_count_fp")) != float(intent["count"])):
                    continue
                if self.storage.conn.execute("""
                        SELECT 1 FROM demo_orders WHERE order_id=? AND client_order_id IS NOT ?
                        UNION ALL SELECT 1 FROM order_intents WHERE trading_env=?
                        AND order_id=? AND client_order_id IS NOT ? LIMIT 1
                        """, (oid, coid, self._trading_env, oid, coid)).fetchone():
                    continue
                status = matched.get("status")
                try:
                    filled = Decimal(str(matched.get("fill_count_fp", matched.get("fill_count"))))
                    remaining = Decimal(str(matched.get("remaining_count_fp", matched.get("remaining_count"))))
                    total = Decimal(str(intent["count"]))
                    if not (filled.is_finite() and remaining.is_finite()
                            and 0 <= filled <= total and 0 <= remaining <= total
                            and ((status == "resting" and remaining > 0 and filled + remaining == total)
                                 or (status == "executed" and filled == total and remaining == 0)
                                 or (status == "canceled" and remaining == 0))):
                        continue
                except InvalidOperation:
                    continue
                fill_cnt, rem_cnt = float(filled), float(remaining)
                if oid:
                    self.storage.upsert_demo_order(
                        {
                            "order_id": oid,
                            "client_order_id": coid,
                            "market_ticker": str(matched.get("ticker") or intent["market_ticker"]),
                            "series_ticker": intent.get("series_ticker"),
                            "side": str(matched.get("book_side") or intent["side"]),
                            "price": parse_float(matched.get("yes_price_dollars") or matched.get("price")) or float(intent["price"]),
                            "count": parse_float(matched.get("initial_count_fp") or matched.get("count")) or float(intent["count"]),
                            "fill_count": fill_cnt,
                            "remaining_count": rem_cnt,
                            "status": status,
                            "post_only": bool(intent.get("post_only", 1)),
                            "created_at": str(matched.get("created_time") or intent["created_at"]),
                        },
                        trading_env=self._trading_env,
                    )
                self.storage.mark_order_intent_reconciled(coid, oid or None, state="RECONCILED")
                reconciled += 1
                continue

            # Missing from order history does not prove rejection, regardless of age.
        return reconciled

    def close(self) -> None:
        if self.ws_supervisor is not None:
            self.ws_supervisor.stop()
        self.demo_public.close()
        self.prod_public.close()
        if self.demo_client is not None:
            self.demo_client.close()
        self.storage.close()

    def __enter__(self) -> DemoTrader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _validate_account_rows(self, positions, resting, fills, settlements):
        """Reject ambiguous pages before a database upsert can hide conflicts."""
        for rows, field in ((positions, "ticker"), (resting, "order_id"),
                            (fills, "fill_id"), (settlements, "ticker")):
            seen = set()
            for row in rows:
                key = row.get(field)
                if field == "fill_id" and not key:
                    key = row.get("trade_id")
                if not isinstance(key, str) or not key.strip() or key in seen:
                    raise ValueError(f"Duplicate or missing {field} in account history")
                seen.add(key)

        def amount(row, field, legacy=None, scale=1):
            value = (Decimal(str(row[field])) if field in row
                     else Decimal(str(row[legacy])) / scale)
            if not value.is_finite() or value < 0 or value > Decimal("1e15"):
                raise ValueError(f"Invalid account amount {field}")
            return value

        def fill_terms(row):
            count = amount(row, "count_fp", "count")
            yes = amount(row, "yes_price_dollars", "yes_price", 100)
            no = amount(row, "no_price_dollars", "no_price", 100)
            if (not count or yes + no != 1 or not isinstance(row.get("is_taker"), bool)
                    or not row.get("order_id") or not row.get("ticker")):
                raise ValueError("Invalid fill terms")
            return (row["order_id"], row["ticker"], row.get("book_side"), row["is_taker"],
                    count, yes, no, amount(row, "fee_cost", "fee_dollars"))

        def settlement_terms(row):
            return (row["market_result"], row["settled_time"],
                    amount(row, "yes_count_fp", "yes_count"), amount(row, "no_count_fp", "no_count"),
                    amount(row, "yes_total_cost_dollars"), amount(row, "no_total_cost_dollars"),
                    amount(row, "fee_cost"), amount(row, "revenue_dollars", "revenue", 100))

        # A correction needs review before it can change daily loss or exposure.
        for rows, terms, query in (
            (fills, fill_terms, "SELECT raw_json FROM demo_fills WHERE fill_id=? AND trading_env=?"),
            (settlements, settlement_terms,
             "SELECT raw_json FROM demo_settlements WHERE market_ticker=? AND trading_env=?"),
        ):
            for row in rows:
                key = (row.get("fill_id") or row.get("trade_id")) if rows is fills else row["ticker"]
                current = terms(row)
                previous = self.storage.conn.execute(query, (key, self._trading_env)).fetchone()
                if previous and terms(json.loads(previous[0])) != current:
                    raise ValueError("Changed fill or settlement history")

    def _read_account_snapshot(self):
        """Retry a transient read once from the beginning, before any ledger changes."""
        client = self.demo_client
        assert client is not None
        for attempt in range(2):
            # A failed status probe permits read-only reconciliation, never dispatch.
            session = (client.trading_session
                       if client.is_trading_active(require_fresh=True) is True else None)
            if (session is None and not attempt and getattr(self, "_full_strategy", False)
                    and getattr(client, "status_interrupted", False) is True
                    and client.recover_connection() is True):
                session = client.trading_session
            started = (time.monotonic(), time.time())
            try:
                return (session, started, client.get_balance(subaccount=0),
                        client.get_positions(count_filter="position"),
                        client.list_orders(status="resting"), client.get_fills(limit=100),
                        client.get_settlements(limit=100))
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                if (attempt or not getattr(self, "_full_strategy", False)
                        or getattr(self, "_stop_requested", False)
                        or time.monotonic() - started[0] >= 25 or time.time() - started[1] >= 25):
                    raise
                logger.warning("Account read interrupted (%s). Repeating full snapshot once.", type(exc).__name__)
                time.sleep(0.5)

    def _reconcile_account(self) -> tuple[float, float, list[dict[str, Any]], list[dict[str, Any]], int, int]:
        """Fetch live demo/production balance, positions, resting orders, fills, and settlements.

        Fail-closed health discipline:
        - Marks `self._last_reconciliation_ok = False` whenever ANY account read fails or
          returns partial/truncated pagination so new opening orders are strictly blocked.
        - Reconciles exact `fill_count`, weighted `avg_fill_price`, and `fee_dollars` from
          `demo_fills` onto `demo_orders` (fixing executed resting makers showing fill_count=0).
        - Reconciles any crash-interrupted `PENDING` intents from `order_intents`.
        """
        self._last_reconciliation_ok = True
        self._last_reconciliation_error = None
        self._account_session = None
        self._account_started = None
        if self.demo_client is None:
            # Dry-run paper bankroll matches configured max exposure * 4
            return (
                self.settings.safety.max_open_exposure_dollars * 4.0,
                0.0,
                [],
                [],
                0,
                0,
            )

        guard = getattr(self, "ws_supervisor", None)
        epoch = guard.protection.account_epoch() if guard else None
        wakeup = getattr(self, "_fill_wakeup", None)
        try:
            waiting = order_transitions.awaiting_account(self.storage.conn, self._trading_env)
            recovering = any(not i["post_only"] for i in
                             self.storage.get_pending_order_intents(trading_env=self._trading_env))
            # Separate GETs may straddle a known fill or settlement. One
            # shared retry, before writes, retains the stream and cash fences.
            can_refresh = bool(getattr(self, "_full_strategy", False) and wakeup)
            required_settlements = {}
            for attempt in range(2):
                # Fence the complete read we actually keep, before its balance GET.
                # Never acknowledge hints absent from verified history or let an
                # event during this attempt authorize trading on earlier cash.
                fill_token = wakeup.begin() if wakeup else None
                session, started, bal, positions, resting_orders, fills_raw, settlements_raw = self._read_account_snapshot()
                if not all(isinstance(rows, list) for rows in
                           (positions, resting_orders, fills_raw, settlements_raw)):
                    raise RuntimeError("Reconciliation returned non-list payload.")
                fills_raw = order_transitions.fill_history(
                    self.demo_client, self.storage.conn, self._trading_env, fills_raw)
                expiry_counts = {}
                # The isolated pilot returns its own validated, stricter history.
                all_recent_orders = self._validate_account_rows(positions, resting_orders, fills_raw, settlements_raw)
                if all_recent_orders is not None:
                    break
                if required_settlements:
                    current = {r["ticker"]: r for r in settlements_raw}
                    if any(current.get(tk) != receipt for tk, receipt in required_settlements.items()):
                        raise RuntimeError("Settlement changed or disappeared on account reread")
                try:
                    all_recent_orders = order_transitions.check_account(
                        self.demo_client, self.storage.conn, self._trading_env,
                        resting_orders, fills_raw, positions, settlements_raw,
                        snapshot_started=started[1] if can_refresh else None)
                    if self._trading_env == "production":
                        expiry_counts = order_transitions.verified_expiry_counts(all_recent_orders)
                    break
                except (order_transitions.FillSnapshotMismatch,
                        order_transitions.SettlementSnapshotMismatch) as exc:
                    if (attempt or not can_refresh or self._stop_requested
                            or not 0 <= time.monotonic() - started[0] < 25
                            or not 0 <= time.time() - started[1] < 25):
                        raise
                    if isinstance(exc, order_transitions.SettlementSnapshotMismatch):
                        required_settlements = exc.receipts
                    else:
                        membership = isinstance(exc, order_transitions.WorkingSetMismatch)
                        if not wakeup.covers(exc.order_ids, working_set=membership):
                            raise
                    logger.warning("Account changed during read (%s). "
                                   "Discarding snapshot and repeating all account reads once.", exc)
                    time.sleep(.5)
                    if self._stop_requested:
                        raise
            if waiting or recovering:
                after = self.demo_client.get_balance(subaccount=0)
                order_transitions.confirm_cash(self.storage.conn, self._trading_env, waiting,
                                               bal.balance_dollars, after.balance_dollars)
                bal = after
            from .cash_observations import observe
            observe(self.storage.conn, self._trading_env, all_recent_orders, settlements_raw)
        except Exception as exc:
            self._last_reconciliation_ok = False
            self._transport_failure = isinstance(
                exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))
            self._last_reconciliation_error = f"Account reconciliation failed: {exc}"
            logger.error("FAIL-CLOSED RECONCILIATION ERROR (opening orders paused): %s", exc)
            return (0.0, 0.0, [], [], 0, 0)

        # Normalize & store fills
        norm_fills: list[dict[str, Any]] = []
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
            cnt = parse_float(f.get("count_fp"))
            if cnt is None and f.get("count") is not None:
                cnt = float(f["count"])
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
        fills_new = self.storage.upsert_demo_fills(norm_fills, trading_env=self._trading_env)
        # Normalize & store settlements
        norm_settles: list[dict[str, Any]] = []
        for s in settlements_raw:
            tk = s.get("ticker")
            if not tk:
                continue
            y_cnt = parse_float(s.get("yes_count_fp") or s.get("yes_count")) or 0.0
            n_cnt = parse_float(s.get("no_count_fp") or s.get("no_count")) or 0.0
            y_cost = parse_float(s.get("yes_total_cost_dollars")) or 0.0
            n_cost = parse_float(s.get("no_total_cost_dollars")) or 0.0
            rev = parse_float(s.get("revenue_dollars"))
            if rev is None and s.get("revenue") is not None:
                rev = float(s["revenue"]) / 100.0
            rev = rev or 0.0
            fee_c = parse_float(s.get("fee_cost")) or 0.0
            # Kalshi nets paired YES+NO contracts before expiration and credits $1.00 * min(yes, no)
            # directly to cash, excluding that netted payout from settlement `revenue`.
            netted_payout = min(y_cnt, n_cnt)
            net_pnl = round(rev + netted_payout - y_cost - n_cost - fee_c, 4)
            norm_settles.append(
                {
                    "market_ticker": tk,
                    "event_ticker": s.get("event_ticker"),
                    "market_result": s.get("market_result"),
                    "yes_count": y_cnt,
                    "no_count": n_cnt,
                    "yes_total_cost_dollars": y_cost,
                    "no_total_cost_dollars": n_cost,
                    "revenue_dollars": rev,
                    "fee_cost_dollars": fee_c,
                    "net_pnl_dollars": net_pnl,
                    "settled_time": s.get("settled_time"),
                    "raw": s,
                }
            )
        settles_new = self.storage.upsert_demo_settlements(norm_settles, trading_env=self._trading_env)

        # Reconcile crash-interrupted PENDING order intents against live exchange orders
        if self.storage.get_pending_order_intents(trading_env=self._trading_env):
            self._reconcile_pending_order_intents(
                resting_orders=resting_orders,
                all_recent_orders=all_recent_orders,
                norm_fills=norm_fills,
            )
            if self.storage.get_pending_order_intents(trading_env=self._trading_env):
                self._last_reconciliation_ok = False
                self._last_reconciliation_error = "Unresolved order intent awaiting exchange evidence"

        # Reconcile exact fill_count, weighted avg_fill_price, and fee_dollars onto local demo_orders
        self.storage.reconcile_orders_from_fills(
            trading_env=self._trading_env,
            live_resting_orders=resting_orders,
            verified_expiry_counts=expiry_counts if self._last_reconciliation_ok else None,
        )

        # Crash recovery must link the order to its intent before attributing fills.
        self._register_receipt_fills(norm_fills)

        if guard and self._last_reconciliation_ok:
            guard.protection.reconcile(epoch, fills_raw)
        if self._last_reconciliation_ok:
            order_transitions.finish_scan(self.storage.conn, self._trading_env, waiting)
            if order_transitions.awaiting_account(self.storage.conn, self._trading_env):
                self._last_reconciliation_ok = False
                self._last_reconciliation_error = "New order arrived during account scan"
        if self._last_reconciliation_ok and wakeup:
            # A burst of partial fills can interrupt several market scans. Save
            # confirmed executions before acknowledging the stream, without
            # synthesizing observations or changing any measurement clocks.
            if self._pending_feedback:
                try:
                    self.storage.sync_fill_markouts(self._pending_feedback, trading_env=self._trading_env)
                except Exception:
                    self._last_reconciliation_ok = False
                    self._last_reconciliation_error = "Fill feedback persistence failed"
                    raise
                self._pending_feedback.clear()
            wakeup.confirm(fill_token, fills_raw)
            if wakeup.pending:
                session = None
        if self._last_reconciliation_ok and session is not None and session is self.demo_client.trading_session:
            self._account_started = started
            self._account_session = session
            self._snapshot_expired = False

        return (
            bal.balance_dollars,
            bal.portfolio_value_dollars,
            positions,
            resting_orders,
            fills_new,
            settles_new,
        )

    def _refresh_highres_conus_forecasts(
        self,
        *,
        min_interval_seconds: float = 1800.0,
        db_fresh_minutes: float = 45.0,
    ) -> int:
        """One best-effort batch per eligible cycle (throttled to 30m; skips HTTP when SQLite is <45m fresh)."""
        now_m = time.monotonic()
        if now_m < self._highres_retry_at:
            return 0
        last_hr = float(getattr(self, "_last_highres_refresh_monotonic", 0.0))
        if last_hr > 0.0 and (now_m - last_hr) < min_interval_seconds:
            return 0
        if db_fresh_minutes > 0.0:
            try:
                fresh_row = self.storage.conn.execute(
                    """
                    SELECT MAX(fetched_at) AS latest_fetch
                    FROM open_meteo_runs
                    WHERE model_id IN ('gfs_hrrr', 'ncep_nbm_conus')
                    """
                ).fetchone()
                latest_fetch = fresh_row["latest_fetch"] if fresh_row is not None else None
                if latest_fetch:
                    fetched_dt = datetime.fromisoformat(str(latest_fetch).replace("Z", "+00:00"))
                    if fetched_dt.tzinfo is None:
                        fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
                    age_sec = (datetime.now(timezone.utc) - fetched_dt.astimezone(timezone.utc)).total_seconds()
                    if -300.0 <= age_sec < db_fresh_minutes * 60.0:
                        # Keep the 30m HTTP throttle tied to actual fetch attempts.
                        # Stamping it on a freshness skip delayed the next stale
                        # refresh by up to 30m after a restart that landed just
                        # inside the 45m window (live 17:55Z HRRR/NBM at 18:39Z).
                        logger.debug(
                            "Skipping high-res CONUS HTTP refresh: SQLite NBM/HRRR runs are fresh (%.1fm < %.0fm).",
                            max(0.0, age_sec) / 60.0,
                            db_fresh_minutes,
                        )
                        return 0
            except Exception as exc:
                logger.debug("High-res SQLite freshness check skipped: %s", exc)
        rows = self.storage.conn.execute(
            """
            SELECT DISTINCT icao_station, latitude, longitude, timezone
            FROM station_mappings
            WHERE latitude IS NOT NULL AND longitude IS NOT NULL
              AND latitude BETWEEN 24.0 AND 50.0
              AND longitude BETWEEN -126.0 AND -66.0
            """
        ).fetchall()
        if not rows:
            return 0
        stations = [dict(r) for r in rows]
        stored = 0
        try:
            # The collector can retry in the background. A trader is holding
            # an account snapshot and must return promptly to risk checks.
            with (RateLimitedHttpClient(user_agent="kalshi-weather-demo/0.2",
                                        budget=getattr(self, "read_budget", None),
                                        timeout_seconds=3, max_retries=0) as http,
                  OpenMeteoEnsembleClient(http_client=http) as om):
                batch = self._weather_read(
                    om.fetch_highres_conus_batch,
                    stations=stations, forecast_days=3, include_hourly=True
                )
            if not any(batch.values()):
                raise ValueError("Empty forecast batch")
            for mid, items in batch.items():
                for st, summaries, init_iso, compact_hourly in items:
                    self.storage.insert_open_meteo_run(
                        station_icao=str(st["icao_station"]),
                        model_id=mid,
                        init_time_utc=init_iso,
                        # Keep the same run key and availability convention as
                        # the collector. Storage tracks actual receipt separately.
                        availability_time_utc=init_iso,
                        latitude=float(st["latitude"]),
                        longitude=float(st["longitude"]),
                        elevation_m=None,
                        member_count=1,
                        forecast_days=3,
                        hourly_payload=compact_hourly,
                        daily_summaries=summaries,
                    )
                    stored += len(summaries)
            self._highres_failures = 0
            self._highres_retry_at = 0.0
            self._last_highres_refresh_monotonic = time.monotonic()
            logger.info("Refreshed high-res CONUS forecasts (NBM 2.5km + HRRR 3km): %d station-days stored", stored)
        except Exception as exc:
            self._highres_failures = min(5, self._highres_failures + 1)
            delay = min(3600, 300 * 2**(self._highres_failures-1))
            response = getattr(exc, "response", None)
            if response is not None and (retry := response.headers.get("Retry-After")):
                try:
                    if retry.isascii() and retry.isdigit():
                        delay = max(delay, float(int(retry)))
                    else:
                        retry_at = parsedate_to_datetime(retry)
                        if retry_at.tzinfo:
                            delay = max(delay, retry_at.timestamp() - time.time())
                except (ValueError, TypeError, OverflowError, OSError):
                    pass
            self._highres_retry_at = time.monotonic() + delay
            logger.warning("High-res forecast unavailable (%s), deferring retries for %.0fs. "
                           "Existing data freshness checks still apply.", type(exc).__name__, delay)
        return stored

    def _refresh_live_asos_metars(self) -> int:
        """Fetch latest exact 0.1°C ASOS METARs (T-group + 6h extremes) for all mapped US stations (<1s)."""
        rows = self.storage.conn.execute(
            "SELECT DISTINCT icao_station FROM station_mappings WHERE icao_station IS NOT NULL AND latitude IS NOT NULL"
        ).fetchall()
        icaos = [str(r["icao_station"]) for r in rows if r["icao_station"]]
        if not icaos:
            return 0
        try:
            budget = getattr(self, "read_budget", None)
            options = {"budget": budget} if budget else {}
            obs = self._weather_read(fetch_live_asos_metars, icaos, hours=6, timeout_seconds=10.0, **options)
            if not obs:
                logger.warning(
                    "Live 0.1°C ASOS METAR refresh returned 0 observations across %d stations; retrying once.",
                    len(icaos),
                )
                time.sleep(0.35)
                obs = self._weather_read(fetch_live_asos_metars, icaos, hours=6, timeout_seconds=10.0, **options)
            stored = 0
            if obs:
                stored = self.storage.insert_nws_observations(obs)
                logger.info(
                    "Refreshed live 0.1°C ASOS METARs: %d obs fetched across %d stations (%d upserted)",
                    len(obs),
                    len({o["station_icao"] for o in obs}),
                    stored,
                )
            else:
                logger.warning(
                    "Live 0.1°C ASOS METAR refresh returned 0 observations across %d stations; falling back to cached obs.",
                    len(icaos),
                )
            from concurrent.futures import ThreadPoolExecutor

            def summaries(fetch, name):
                result = fetch(icaos, timeout_seconds=8.0, **options)
                if not result:
                    logger.warning("Live NWS %s refresh returned 0 bulletins; retrying once.", name)
                    time.sleep(0.35)
                    result = fetch(icaos, timeout_seconds=8.0, **options)
                return result or []

            # Keep both attempts parallel when the common archive is offline.
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_dsm = pool.submit(summaries, fetch_live_nws_dsm_reports, "DSM")
                fut_cli = pool.submit(summaries, fetch_live_nws_cli_reports, "CLI")
                dsm_rows = self._weather_read(fut_dsm.result)
                cli_rows = self._weather_read(fut_cli.result)
            if not dsm_rows:
                logger.warning(
                    "Live NWS DSM refresh returned 0 bulletins; keeping previously stored DSM rows."
                )
            if not cli_rows:
                logger.warning(
                    "Live NWS CLI refresh returned 0 bulletins; keeping previously stored CLI rows."
                )
            if dsm_rows or cli_rows:
                # Merge DSM and CLI bulletins by `(icao, target_date, hhmm)` before writing so
                # colliding keys do not ping-pong between DSM (`1223`) and CLI (`12:23 PM`) formats
                # every 3 minutes and bloat `nws_dsm_revisions`. Prefer official CLI on collision.
                merged_summary: dict[tuple[str, str, str], dict[str, Any]] = {}
                for row in dsm_rows:
                    key = (
                        str(row.get("station_icao") or "").upper(),
                        str(row.get("target_date_lst") or ""),
                        str(row.get("as_of_lst_hhmm") or "2400"),
                    )
                    if key[0] and key[1]:
                        merged_summary[key] = row
                for row in cli_rows:
                    key = (
                        str(row.get("station_icao") or "").upper(),
                        str(row.get("target_date_lst") or ""),
                        str(row.get("as_of_lst_hhmm") or "2400"),
                    )
                    if key[0] and key[1]:
                        merged_summary[key] = row
                summary_stored = self.storage.upsert_nws_dsm_reports(list(merged_summary.values()))
                logger.info(
                    "Refreshed official NWS DSM/CLI summaries: %d DSM + %d CLI bulletins merged to %d unique keys (%d upserted)",
                    len(dsm_rows),
                    len(cli_rows),
                    len(merged_summary),
                    summary_stored,
                )
            now_m = time.monotonic()
            last_5m = float(getattr(self, "_last_5min_obs_refresh_monotonic", 0.0))
            # 3-minute live cycles can start <180s after the previous 5-min pull.
            # A 90s floor still rate-limits NWS, but every cycle can refresh.
            if last_5m <= 0.0 or (now_m - last_5m) >= 90.0:
                failures_5m: dict[str, str] = {}
                try:
                    obs_5m = self._weather_read(
                        fetch_live_nws_5min_observations,
                        icaos,
                        limit=6,
                        # NWS routinely exceeds 4s around the top of the hour, when
                        # live pulls have dropped 13-19 of 40 stations to ReadTimeout.
                        timeout_seconds=10.0,
                        max_workers=10,
                        user_agent=self.settings.nws_user_agent,
                        failures_out=failures_5m,
                        **options,
                    )
                    if obs_5m:
                        stored_5m = self.storage.insert_nws_observations(obs_5m)
                        covered = len({o["station_icao"] for o in obs_5m})
                        logger.info(
                            "Refreshed live 5-min NWS ASOS obs: %d obs across %d/%d stations (%d upserted)",
                            len(obs_5m),
                            covered,
                            len(icaos),
                            stored_5m,
                        )
                    else:
                        logger.warning(
                            "Live 5-min NWS ASOS refresh returned 0 observations across %d stations (%d failures).",
                            len(icaos),
                            len(failures_5m),
                        )
                    succeeded_ratio = (len(icaos) - len(failures_5m)) / max(len(icaos), 1)
                    if obs_5m and succeeded_ratio >= 0.75:
                        self._last_5min_obs_refresh_monotonic = time.monotonic()
                    elif failures_5m:
                        logger.warning(
                            "Live 5-min NWS ASOS coverage below 75%% (%.0f%%); will retry on next cycle.",
                            succeeded_ratio * 100.0,
                        )
                except Exception as exc:
                    logger.warning("Live 5-min NWS ASOS refresh failed: %s", exc)
            # The optional products endpoint shares the station read budget.
            # A 429 or 503 there must not defer this cycle's observation pass.
            wakeup = getattr(self, "_fill_wakeup", None)
            if (not dsm_rows and not cli_rows and budget and not (wakeup and wakeup.pending)
                    and not getattr(self, "_stop_requested", False)):
                if not hasattr(self, "_bulletin_backup"):
                    self._bulletin_backup = BulletinBackup()
                missing = self._bulletin_backup.missing(self.storage.conn, budget, self.settings.nws_user_agent)
                if missing:
                    added = self.storage.upsert_nws_dsm_reports(missing)
                    logger.info("Direct NWS backup added %d missing daily bulletins", added)
            return stored
        except Exception as exc:
            logger.warning("Live ASOS METAR/DSM refresh failed (falling back to cached obs): %s", exc)
        return 0

    def _refresh_live_nws_forecasts(
        self,
        *,
        min_interval_seconds: float = 1200.0,
        db_fresh_minutes: float = 20.0,
    ) -> int:
        """Refresh NWS daily/hourly point forecasts when SQLite receipts are older than 20m.

        The collector only fetches these every 6 cycles (~90m). Live D0 pricing uses the
        latest issued hourly max/min, so a 50-minute-old receipt can miss a new issuance
        during afternoon heating. Freshness skips do not start the HTTP throttle.
        """
        now_m = time.monotonic()
        last = float(getattr(self, "_last_nws_forecast_refresh_monotonic", 0.0))
        if last > 0.0 and (now_m - last) < min_interval_seconds:
            return 0
        if db_fresh_minutes > 0.0:
            try:
                fresh_row = self.storage.conn.execute(
                    """
                    SELECT MAX(fetched_at) AS latest_fetch
                    FROM nws_forecasts
                    WHERE forecast_type = 'hourly'
                    """
                ).fetchone()
                latest_fetch = fresh_row["latest_fetch"] if fresh_row is not None else None
                if latest_fetch:
                    fetched_dt = datetime.fromisoformat(str(latest_fetch).replace("Z", "+00:00"))
                    if fetched_dt.tzinfo is None:
                        fetched_dt = fetched_dt.replace(tzinfo=timezone.utc)
                    age_sec = (datetime.now(timezone.utc) - fetched_dt.astimezone(timezone.utc)).total_seconds()
                    if -300.0 <= age_sec < db_fresh_minutes * 60.0:
                        logger.debug(
                            "Skipping live NWS forecast HTTP refresh: SQLite hourly rows are fresh (%.1fm < %.0fm).",
                            max(0.0, age_sec) / 60.0,
                            db_fresh_minutes,
                        )
                        return 0
            except Exception as exc:
                logger.debug("NWS forecast SQLite freshness check skipped: %s", exc)
        stations = [
            st for st in self.storage.get_unique_stations()
            if str(st.get("icao_station") or "").startswith("K")
        ]
        if not stations:
            return 0
        stored = 0
        try:
            with (
                RateLimitedHttpClient(
                    user_agent=self.settings.nws_user_agent,
                    default_headers={"Accept": "application/geo+json"},
                    min_interval_seconds=0.2,
                    budget=getattr(self, "read_budget", None),
                    timeout_seconds=8.0,
                    max_retries=0,
                ) as http,
                NWSClient(user_agent=self.settings.nws_user_agent, http_client=http) as nws,
            ):
                for st in stations:
                    icao = str(st["icao_station"])
                    daily_url = st.get("nws_forecast_url")
                    hourly_url = st.get("nws_forecast_hourly_url")
                    if (not daily_url or not hourly_url) and st.get("latitude") is not None:
                        try:
                            pt = self._weather_read(
                                nws.get_point_metadata, float(st["latitude"]), float(st["longitude"])
                            )
                            daily_url = daily_url or pt.get("forecast_url")
                            hourly_url = hourly_url or pt.get("forecast_hourly_url")
                        except Exception as exc:
                            logger.warning("Live NWS /points failed for %s: %s", icao, exc)
                            continue
                    for ftype, url in (("daily", daily_url), ("hourly", hourly_url)):
                        if not url:
                            continue
                        try:
                            fc = self._weather_read(nws.get_forecast_periods, str(url), forecast_type=ftype)
                            stored += self.storage.insert_nws_forecasts(
                                station_icao=icao,
                                grid_id=st.get("nws_grid_id"),
                                grid_x=st.get("nws_grid_x"),
                                grid_y=st.get("nws_grid_y"),
                                forecast_payload=fc,
                            )
                        except Exception as exc:
                            logger.warning("Live NWS %s forecast fetch failed for %s: %s", ftype, icao, exc)
            self._last_nws_forecast_refresh_monotonic = time.monotonic()
            logger.info("Refreshed live NWS daily/hourly forecasts: %d new period rows", stored)
        except Exception as exc:
            logger.warning("Live NWS forecast refresh failed (falling back to cached runs): %s", exc)
        return stored

    def _refresh_live_mos_bulletins(self, *, min_interval_seconds: float = 1800.0) -> int:
        """Refresh latest NOAA NBS, GFS MAV MOS, and hourly LAMP (LAV) bulletins (throttled to every 30m)."""
        now_m = time.monotonic()
        if self._last_mos_refresh_monotonic > 0.0 and (now_m - self._last_mos_refresh_monotonic) < min_interval_seconds:
            return 0
        rows = self.storage.conn.execute(
            "SELECT DISTINCT icao_station FROM station_mappings WHERE icao_station IS NOT NULL"
        ).fetchall()
        icaos = [str(r["icao_station"]) for r in rows if str(r["icao_station"] or "").startswith("K")]
        if not icaos:
            return 0
        try:
            mos_rows = self._weather_read(
                fetch_live_mos_bulletins,
                icaos, models=("NBS", "GFS", "LAV"), timeout_seconds=12.0,
                budget=getattr(self, "read_budget", None),
            )
            if mos_rows:
                stored = self.storage.upsert_mos_forecasts(mos_rows)
                self._last_mos_refresh_monotonic = now_m
                logger.info("Refreshed live NOAA MOS (NBS/GFS/LAV): %d rows upserted", stored)
                return stored
        except Exception as exc:
            logger.warning("Live NOAA MOS refresh failed (falling back to cached runs): %s", exc)
        return 0

    def _hydrate_mid_history(self, now: datetime) -> None:
        """Restore the rolling range, including prices seen between collector sweeps."""
        if getattr(self, "_mid_history_hydrated", False):
            return
        lookback_min = int(getattr(self.settings, "mid_lookback_minutes", 30) or 0)
        if lookback_min <= 0:
            return
        now = now.astimezone(timezone.utc)
        cutoff = now - timedelta(minutes=lookback_min)
        cutoff_iso = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        production = getattr(self, "_trading_env", None) == "production"
        try:
            # Decisions have no venue column. Use only non-dry scans in an
            # unambiguous production window, including markets we skipped.
            rows = self.storage.conn.execute(
                """
                SELECT snapshot_ts, market_ticker, yes_bid_dollars, yes_ask_dollars, 0 AS scan
                FROM market_snapshots
                WHERE snapshot_ts BETWEEN :start AND :end
                  AND yes_bid_dollars IS NOT NULL AND yes_ask_dollars IS NOT NULL
                UNION ALL
                SELECT decision_ts, market_ticker, yes_bid, yes_ask, 1
                FROM trade_decisions
                WHERE :production AND dry_run = 0
                  AND decision_ts >= :start AND decision_ts < :end
                  AND yes_bid IS NOT NULL AND yes_ask IS NOT NULL
                  AND EXISTS (SELECT 1 FROM demo_account_snapshots WHERE trading_env = 'production'
                              AND snapshot_ts BETWEEN :start AND :end)
                  AND NOT EXISTS (SELECT 1 FROM demo_account_snapshots WHERE trading_env = 'demo'
                                  AND snapshot_ts BETWEEN :start AND :end)
                ORDER BY snapshot_ts ASC
                """,
                {"start": cutoff_iso, "end": now_iso, "production": production},
            ).fetchall()
        except sqlite3.Error:
            if production:
                # Abort this scan before new entries. Retry hydration on the next scan.
                raise
            logger.debug("Midpoint history unavailable", exc_info=True)
            return
        hist = getattr(self, "_mid_history", None)
        if hist is None:
            hist = {}
            self._mid_history = hist
        for r in rows:
            b = parse_float(r["yes_bid_dollars"])
            a = parse_float(r["yes_ask_dollars"])
            if b is None or a is None or not (0.0 <= b <= a <= 1.0) or (b <= 0.0 and a >= 1.0):
                continue
            try:
                ts_dt = datetime.fromisoformat(str(r["snapshot_ts"]).replace("Z", "+00:00"))
                if ts_dt.tzinfo is None:
                    ts_dt = ts_dt.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            ts_dt = ts_dt.astimezone(timezone.utc)
            if not cutoff <= ts_dt <= now:
                continue
            tk = str(r["market_ticker"])
            mid = 0.5 * (b + a)
            hist.setdefault(tk, []).append((ts_dt, mid))
            if r["scan"]:
                self._prev_mids[tk] = mid
        self._mid_history_hydrated = True

    def _get_mid_window_bounds(self, ticker: str, now: datetime) -> tuple[float | None, float | None]:
        """Return `(min_mid, max_mid)` over the rolling lookback window strictly <= `now`."""
        lookback_min = int(getattr(self.settings, "mid_lookback_minutes", 30) or 0)
        if lookback_min <= 0:
            return None, None
        hist = getattr(self, "_mid_history", None)
        if not hist or ticker not in hist:
            return None, None
        cutoff = now - timedelta(minutes=lookback_min)
        recent = [(ts, m) for ts, m in hist[ticker] if cutoff <= ts <= now]
        hist[ticker] = recent
        if not recent:
            return None, None
        mids = [m for _, m in recent]
        return min(mids), max(mids)

    def _record_mid_sample(self, ticker: str, now: datetime, mid: float) -> None:
        lookback_min = int(getattr(self.settings, "mid_lookback_minutes", 30) or 0)
        if lookback_min <= 0:
            return
        hist = getattr(self, "_mid_history", None)
        if hist is None:
            hist = {}
            self._mid_history = hist
        cutoff = now - timedelta(minutes=lookback_min)
        samples = [(ts, m) for ts, m in hist.get(ticker, []) if cutoff <= ts <= now]
        samples.append((now, mid))
        hist[ticker] = samples

    def _get_latest_station_obs_age_minutes(self, station_icao: str, as_of: datetime) -> float | None:
        """Return age in minutes of the station's newest valid temperature observation <= `as_of`."""
        as_of_utc = as_of.astimezone(timezone.utc)
        as_of_iso = as_of_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            row = self.storage.conn.execute(
                """
                SELECT MAX(obs_time_utc) AS latest_ts
                FROM nws_observations
                WHERE station_icao = ? AND temp_f IS NOT NULL AND obs_time_utc <= ?
                """,
                (station_icao, as_of_iso),
            ).fetchone()
        except Exception:
            return None
        latest_ts = row["latest_ts"] if row is not None else None
        if not latest_ts:
            return None
        try:
            obs_dt = datetime.fromisoformat(str(latest_ts).replace("Z", "+00:00"))
            if obs_dt.tzinfo is None:
                obs_dt = obs_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
        return max(0.0, (as_of_utc - obs_dt.astimezone(timezone.utc)).total_seconds() / 60.0)

    def _station_obs_cadence_minutes(self, station_icao: str, as_of: datetime) -> float | None:
        """Median gap between the station's latest valid temperature observations."""
        as_of_iso = as_of.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            rows = self.storage.conn.execute(
                """
                SELECT obs_time_utc
                FROM nws_observations
                WHERE station_icao = ? AND temp_f IS NOT NULL AND obs_time_utc <= ?
                ORDER BY obs_time_utc DESC
                LIMIT 5
                """,
                (station_icao, as_of_iso),
            ).fetchall()
        except Exception:
            return None
        stamps: list[datetime] = []
        for row in rows:
            try:
                obs_dt = datetime.fromisoformat(str(row["obs_time_utc"]).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                continue
            if obs_dt.tzinfo is None:
                obs_dt = obs_dt.replace(tzinfo=timezone.utc)
            stamps.append(obs_dt.astimezone(timezone.utc))
        if len(stamps) < 3:
            return None
        gaps = [
            (stamps[i] - stamps[i + 1]).total_seconds() / 60.0
            for i in range(len(stamps) - 1)
            if stamps[i] > stamps[i + 1]
        ]
        if not gaps:
            return None
        return float(statistics.median(gaps))

    def _d0_obs_age_limit_for_station(
        self,
        station_icao: str,
        as_of: datetime,
        base_limit_minutes: float | None,
    ) -> float | None:
        """Keep the configured D0 freshness cap, but give hourly-only stations one METAR cycle."""
        if base_limit_minutes is None:
            return None
        cadence = self._station_obs_cadence_minutes(station_icao, as_of)
        if cadence is not None and cadence >= 40.0:
            # Hourly METARs plus receipt lag routinely exceed a 45-minute cap
            # for ~15 minutes before the next :51/:53 report.
            return max(float(base_limit_minutes), 75.0)
        # Limit five-minute observations to 30 minutes even if the general cap is longer.
        if cadence is not None and cadence <= 15.0:
            return min(float(base_limit_minutes), 30.0)
        return float(base_limit_minutes)

    def _d0_opening_obs_stale_reason(self, ticker: str, now: datetime) -> str | None:
        """Cancel a resting D0 temperature opener once the station observation is stale."""
        series = ticker.split("-", 1)[0]
        if not series.startswith(("KXHIGH", "KXLOWT")):
            return None
        if not (
            bool(getattr(self, "_enforce_d0_obs_freshness", True))
            and int(getattr(self.settings, "d0_max_obs_age_minutes", 0) or 0) > 0
        ):
            return None
        tkey = build_target_key(series, {"ticker": ticker})
        mapping = self.storage.get_station_mapping_by_target(tkey)
        if not mapping or not mapping.get("icao_station") or not mapping.get("timezone"):
            return None
        parts = ticker.split("-")
        raw_evt = "-".join(parts[:2]) if len(parts) >= 2 else ticker
        target_date = parse_event_target_date(raw_evt)
        if not target_date:
            return None
        hrs_lst = _local_standard_hours(now, target_date, str(mapping["timezone"]))
        if hrs_lst is None:
            return None
        if series.startswith("KXHIGH") and hrs_lst < 10.0:
            return None
        if series.startswith("KXLOWT") and hrs_lst < 4.0:
            return None
        station = str(mapping["icao_station"]).upper()
        age = self._get_latest_station_obs_age_minutes(station, now)
        limit = self._d0_obs_age_limit_for_station(
            station, now, float(self.settings.d0_max_obs_age_minutes)
        )
        if limit is None:
            return None
        if age is None or age > limit:
            age_desc = "missing" if age is None else f"{age:.1f}m"
            return (
                f"Stale D0 station observation for {station} "
                f"({age_desc} > {limit:.0f}m freshness limit)."
            )
        return None

    def _is_ticker_in_autoexit_cooldown(self, ticker: str, now: datetime) -> bool:
        """Return True if `ticker` had an AUTO-EXIT within `autoexit_cooldown_minutes` (restart-safe)."""
        cooldown_min = int(getattr(self.settings, "autoexit_cooldown_minutes", 30) or 0)
        if cooldown_min <= 0:
            return False
        now_utc = now.astimezone(timezone.utc)
        mem = getattr(self, "_autoexit_cooldown_until", None) or {}
        until = mem.get(ticker)
        if until is not None and now_utc < until:
            return True
        cutoff_iso = (now_utc - timedelta(minutes=cooldown_min)).strftime("%Y-%m-%dT%H:%M:%SZ")
        now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            row = self.storage.conn.execute(
                """
                SELECT created_at
                FROM order_intents
                WHERE trading_env = ?
                  AND market_ticker = ?
                  AND reduce_only = 1
                  AND intent_key LIKE '%-autoexit'
                  AND state != 'FAILED'
                  AND created_at >= ?
                  AND created_at <= ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (self._trading_env, ticker, cutoff_iso, now_iso),
            ).fetchone()
            return row is not None
        except Exception:
            return False

    def _position_opened_recently(self, ticker: str, now: datetime, *, min_age_minutes: float = 5.0) -> bool:
        """Keep the early-sale guard unless recent fills are proven closes."""
        cutoff = now.astimezone(timezone.utc) - timedelta(minutes=min_age_minutes)
        # Passive exits are post-only, so they cannot use the venue's IOC-only
        # reduce flag. Match the original exit intent and its actual maker fill.
        try:
            rows = self.storage.conn.execute(
                """
                SELECT f.created_time, i.reduce_only, i.intent_key, i.side, i.price, i.count,
                       (i.state IN ('SUBMITTED','RECONCILED')
                        AND i.post_only=1 AND o.post_only=1 AND f.is_taker=0
                        AND i.side=o.side AND i.price=o.price AND f.yes_price=o.price
                        AND ((i.side='ask' AND f.side='no' AND f.action='sell')
                          OR (i.side='bid' AND f.side='yes' AND f.action='buy'))
                        AND i.count=o.count AND f.count>0 AND f.count<=o.count
                        AND i.count=CAST(i.count AS INTEGER) AND i.price>0 AND i.price<1)
                FROM demo_fills f
                LEFT JOIN demo_orders o USING (trading_env, market_ticker, order_id)
                LEFT JOIN order_intents i USING (trading_env, market_ticker, order_id, client_order_id)
                WHERE f.trading_env=? AND f.market_ticker=?
                """,
                (self._trading_env, ticker),
            )
            for stamp, reduce_only, key, side, price, size, maker_match in rows:
                filled = datetime.fromisoformat(stamp)
                if filled.tzinfo is None or filled > now:
                    return True
                if filled < cutoff or reduce_only == 1:
                    continue
                if not maker_match or not key:
                    return True
                prefix = f"{ticker}:{side}:{price:.4f}:{int(size)}:L1:O:"
                if not key.startswith(prefix) or not key.endswith("-passivetp"):
                    return True
                cycle = key[len(prefix):].removesuffix("-passivetp")
                if len(cycle) != 13 or datetime.strptime(cycle, "%Y%m%dT%H%M").replace(tzinfo=timezone.utc) > filled:
                    return True
            return False
        except (sqlite3.Error, TypeError, ValueError, OverflowError):
            return True

    def _load_fresh_prod_reference(
        self,
        now: datetime,
        *,
        max_age_minutes: int = 35,
    ) -> dict[str, tuple[float, float]]:
        """Load latest read-only Stage 1 public Production quotes `(prod_bid, prod_ask)` within `max_age_minutes`."""
        cutoff_iso = (now - timedelta(minutes=max_age_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = self.storage.conn.execute(
            """
            SELECT ms.market_ticker, ms.yes_bid_dollars, ms.yes_ask_dollars
            FROM market_snapshots ms
            JOIN (
                SELECT market_ticker, MAX(rowid) AS mid
                FROM market_snapshots
                WHERE snapshot_ts >= ?
                GROUP BY market_ticker
            ) mx ON mx.mid = ms.rowid
            """,
            (cutoff_iso,),
        ).fetchall()
        ref: dict[str, tuple[float, float]] = {}
        for r in rows:
            pb = parse_float(r["yes_bid_dollars"])
            pa = parse_float(r["yes_ask_dollars"])
            if pb is None or pa is None:
                continue
            if 0.0 <= pb <= pa <= 1.0 and (pb > 0.0 or pa < 1.0):
                ref[str(r["market_ticker"])] = (pb, pa)
        return ref

    def _refresh_prod_reference_quotes(
        self,
        series_tickers: list[str],
        now_iso: str,
    ) -> dict[str, tuple[float, float]]:
        """On-demand read-only fetch of public Production top-of-book quotes when SQLite cache is stale/incomplete."""
        ref: dict[str, tuple[float, float]] = {}
        try:
            for st in series_tickers:
                mkts = self.prod_public.list_markets(series_ticker=st, status="open")
                for m in mkts:
                    tk = str(m.get("ticker") or "")
                    if not tk:
                        continue
                    pb = parse_float(m.get("yes_bid_dollars"))
                    pa = parse_float(m.get("yes_ask_dollars"))
                    if pb is None or pa is None:
                        continue
                    if 0.0 <= pb <= pa <= 1.0 and (pb > 0.0 or pa < 1.0):
                        ref[tk] = (pb, pa)
            if ref:
                logger.info(
                    "Refreshed %d live read-only public Production reference quotes inline (%s)",
                    len(ref),
                    now_iso,
                )
        except Exception as exc:
            logger.warning("Inline public Production reference refresh failed: %s", exc)
        return ref

    @staticmethod
    def _blend_bayesian_fair_prob(
        p_weather: float,
        prod_ref: tuple[float, float] | None,
        *,
        is_post_cutoff: bool,
    ) -> float:
        """Blend our independent weather model with fresh tight read-only Stage 1 public Production prior."""
        if prod_ref is None:
            return p_weather
        pb, pa = prod_ref
        spread = pa - pb
        if spread > 0.15:
            return p_weather
        prod_mid = 0.5 * (pb + pa)
        if is_post_cutoff or (spread <= 0.10 and (prod_mid >= 0.92 or prod_mid <= 0.08)):
            # Past intraday cutoff OR when tight Production is already at >=92%/<=8% certainty
            # (reflecting live 1-min ASOS/METAR observations already confirming the outcome),
            # anchor closely to tight reference mid so lagged global grids never buy 2c dead lottery tickets.
            p_post = 0.05 * p_weather + 0.95 * prod_mid
        elif spread <= 0.10:
            p_post = 0.25 * p_weather + 0.75 * prod_mid
        else:
            p_post = 0.40 * p_weather + 0.60 * prod_mid
        return min(max(p_post, 0.005), 0.995)

    @staticmethod
    def _is_past_intraday_cutoff(
        series_ticker: str,
        target_date_lst: str,
        tz_name: str,
        now: datetime,
    ) -> bool:
        try:
            day_start_utc, _ = lst_day_utc_bounds(date.fromisoformat(target_date_lst), tz_name)
        except Exception:
            return False
        if series_ticker.startswith("KXLOWT"):
            return now >= day_start_utc + timedelta(hours=6)
        if series_ticker.startswith("KXHIGH"):
            return now >= day_start_utc + timedelta(hours=10)
        if series_ticker == "KXRAIN":
            return now >= day_start_utc
        return False

    def _cancel_stale_orders(
        self,
        resting_orders: list[dict[str, Any]],
        market_close_by_ticker: dict[str, str | None],
        now: datetime,
        *,
        positions: list[dict[str, Any]] | None = None,
        hourly_orders_used: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Cancel resting orders that are stale or too close to market close.

        Execution discipline (preserves FIFO queue priority & hourly order budget):
        - Always cancels any order inside `min_minutes_to_close` (hard close-window safety).
        - Never cancels `$0`-collateral position-reducing closing orders solely for age
          (the passive closing ladder dynamically re-prices them if model fair value shifts).
        - In Real-World Mode (`use_prod_reference_oracle=False`), lets opening `$0`-fee makers
          rest at least 60 minutes, and skips age-only cancellation when hourly order budget is
          tight (`>= max_orders_per_hour - 8`) so we never cancel orders we cannot replace.
        """
        if self.demo_client is None or not resting_orders:
            return 0, resting_orders

        pos_qty_by_ticker: dict[str, float] = {}
        for p in positions or []:
            ptk = str(p.get("ticker") or "")
            if ptk:
                pos_qty_by_ticker[ptk] = (
                    parse_float(p.get("position_fp") or p.get("position")) or 0.0
                )

        canceled = 0
        still_resting: list[dict[str, Any]] = []
        cfg = self.settings.strategy
        opening_stale_mins = float(cfg.stale_order_minutes)
        if self.settings.mirror_public_makers:
            opening_stale_mins = min(opening_stale_mins, 15.0)
        elif not cfg.use_prod_reference_oracle:
            opening_stale_mins = max(opening_stale_mins, 60.0)
        budget_tight = hourly_orders_used >= max(
            self.settings.safety.max_orders_per_hour - 8, 1
        )

        for o in resting_orders:
            oid = str(o.get("order_id") or "")
            tk = str(o.get("ticker") or "")
            age_m = _order_age_minutes(o.get("created_time"), now)
            mins_left = minutes_until_close(market_close_by_ticker.get(tk), now=now)

            is_closing_order = self._resting_exit(o, pos_qty_by_ticker.get(tk, 0.0))

            cancel_reason: str | None = None
            if mins_left is not None and mins_left < cfg.min_minutes_to_close:
                cancel_reason = f"Inside close window ({mins_left:.1f}m < {cfg.min_minutes_to_close}m)."
            elif (not is_closing_order) and (not budget_tight) and age_m >= opening_stale_mins:
                cancel_reason = f"Stale opening order ({age_m:.1f}m >= {opening_stale_mins:.0f}m)."

            if cancel_reason and oid and tk:
                try:
                    order_receipts.cancel_observed(self.demo_client, o)
                    canceled += 1
                    self.storage.upsert_demo_order(
                        {
                            "order_id": oid,
                            "client_order_id": o.get("client_order_id"),
                            "market_ticker": tk,
                            "side": self._markout_side(o) or str(o.get("side") or "bid"),
                            "price": parse_float(o.get("yes_price_dollars") or o.get("price")) or 0.0,
                            "count": parse_float(o.get("initial_count_fp") or o.get("count")) or 0.0,
                            "fill_count": parse_float(o.get("fill_count_fp") or o.get("fill_count")) or 0.0,
                            "remaining_count": 0.0,
                            "status": "canceled",
                            "canceled_reason": cancel_reason,
                        },
                        trading_env=self._trading_env,
                    )
                    logger.info("Canceled demo order %s on %s: %s", oid, tk, cancel_reason)
                    continue
                except Exception as exc:
                    logger.warning("Failed to cancel order %s on %s: %s", oid, tk, exc)
            still_resting.append(o)

        return canceled, still_resting

    def _accept_temperature_event(self, series, event, day, mapping, markets) -> bool:
        """Require station-local time and keep Celsius contracts out of Fahrenheit pricing."""
        return bool(mapping.get("icao_station") and mapping.get("timezone") and markets
                    and not is_celsius_contract(series)
                    and not any(is_celsius_contract(m.get("ticker") or series, m) for m in markets))

    def _price_weather_events(self, weather: WeatherSnapshot, demo_markets_by_series, series_fee_map):
        """Price every event from the same weather and station mapping snapshot."""
        now = weather.cutoff
        pure_model_prob_by_ticker: dict[str, float] = {}
        phys_locked_by_ticker: dict[str, bool] = {}
        has_highres_by_ticker: dict[str, bool] = {}
        market_eval_records: list[dict[str, Any]] = []

        for st, mkts in demo_markets_by_series.items():
            fee_type, fee_mult = series_fee_map.get(st, ("quadratic", 1.0))
            by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for m in mkts:
                by_event[str(m.get("event_ticker") or "")].append(m)

            for evt, evt_mkts in by_event.items():
                target_date = parse_event_target_date(evt)
                if not target_date:
                    continue

                is_high = st.startswith("KXHIGH")
                is_low = st.startswith("KXLOWT")
                is_rain = st == "KXRAIN"

                if is_high or is_low:
                    mp = self.storage.get_station_mapping_by_target(st)
                    if not mp or not self._accept_temperature_event(st, evt, target_date, mp, evt_mkts):
                        continue
                    icao = str(mp["icao_station"])
                    tz_name = str(mp["timezone"])
                    metric = "high" if is_high else "low"
                    ens = weather.load_ensemble_members(
                        station_icao=icao,
                        target_date_lst=target_date,
                        as_of_dt=now,
                    )
                    members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
                    if not members:
                        continue
                    nws_temp, _ = weather.load_nws_point_forecast(
                        station_icao=icao,
                        target_date_lst=target_date,
                        metric=metric,
                        as_of_dt=now,
                        tz_name=tz_name,
                    )
                    (obs_max, obs_min, _, obs_exact, obs_covers_start,
                     dsm_max_conf, dsm_min_conf) = weather.load_intraday_observed_extremes_detailed(
                        station_icao=icao,
                        target_date_lst=target_date,
                        tz_name=tz_name,
                        as_of_dt=now,
                    )
                    obs_dsm_conf = dsm_max_conf if is_high else dsm_min_conf
                    rem_ext, hrs_to_end = weather.load_remaining_day_nowcast_extreme(
                        station_icao=icao,
                        target_date_lst=target_date,
                        metric=metric,
                        as_of_dt=now,
                        tz_name=tz_name,
                    )
                    obs_constraint = obs_max if is_high else obs_min
                    if self._explicit_calibration is None:
                        cal_by_metric = weather.load_empirical_calibrations(now, target_date_lst=target_date)
                    else:
                        cal_by_metric = dict.fromkeys(("high", "low"), self._explicit_calibration)
                    metric_cal = cal_by_metric[metric]
                    station_biases = weather.load_station_bias_adjustments(
                        cal_by_metric, now, target_date_lst=target_date,
                    )
                    hr_pts = ens.get("highres_max_f" if is_high else "highres_min_f") or {}
                    mos_g = weather.load_mos_guidance(
                        station_icao=icao,
                        target_date_lst=target_date,
                        metric=metric,
                        as_of_dt=now,
                        tz_name=tz_name,
                    )
                    model_st_biases = weather.load_rolling_model_station_biases(
                        now, target_date_lst=target_date,
                    ).get((icao, metric))
                    has_hr = bool(hr_pts) or (mos_g.nbs_temp_f is not None)
                    st_bias = station_biases.get((icao, metric), 0.0)
                    dist = build_temp_distribution(
                        station_icao=icao,
                        target_date_lst=target_date,
                        metric=metric,
                        raw_members_f=members,
                        calibration=metric_cal,
                        nws_point_f=nws_temp,
                        highres_points_f=hr_pts,
                        mos_guidance=mos_g,
                        model_station_biases=model_st_biases,
                        station_bias_f=st_bias,
                        observed_constraint_f=obs_constraint,
                        obs_is_exact_asos=obs_exact,
                        obs_is_dsm_confirmed=obs_dsm_conf,
                        remaining_extreme_f=rem_ext,
                        hours_to_day_end=hrs_to_end,
                    )
                    # Strict physical lock-in detection (prevents premature lock-in before evening fronts
                    # or when morning observations are missing for daily lows!)
                    is_phys_locked = is_temp_physically_locked(
                        metric=metric,
                        obs_constraint_f=obs_constraint,
                        obs_is_exact=obs_exact,
                        remaining_extreme_f=rem_ext,
                        remaining_sigma_f=dist.remaining_sigma_f,
                        hours_to_day_end=hrs_to_end,
                        obs_covers_day_start=obs_covers_start if is_low else True,
                    )
                    specs = [
                        BracketSpec(
                            ticker=str(m["ticker"]),
                            strike_type=str(m.get("strike_type") or ""),
                            floor_strike=parse_float(m.get("floor_strike")),
                            cap_strike=parse_float(m.get("cap_strike")),
                        )
                        for m in evt_mkts
                        if m.get("strike_type")
                    ]
                    probs = price_temperature_brackets(dist, specs)
                    is_post_cut = self._is_past_intraday_cutoff(st, target_date, tz_name, now)
                    for m in evt_mkts:
                        tk = str(m["ticker"])
                        if tk not in probs:
                            continue
                        p_w = probs[tk]
                        # A model tail probability alone cannot establish physical elimination.
                        pure_model_prob_by_ticker[tk] = p_w
                        phys_locked_by_ticker[tk] = is_phys_locked
                        has_highres_by_ticker[tk] = has_hr
                        market_eval_records.append(
                            {
                                "market": m,
                                "series_ticker": st,
                                "event_ticker": evt,
                                "station_icao": icao,
                                "target_date_lst": target_date,
                                "tz_name": tz_name,
                                "fee_type": fee_type,
                                "fee_mult": fee_mult,
                                "p_weather": p_w,
                                "is_post_cut": is_post_cut,
                                "is_phys_locked": is_phys_locked,
                                "is_dsm_confirmed": obs_dsm_conf,
                                "has_highres": has_hr,
                                "sample_count": metric_cal.sample_count,
                            }
                        )

                elif is_rain:
                    for m in evt_mkts:
                        tk = str(m["ticker"])
                        tkey = build_target_key(st, m)
                        mp = self.storage.get_station_mapping_by_target(tkey)
                        if not mp or not mp.get("icao_station") or not mp.get("timezone"):
                            continue
                        icao = str(mp["icao_station"])
                        tz_name = str(mp["timezone"])
                        ens = weather.load_ensemble_members(
                            station_icao=icao,
                            target_date_lst=target_date,
                            as_of_dt=now,
                        )
                        if not ens["precip_in"]:
                            continue
                        rain_g = weather.load_remaining_day_rain_guidance(
                            station_icao=icao,
                            target_date_lst=target_date,
                            as_of_dt=now,
                            tz_name=tz_name,
                        )
                        p_by_m = ens.get("precip_by_model") or {}
                        ifs_p = p_by_m.get("ecmwf_ifs025")
                        aifs_p = p_by_m.get("ecmwf_aifs025")
                        rain_has_hr = (
                            rain_g.nbs_rem_pop is not None
                            or rain_g.nws_rem_pop_pct is not None
                            or bool(ifs_p)
                        )
                        # Refuse rain physical-lock override when the traded book disagrees with 99.5% by >20c
                        # (e.g. noisy ASOS single-tip/snow/maintenance readings that the market doubts).
                        m_bid_r = parse_float(m.get("yes_bid_dollars"))
                        m_ask_r = parse_float(m.get("yes_ask_dollars"))
                        effective_already_rained = bool(rain_g.already_rained)
                        if (
                            effective_already_rained
                            and m_bid_r is not None
                            and m_ask_r is not None
                            and 0.0 <= m_bid_r <= m_ask_r <= 1.0
                            and not (m_bid_r <= 0.0 and m_ask_r >= 1.0)
                        ):
                            m_mid_r = 0.5 * (m_bid_r + m_ask_r)
                            if (0.995 - m_mid_r) > 0.20 + 1e-9:
                                effective_already_rained = False
                        p_rain = price_rain_probability(
                            member_precips_in=ens["precip_in"],
                            calibration=self.calibration,
                            nws_pop_pct=rain_g.nws_rem_pop_pct,
                            nbs_pop=rain_g.nbs_rem_pop,
                            gfs_pop=rain_g.gfs_rem_pop,
                            already_rained=effective_already_rained,
                            ecmwf_ifs_precips_in=ifs_p,
                            ecmwf_aifs_precips_in=aifs_p,
                            is_same_day=rain_g.is_same_day,
                            hours_to_day_end=rain_g.hours_to_day_end,
                            use_logit_blend=True,
                            active_rain_today=rain_g.active_rain_today,
                            active_rain_recent=rain_g.active_rain_recent,
                        )
                        is_post_cut = self._is_past_intraday_cutoff(st, target_date, tz_name, now)
                        pure_model_prob_by_ticker[tk] = p_rain
                        phys_locked_by_ticker[tk] = effective_already_rained
                        has_highres_by_ticker[tk] = rain_has_hr
                        market_eval_records.append(
                            {
                                "market": m,
                                "series_ticker": st,
                                "event_ticker": evt,
                                "station_icao": icao,
                                "target_date_lst": target_date,
                                "tz_name": tz_name,
                                "fee_type": fee_type,
                                "fee_mult": fee_mult,
                                "p_weather": p_rain,
                                "is_post_cut": is_post_cut,
                                "is_phys_locked": effective_already_rained,
                                # Never mark unconfirmed METAR rain as an official 1-minute NWS DSM.
                                "is_dsm_confirmed": False,
                                "has_highres": rain_has_hr,
                                "sample_count": self.calibration.sample_count,
                            }
                        )

        return pure_model_prob_by_ticker, phys_locked_by_ticker, has_highres_by_ticker, market_eval_records

    def run_cycle(self) -> DemoCycleSummary:
        """Include verified executions from the same cycle in the returned counts."""
        self._post_submit_fills = 0
        self._snapshot_expired = False
        self._transport_failure = False
        self._incomplete_markets = False
        self._exchange_unavailable = False
        summary = self._run_trading_cycle()
        summary.fills_reconciled += self._post_submit_fills
        return summary

    @staticmethod
    def _event_exposure_key(
        market_ticker: str,
        event_ticker: str | None = None,
        series_ticker: str | None = None,
    ) -> str:
        """Per-event exposure key: isolate KXRAIN cities by market_ticker instead of shared date event."""
        tk = str(market_ticker or "").strip()
        series = str(series_ticker or (tk.split("-")[0] if tk else "")).strip().upper()
        if series == "KXRAIN" or tk.upper().startswith("KXRAIN-"):
            return tk
        if event_ticker:
            return str(event_ticker).strip()
        parts = tk.split("-")
        return "-".join(parts[:2]) if len(parts) >= 2 else tk

    @staticmethod
    def _is_passive_tp_rw_within_book_band(
        qty: float,
        target_tp_yes: float,
        best_yes_bid: float | None,
        best_yes_ask: float | None,
        *,
        max_distance: float = 0.12,
    ) -> bool:
        """Require PASSIVE-TP-RW quotes to sit within `max_distance` of the current book touch."""
        if qty > 0:
            return best_yes_ask is None or target_tp_yes <= round(best_yes_ask + max_distance, 2) + 1e-9
        return best_yes_bid is None or target_tp_yes >= round(best_yes_bid - max_distance, 2) - 1e-9

    @staticmethod
    def _maker_size_reason(reason: str, *, proposed: int, after_feedback: int, final: int) -> str:
        """Keep proposal economics distinct from the final order quantity."""
        if final == proposed:
            return reason
        steps = []
        if after_feedback != proposed:
            steps.append(f"feedback reduced {proposed} to {after_feedback}")
        if final != after_feedback:
            steps.append(f"budget reduced {after_feedback} to {final}")
        return f"Final size {final} ({', '.join(steps)}). Original proposal was {reason}"

    @staticmethod
    def _resize_maker_for_budget(
        eff_contracts: int,
        cost_pc: float,
        avail_budget: float,
        *,
        enable_diversified_maker: bool,
    ) -> int:
        """Resize a cap-clipped opening maker order; drop 1-contract / <$1.50 scraps under diversified maker."""
        if avail_budget <= 0.0 or cost_pc <= 0.0:
            return 0
        resized_cts = min(int(eff_contracts), int(avail_budget / cost_pc))
        if enable_diversified_maker and (
            resized_cts < 2 or round(resized_cts * cost_pc, 4) < 1.50 - 1e-9
        ):
            return 0
        return max(0, resized_cts)

    @staticmethod
    def _compute_ladder_single_market_cap(
        *,
        hard_single_market_cap: float,
        max_dollars_per_trade: float,
        alpha_tier_budget: float | None = None,
    ) -> float:
        """Clamp L2/L3 passive ladder single-market cap to per-trade and alpha risk-tier limits."""
        cap = float(hard_single_market_cap)
        if max_dollars_per_trade > 0.0:
            cap = min(cap, float(max_dollars_per_trade))
        if alpha_tier_budget is not None and alpha_tier_budget > 0.0:
            cap = min(cap, float(alpha_tier_budget))
        return max(0.0, cap)

    @staticmethod
    def _is_closing_order_for_position(order_side: str, pos_qty: float) -> bool:
        """Return True only when a resting order reduces an open position (opposite side).

        Same-side resting orders on a partially filled position (e.g. remaining BID on a LONG YES
        position) are still opening/adding orders that consume collateral and require toxic/stale hygiene.
        """
        side = str(order_side or "").lower()
        return (pos_qty > 0 and side == "ask") or (pos_qty < 0 and side == "bid")

    @classmethod
    def _resting_exit(cls, order: dict[str, Any], pos_qty: float) -> bool:
        """Only exempt the order from opening checks when the full remainder offsets inventory."""
        side = cls._markout_side(order)
        remaining = parse_float(order.get("remaining_count_fp", order.get("remaining_count")))
        return (side is not None and cls._is_closing_order_for_position(side, pos_qty)
                and remaining is not None and 0 < remaining <= abs(pos_qty) + 1e-6)

    @staticmethod
    def _excess_exit_ids(closes: list[dict[str, Any]], qty: float) -> set[str]:
        """Earlier resting quotes claim inventory first. Do not exempt a net reversal."""
        room = abs(qty)
        excess = set()
        for order in sorted(closes, key=lambda o: (str(o.get("created_time") or ""), str(o["order_id"]))):
            rem = parse_float(order.get("remaining_count_fp", order.get("remaining_count")))
            if rem is None or not 0 < rem <= room + 1e-6:
                excess.add(order["order_id"])
            else:
                room -= rem
        return excess

    @staticmethod
    def _release_canceled_resting_exposure(
        order: dict[str, Any],
        *,
        active_resting: list[dict[str, Any]],
        resting_by_ticker: dict[str, list[dict[str, Any]]],
        resting_tickers: set[str],
        total_exposure: float,
        exposure_by_ticker: dict[str, float],
        exposure_by_region: dict[str, float],
        exposure_by_event: dict[str, float],
        exposure_by_city_day: dict[tuple[str, str], float],
        ticker_region: str,
        event_key: str,
        city_day_key: tuple[str, str] | None,
    ) -> float:
        """Drop a confirmed-canceled resting order from working sets and reserved exposure."""
        oid = str(order.get("order_id") or "")
        ticker = str(order.get("ticker") or order.get("market_ticker") or "")
        victim_exp = resting_principal(order)
        active_resting[:] = [
            row for row in active_resting if str(row.get("order_id") or "") != oid
        ]
        remaining_on_ticker = [
            row
            for row in (resting_by_ticker.get(ticker) or [])
            if str(row.get("order_id") or "") != oid
        ]
        if remaining_on_ticker:
            resting_by_ticker[ticker] = remaining_on_ticker
        else:
            resting_by_ticker.pop(ticker, None)
            resting_tickers.discard(ticker)
        exposure_by_ticker[ticker] = max(0.0, float(exposure_by_ticker.get(ticker, 0.0)) - victim_exp)
        exposure_by_region[ticker_region] = max(
            0.0, float(exposure_by_region.get(ticker_region, 0.0)) - victim_exp
        )
        exposure_by_event[event_key] = max(0.0, float(exposure_by_event.get(event_key, 0.0)) - victim_exp)
        if city_day_key is not None:
            exposure_by_city_day[city_day_key] = max(
                0.0, float(exposure_by_city_day.get(city_day_key, 0.0)) - victim_exp
            )
        return max(0.0, float(total_exposure) - victim_exp)

    @staticmethod
    def _opening_order_stale_or_toxic_reason(
        *,
        side: str,
        order_yes_price: float | None,
        fair_prob_yes: float | None,
        best_yes_bid: float | None,
        best_yes_ask: float | None,
        age_minutes: float,
        min_reprice_age_minutes: float = 6.0,
        max_behind_touch_dollars: float = 0.03,
    ) -> str | None:
        """Return cancel reason if a resting opening maker turned toxic (-EV) or drifted far behind touch."""
        if order_yes_price is None:
            return None
        s = side.lower()
        if fair_prob_yes is not None:
            if s == "ask" and (order_yes_price - fair_prob_yes) < 0.005:
                return (
                    f"Toxic opening ASK @ ${order_yes_price:.2f} vs fair=${fair_prob_yes:.3f} "
                    f"(edge={order_yes_price - fair_prob_yes:+.3f})"
                )
            if s == "bid" and (fair_prob_yes - order_yes_price) < 0.005:
                return (
                    f"Toxic opening BID @ ${order_yes_price:.2f} vs fair=${fair_prob_yes:.3f} "
                    f"(edge={fair_prob_yes - order_yes_price:+.3f})"
                )
        if age_minutes >= min_reprice_age_minutes:
            if (
                s == "ask"
                and best_yes_ask is not None
                and 0.0 < best_yes_ask < 1.0
                and (order_yes_price - best_yes_ask) >= max_behind_touch_dollars - 1e-9
            ):
                return (
                    f"Opening ASK @ ${order_yes_price:.2f} drifted "
                    f"{(order_yes_price - best_yes_ask) * 100:.0f}c behind touch ${best_yes_ask:.2f} "
                    f"(age={age_minutes:.1f}m)"
                )
            if (
                s == "bid"
                and best_yes_bid is not None
                and 0.0 < best_yes_bid < 1.0
                and (best_yes_bid - order_yes_price) >= max_behind_touch_dollars - 1e-9
            ):
                return (
                    f"Opening BID @ ${order_yes_price:.2f} drifted "
                    f"{(best_yes_bid - order_yes_price) * 100:.0f}c behind touch ${best_yes_bid:.2f} "
                    f"(age={age_minutes:.1f}m)"
                )
        return None

    @staticmethod
    def _should_take_profit_exit(
        *,
        net_exit_val: float,
        hold_val: float,
        avg_cost: float,
    ) -> bool:
        """Require meaningful realized profit (>=5c and >=70% of max upside) before paying taker fees to early-exit >=96c winners.

        Prevents DSM bonds entered at $0.94-$0.97 from immediately churning out at $0.96-$0.97
        for ~0c profit instead of holding cleanly to $1.00 settlement.
        """
        if net_exit_val < 0.96 or hold_val < 0.95:
            return False
        profit_vs_cost = net_exit_val - avg_cost
        max_upside = max(1.0 - avg_cost, 0.01)
        return profit_vs_cost >= 0.05 - 1e-9 and (profit_vs_cost / max_upside) >= 0.70 - 1e-9

    @staticmethod
    def _should_profitable_phys_salvage(
        *,
        use_prod_oracle: bool,
        has_live_exit: bool,
        profit_vs_cost: float,
        raw_salvage_edge: float,
        salvage_edge: float,
        phys_locked: bool,
        opened_recently: bool,
    ) -> bool:
        """Taker-salvage a profitable hold only when raw physics and the shrunk book agree.

        Favorite-buy entries can fill on a book-shrunk posterior while the raw density stays
        much lower. Dumping that inventory because raw_edge >= 12c, even after the shrunk
        hold has recovered above the exit, recreates the entry/exit mismatch this path was
        meant to avoid. Require salvage_edge >= 0 so the posterior also prefers exiting.
        """
        if use_prod_oracle or not has_live_exit:
            return False
        if profit_vs_cost < 0.02 - 1e-12 or raw_salvage_edge < 0.12 - 1e-12:
            return False
        if salvage_edge < 0.0 - 1e-12:
            return False
        if (not phys_locked) and opened_recently:
            return False
        return True

    @staticmethod
    def _compute_passive_salvage_yes_price(
        *,
        qty: float,
        eff_salvage_hold: float,
        best_yes_bid: float | None,
        best_yes_ask: float | None,
    ) -> float:
        """Price a PASSIVE-SALVAGE exit inside the spread without leaping >2c ahead of the current #1 touch."""
        salvage_exit_val = round(min(0.94, max(0.06, eff_salvage_hold + 0.05)), 2)
        if qty > 0:
            if best_yes_bid is not None and salvage_exit_val <= best_yes_bid:
                if best_yes_ask is not None and best_yes_ask >= round(best_yes_bid + 0.02, 2):
                    return round(min(0.94, best_yes_ask - 0.01), 2)
                return round(min(0.94, best_yes_bid + 0.01), 2)
            floor_from_ask = (
                round(best_yes_ask - 0.02, 2)
                if (best_yes_ask is not None and best_yes_ask < 1.0)
                else 0.06
            )
            px = round(min(0.94, max(salvage_exit_val, floor_from_ask)), 2)
            # If the model-plus-5c quote would sit at or behind the offer, improve 1c inside
            # a >=2c spread so urgent salvage is not stuck in the back of the queue.
            if best_yes_ask is not None and 0.0 < best_yes_ask < 1.0 and px >= best_yes_ask:
                if best_yes_bid is not None and best_yes_ask >= round(best_yes_bid + 0.02, 2):
                    px = round(best_yes_ask - 0.01, 2)
                else:
                    px = round(best_yes_ask, 2)
            if best_yes_bid is not None and px <= best_yes_bid:
                px = round(min(0.94, best_yes_bid + 0.01), 2)
            return px
        raw_tp_yes = round(1.0 - salvage_exit_val, 2)
        if best_yes_ask is not None and raw_tp_yes >= best_yes_ask:
            if best_yes_bid is not None and best_yes_bid <= round(best_yes_ask - 0.02, 2):
                return round(max(0.06, best_yes_bid + 0.01), 2)
            return round(max(0.06, best_yes_ask - 0.01), 2)
        cap_from_bid = (
            round(best_yes_bid + 0.02, 2)
            if (best_yes_bid is not None and best_yes_bid > 0.0)
            else 0.94
        )
        px = round(max(0.06, min(raw_tp_yes, cap_from_bid)), 2)
        # If the cover quote would sit at or behind the bid, improve 1c inside a >=2c spread.
        if best_yes_bid is not None and best_yes_bid > 0.0 and px <= best_yes_bid:
            if best_yes_ask is not None and best_yes_ask >= round(best_yes_bid + 0.02, 2):
                px = round(best_yes_bid + 0.01, 2)
            else:
                px = round(best_yes_bid, 2)
        if best_yes_ask is not None and px >= best_yes_ask:
            px = round(max(0.06, best_yes_ask - 0.01), 2)
        return px

    @staticmethod
    def _unconfirmed_salvage_preemption_should_abort() -> bool:
        """Keep evaluating after a fill-race cancel; do not free unconfirmed headroom.

        Live NY D1 `20 @ 0.64` filled `11.75` while salvage tried to preempt it at
        01:37Z. Aborting left `markets_evaluated=0` and delayed fill reconciliation.
        """
        return False

    @staticmethod
    def _unconfirmed_cancel_should_abort() -> bool:
        """Keep evaluating after a raced cancel; reserved principal stays until fill count is proven."""
        return False

    @staticmethod
    def _confirmed_ioc_exit_should_abort_before_reconcile() -> bool:
        """A filled auto-exit must refresh cash and inventory before any new quote."""
        return False

    def _open_exposure_maps(
        self,
        *,
        positions: list[dict[str, Any]],
        active_resting: list[dict[str, Any]],
        ticker_region,
        ticker_event_and_city_day,
    ) -> dict[str, Any]:
        """Rebuild reserved exposure from the latest positions and resting orders."""
        resting_tickers: set[str] = set()
        resting_by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pos_qty_by_ticker: dict[str, float] = {}
        exposure_by_ticker: dict[str, float] = defaultdict(float)
        exposure_by_region: dict[str, float] = defaultdict(float)
        exposure_by_event: dict[str, float] = defaultdict(float)
        exposure_by_city_day: dict[tuple[str, str], float] = defaultdict(float)
        total_exposure = 0.0

        for p in positions:
            tk = str(p.get("ticker") or "")
            if not tk:
                continue
            qty = parse_float(p.get("position_fp") or p.get("position")) or 0.0
            pos_qty_by_ticker[tk] = qty
            exp = order_transitions.position_risk(p)
            total_exposure += exp
            exposure_by_ticker[tk] += exp
            exposure_by_region[ticker_region(tk)] += exp
            evt_k, cd_k = ticker_event_and_city_day(tk)
            exposure_by_event[evt_k] += exp
            if cd_k is not None:
                exposure_by_city_day[cd_k] += exp

        for o in active_resting:
            tk = str(o.get("ticker") or o.get("market_ticker") or "")
            if not tk:
                raise SafetyViolationError("Resting order missing ticker")
            resting_by_ticker[tk].append(o)
            resting_tickers.add(tk)
            exp = resting_principal(o)
            total_exposure += exp
            exposure_by_ticker[tk] += exp
            exposure_by_region[ticker_region(tk)] += exp
            evt_k, cd_k = ticker_event_and_city_day(tk)
            exposure_by_event[evt_k] += exp
            if cd_k is not None:
                exposure_by_city_day[cd_k] += exp

        return {
            "resting_tickers": resting_tickers,
            "resting_by_ticker": resting_by_ticker,
            "pos_qty_by_ticker": pos_qty_by_ticker,
            "exposure_by_ticker": exposure_by_ticker,
            "exposure_by_region": exposure_by_region,
            "exposure_by_event": exposure_by_event,
            "exposure_by_city_day": exposure_by_city_day,
            "total_exposure": total_exposure,
        }

    @staticmethod
    def _passive_exit_slot_available(
        *,
        tp_mode: str,
        passive_submitted_this_cycle: int,
        cap: int = 3,
    ) -> bool:
        """Urgent salvage must not wait behind the per-cycle take-profit restoration cap."""
        if tp_mode == "PASSIVE-SALVAGE":
            return True
        return passive_submitted_this_cycle < cap

    @staticmethod
    def _passive_exit_worth_quoting(
        *,
        tp_mode: str,
        tp_qty: int,
        expected_exit_val: float,
        allow_dust: bool = False,
        overnight: bool = False,
    ) -> bool:
        """Only the overnight policy applies the original take-profit minimum."""
        if overnight and tp_mode != "PASSIVE-SALVAGE":
            return tp_qty >= 4 or tp_qty * expected_exit_val >= 3.00
        # Live SFO T60 filled 2 of 5 at 0.93 and left a 3-lot remainder (~$2.79).
        # The old qty>=4 / $3 floor would drop that remainder if the close had to be replaced.
        return tp_qty >= 1

    @staticmethod
    def _log_passive_capacity_skip(mode, ticker, constraint, room, cost, fit_qty, exit_value):
        if fit_qty < 1:
            logger.info(
                "Skipped %s close on %s: %s $%.2f cannot fit 1 contract at $%.2f",
                mode, ticker, constraint, room, cost,
            )
        else:
            logger.info(
                "Skipped %s close on %s: %s $%.2f fits %d at $%.2f, "
                "below overnight take-profit minimum (expected proceeds $%.2f)",
                mode, ticker, constraint, room, fit_qty, cost, fit_qty * exit_value,
            )

    @staticmethod
    def _passive_close_leaves_unquoted_inventory(
        *,
        covered_qty: float,
        position_qty: float,
    ) -> bool:
        """True when a resting close covers at least 1 fewer contract than the live position."""
        return (abs(float(position_qty)) - float(covered_qty)) >= 1.0 - 1e-9

    @classmethod
    def _largest_preemptible_order(cls, active_resting, pos_qty_by_ticker):
        """Use the same single opener for the room projection and actual preemption."""
        def eligible(order):
            ticker = str(order.get("ticker") or order.get("market_ticker") or "")
            return order.get("order_id") and not cls._resting_exit(
                order, pos_qty_by_ticker.get(ticker, 0.0)
            )

        return max(filter(eligible, active_resting), key=resting_principal, default=None)

    @staticmethod
    def _passive_contracts_that_fit(room: float, cost: float) -> int:
        """Use the same dollar tolerance as the exposure checks at exact cent boundaries."""
        if not math.isfinite(room) or not math.isfinite(cost) or room <= 0 or cost <= 0:
            return 0
        return math.floor((room + 1e-9) / max(cost, 0.01))

    @classmethod
    def _passive_exit_price_action(
        cls, *, mode, qty, price, target, bid, ask,
    ) -> Literal["keep", "cancel", "check_capacity"]:
        """Classify price drift only after forced inventory and validity checks."""
        if mode in ("PASSIVE-TP-RW", "PASSIVE-SALVAGE") and not cls._is_passive_tp_rw_within_book_band(
            qty, price, bid, ask, max_distance=0.15
        ):
            return "cancel"
        # Even a large target change is discretionary when the current close
        # is still in band. Check replacement capacity before surrendering it.
        if (mode == "PASSIVE-SALVAGE" and abs(price - target) > 1e-9
                and cls._salvage_quote_is_behind_touch(qty, price, bid, ask)):
            return "check_capacity"
        if qty > 0:
            drift = price < target - 0.06 or price > target + 0.08
        else:
            drift = price > target + 0.06 or price < target - 0.08
        if drift:
            return "cancel"
        return "keep"

    def _salvage_book_clear(self, ticker: str, side: str, target: float) -> bool:
        """Before an optional cancel, check the replacement can still rest.

        This short, paced GET never replaces the independent check before POST.
        It cannot authorize a write, change the price or release collateral.
        """
        if not getattr(self, "_full_strategy", False) or not self.settings.strategy.enable_live_informed_alpha:
            return True
        if not self._pricing_account_ready():
            return False
        deadline = time.monotonic() + 2.
        try:
            crossed = self.demo_public.maker_would_cross(ticker, side, target, deadline=deadline)
        except (httpx.HTTPError, ValueError, TimeoutError) as exc:
            logger.info("Deferring optional salvage cancel on %s after book read failed (%s)",
                        ticker, type(exc).__name__)
            return False
        if crossed is not False or time.monotonic() >= deadline:
            logger.info("Deferring optional salvage cancel on %s after book moved or timed out", ticker)
            return False
        return self._pricing_account_ready()

    def _salvage_reprice_fits(
        self, *, order, qty, target_yes, active_resting, pos_qty_by_ticker,
        total_room, market_exposure, region_exposure, balance, hourly_orders_used,
    ) -> bool:
        """Project one replacement contract. No reservation is released by this check."""
        if getattr(self, "_full_strategy", False) and self._snapshot_too_old():
            return False
        safety = self.settings.safety
        strategy = self.settings.strategy
        if abs(qty) < 1 or hourly_orders_used >= max(int(safety.max_orders_per_hour * 0.55), 5):
            return False
        released = resting_principal(order)
        cost = 1.0 - target_yes if qty > 0 else target_yes
        local_room = min(
            self._single_market_exit_room(
                current_market_exposure=max(0.0, market_exposure - released),
                max_single_market_exposure=safety.max_single_market_exposure_dollars,
            ),
            strategy.max_region_exposure_dollars - max(0.0, region_exposure - released),
            balance - safety.min_cash_reserve_dollars,
            strategy.max_dollars_per_trade,
        )
        if not self._passive_contracts_that_fit(local_room, cost):
            return False
        if self._passive_contracts_that_fit(total_room + released, cost):
            return True
        opener = self._largest_preemptible_order(
            (row for row in active_resting if row.get("order_id") != order.get("order_id")),
            pos_qty_by_ticker,
        )
        return opener is not None and self._passive_contracts_that_fit(
            total_room + released + resting_principal(opener), cost
        ) >= 1

    @staticmethod
    def _salvage_quote_is_behind_touch(
        qty: float,
        quote_yes: float,
        best_yes_bid: float | None,
        best_yes_ask: float | None,
        *,
        max_behind: float = 0.01,
    ) -> bool:
        """True when a resting salvage quote is more than `max_behind` worse than the live touch."""
        if qty > 0:
            return (
                best_yes_ask is not None
                and quote_yes > round(float(best_yes_ask) + max_behind, 2) + 1e-9
            ) or (
                best_yes_ask is not None
                and best_yes_bid is not None
                and float(best_yes_ask) >= round(float(best_yes_bid) + 0.02, 2)
                and quote_yes >= float(best_yes_ask) - 1e-9
            )
        return (
            best_yes_bid is not None
            and quote_yes < round(float(best_yes_bid) - max_behind, 2) - 1e-9
        ) or (
            best_yes_bid is not None
            and best_yes_ask is not None
            and float(best_yes_ask) >= round(float(best_yes_bid) + 0.02, 2)
            and quote_yes <= float(best_yes_bid) + 1e-9
        )

    @staticmethod
    def _live_position_qty_for_ticker(
        positions: list[dict[str, Any]] | None,
        ticker: str,
    ) -> float | None:
        """Read one ticker's signed quantity from a fresh positions payload."""
        if not isinstance(positions, list) or not ticker:
            return None
        for row in positions:
            if not isinstance(row, dict):
                return None
            if str(row.get("ticker") or "") != ticker:
                continue
            parsed = parse_float(row.get("position_fp") or row.get("position"))
            return None if parsed is None else float(parsed)
        return 0.0

    @staticmethod
    def _replacement_qty_after_confirmed_exit_cancel(
        *,
        prior_qty: float,
        refreshed_qty: float | None,
        exit_sent: bool,
    ) -> float | None:
        """Allow a same-cycle close replacement only when inventory did not shrink."""
        if exit_sent or refreshed_qty is None:
            return None
        if prior_qty > 0 and refreshed_qty <= 0:
            return None
        if prior_qty < 0 and refreshed_qty >= 0:
            return None
        if abs(float(refreshed_qty)) + 1e-6 < abs(float(prior_qty)):
            return None
        if abs(float(refreshed_qty)) < 1.0:
            return None
        return float(refreshed_qty)

    def _record_dropped_actionable_proposal(
        self,
        proposal: TradeProposal,
        *,
        decision_ts: str,
        reason: str,
    ) -> None:
        """Persist makers/takers that cleared evaluation but were dropped later in the cycle."""
        self.storage.insert_trade_decision(
            {
                "decision_ts": decision_ts,
                "market_ticker": proposal.market_ticker,
                "series_ticker": proposal.series_ticker,
                "event_ticker": proposal.event_ticker,
                "station_icao": proposal.station_icao,
                "region": proposal.region,
                "target_date_lst": proposal.target_date_lst,
                "model_prob": proposal.model_prob,
                "yes_bid": proposal.yes_bid,
                "yes_ask": proposal.yes_ask,
                "fair_edge": proposal.fair_edge,
                "fee_estimate": proposal.fee_estimate,
                "net_ev_per_contract": proposal.net_ev_per_contract,
                "action": "SKIP",
                "side": proposal.side,
                "is_maker": 1 if proposal.is_maker else 0,
                "limit_price": proposal.limit_price,
                "contracts": 0,
                "max_loss_dollars": 0.0,
                "reason": reason,
                "order_id": None,
                "dry_run": 1 if self.dry_run else 0,
                "inputs_json": None,
            }
        )

    def _maker_quote_limits(self, *, full_alpha, use_prod_oracle, total_exposure,
                            effective_max_exposure, ladder_levels):
        """Additional cycle and resting limits, independent of funded risk checks."""
        if use_prod_oracle:
            return (2 if total_exposure < .30 * effective_max_exposure else 0), 2
        if full_alpha:
            # Funded hourly, market, event, city-day, region, cash and total
            # limits still apply at execution, including existing commitments.
            return math.inf, math.inf
        if self.settings.enable_diversified_maker:
            return 6, max(12, 8 * int(ladder_levels))
        return 4, 10

    @staticmethod
    def _markout_extra_margin_blocks(
        *,
        use_live_informed_alpha: bool,
        net_ev_per_contract: float,
        extra_margin_dollars: float,
    ) -> bool:
        """Alpha setups already cleared the candidate hurdle; extra margin still sizes them down."""
        return (not use_live_informed_alpha) and (
            float(net_ev_per_contract) < float(extra_margin_dollars)
        )

    @staticmethod
    def _is_confirmed_post_only_cross(exc: BaseException) -> bool:
        """A price crossing caught locally or explicitly rejected by Kalshi."""
        if isinstance(exc, MakerWouldCross):
            return True
        resp_obj = getattr(exc, "response", None)
        status_code = getattr(resp_obj, "status_code", None)
        resp_body = str(getattr(resp_obj, "text", "") or "")
        return status_code == 400 and "post only cross" in f"{resp_body} {exc}".lower()

    @staticmethod
    def _real_world_exit_hold(*, hold_val: float, shrunk_hold: float, use_prod_oracle: bool) -> float:
        """Real-world exits follow the stronger of physical and book-shrunk hold values."""
        if use_prod_oracle:
            return float(hold_val)
        return max(float(hold_val), float(shrunk_hold))

    @staticmethod
    def _real_world_tp_exit_target(
        *, safe_hold_floor: float, avg_cost: float, overnight: bool = False,
    ) -> float | None:
        """Price a real-world take-profit, keeping the 0.96 cap when hold is already high.

        Live MKE rain short hold `$0.945` could not rest a 4c cover: the 0.96 cap sat
        below hold+5.5c, and locked TP still requires hold>=0.95. A 0.96 exit still
        beats cost by 8c, so quote it instead of leaving the winner unquoted.
        """
        hold = float(safe_hold_floor)
        cost = float(avg_cost)
        target = round(min(0.96, max(hold + 0.06, cost + 0.08)), 2)
        if overnight:
            return target if target >= hold + 0.055 else None
        if target + 1e-9 >= hold + 0.055 and target <= 0.96 + 1e-9:
            return target
        if target >= 0.96 - 1e-9 and target + 1e-9 >= cost + 0.08:
            return 0.96
        return None

    @staticmethod
    def _keep_resting_close_in_exit_dead_zone(
        *,
        tp_mode: str,
        qty: float,
        avg_cost: float,
        quote_yes: float | None,
        best_yes_bid: float | None,
        best_yes_ask: float | None,
    ) -> bool:
        """Keep a still-valid resting close when neither take-profit nor salvage recomputes."""
        if tp_mode or quote_yes is None:
            return False
        px = float(quote_yes)
        if qty > 0:
            if px <= float(avg_cost) + 1e-9:
                return False
            if best_yes_bid is not None and px <= float(best_yes_bid) + 1e-9:
                return False
        else:
            if (1.0 - px) <= float(avg_cost) + 1e-9:
                return False
            if best_yes_ask is not None and px >= float(best_yes_ask) - 1e-9:
                return False
        return DemoTrader._is_passive_tp_rw_within_book_band(
            qty, px, best_yes_bid, best_yes_ask, max_distance=0.15
        )

    @staticmethod
    def _dead_zone_close_yes_price(
        *,
        qty: float,
        avg_cost: float,
        best_yes_bid: float | None,
        best_yes_ask: float | None,
        overnight: bool = False,
    ) -> float | None:
        """Join the live touch with a still-profitable maker close in the TP/salvage dead zone."""
        if overnight or abs(float(qty)) < 1.0:
            return None
        if qty > 0:
            if best_yes_ask is None:
                return None
            px = round(float(best_yes_ask), 2)
            if px <= float(avg_cost) + 1e-9:
                return None
            if best_yes_bid is not None and px <= float(best_yes_bid) + 1e-9:
                return None
            # Allow the same upper price as a locked take-profit.
            if not (0.10 <= px <= 0.98):
                return None
            return px
        if best_yes_bid is None:
            return None
        px = round(float(best_yes_bid), 2)
        if (1.0 - px) <= float(avg_cost) + 1e-9:
            return None
        if best_yes_ask is not None and px >= float(best_yes_ask) - 1e-9:
            return None
        if not (0.04 <= px <= 0.90):
            return None
        return px

    @staticmethod
    def _tp_join_touch_if_behind(
        *,
        qty: float,
        avg_cost: float,
        target_tp_yes: float,
        best_yes_bid: float | None,
        best_yes_ask: float | None,
        max_behind: float = 0.03,
        overnight: bool = False,
    ) -> float | None:
        """Join the live touch when a take-profit quote sits behind or through the book."""
        join_px = DemoTrader._dead_zone_close_yes_price(
            overnight=overnight,
            qty=qty,
            avg_cost=avg_cost,
            best_yes_bid=best_yes_bid,
            best_yes_ask=best_yes_ask,
        )
        if join_px is None:
            return None
        if qty > 0:
            if best_yes_ask is None:
                return None
            crosses = best_yes_bid is not None and float(target_tp_yes) <= float(best_yes_bid) + 1e-9
            behind = float(target_tp_yes) + 1e-9 >= round(float(best_yes_ask) + max_behind, 2)
            if not (crosses or behind):
                return None
            return join_px
        if best_yes_bid is None:
            return None
        crosses = best_yes_ask is not None and float(target_tp_yes) + 1e-9 >= float(best_yes_ask)
        behind = float(target_tp_yes) - 1e-9 <= round(float(best_yes_bid) - max_behind, 2)
        if not (crosses or behind):
            return None
        return join_px

    @staticmethod
    def _parse_order_expiry_epoch(value: Any) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            ts = float(value)
            return ts / 1000.0 if ts > 1e12 else ts
        text = str(value).strip()
        if not text:
            return None
        try:
            if text.isdigit():
                ts = float(text)
                return ts / 1000.0 if ts > 1e12 else ts
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None

    @staticmethod
    def _closing_order_needs_deadman_refresh(
        order: dict[str, Any],
        now: datetime,
        *,
        refresh_within_seconds: float = 600.0,
        fallback_age_minutes: float = 230.0,
    ) -> bool:
        """Replace a live close before the 4h exchange dead-man silently drops it."""
        expiry_ts = DemoTrader._parse_order_expiry_epoch(
            order.get("expiration_time") or order.get("expiration_ts")
        )
        now_ts = now.timestamp()
        if expiry_ts is not None:
            return expiry_ts <= now_ts + float(refresh_within_seconds)
        return _order_age_minutes(order.get("created_time"), now) >= float(fallback_age_minutes)

    @staticmethod
    def _single_market_exit_room(
        *,
        current_market_exposure: float,
        max_single_market_exposure: float,
    ) -> float:
        cap = float(max_single_market_exposure)
        if cap <= 0.0:
            return float("inf")
        return max(0.0, cap - float(current_market_exposure))

    @staticmethod
    def _salvage_preemption_can_free_room(
        *,
        tp_mode: str,
        tp_risk: float,
        tp_rem_total: float,
        tp_rem_mkt: float,
        tp_cost_pc: float,
        tp_rem_reg: float,
        tp_rem_cash: float,
    ) -> bool:
        """Preempt another opener only when total headroom, not the $25 market cap, blocks a close."""
        # An unfilled opener can release total headroom for a profitable close.
        if tp_mode not in ("PASSIVE-SALVAGE", "PASSIVE-TP-RW", "PASSIVE-TP", "PASSIVE-TP-LOCKED"):
            return False
        if float(tp_risk) <= float(tp_rem_total) + 1e-9:
            return False
        if float(tp_rem_mkt) + 1e-9 < float(tp_cost_pc):
            return False
        if min(float(tp_rem_reg), float(tp_rem_cash)) + 1e-9 < float(tp_cost_pc):
            return False
        return True

    def _screen_alpha_entry(self, proposal: TradeProposal) -> TradeProposal:
        """Live-mode hook before ranking and recycling working quotes."""
        return proposal

    def _observe_market_close(self, ticker: str, close: str | None) -> None:
        """Live-mode hook for the current complete market response."""

    @staticmethod
    def _can_expand_close(*, qty, covered, unit_cost, max_contracts, room):
        """Only sacrifice queue priority for a size refresh if a larger clip can fit."""
        needed = int(covered) + 1
        return (0 < unit_cost < 1 and needed <= min(int(abs(qty)), max_contracts)
                and needed * unit_cost <= room + 1e-9)

    def _weather_read(self, fetch, /, *args, **kwargs):
        """Only network calls belong here. Keep storage on the trading thread."""
        return fetch(*args, **kwargs)

    def _refresh_cycle_weather(self) -> None:
        """Report actual main-thread progress without advancing the last completed scan."""
        self._refresh_live_asos_metars()
        self._report_weather_progress()
        self._refresh_highres_conus_forecasts()
        self._refresh_live_nws_forecasts()
        self._refresh_live_mos_bulletins()
        self._report_weather_progress()

    def _report_weather_progress(self) -> None:
        health = getattr(self, "_scan_health", None)
        if health is not None:
            health.publish("scanning", pending=self._fill_wakeup.pending,
                           fill_stream=self._fill_wakeup.online.is_set())

    def _pricing_account_ready(self) -> bool:
        if not self._last_reconciliation_ok or self._stop_requested:
            return False
        if self._fill_wakeup and self._fill_wakeup.pending:
            return False
        if (self._account_started is None or self._account_session is None
                or self._account_session is not self.demo_client.trading_session):
            self._exchange_unavailable = True
            self._transport_failure |= self.demo_client.status_interrupted is True
            return False
        return not self._snapshot_too_old()

    def _account_after_market_reads(self, summary, positions, resting):
        """Refresh once before any order actions if market discovery consumed a third of the TTL."""
        if not getattr(self, "_full_strategy", False) or self.dry_run:
            return positions, resting
        if not self._pricing_account_ready():
            return None
        mono, wall = self._account_started
        if max(time.monotonic() - mono, time.time() - wall) < 20:
            return positions, resting
        logger.info("Slow market discovery. Refreshing the full account before pricing.")
        balance, value, positions, resting, fills, settlements = self._reconcile_account()
        summary.fills_reconciled += fills
        # Fills count new inserts. Settlement upserts count the entire
        # history again, just as they do after an immediate exit.
        if settlements:
            summary.settlements_reconciled = settlements
        if not self._pricing_account_ready():
            return None
        summary.balance_dollars = balance
        summary.portfolio_value_dollars = value
        return positions, resting

    def _run_trading_cycle(self) -> DemoCycleSummary:
        self._assert_execution_environment()
        self.safety_guard.assert_venue(self.settings.trading_base_url)
        engaged, ks_reason = is_kill_switch_engaged(self.settings.safety)
        if engaged:
            self.cancel_all_resting_orders(reason=f"Kill switch engaged: {ks_reason}")
        self.safety_guard.assert_startup_safe()

        # Refresh weather feeds BEFORE `_reconcile_account()` so a slow NWS/Open-Meteo HTTP
        # response never eats into the strict 60s account-snapshot dispatch TTL.
        self._refresh_cycle_weather()

        now = datetime.now(timezone.utc).replace(microsecond=0)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        cycle_bucket = now.strftime("%Y%m%dT%H%M")

        (
            balance,
            portfolio_val,
            positions,
            resting_orders,
            fills_new,
            settles_new,
        ) = self._reconcile_account()

        summary = DemoCycleSummary(
            dry_run=self.dry_run,
            balance_dollars=balance,
            portfolio_value_dollars=portfolio_val,
            fills_reconciled=fills_new,
            settlements_reconciled=settles_new,
        )

        # Fail-closed health check: if account reconciliation failed or was partial, never open new orders!
        if not self._last_reconciliation_ok:
            logger.error(
                "Aborting order actions this cycle due to failed reconciliation: %s",
                self._last_reconciliation_error,
            )
            return summary

        if self._fill_wakeup and self._account_session is None:
            self._exchange_unavailable = not self._fill_wakeup.pending
            self._transport_failure = self.demo_client.status_interrupted
            return summary

        # Load station mappings & series fee metadata from Stage 1 SQLite DB
        series_tickers = self.storage.get_active_series_tickers()
        if not series_tickers:
            logger.warning("No series mapped in DB; run Stage 1 `discover` / `collect` first.")
            return summary

        series_fee_map: dict[str, tuple[str, float]] = {}
        for r in self.storage.conn.execute(
            "SELECT ticker, fee_type, fee_multiplier FROM series"
        ).fetchall():
            series_fee_map[str(r["ticker"])] = (
                str(r["fee_type"] or "quadratic"),
                float(r["fee_multiplier"] or 1.0),
            )

        # Fetch open markets across our mapped weather series (paced cleanly by KalshiPublicClient)
        demo_markets_by_series: dict[str, list[dict[str, Any]]] = {}
        demo_market_by_ticker: dict[str, dict[str, Any]] = {}
        quote_batches = []
        one_sided = []
        close_by_ticker: dict[str, str | None] = {}
        for st in series_tickers:
            if is_celsius_contract(st) or st == "KXSNOW":
                continue
            if st == "KXRAIN" and not self.settings.strategy.trade_rain_markets:
                continue
            if self._fill_wakeup and self._fill_wakeup.pending:
                return summary
            try:
                started = datetime.now(timezone.utc)
                if (getattr(self, "_full_strategy", False) and self._trading_env == "production"
                        and self.demo_client is not None and self.settings.coordinated_reads):
                    mkts = self.demo_client.open_market_pages(st)
                else:
                    mkts = self.demo_public.list_markets(
                        series_ticker=st, status="open", limit=200, require_complete=True
                    )
                received = datetime.now(timezone.utc)
            except Exception as exc:
                self._incomplete_markets = True
                self._transport_failure |= isinstance(
                    exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))
                logger.warning("Market fetch failed for %s: %s", st, exc)
                continue
            if mkts:
                demo_markets_by_series[st] = mkts
                mids = {}
                bounds = {}
                for m in mkts:
                    mtk = str(m["ticker"])
                    demo_market_by_ticker[mtk] = m
                    close_by_ticker[mtk] = m.get("close_time")
                    if mtk.split("-", 1)[0] == st:
                        self._observe_market_close(mtk, close_by_ticker[mtk])
                    bid = parse_float(m.get("yes_bid_dollars"))
                    ask = parse_float(m.get("yes_ask_dollars"))
                    if bid is not None and ask is not None and 0 < bid < ask < 1:
                        mids[mtk] = (bid + ask) / 2
                    elif bid is not None and ask is not None and (bid == 0 or ask == 1):
                        bounds[mtk] = (bid, ask)
                if bounds:
                    one_sided.append((started, received, bounds))
                if mids:
                    quote_batches.append((started, received, mids))

        account = self._account_after_market_reads(summary, positions, resting_orders)
        if account is None:
            return summary
        positions, resting_orders = account
        balance, portfolio_val = summary.balance_dollars, summary.portfolio_value_dollars

        trading_active = (
            True
            if (self.dry_run or self.demo_client is None)
            else (self._account_session is not None
                  and self.demo_client.is_trading_active(require_fresh=True)
                  and self._account_session is self.demo_client.trading_session)
        )

        # Cancel stale orders before computing current exposure (skip during exchange maintenance)
        if trading_active:
            hourly_used_pre = self.storage.count_demo_orders_last_hour(trading_env=self._trading_env)
            canceled_cnt, active_resting = self._cancel_stale_orders(
                resting_orders,
                close_by_ticker,
                now,
                positions=positions,
                hourly_orders_used=hourly_used_pre,
            )
            summary.orders_canceled = canceled_cnt
        else:
            active_resting = list(resting_orders)

        # Compute open exposure (total + per region + per ticker) and resting-order tickers
        resting_tickers: set[str] = set()
        resting_by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pos_qty_by_ticker: dict[str, float] = {}
        exposure_by_ticker: dict[str, float] = defaultdict(float)
        exposure_by_region: dict[str, float] = defaultdict(float)
        exposure_by_event: dict[str, float] = defaultdict(float)
        exposure_by_city_day: dict[tuple[str, str], float] = defaultdict(float)
        total_exposure = 0.0

        def _ticker_region(ticker: str) -> str:
            series_part = ticker.split("-", 1)[0]
            tkey = build_target_key(series_part, {"ticker": ticker})
            mp = self.storage.get_station_mapping_by_target(tkey)
            return get_station_region(mp["icao_station"] if mp else None)

        def _ticker_event_and_city_day(ticker: str) -> tuple[str, tuple[str, str] | None]:
            parts = ticker.split("-")
            raw_evt = "-".join(parts[:2]) if len(parts) >= 2 else ticker
            series_part = parts[0] if parts else ticker
            evt_tk = self._event_exposure_key(ticker, event_ticker=raw_evt, series_ticker=series_part)
            tkey = build_target_key(series_part, {"ticker": ticker})
            mp = self.storage.get_station_mapping_by_target(tkey)
            td = parse_event_target_date(raw_evt)
            if mp and mp.get("icao_station") and td:
                return evt_tk, (str(mp["icao_station"]).upper(), td)
            return evt_tk, None

        for p in positions:
            tk = str(p.get("ticker") or "")
            if not tk:
                continue
            qty = parse_float(p.get("position_fp") or p.get("position")) or 0.0
            pos_qty_by_ticker[tk] = qty
            exp = order_transitions.position_risk(p)
            total_exposure += exp
            exposure_by_ticker[tk] += exp
            exposure_by_region[_ticker_region(tk)] += exp
            evt_k, cd_k = _ticker_event_and_city_day(tk)
            exposure_by_event[evt_k] += exp
            if cd_k is not None:
                exposure_by_city_day[cd_k] += exp

        for o in active_resting:
            tk = str(o.get("ticker") or "")
            if not tk:
                raise SafetyViolationError("Resting order missing ticker")
            resting_by_ticker[tk].append(o)
            resting_tickers.add(tk)
            exp = resting_principal(o)
            total_exposure += exp
            exposure_by_ticker[tk] += exp
            exposure_by_region[_ticker_region(tk)] += exp
            evt_k, cd_k = _ticker_event_and_city_day(tk)
            exposure_by_event[evt_k] += exp
            if cd_k is not None:
                exposure_by_city_day[cd_k] += exp

        # Dynamic equity-scaled exposure ceiling: compound up to 85% of live account equity
        # (never exceeding configured hard safety cap or available cash collateral).
        live_equity = round(balance + portfolio_val, 4)
        account_equity = max(live_equity, balance, 10.0)
        effective_max_exposure = min(
            self.settings.safety.max_open_exposure_dollars,
            round(0.85 * account_equity, 2),
        )

        loss_info = self.storage.effective_daily_loss_today_dollars(
            current_equity_dollars=(None if self.dry_run else live_equity),
            trading_env=self._trading_env,
        )
        realized_loss_today = float(loss_info["combined_realized_loss_dollars"])
        intraday_drawdown_today = float(loss_info["intraday_mtm_drawdown_dollars"])
        effective_loss_today = float(loss_info["effective_daily_loss_dollars"])

        snap_payload = {
            "snapshot_ts": now_iso,
            "balance_dollars": balance,
            "portfolio_value_dollars": portfolio_val,
            "open_positions_count": len(positions),
            "resting_orders_count": len(active_resting),
            "estimated_open_exposure_dollars": round(total_exposure, 2),
            "realized_daily_loss_dollars": round(effective_loss_today, 2),
            "intraday_drawdown_dollars": round(intraday_drawdown_today, 2),
            "high_water_equity_dollars": loss_info["high_water_equity_dollars"],
        }
        if self.dry_run:
            # Strict table isolation: paper/dry-run equity NEVER contaminates live account snapshots
            self.storage.insert_shadow_account_snapshot(
                snap_payload,
                mode="dry_run",
                trading_env=self._trading_env,
            )
        else:
            self.storage.insert_demo_account_snapshot(
                snap_payload,
                trading_env=self._trading_env,
            )

        # Hard daily-loss / intraday MTM drawdown circuit breaker:
        # immediately cancel all resting orders on breach so exposure cannot keep growing!
        if (
            not self.dry_run
            and effective_loss_today >= self.settings.safety.max_daily_loss_dollars - 1e-9
        ):
            reason = (
                f"Daily loss breach (realized=${realized_loss_today:.2f}, "
                f"intraday_mtm_drawdown=${intraday_drawdown_today:.2f}, "
                f"effective=${effective_loss_today:.2f} >= cap=${self.settings.safety.max_daily_loss_dollars:.2f})"
            )
            cancel_res = self.cancel_all_resting_orders(reason=reason)
            summary.orders_canceled += cancel_res.canceled
            raise SafetyViolationError(
                f"{reason}; max_daily_loss_dollars tripped and resting orders canceled."
            )

        # Account snapshots and idempotency keys refer to cycle start; weather feeds were
        # refreshed immediately prior to `_reconcile_account()` above.
        now = datetime.now(timezone.utc).replace(microsecond=0)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Hard production stale-weather-data guard (blocks NEW opening orders if obs or ensembles go stale;
        # reduce-only exits & risk reductions remain allowed!)
        freshness = self.storage.get_latest_data_freshness(now=now)
        stale_reasons: list[str] = []
        obs_age_m = freshness.get("obs_age_minutes")
        fc_age_h = freshness.get("forecast_age_hours")
        if obs_age_m is None or obs_age_m > self.settings.safety.max_obs_age_minutes:
            stale_reasons.append(
                f"ASOS obs age={obs_age_m}m > {self.settings.safety.max_obs_age_minutes}m"
            )
        if fc_age_h is None or fc_age_h > self.settings.safety.max_forecast_age_hours:
            stale_reasons.append(
                f"Ensemble forecast age={fc_age_h}h > {self.settings.safety.max_forecast_age_hours}h"
            )
        data_stale_reason: str | None = "; ".join(stale_reasons) if stale_reasons else None
        if data_stale_reason:
            logger.warning("STALE DATA GUARD ACTIVE (opening orders paused): %s", data_stale_reason)

        # Real-World Mode (default: use_prod_reference_oracle=False):
        # Strictly ZERO peeking at external Production quotes! Trade purely off real-world physical
        # meteorology (NBM 2.5km + HRRR 3km + ECMWF + NWS + exact 0.1°C ASOS METAR + remaining-day
        # physical envelope) and the traded exchange's own live orderbook.
        use_prod_oracle = bool(self.settings.strategy.use_prod_reference_oracle)
        mirror = self.settings.mirror_public_makers
        policy = AlphaPolicy.select(
            self.settings,
            production_full=self._trading_env == "production" and getattr(self, "_full_strategy", False),
        )
        use_live_informed_alpha = policy.enabled
        overnight = policy.overnight
        full_alpha = policy.expanded
        prod_ref_map: dict[str, tuple[float, float]] = {}
        if use_prod_oracle:
            prod_ref_map = self._load_fresh_prod_reference(now, max_age_minutes=15)
            open_demo_tickers = {
                str(m["ticker"])
                for mkts in demo_markets_by_series.values()
                for m in mkts
                if m.get("ticker")
            }
            covered = sum(1 for tk in open_demo_tickers if tk in prod_ref_map)
            if open_demo_tickers and covered < int(0.85 * len(open_demo_tickers)):
                refreshed = self._refresh_prod_reference_quotes(
                    list(demo_markets_by_series.keys()), now_iso
                )
                if refreshed:
                    prod_ref_map.update(refreshed)
            logger.info(
                "Oracle mode: loaded %d Stage 1 reference quotes (covers %d/%d tickers)",
                len(prod_ref_map),
                sum(1 for tk in open_demo_tickers if tk in prod_ref_map),
                len(open_demo_tickers),
            )
            prod_mtm_val = 0.0
            for pos in positions:
                tk = str(pos.get("ticker") or "")
                qty = parse_float(pos.get("position_fp") or pos.get("position")) or 0.0
                if abs(qty) < 1e-6:
                    continue
                pref = prod_ref_map.get(tk)
                if pref is not None:
                    pmid = 0.5 * (pref[0] + pref[1])
                    prod_mtm_val += qty * pmid if qty > 0 else abs(qty) * (1.0 - pmid)
                else:
                    prod_mtm_val += _estimate_position_exposure(pos)
            account_equity = max(balance + max(portfolio_val, prod_mtm_val), balance, 10.0)
        else:
            logger.info(
                "Real-World Mode active (use_prod_reference_oracle=False): pricing 100%% from physical meteorology + live 0.1°C ASOS + traded book."
            )
            account_equity = max(balance + portfolio_val, balance, 10.0)

        effective_max_exposure = min(
            self.settings.safety.max_open_exposure_dollars,
            round(0.95 * account_equity, 2),
        )

        # Evaluate each series/event using Stage 2 probabilities & Stage 3 strategy rules
        hourly_orders_used = self.storage.count_demo_orders_last_hour(trading_env=self._trading_env)

        # Check Kalshi Demo exchange status before any order writes (avoids 503 spam during maintenance)
        if not trading_active:
            self._exchange_unavailable = True
            self._transport_failure |= getattr(self.demo_client, "status_interrupted", False) is True
            logger.info("Exchange status unverified or paused. Skipping order actions this cycle.")
            return summary

        # Release the read snapshot before any websocket or order action.
        with _pricing_snapshot(self.storage.conn, now) as weather:
            (pure_model_prob_by_ticker, phys_locked_by_ticker, has_highres_by_ticker,
             market_eval_records) = self._price_weather_events(
                weather, demo_markets_by_series, series_fee_map,
            )
            if self.settings.mirror_public_makers:
                station_deadlines = {
                    key: public_makers.station_valid_until(self.storage.conn, *key, self.settings.safety, now)
                    for key in {(r["station_icao"], r["target_date_lst"]) for r in market_eval_records}
                }

        # Immediately push newly computed physical weather fair values (from fresh ASOS METAR/SPECI/DSM)
        # to the live WebSocket supervisor so stale resting orders are canceled in milliseconds!
        if self.ws_supervisor is not None:
            if not self.ws_supervisor.stats()["running"] and demo_market_by_ticker:
                self.ws_supervisor.start(market_tickers=list(demo_market_by_ticker.keys()))
            if pure_model_prob_by_ticker:
                ws_weather_cancels = self.ws_supervisor.on_weather_event(
                    fair_probs_by_ticker=pure_model_prob_by_ticker,
                    source="ASOS_METAR_DSM",
                )
                summary.orders_canceled += len(ws_weather_cancels)

        # Update 1m/5m/30m & settlement markouts across all live fills and persist
        self._sync_markouts_and_persist(quote_batches=quote_batches)
        try:
            entry_ids, resting_entries = maker_feedback.opening_evidence(
                self.storage.conn, self._trading_env
            )
            entries = [r for r in self.markout_monitor.records if r.fill_id in entry_ids]
            maker_feedback.observe_bounds(self.storage.conn, self._trading_env, entries, one_sided)
            loss_bounds = maker_feedback.load_bounds(self.storage.conn, self._trading_env, entries)
        except (sqlite3.Error, TypeError, ValueError) as exc:
            # Keep exits available even if feedback is unreadable. Never size as healthy on a DB failure.
            logger.error("Maker entry feedback unavailable (%s)", type(exc).__name__)
            entry_ids = None
            resting_entries = {}
            loss_bounds = {}

        # Precompute Real-World event-normalized shrunk posteriors BEFORE Step B so exits and entries
        # share a consistent probability model (preventing buy-on-shrunk / salvage-on-raw churn).
        def _compute_rw_shrunk(records: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float], dict[str, list[dict[str, Any]]]]:
            shrunk_map: dict[str, float] = {}
            mid_sum_map: dict[str, float] = {}
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in records:
                grouped[rec["event_ticker"]].append(rec)
            for evt_k, recs in grouped.items():
                is_temp_evt = not str(recs[0]["series_ticker"]).startswith("KXRAIN")
                entries = [
                    (
                        str(r["market"]["ticker"]),
                        float(r["p_weather"]),
                        parse_float(r["market"].get("yes_bid_dollars")),
                        parse_float(r["market"].get("yes_ask_dollars")),
                        bool(r["has_highres"]),
                        bool(r["is_phys_locked"]),
                    )
                    for r in recs
                ]
                b_specs = (
                    {
                        str(r["market"]["ticker"]): BracketSpec(
                            ticker=str(r["market"]["ticker"]),
                            strike_type=str(r["market"]["strike_type"]),
                            floor_strike=r["market"].get("floor_strike"),
                            cap_strike=r["market"].get("cap_strike"),
                        )
                        for r in recs
                        if r["market"].get("strike_type")
                    }
                    if is_temp_evt
                    else None
                )
                evt_dsm = any(bool(r.get("is_dsm_confirmed", False)) for r in recs)
                e_probs, e_mid_sum = shrink_event_probs_with_traded_books(
                    entries,
                    is_partition=is_temp_evt,
                    bracket_specs=b_specs,
                    obs_is_dsm_confirmed=evt_dsm,
                    use_parametric_model=True,
                )
                if (not is_temp_evt) and self.settings.strategy.enable_live_informed_alpha:
                    rain_gamma = AlphaStrategyConfig().rain_flb_gamma
                    if self.settings.strategy.enable_scaled_capacity:
                        rain_gamma = AlphaStrategyConfig.scaled_capacity(
                            account_equity
                        ).rain_flb_gamma
                    e_probs = {
                        k_tk: recalibrate_rain_flb(v_p, rain_gamma=rain_gamma)
                        for k_tk, v_p in e_probs.items()
                    }
                shrunk_map.update(e_probs)
                mid_sum_map[evt_k] = e_mid_sum
            return shrunk_map, mid_sum_map, grouped

        rw_shrunk_by_ticker: dict[str, float] = {}
        event_mid_sum_by_evt: dict[str, float] = {}
        by_evt_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if not use_prod_oracle:
            rw_shrunk_by_ticker, event_mid_sum_by_evt, by_evt_recs = _compute_rw_shrunk(market_eval_records)

        # --- Step B: Automated Position Exits & $0-Fee Passive Closing Ladder (runs BEFORE new entries) ---
        # In Real-World Mode (use_prod_oracle=False), exits require agreement between raw physical
        # meteorology and the traded-book shrunk posterior to eliminate entry/exit model mismatch churn.
        exit_sent = False
        recycle_pool: list[dict[str, Any]] = []
        if not self.settlement_only and not self.dry_run and self.demo_client is not None and positions:
            sorted_positions = sorted(
                positions,
                key=lambda p: abs(parse_float(p.get("position_fp") or p.get("position")) or 0.0),
                reverse=True,
            )
            passive_submitted_this_cycle = 0
            exchange_unavailable = False
            for pos in sorted_positions:
                if self._fill_wakeup and self._fill_wakeup.pending:
                    break
                if exchange_unavailable or hourly_orders_used >= self.settings.safety.max_orders_per_hour:
                    break
                tk = str(pos.get("ticker") or "")
                qty = parse_float(pos.get("position_fp") or pos.get("position")) or 0.0
                if not tk or abs(qty) < 1.0:
                    continue

                pref: tuple[float, float] | None = None
                if use_prod_oracle:
                    pref = prod_ref_map.get(tk)
                    try:
                        live_pm = self.prod_public.get_market(tk)
                        lpb = parse_float(live_pm.get("yes_bid_dollars"))
                        lpa = parse_float(live_pm.get("yes_ask_dollars"))
                        if lpb is not None and lpa is not None and 0.0 <= lpb <= lpa <= 1.0 and (lpb > 0.0 or lpa < 1.0):
                            pref = (lpb, lpa)
                    except Exception:
                        pass
                    if pref is None or (pref[1] - pref[0]) > 0.12:
                        continue
                    fair_yes = 0.5 * (pref[0] + pref[1])
                    ref_yes_bid, ref_yes_ask = pref[0], pref[1]
                    salvage_thresh = 0.04
                else:
                    p_mod = pure_model_prob_by_ticker.get(tk)
                    if p_mod is None:
                        continue
                    fair_yes = p_mod
                    ref_yes_bid = max(0.01, round(p_mod - 0.04, 2))
                    ref_yes_ask = min(0.99, round(p_mod + 0.04, 2))
                    salvage_thresh = 0.04 if phys_locked_by_ticker.get(tk) else 0.06

                # Reuse top-of-book already fetched in `demo_market_by_ticker` (saves ~25 REST calls/cycle
                # and prevents HTTP 429 bursts!). Only fetch L2 orderbook if ticker wasn't in the open list.
                cached_mkt = demo_market_by_ticker.get(tk)
                if cached_mkt is not None:
                    c_bid = parse_float(cached_mkt.get("yes_bid_dollars"))
                    c_ask = parse_float(cached_mkt.get("yes_ask_dollars"))
                    c_bsz = parse_float(cached_mkt.get("yes_bid_size_fp"))
                    c_asz = parse_float(cached_mkt.get("yes_ask_size_fp"))
                    best_yes_bid = c_bid if (c_bid is not None and c_bid > 0.0) else None
                    best_yes_ask = c_ask if (c_ask is not None and c_ask < 1.0) else None
                    best_yes_bid_size = c_bsz
                    best_yes_ask_size = c_asz
                else:
                    try:
                        ob = self.demo_public.get_orderbook(tk, depth=3)
                        best_yes_bid = ob.best_yes_bid
                        best_yes_ask = ob.best_yes_ask
                        best_yes_bid_size = ob.best_yes_bid_size
                        best_yes_ask_size = ob.best_yes_ask_size
                    except Exception:
                        continue
                st_part = tk.split("-", 1)[0]
                ft, fm = series_fee_map.get(st_part, ("quadratic", 1.0))
                pos_exp = _estimate_position_exposure(pos)
                avg_cost = pos_exp / abs(qty) if abs(qty) > 0 else 0.5

                # Compute immediate IOC exit metrics (do NOT skip passive ladder if one side of book is empty)
                has_live_exit = False
                net_exit_val = 0.0
                limit_yes = 0.5
                if qty > 0:
                    hold_val = fair_yes
                    exit_side = "ask"
                    exit_px = best_yes_bid
                    if exit_px is not None and exit_px > 0.01:
                        exit_fee = float(compute_fee(1, exit_px, is_maker=False, fee_type=ft, fee_multiplier=fm))
                        net_exit_val = exit_px - exit_fee
                        limit_yes = round(exit_px, 2)
                        has_live_exit = True
                else:
                    hold_val = 1.0 - fair_yes
                    exit_side = "bid"
                    exit_px = best_yes_ask
                    if exit_px is not None and exit_px < 0.99:
                        exit_fee = float(compute_fee(1, exit_px, is_maker=False, fee_type=ft, fee_multiplier=fm))
                        net_exit_val = (1.0 - exit_px) - exit_fee
                        limit_yes = round(exit_px, 2)
                        has_live_exit = True

                if use_prod_oracle:
                    salvage_hold_val = hold_val
                else:
                    p_shrunk_exit = rw_shrunk_by_ticker.get(
                        tk,
                        shrink_prob_with_traded_book(
                            p_weather=fair_yes,
                            traded_bid=best_yes_bid,
                            traded_ask=best_yes_ask,
                            has_highres_nwp=has_highres_by_ticker.get(tk, False),
                            obs_physically_locked=bool(phys_locked_by_ticker.get(tk)),
                        ),
                    )
                    shrunk_hold_exit = p_shrunk_exit if qty > 0 else (1.0 - p_shrunk_exit)
                    salvage_hold_val = max(hold_val, shrunk_hold_exit)

                salvage_edge = net_exit_val - salvage_hold_val
                raw_salvage_edge = net_exit_val - hold_val
                profit_vs_cost = net_exit_val - avg_cost
                is_profitable_phys_salvage = self._should_profitable_phys_salvage(
                    use_prod_oracle=use_prod_oracle,
                    has_live_exit=has_live_exit,
                    profit_vs_cost=profit_vs_cost,
                    raw_salvage_edge=raw_salvage_edge,
                    salvage_edge=salvage_edge,
                    phys_locked=bool(phys_locked_by_ticker.get(tk)),
                    opened_recently=self._position_opened_recently(tk, now, min_age_minutes=5.0),
                )
                is_salvage = (has_live_exit and salvage_edge >= salvage_thresh) or is_profitable_phys_salvage
                is_take_profit = has_live_exit and self._should_take_profit_exit(
                    net_exit_val=net_exit_val,
                    hold_val=hold_val,
                    avg_cost=avg_cost,
                )
                # Empirically verified on 125k Production snapshots: truncating binary winners
                # early at +4c while holding losers to settlement turns +8.2% ROI into -7.5% ROI.
                # Only use mid-range convergence exits in Demo-oracle mode; in Real-World Mode,
                # hold winners to settlement (or >=96c locked take-profit).
                is_convergence = (
                    use_prod_oracle
                    and has_live_exit
                    and net_exit_val >= hold_val - 0.01
                    and profit_vs_cost >= 0.04
                    and hold_val < 0.90
                )
                if (is_salvage or is_take_profit or is_convergence) and not exit_sent:
                    exit_tag = (
                        "MODEL-SALVAGE"
                        if is_salvage
                        else ("MODEL-TAKE_PROFIT" if is_take_profit else "MODEL-CONVERGENCE")
                    )
                    for ro in list(resting_by_ticker.get(tk, [])):
                        if self._fill_wakeup and self._fill_wakeup.pending:
                            return summary
                        roid = str(ro.get("order_id") or "")
                        if roid:
                            try:
                                order_receipts.cancel_observed(self.demo_client, ro)
                                summary.orders_canceled += 1
                            except Exception as exc:
                                logger.warning("Exit cancellation uncertain: %s", exc)
                                return summary
                    if self._fill_wakeup and self._fill_wakeup.pending:
                        return summary
                    resting_by_ticker[tk] = []

                    close_qty = min(int(abs(qty)), self.settings.safety.max_contracts_per_order)
                    if close_qty <= 0:
                        continue
                    exit_ctx = OrderSafetyContext(
                        contracts=close_qty,
                        order_max_loss_dollars=0.0,
                        current_open_exposure_dollars=0.0,
                        orders_placed_last_hour=hourly_orders_used,
                        realized_daily_loss_dollars=realized_loss_today,
                        is_reduce_only=True,
                    )
                    try:
                        resp = self._submit_order_idempotent(
                            ticker=tk,
                            series_ticker=st_part,
                            side=exit_side,
                            contracts=close_qty,
                            yes_price=limit_yes,
                            post_only=False,
                            reduce_only=True,
                            safety_ctx=exit_ctx,
                            cycle_bucket=f"{cycle_bucket}-autoexit",
                        )
                        hourly_orders_used += 1
                        summary.orders_submitted += 1
                        fill_cnt = parse_float(resp.get("fill_count_fp") or resp.get("fill_count")) or 0.0
                        rem_cnt = parse_float(resp.get("remaining_count_fp") or resp.get("remaining_count")) or 0.0
                        resp_status = str(resp.get("status") or "").lower()
                        if fill_cnt > 0:
                            summary.orders_filled_immediately += 1
                            cooldown_min = int(getattr(self.settings, "autoexit_cooldown_minutes", 30) or 0)
                            if cooldown_min > 0:
                                self._autoexit_cooldown_until[tk] = now.astimezone(timezone.utc) + timedelta(
                                    minutes=cooldown_min
                                )
                            logger.info(
                                "AUTO-EXIT (%s) %s %dx @ yes=$%.2f (estimated_net_exit=$%.2f vs model_hold=$%.2f, raw_hold=$%.2f, cost=$%.2f, edge=%+.2f, filled=%.2f)",
                                exit_tag,
                                tk,
                                close_qty,
                                limit_yes,
                                net_exit_val,
                                salvage_hold_val,
                                hold_val,
                                avg_cost,
                                salvage_edge,
                                fill_cnt,
                            )
                            # Other exchange-enforced reductions can still protect the account.
                            # No passive orders or entries until actual cash and fees are known.
                            exit_sent = True
                        elif rem_cnt > 0 or resp_status != "canceled":
                            exit_sent = True
                        else:
                            logger.info(
                                "AUTO-EXIT (%s) %s %dx @ yes=$%.2f filled=0 (IOC canceled cleanly); continuing cycle.",
                                exit_tag,
                                tk,
                                close_qty,
                                limit_yes,
                            )
                    except Exception as exc:
                        logger.warning("Auto-exit failed for %s: %s", tk, exc)
                        return summary
                    continue

                # After an IOC auto-exit, cash and fees are unknown, so skip new quotes.
                # Remaining positions still need stale passive-exit cancels this cycle.
                if (not exit_sent) and has_live_exit and net_exit_val >= 0.20:
                    top_liq = (
                        float(best_yes_bid_size or 0.0)
                        if qty > 0
                        else float(best_yes_ask_size or 0.0)
                    )
                    if top_liq >= 1.0:
                        recycle_pool.append(
                            {
                                "ticker": tk,
                                "pos": pos,
                                "qty": abs(qty),
                                "is_yes": qty > 0,
                                "exit_side": exit_side,
                                "limit_yes": limit_yes,
                                "net_exit_val": net_exit_val,
                                "top_liq": top_liq,
                                "pure_hold_val": hold_val,
                                "pos_exp": pos_exp,
                                "region": _ticker_region(tk),
                            }
                        )

                # Passive exits can outlive the position. Reserve their standalone risk.
                # Only treat resting orders on `tp_side` as closing orders; never cancel a
                # partially-filled opening maker order on the opposite side!
                tp_side = "ask" if qty > 0 else "bid"
                all_resting_for_tk = resting_by_ticker.get(tk, [])
                existing_closes = [
                    ro
                    for ro in all_resting_for_tk
                    if self._markout_side(ro) == tp_side
                ]
                excess_exits = self._excess_exit_ids(existing_closes, qty)
                tp_expiry = _passive_exit_expiry(
                    close_by_ticker.get(tk), self.settings.strategy.min_minutes_to_close
                )
                if tp_expiry is None:
                    continue
                tp_mode = ""
                target_tp_yes = 0.0
                valid_tp = False
                valid_tp_keep: bool | None = None
                dead_zone_close = False

                p_shrunk_tp = (
                    fair_yes
                    if use_prod_oracle
                    else rw_shrunk_by_ticker.get(
                        tk,
                        shrink_prob_with_traded_book(
                            p_weather=fair_yes,
                            traded_bid=best_yes_bid,
                            traded_ask=best_yes_ask,
                            obs_physically_locked=bool(phys_locked_by_ticker.get(tk)),
                        ),
                    )
                )
                shrunk_hold = p_shrunk_tp if qty > 0 else (1.0 - p_shrunk_tp)
                locked_target_yes = 0.98 if qty > 0 else 0.02
                locked_tp_ok = (
                    hold_val >= 0.95
                    and avg_cost <= 0.94
                    and (
                        use_prod_oracle
                        or (
                            shrunk_hold >= 0.90
                            and self._is_passive_tp_rw_within_book_band(
                                qty, locked_target_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                            )
                        )
                        or (bool(phys_locked_by_ticker.get(tk)) and shrunk_hold >= 0.85)
                    )
                )

                if locked_tp_ok:
                    tp_mode = "PASSIVE-TP-LOCKED"
                    target_tp_yes = locked_target_yes
                    valid_tp = (
                        (best_yes_bid is None or target_tp_yes > best_yes_bid)
                        if qty > 0
                        else (best_yes_ask is None or target_tp_yes < best_yes_ask)
                    )
                elif self._real_world_exit_hold(
                    hold_val=hold_val,
                    shrunk_hold=shrunk_hold,
                    use_prod_oracle=use_prod_oracle,
                ) >= avg_cost + 0.03:
                    if use_prod_oracle:
                        tp_mode = "PASSIVE-TP"
                        if qty > 0:
                            target_tp_yes = round(max(ref_yes_ask, avg_cost + 0.04), 2)
                            valid_tp = (
                                0.05 <= target_tp_yes <= 0.97
                                and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                                and (target_tp_yes - avg_cost) >= 0.04
                            )
                        else:
                            target_tp_yes = round(min(ref_yes_bid, 1.0 - (avg_cost + 0.04)), 2)
                            valid_tp = (
                                0.03 <= target_tp_yes <= 0.95
                                and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                                and ((1.0 - target_tp_yes) - avg_cost) >= 0.04
                            )
                    elif self._real_world_exit_hold(
                        hold_val=hold_val,
                        shrunk_hold=shrunk_hold,
                        use_prod_oracle=use_prod_oracle,
                    ) >= avg_cost + 0.05:
                        # Model-priced passive exit
                        # Require >= +6c above BOTH physical model AND market-shrunk posterior,
                        # and >= +8c above average cost basis so any fill strictly beats holding.
                        safe_hold_floor = max(hold_val, shrunk_hold)
                        target_exit_val = self._real_world_tp_exit_target(
                            safe_hold_floor=safe_hold_floor, overnight=overnight,
                            avg_cost=avg_cost,
                        )
                        if target_exit_val is not None:
                            tp_mode = "PASSIVE-TP-RW"
                            if qty > 0:
                                target_tp_yes = target_exit_val
                                base_tp_ok = (
                                    0.10 <= target_tp_yes <= 0.96
                                    and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                                )
                                valid_tp = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                    qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.12
                                )
                                valid_tp_keep = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                    qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                                )
                            else:
                                target_tp_yes = round(1.0 - target_exit_val, 2)
                                base_tp_ok = (
                                    0.04 <= target_tp_yes <= 0.90
                                    and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                                )
                                valid_tp = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                    qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.12
                                )
                                valid_tp_keep = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                    qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                                )
                            join_tp_yes = self._tp_join_touch_if_behind(
                                overnight=overnight,
                                qty=qty,
                                avg_cost=avg_cost,
                                target_tp_yes=target_tp_yes,
                                best_yes_bid=best_yes_bid,
                                best_yes_ask=best_yes_ask,
                            )
                            if join_tp_yes is not None:
                                # Live MIN rain TP 10 @ 0.28 sat 8c behind the $0.36 bid for hours.
                                target_tp_yes = join_tp_yes
                                if qty > 0:
                                    base_tp_ok = (
                                        0.10 <= target_tp_yes <= 0.96
                                        and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                                    )
                                else:
                                    base_tp_ok = (
                                        0.04 <= target_tp_yes <= 0.90
                                        and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                                    )
                                valid_tp = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                    qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.12
                                )
                                valid_tp_keep = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                    qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                                )
                elif (hold_val if use_prod_oracle else max(hold_val, shrunk_hold)) < avg_cost - 0.03:
                    tp_mode = "PASSIVE-SALVAGE"
                    # Skip (and cancel any resting) dead salvage on pinned/decided books so we
                    # never burn exposure headroom bidding $0.94 against a 0.99/1.00 loser.
                    book_pinned_against = (
                        (qty < 0 and best_yes_bid is not None and best_yes_bid >= 0.96 - 1e-9)
                        or (qty > 0 and best_yes_ask is not None and best_yes_ask <= 0.04 + 1e-9)
                    )
                    if book_pinned_against:
                        valid_tp = False
                        valid_tp_keep = False
                    else:
                        eff_salvage_hold = hold_val if use_prod_oracle else max(hold_val, shrunk_hold)
                        target_tp_yes = self._compute_passive_salvage_yes_price(
                            qty=qty,
                            eff_salvage_hold=eff_salvage_hold,
                            best_yes_bid=best_yes_bid,
                            best_yes_ask=best_yes_ask,
                        )
                        if qty > 0:
                            base_tp_ok = (
                                0.06 <= target_tp_yes <= 0.94
                                and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                            )
                            valid_tp = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.12
                            )
                            valid_tp_keep = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                            )
                        else:
                            base_tp_ok = (
                                0.06 <= target_tp_yes <= 0.94
                                and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                            )
                            valid_tp = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.12
                            )
                            valid_tp_keep = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                                qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                            )

                if not tp_mode:
                    # Hold can sit between salvage and take-profit while the book
                    # walks away from an old close. Live SFO T60 canceled 5 @ 0.89
                    # at 22:46Z and then left the remaining YES unquoted.
                    keepable_dead_zone_close = bool(existing_closes) and not excess_exits and all(
                        (
                            (parse_float(ro.get("remaining_count_fp") or ro.get("remaining_count")) or 0.0)
                            <= abs(qty) + 1e-6
                        )
                        and self._keep_resting_close_in_exit_dead_zone(
                            tp_mode=tp_mode,
                            qty=qty,
                            avg_cost=avg_cost,
                            quote_yes=parse_float(ro.get("yes_price_dollars") or ro.get("price")),
                            best_yes_bid=best_yes_bid,
                            best_yes_ask=best_yes_ask,
                        )
                        for ro in existing_closes
                    )
                    dead_zone_px = None
                    if not keepable_dead_zone_close:
                        dead_zone_px = self._dead_zone_close_yes_price(
                            overnight=overnight,
                            qty=qty,
                            avg_cost=avg_cost,
                            best_yes_bid=best_yes_bid,
                            best_yes_ask=best_yes_ask,
                        )
                    if dead_zone_px is not None:
                        dead_zone_close = True
                        tp_mode = "PASSIVE-TP-RW"
                        target_tp_yes = dead_zone_px
                        if qty > 0:
                            base_tp_ok = (
                                0.10 <= target_tp_yes <= 0.98
                                and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                            )
                        else:
                            base_tp_ok = (
                                0.04 <= target_tp_yes <= 0.90
                                and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                            )
                        valid_tp = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                            qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.12
                        )
                        valid_tp_keep = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                            qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                        )

                if valid_tp_keep is None:
                    valid_tp_keep = valid_tp

                # A profitable target may still cross the book. Try a passive price at the touch.
                if not valid_tp:
                    dead_zone_px = self._dead_zone_close_yes_price(
                        overnight=overnight,
                        qty=qty,
                        avg_cost=avg_cost,
                        best_yes_bid=best_yes_bid,
                        best_yes_ask=best_yes_ask,
                    )
                    if dead_zone_px is not None:
                        dead_zone_close = True
                        tp_mode = "PASSIVE-TP-RW"
                        target_tp_yes = dead_zone_px
                        if qty > 0:
                            base_tp_ok = (
                                0.10 <= target_tp_yes <= 0.98
                                and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                            )
                        else:
                            base_tp_ok = (
                                0.04 <= target_tp_yes <= 0.90
                                and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                            )
                        valid_tp = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                            qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.12
                        )
                        valid_tp_keep = base_tp_ok and self._is_passive_tp_rw_within_book_band(
                            qty, target_tp_yes, best_yes_bid, best_yes_ask, max_distance=0.15
                        )

                if (not tp_mode) and existing_closes and not excess_exits:
                    keep_dead_zone = True
                    for ro in existing_closes:
                        ro_px = parse_float(ro.get("yes_price_dollars") or ro.get("price"))
                        ro_rem = parse_float(ro.get("remaining_count_fp") or ro.get("remaining_count")) or 0.0
                        if (
                            ro_rem > abs(qty) + 1e-6
                            or not self._keep_resting_close_in_exit_dead_zone(
                                tp_mode=tp_mode,
                                qty=qty,
                                avg_cost=avg_cost,
                                quote_yes=ro_px,
                                best_yes_bid=best_yes_bid,
                                best_yes_ask=best_yes_ask,
                            )
                        ):
                            keep_dead_zone = False
                            break
                    if keep_dead_zone:
                        covered_close_qty = sum(
                            parse_float(close.get("remaining_count_fp") or close.get("remaining_count")) or 0.0
                            for close in existing_closes
                        )
                        # A subsequent fill can leave a whole contract or more uncovered.
                        if overnight or not self._passive_close_leaves_unquoted_inventory(
                            covered_qty=covered_close_qty,
                            position_qty=qty,
                        ):
                            continue

                # cancel_observed requires the full remainder. After a confirmed
                # cancel, refresh inventory and replace in this cycle unless a
                # fill raced or an IOC exit left cash unknown.
                # An opening maker on the same ticker must not block a needed close.
                # Live DTW rain currently rests an adding ask against a 12-lot short.
                had_resting_order = bool(existing_closes)
                confirmed_close_cancel = False
                for ro in list(existing_closes):
                    roid = str(ro.get("order_id") or "")
                    ro_px = parse_float(ro.get("yes_price_dollars") or ro.get("price"))
                    ro_rem = parse_float(ro.get("remaining_count_fp") or ro.get("remaining_count")) or 0.0
                    stale_or_bad = not valid_tp_keep or ro_px is None or roid in excess_exits
                    price_action = "keep"
                    if not stale_or_bad and ro_px is not None:
                        price_action = self._passive_exit_price_action(
                            mode=tp_mode, qty=qty, price=ro_px, target=target_tp_yes,
                            bid=best_yes_bid, ask=best_yes_ask,
                        )
                        stale_or_bad = price_action == "cancel"
                    if price_action == "check_capacity":
                        # Defer only discretionary repricing of an otherwise valid sole exit.
                        # Excess inventory, invalid prices and expiry still force cleanup.
                        discretionary = (
                            valid_tp and not exit_sent and len(existing_closes) == 1
                            and self._resting_exit(ro, qty)
                            and not self._closing_order_needs_deadman_refresh(ro, now)
                            and 0.06 <= ro_px <= 0.94
                            and (ro_px > target_tp_yes if qty > 0 else ro_px < target_tp_yes)
                        )
                        stale_or_bad = True
                        if discretionary:
                            fits = self._salvage_reprice_fits(
                                order=ro, qty=qty, target_yes=target_tp_yes,
                                active_resting=active_resting, pos_qty_by_ticker=pos_qty_by_ticker,
                                total_room=effective_max_exposure - total_exposure,
                                market_exposure=exposure_by_ticker[tk],
                                region_exposure=exposure_by_region[_ticker_region(tk)],
                                balance=balance, hourly_orders_used=hourly_orders_used,
                            )
                            if not fits:
                                logger.info("Retaining valid salvage close on %s until replacement fits", tk)
                                stale_or_bad = False
                            elif not self._salvage_book_clear(tk, tp_side, target_tp_yes):
                                continue
                    if (
                        not stale_or_bad
                        and tp_mode == "PASSIVE-TP-RW"
                        and ro_px is not None
                        and abs(ro_px - target_tp_yes) > 1e-9
                        and self._tp_join_touch_if_behind(
                            overnight=overnight,
                            qty=qty,
                            avg_cost=avg_cost,
                            target_tp_yes=ro_px,
                            best_yes_bid=best_yes_bid,
                            best_yes_ask=best_yes_ask,
                        )
                        is not None
                    ):
                        stale_or_bad = True
                    covered_close_qty = sum(
                        parse_float(close.get("remaining_count_fp") or close.get("remaining_count")) or 0.0
                        for close in existing_closes
                    )
                    if (
                        not stale_or_bad
                        and not overnight
                        and self._passive_close_leaves_unquoted_inventory(
                            covered_qty=covered_close_qty,
                            position_qty=qty,
                        )
                    ):
                        # A clipped close can otherwise be canceled and re-posted at
                        # identical terms every cycle. This projection releases nothing.
                        released = resting_principal(ro)
                        region = _ticker_region(tk)
                        room = min(
                            self._single_market_exit_room(
                                current_market_exposure=exposure_by_ticker[tk] - released,
                                max_single_market_exposure=self.settings.safety.max_single_market_exposure_dollars,
                            ),
                            self.settings.strategy.max_region_exposure_dollars - exposure_by_region[region] + released,
                            self.settings.strategy.max_dollars_per_trade,
                            balance - self.settings.safety.min_cash_reserve_dollars,
                            effective_max_exposure - total_exposure + released,
                        )
                        stale_or_bad = (
                            valid_tp and not exit_sent and len(existing_closes) == 1
                            and self._passive_exit_slot_available(
                                tp_mode=tp_mode, passive_submitted_this_cycle=passive_submitted_this_cycle,
                            )
                            and hourly_orders_used < max(int(self.settings.safety.max_orders_per_hour * 0.55), 5)
                            and self._can_expand_close(
                                qty=qty, covered=covered_close_qty, room=room,
                                unit_cost=target_tp_yes if tp_side == "bid" else 1 - target_tp_yes,
                                max_contracts=self.settings.safety.max_contracts_per_order,
                            )
                        )
                    if (
                        not stale_or_bad
                        and self._closing_order_needs_deadman_refresh(ro, now)
                    ):
                        # Live MIN rain TP 10 @ 0.28 expired at 02:07:11Z, exactly 4h
                        # after create, and left the short unquoted until the next cycle.
                        stale_or_bad = True
                    if stale_or_bad and roid:
                        # Private fills invalidate the inventory snapshot. Don't
                        # pull the next close when replacement is already barred.
                        if self._fill_wakeup and self._fill_wakeup.pending:
                            break
                        try:
                            order_receipts.cancel_observed(self.demo_client, ro)
                            summary.orders_canceled += 1
                            existing_closes.remove(ro)
                            self.storage.upsert_demo_order(
                                {
                                    "order_id": roid,
                                    "client_order_id": ro.get("client_order_id"),
                                    "market_ticker": tk,
                                    "side": tp_side,
                                    "price": ro_px or 0.0,
                                    "count": parse_float(ro.get("initial_count_fp") or ro.get("count")) or 0.0,
                                    "fill_count": parse_float(ro.get("fill_count_fp") or ro.get("fill_count")) or 0.0,
                                    "remaining_count": 0.0,
                                    "status": "canceled",
                                    "canceled_reason": f"Stale passive exit ({tp_mode or 'invalid'})",
                                },
                                trading_env=self._trading_env,
                            )
                            if self._fill_wakeup:
                                self._fill_wakeup.note_cancel(roid)
                            logger.info(
                                "Canceled stale passive exit %s on %s (side=%s px=%s rem=%.2f)",
                                roid,
                                tk,
                                tp_side,
                                ro_px,
                                ro_rem,
                            )
                            confirmed_close_cancel = True
                            cancel_evt, cancel_cd = _ticker_event_and_city_day(tk)
                            total_exposure = self._release_canceled_resting_exposure(
                                ro,
                                active_resting=active_resting,
                                resting_by_ticker=resting_by_ticker,
                                resting_tickers=resting_tickers,
                                total_exposure=total_exposure,
                                exposure_by_ticker=exposure_by_ticker,
                                exposure_by_region=exposure_by_region,
                                exposure_by_event=exposure_by_event,
                                exposure_by_city_day=exposure_by_city_day,
                                ticker_region=_ticker_region(tk),
                                event_key=cancel_evt,
                                city_day_key=cancel_cd,
                            )
                        except Exception as exc:
                            logger.warning("Unconfirmed passive exit cancel on %s: %s", tk, exc)
                            # Do not replace a close until the cancel fill count is proven.
                            if self._unconfirmed_cancel_should_abort():
                                return summary
                            continue

                if self._fill_wakeup and self._fill_wakeup.pending:
                    break
                if confirmed_close_cancel and not existing_closes:
                    refreshed_qty = None
                    if not exit_sent and self.demo_client is not None:
                        try:
                            refreshed_qty = self._live_position_qty_for_ticker(
                                self.demo_client.get_positions(count_filter="position"),
                                tk,
                            )
                        except Exception as exc:
                            logger.warning(
                                "Position refresh after passive-exit cancel failed on %s: %s",
                                tk,
                                exc,
                            )
                    safe_qty = self._replacement_qty_after_confirmed_exit_cancel(
                        prior_qty=qty,
                        refreshed_qty=refreshed_qty,
                        exit_sent=exit_sent,
                    )
                    if safe_qty is None:
                        if refreshed_qty is not None and abs(float(refreshed_qty)) < 1.0:
                            continue
                    else:
                        qty = safe_qty
                        had_resting_order = any(
                            self._markout_side(ro) == tp_side
                            for ro in resting_by_ticker.get(tk, [])
                        )

                # Reserve >=45% of max_orders_per_hour strictly for urgent AUTO-EXITs & Step C entries
                # so passive exit orders leave capacity for entries or salvage.
                passive_slot_cap = max(int(self.settings.safety.max_orders_per_hour * 0.55), 5)
                tp_qty = min(int(abs(qty)), self.settings.safety.max_contracts_per_order)
                expected_exit_val = target_tp_yes if qty > 0 else (1.0 - target_tp_yes)
                worth_passive_slot = self._passive_exit_worth_quoting(
                    tp_mode=tp_mode,
                    tp_qty=tp_qty,
                    expected_exit_val=expected_exit_val,
                    allow_dust=dead_zone_close, overnight=overnight,
                )
                if (
                    valid_tp
                    and worth_passive_slot
                    and not had_resting_order
                    and not exit_sent
                    and self._passive_exit_slot_available(
                        tp_mode=tp_mode,
                        passive_submitted_this_cycle=passive_submitted_this_cycle,
                    )
                    and hourly_orders_used < passive_slot_cap
                ):
                    tp_cost_pc = target_tp_yes if tp_side == "bid" else (1.0 - target_tp_yes)
                    tp_risk = tp_qty * tp_cost_pc
                    tp_region = _ticker_region(tk)
                    tp_rem_total = effective_max_exposure - total_exposure
                    tp_rem_reg = self.settings.strategy.max_region_exposure_dollars - exposure_by_region[tp_region]
                    tp_rem_cash = balance - self.settings.safety.min_cash_reserve_dollars
                    tp_rem_trade = self.settings.strategy.max_dollars_per_trade
                    tp_rem_mkt = self._single_market_exit_room(
                        current_market_exposure=exposure_by_ticker[tk],
                        max_single_market_exposure=self.settings.safety.max_single_market_exposure_dollars,
                    )
                    tp_avail = min(tp_rem_reg, tp_rem_cash, tp_rem_trade, tp_rem_mkt)

                    # Clip to the $25 single-market cap before preempting another opener.
                    # Live DEN D1 24 YES already reserved $18.24, so a 24-lot salvage ask
                    # projected $26.16 and then failed after PHIL D1 16 @ 0.58 was canceled.
                    if tp_risk > tp_avail + 1e-9:
                        fit_qty = self._passive_contracts_that_fit(tp_avail, tp_cost_pc)
                        if fit_qty >= 1 and self._passive_exit_worth_quoting(
                            tp_mode=tp_mode,
                            tp_qty=fit_qty,
                            expected_exit_val=expected_exit_val,
                            allow_dust=dead_zone_close, overnight=overnight,
                        ):
                            tp_qty = fit_qty
                            tp_risk = tp_qty * tp_cost_pc
                        else:
                            self._log_passive_capacity_skip(
                                tp_mode, tk, "market/region/cash headroom", tp_avail,
                                tp_cost_pc, fit_qty, expected_exit_val,
                            )
                            continue
                    tp_avail = min(tp_avail, tp_rem_total)

                    # A held-position close must never be starved out by unfilled
                    # opening makers on other markets: preempt one unfilled opening order to free room.
                    if (
                        (not overnight or tp_mode == "PASSIVE-SALVAGE")
                        and self._salvage_preemption_can_free_room(
                            tp_mode=tp_mode,
                            tp_risk=tp_risk,
                            tp_rem_total=tp_rem_total,
                            tp_rem_mkt=tp_rem_mkt,
                            tp_cost_pc=tp_cost_pc,
                            tp_rem_reg=tp_rem_reg,
                            tp_rem_cash=tp_rem_cash,
                        )
                        and active_resting
                    ):
                        victim = self._largest_preemptible_order(active_resting, pos_qty_by_ticker)
                        if victim is not None:
                            if self._fill_wakeup and self._fill_wakeup.pending:
                                break
                            # A passive close needs an opening-session check. Do
                            # not sacrifice a working quote if it already expired.
                            if getattr(self, "_full_strategy", False) and self._snapshot_too_old():
                                continue
                            if tp_mode == "PASSIVE-SALVAGE" and not self._salvage_book_clear(
                                tk, tp_side, target_tp_yes
                            ):
                                continue
                            v_oid = str(victim.get("order_id") or "")
                            v_tk = str(victim.get("ticker") or victim.get("market_ticker") or "")
                            try:
                                order_receipts.cancel_observed(self.demo_client, victim)
                                summary.orders_canceled += 1
                                self.storage.upsert_demo_order(
                                    {
                                        "order_id": v_oid,
                                        "client_order_id": victim.get("client_order_id"),
                                        "market_ticker": v_tk,
                                        "side": str(victim.get("book_side") or victim.get("side") or "ask"),
                                        "price": parse_float(victim.get("yes_price_dollars") or victim.get("price")) or 0.0,
                                        "count": parse_float(victim.get("initial_count_fp") or victim.get("count")) or 0.0,
                                        "fill_count": parse_float(victim.get("fill_count_fp") or victim.get("fill_count")) or 0.0,
                                        "remaining_count": 0.0,
                                        "status": "canceled",
                                        "canceled_reason": f"Preempted for {tp_mode} on {tk}",
                                    },
                                    trading_env=self._trading_env,
                                )
                                if self._fill_wakeup:
                                    self._fill_wakeup.note_cancel(v_oid)
                                logger.info(
                                    "Preempted unfilled opening order %s on %s to free headroom for %s on %s",
                                    v_oid,
                                    v_tk,
                                    tp_mode,
                                    tk,
                                )
                            except Exception as exc:
                                logger.warning("Unconfirmed salvage-preemption cancel on %s: %s", v_tk, exc)
                                # Cancellation acknowledgment or a raced fill cannot prove
                                # the final fill count, so reserved principal stays put.
                                if self._unconfirmed_salvage_preemption_should_abort():
                                    return summary
                                continue
                            v_evt, v_cd = _ticker_event_and_city_day(v_tk)
                            total_exposure = self._release_canceled_resting_exposure(
                                victim,
                                active_resting=active_resting,
                                resting_by_ticker=resting_by_ticker,
                                resting_tickers=resting_tickers,
                                total_exposure=total_exposure,
                                exposure_by_ticker=exposure_by_ticker,
                                exposure_by_region=exposure_by_region,
                                exposure_by_event=exposure_by_event,
                                exposure_by_city_day=exposure_by_city_day,
                                ticker_region=_ticker_region(v_tk),
                                event_key=v_evt,
                                city_day_key=v_cd,
                            )
                            tp_rem_total = effective_max_exposure - total_exposure
                            tp_rem_reg = (
                                self.settings.strategy.max_region_exposure_dollars
                                - exposure_by_region[tp_region]
                            )
                            tp_avail = min(tp_rem_total, tp_rem_reg, tp_rem_cash, tp_rem_trade, tp_rem_mkt)
                            # Keep going in this cycle so the salvage can rest immediately.

                    # Resize passive exit cleanly if headroom fits a partial clip (e.g. position > max_dollars_per_trade)
                    if tp_risk > tp_avail + 1e-9:
                        fit_qty = self._passive_contracts_that_fit(tp_avail, tp_cost_pc)
                        if fit_qty >= 1 and self._passive_exit_worth_quoting(
                            tp_mode=tp_mode,
                            tp_qty=fit_qty,
                            expected_exit_val=expected_exit_val,
                            allow_dust=dead_zone_close, overnight=overnight,
                        ):
                            tp_qty = fit_qty
                            tp_risk = tp_qty * tp_cost_pc
                        else:
                            self._log_passive_capacity_skip(
                                tp_mode, tk, "open-cap headroom", tp_avail,
                                tp_cost_pc, fit_qty, expected_exit_val,
                            )
                            continue
                    if self._fill_wakeup and self._fill_wakeup.pending:
                        break
                    tp_ctx = OrderSafetyContext(
                        contracts=tp_qty,
                        order_max_loss_dollars=tp_risk,
                        current_open_exposure_dollars=total_exposure,
                        current_market_exposure_dollars=exposure_by_ticker[tk],
                        orders_placed_last_hour=hourly_orders_used,
                        realized_daily_loss_dollars=realized_loss_today,
                        intraday_drawdown_dollars=intraday_drawdown_today,
                        data_stale_reason=data_stale_reason,
                        reconciliation_failed_reason=self._last_reconciliation_error,
                        is_reduce_only=False,
                    )
                    try:
                        resp = self._submit_order_idempotent(
                            ticker=tk,
                            series_ticker=st_part,
                            side=tp_side,
                            contracts=tp_qty,
                            yes_price=target_tp_yes,
                            post_only=True,
                            reduce_only=False,
                            safety_ctx=tp_ctx,
                            expiration_time=tp_expiry,
                            cycle_bucket=f"{cycle_bucket}-passivetp",
                        )
                        total_exposure += tp_risk
                        exposure_by_ticker[tk] += tp_risk
                        exposure_by_region[tp_region] += tp_risk
                        tp_evt_k, tp_cd_k = _ticker_event_and_city_day(tk)
                        exposure_by_event[tp_evt_k] += tp_risk
                        if tp_cd_k is not None:
                            exposure_by_city_day[tp_cd_k] += tp_risk
                        balance -= tp_risk
                        resting_tickers.add(tk)
                        hourly_orders_used += 1
                        passive_submitted_this_cycle += 1
                        summary.orders_submitted += 1
                        resting_by_ticker.setdefault(tk, []).append(dict(
                            resp, ticker=tk, book_side=tp_side, yes_price_dollars=target_tp_yes,
                            initial_count_fp=str(tp_qty),
                        ))
                        logger.info(
                            "%s %s %s %dx @ yes=$%.2f (cost=$%.2f, model_hold=$%.2f)",
                            tp_mode,
                            tp_side.upper(),
                            tk,
                            tp_qty,
                            target_tp_yes,
                            avg_cost,
                            hold_val,
                        )
                    except SafetyViolationError as exc:
                        logger.warning("Passive exit blocked on %s: %s", tk, exc)
                    except Exception as exc:
                        if self._is_confirmed_post_only_cross(exc):
                            logger.info(
                                "Post-only passive exit on %s would cross a moved book. Continuing cycle.",
                                tk,
                            )
                            continue
                        # Reconcile uncertain submissions before allocating any more cash.
                        logger.warning("Unconfirmed passive exit on %s. Ending cycle: %s", tk, exc)
                        return summary

        if exit_sent:
            # Live CHI D0 6 @ 0.96 filled at 01:55Z, then the cycle ended with
            # markets_evaluated=0 while cash and fees were still unknown.
            if self._confirmed_ioc_exit_should_abort_before_reconcile():
                return summary
            logger.info(
                "AUTO-EXIT submitted; reconciling cash, fees, and inventory before new quotes."
            )
            (
                balance,
                portfolio_val,
                positions,
                resting_orders,
                fills_after_exit,
                settles_after_exit,
            ) = self._reconcile_account()
            summary.balance_dollars = balance
            summary.portfolio_value_dollars = portfolio_val
            summary.fills_reconciled += int(fills_after_exit or 0)
            if settles_after_exit:
                summary.settlements_reconciled = int(settles_after_exit)
            if not self._last_reconciliation_ok:
                logger.error(
                    "Aborting new quotes after auto-exit due to failed reconciliation: %s",
                    self._last_reconciliation_error,
                )
                return summary
            active_resting = list(resting_orders)
            rebuilt = self._open_exposure_maps(
                positions=positions,
                active_resting=active_resting,
                ticker_region=_ticker_region,
                ticker_event_and_city_day=_ticker_event_and_city_day,
            )
            resting_tickers = rebuilt["resting_tickers"]
            resting_by_ticker = rebuilt["resting_by_ticker"]
            pos_qty_by_ticker = rebuilt["pos_qty_by_ticker"]
            exposure_by_ticker = rebuilt["exposure_by_ticker"]
            exposure_by_region = rebuilt["exposure_by_region"]
            exposure_by_event = rebuilt["exposure_by_event"]
            exposure_by_city_day = rebuilt["exposure_by_city_day"]
            total_exposure = float(rebuilt["total_exposure"])
            live_equity = round(balance + portfolio_val, 4)
            account_equity = max(live_equity, balance, 10.0)
            effective_max_exposure = min(
                self.settings.safety.max_open_exposure_dollars,
                round(0.95 * account_equity, 2),
            )
            hourly_orders_used = self.storage.count_demo_orders_last_hour(
                trading_env=self._trading_env
            )

        # --- Step C: Build Entry Proposals (Real-World Event-Normalized Shrunk Posterior vs Traded Book) ---
        if mirror:
            # Replace only the entry book. No comparisons against a reference midpoint
            # or taker trades across venues. Exits still manage actual demo inventory.
            market_eval_records = public_makers.entry_records(market_eval_records)
            now_iso = datetime.now(timezone.utc).isoformat()
            if not use_prod_oracle:
                rw_shrunk_by_ticker, event_mid_sum_by_evt, by_evt_recs = _compute_rw_shrunk(market_eval_records)

        # Identify opening/adding maker orders (strictly excluding opposite-side $0-collateral
        # closing/TP orders on held positions, while STILL covering same-side partially filled
        # opening orders that consume collateral and remain exposed to adverse selection).
        pos_qty_by_ticker_live = {
            str(pos.get("ticker") or ""): (
                parse_float(pos.get("position_fp") or pos.get("position")) or 0.0
            )
            for pos in positions
        }

        # Real-World active resting-order hygiene: immediately cancel opening/adding makers that
        # turned toxic (<+0.5c EV against fresh shrunk fair value) or drifted >=3c behind touch
        # after 6m, freeing dead collateral while preserving FIFO priority for live top-of-book orders.
        if (
            not self.dry_run
            and not mirror
            and not use_prod_oracle
            and not self.settlement_only
            and self.demo_client is not None
            and active_resting
        ):
            opening_canceled = False
            for ro in list(active_resting):
                rtk = str(ro.get("ticker") or ro.get("market_ticker") or "")
                roid = str(ro.get("order_id") or "")
                ro_side = self._markout_side(ro)
                if (
                    not rtk
                    or not roid
                    or ro_side not in ("bid", "ask")
                    or self._resting_exit(ro, pos_qty_by_ticker_live.get(rtk, 0.0))
                ):
                    continue
                ro_px = parse_float(ro.get("yes_price_dollars") or ro.get("price"))
                mkt_cur = demo_market_by_ticker.get(rtk) or {}
                cur_bid = parse_float(mkt_cur.get("yes_bid_dollars"))
                cur_ask = parse_float(mkt_cur.get("yes_ask_dollars"))
                age_m = _order_age_minutes(ro.get("created_time"), now)
                cancel_why = self._d0_opening_obs_stale_reason(rtk, now)
                if (not cancel_why and ro_px is not None
                        and resting_entries.get(roid) == (rtk, ro_side, ro_px)):
                    segment = classify_strategy_segment(
                        series_ticker=rtk.split("-", 1)[0], side=ro_side, limit_price=ro_px,
                    )
                    throttle = self.markout_monitor.entry_throttle(
                        segment, price=ro_px, alpha=policy.pooled_feedback,
                        sizing_only=full_alpha,
                        include_fill_ids=entry_ids, loss_bounds=loss_bounds,
                        now=now, cooldown_probe_hours=2.0,
                    )
                    if throttle.size_multiplier <= 0:
                        cancel_why = f"Markout disabled opening segment {throttle.segment}"
                if not cancel_why:
                    cancel_why = self._opening_order_stale_or_toxic_reason(
                        side=ro_side,
                        order_yes_price=ro_px,
                        fair_prob_yes=rw_shrunk_by_ticker.get(rtk),
                        best_yes_bid=cur_bid,
                        best_yes_ask=cur_ask,
                        age_minutes=age_m,
                    )
                if not cancel_why:
                    continue
                try:
                    order_receipts.cancel_observed(self.demo_client, ro)
                    summary.orders_canceled += 1
                    opening_canceled = True
                    self.storage.upsert_demo_order(
                        {
                            "order_id": roid,
                            "client_order_id": ro.get("client_order_id"),
                            "market_ticker": rtk,
                            "side": ro_side,
                            "price": ro_px or 0.0,
                            "count": parse_float(ro.get("initial_count_fp") or ro.get("count")) or 0.0,
                            "fill_count": parse_float(ro.get("fill_count_fp") or ro.get("fill_count")) or 0.0,
                            "remaining_count": 0.0,
                            "status": "canceled",
                            "canceled_reason": cancel_why,
                        },
                        trading_env=self._trading_env,
                    )
                    logger.info("Canceled stale/toxic opening order %s on %s: %s", roid, rtk, cancel_why)
                    cancel_evt, cancel_cd = _ticker_event_and_city_day(rtk)
                    total_exposure = self._release_canceled_resting_exposure(
                        ro,
                        active_resting=active_resting,
                        resting_by_ticker=resting_by_ticker,
                        resting_tickers=resting_tickers,
                        total_exposure=total_exposure,
                        exposure_by_ticker=exposure_by_ticker,
                        exposure_by_region=exposure_by_region,
                        exposure_by_event=exposure_by_event,
                        exposure_by_city_day=exposure_by_city_day,
                        ticker_region=_ticker_region(rtk),
                        event_key=cancel_evt,
                        city_day_key=cancel_cd,
                    )
                except Exception as exc:
                    logger.warning("Unconfirmed stale/toxic opening cancel on %s: %s", rtk, exc)
                    # Cancellation acknowledgment or a raced fill cannot prove the final fill count.
                    if self._unconfirmed_cancel_should_abort():
                        return summary
                    continue
            if opening_canceled:
                # Confirmed cancels already released reserved principal. Keep evaluating
                # so exits and replacement quotes are not delayed a full cycle
                # (live SAN 3c-behind cancel at 22:07Z finished with markets_evaluated=0).
                logger.info(
                    "Confirmed stale/toxic opening cancel released headroom; continuing this cycle."
                )

        if self._fill_wakeup and self._fill_wakeup.pending:
            return summary
        unfilled_opening_orders: list[tuple[dict[str, Any], float, str, str]] = []
        reclaimable_maker_exposure = 0.0
        for ro in active_resting:
            rtk = str(ro.get("ticker") or ro.get("market_ticker") or "")
            if not rtk or self._resting_exit(ro, pos_qty_by_ticker_live.get(rtk, 0.0)):
                continue
            r_exp = resting_principal(ro)
            r_reg = _ticker_region(rtk)
            unfilled_opening_orders.append((ro, r_exp, rtk, r_reg))
            reclaimable_maker_exposure += r_exp

        eval_total_exposure = max(0.0, total_exposure - reclaimable_maker_exposure)

        all_proposals: list[TradeProposal] = []
        dv_by_ticker: dict[str, float] = {}
        cur_vol_by_ticker: dict[str, float] = {}
        decision_meta_by_ticker: dict[str, dict[str, Any]] = {}
        quarantined_stations = get_quarantined_stations(self.storage.conn)
        use_rolling_mid = (
            bool(getattr(self, "_enforce_rolling_mid_window", True))
            and not mirror
            and int(getattr(self.settings, "mid_lookback_minutes", 30) or 0) > 0
        )
        if use_rolling_mid:
            self._hydrate_mid_history(now)
        d0_max_obs_age: float | None = (
            float(self.settings.d0_max_obs_age_minutes)
            if (
                bool(getattr(self, "_enforce_d0_obs_freshness", True))
                and not mirror
                and int(getattr(self.settings, "d0_max_obs_age_minutes", 0) or 0) > 0
            )
            else None
        )
        obs_age_by_station: dict[str, float | None] = {}
        obs_age_limit_by_station: dict[str, float | None] = {}
        # Live-informed alpha quotes one maker rung; other modes keep the env ladder.
        alpha_cfg = policy.quote_config(self.settings, account_equity)
        effective_ladder_levels = alpha_cfg.ladder_levels
        alpha_seg_by_ticker: dict[str, str] = {}
        for rec in market_eval_records:
            m = rec["market"]
            tk = str(m["ticker"])
            st = rec["series_ticker"]
            evt = rec["event_ticker"]
            icao = rec["station_icao"]
            if icao.upper() in quarantined_stations:
                logger.warning(
                    "QUARANTINED STATION BLOCK skipped %s (%s): station flagged by settlement discrepancy auditor",
                    tk,
                    icao,
                )
                continue
            reg = get_station_region(icao)
            y_bid = parse_float(m.get("yes_bid_dollars"))
            y_ask = parse_float(m.get("yes_ask_dollars"))
            y_bid_sz = parse_float(m.get("yes_bid_size_fp"))
            y_ask_sz = parse_float(m.get("yes_ask_size_fp"))
            prev_mid = self._prev_mids.get(tk)
            win_min_mid, win_max_mid = (
                self._get_mid_window_bounds(tk, now) if use_rolling_mid else (None, None)
            )
            pref = prod_ref_map.get(tk) if use_prod_oracle else None

            if use_prod_oracle:
                p_fair = self._blend_bayesian_fair_prob(
                    rec["p_weather"], pref, is_post_cutoff=rec["is_post_cut"]
                )
            else:
                # Real-World Mode: Kolmogorov event-normalized log-odds pooling strictly toward
                # the TRADED event's own books (zero external peeking!).
                p_fair = rw_shrunk_by_ticker.get(
                    tk,
                    shrink_prob_with_traded_book(
                        p_weather=rec["p_weather"],
                        traded_bid=y_bid,
                        traded_ask=y_ask,
                        has_highres_nwp=rec["has_highres"],
                        obs_physically_locked=rec["is_phys_locked"],
                    ),
                )

            station_obs_age: float | None = None
            station_d0_max_obs_age = d0_max_obs_age
            if d0_max_obs_age is not None:
                if icao not in obs_age_by_station:
                    obs_age_by_station[icao] = self._get_latest_station_obs_age_minutes(icao, now)
                    obs_age_limit_by_station[icao] = self._d0_obs_age_limit_for_station(
                        icao, now, d0_max_obs_age
                    )
                station_obs_age = obs_age_by_station[icao]
                station_d0_max_obs_age = obs_age_limit_by_station.get(icao, d0_max_obs_age)

            if not mirror and self._is_ticker_in_autoexit_cooldown(tk, now):
                prop = TradeProposal(
                    market_ticker=tk,
                    series_ticker=st,
                    event_ticker=evt,
                    station_icao=icao,
                    region=reg,
                    target_date_lst=rec["target_date_lst"],
                    model_prob=round(p_fair, 5),
                    yes_bid=y_bid,
                    yes_ask=y_ask,
                    action="SKIP",
                    side=None,
                    is_maker=True,
                    limit_price=None,
                    contracts=0,
                    fair_edge=0.0,
                    fee_estimate=0.0,
                    net_ev_per_contract=0.0,
                    max_loss_dollars=0.0,
                    reason="Post-autoexit cooldown active (preventing re-entry whipsaw).",
                )
            elif use_live_informed_alpha:
                prop, alpha_seg = evaluate_alpha_opportunity(
                    market_ticker=tk,
                    series_ticker=st,
                    event_ticker=evt,
                    station_icao=icao,
                    target_date_lst=rec["target_date_lst"],
                    model_prob_yes=p_fair,
                    yes_bid=y_bid,
                    yes_ask=y_ask,
                    close_time_iso=m.get("close_time"),
                    fee_type=rec["fee_type"],
                    fee_multiplier=rec["fee_mult"],
                    bankroll_dollars=account_equity,
                    current_region_exposure=exposure_by_region[reg],
                    current_total_exposure=eval_total_exposure,
                    max_open_exposure_dollars=effective_max_exposure,
                    max_contracts_per_order=self.settings.safety.max_contracts_per_order,
                    cfg=self.settings.strategy,
                    alpha_cfg=alpha_cfg,
                    has_existing_position_or_order=(tk in resting_tickers),
                    current_market_exposure=exposure_by_ticker[tk],
                    now=now,
                    tz_name=rec["tz_name"],
                    model_sample_count=rec["sample_count"],
                    obs_physically_locked=rec["is_phys_locked"],
                    event_mid_sum=event_mid_sum_by_evt.get(evt),
                    raw_model_prob_yes=rec["p_weather"],
                    yes_bid_size=y_bid_sz,
                    yes_ask_size=y_ask_sz,
                    prev_mid_price=prev_mid,
                    window_min_mid_price=win_min_mid,
                    window_max_mid_price=win_max_mid,
                    obs_is_dsm_confirmed=bool(rec.get("is_dsm_confirmed", False)),
                    latest_obs_age_minutes=station_obs_age,
                    max_d0_obs_age_minutes=station_d0_max_obs_age,
                    already_recalibrated_rain=(st.upper() == "KXRAIN" and tk in rw_shrunk_by_ticker),
                )
                prop = self._screen_alpha_entry(prop)
                if prop.action != "SKIP":
                    alpha_seg_by_ticker[tk] = alpha_seg
            else:
                prop = evaluate_market_opportunity(
                    market_ticker=tk,
                    series_ticker=st,
                    event_ticker=evt,
                    station_icao=icao,
                    target_date_lst=rec["target_date_lst"],
                    model_prob_yes=p_fair,
                    yes_bid=y_bid,
                    yes_ask=y_ask,
                    close_time_iso=m.get("close_time"),
                    fee_type=rec["fee_type"],
                    fee_multiplier=rec["fee_mult"],
                    bankroll_dollars=account_equity,
                    current_region_exposure=exposure_by_region[reg],
                    current_total_exposure=eval_total_exposure,
                    max_open_exposure_dollars=effective_max_exposure,
                    max_contracts_per_order=self.settings.safety.max_contracts_per_order,
                    cfg=self.settings.strategy,
                    has_existing_position_or_order=(tk in resting_tickers or
                        (mirror and (tk in resting_by_ticker or pos_qty_by_ticker.get(tk, 0) != 0))),
                    current_market_exposure=exposure_by_ticker[tk],
                    now=now,
                    tz_name=rec["tz_name"],
                    model_sample_count=rec["sample_count"],
                    prod_bid=pref[0] if pref else None,
                    prod_ask=pref[1] if pref else None,
                    obs_physically_locked=rec["is_phys_locked"],
                    event_mid_sum=event_mid_sum_by_evt.get(evt) if not use_prod_oracle else None,
                    raw_model_prob_yes=rec["p_weather"] if not use_prod_oracle else None,
                    yes_bid_size=y_bid_sz,
                    yes_ask_size=y_ask_sz,
                    prev_mid_price=prev_mid,
                    window_min_mid_price=win_min_mid,
                    window_max_mid_price=win_max_mid,
                    obs_is_dsm_confirmed=bool(rec.get("is_dsm_confirmed", False)),
                    max_clip_contracts=(
                        self.settings.strategy.max_clip_contracts_per_level
                        if self.settings.strategy.enable_scaled_channels or mirror
                        else None
                    ),
                    allow_real_world_taker=self._allow_real_world_taker,
                    latest_obs_age_minutes=station_obs_age,
                    max_d0_obs_age_minutes=station_d0_max_obs_age,
                )
            if y_bid is not None and y_ask is not None and 0.0 <= y_bid <= y_ask <= 1.0:
                cur_mid_val = 0.5 * (y_bid + y_ask)
                self._prev_mids[tk] = cur_mid_val
                if use_rolling_mid and not (y_bid <= 0.0 and y_ask >= 1.0):
                    self._record_mid_sample(tk, now, cur_mid_val)
            cur_vol = parse_float(m.get("volume_fp") or m.get("volume"))
            prev_vol = self._prev_vols.get(tk)
            if cur_vol is not None:
                cur_vol_by_ticker[tk] = cur_vol
                if prev_vol is not None:
                    dv_by_ticker[tk] = max(0.0, cur_vol - prev_vol)
                self._prev_vols[tk] = cur_vol
            if prop.action != "SKIP":
                decision_meta_by_ticker[tk] = {
                    "raw_model_prob": round(float(rec["p_weather"]), 5),
                    "shrunk_model_prob": round(float(p_fair), 5),
                    "event_mid_sum": round(float(event_mid_sum_by_evt[evt]), 4) if evt in event_mid_sum_by_evt else None,
                    "obs_physically_locked": bool(rec["is_phys_locked"]),
                    "obs_is_dsm_confirmed": bool(rec.get("is_dsm_confirmed", False)),
                    "has_highres": bool(rec["has_highres"]),
                    "latest_obs_age_minutes": round(float(station_obs_age), 2) if station_obs_age is not None else None,
                    "yes_bid_size": y_bid_sz,
                    "yes_ask_size": y_ask_sz,
                    "prev_mid": round(float(prev_mid), 4) if prev_mid is not None else None,
                    "window_min_mid": round(float(win_min_mid), 4) if win_min_mid is not None else None,
                    "window_max_mid": round(float(win_max_mid), 4) if win_max_mid is not None else None,
                    "dv_prev": round(float(dv_by_ticker.get(tk, 0.0)), 2),
                    "cur_vol": round(float(cur_vol), 2) if cur_vol is not None else None,
                }
            all_proposals.append(prop)

        # Rank actionable proposals: confirmed immediate TAKER fills FIRST by activity-weighted ROC,
        # so active liquid markets with high edge get funded before idle wide-spread quotes!
        actionable = [p for p in all_proposals if p.action != "SKIP"]
        skips = [p for p in all_proposals if p.action == "SKIP"]

        def _roc_score(p: TradeProposal) -> float:
            px = float(p.limit_price or 0.5)
            if use_live_informed_alpha and p.side in ("bid", "ask"):
                return score_alpha_proposal(
                    fair_prob_yes=p.model_prob,
                    side=p.side,
                    limit_price=px,
                    series_ticker=p.series_ticker,
                    segment=alpha_seg_by_ticker.get(p.market_ticker, ""),
                    dv_prev=dv_by_ticker.get(p.market_ticker, 0.0),
                    alpha_cfg=alpha_cfg,
                )
            cost_pc = px if p.side == "bid" else max(1.0 - px, 0.05)
            win_p = p.model_prob if p.side == "bid" else (1.0 - p.model_prob)
            roc = p.net_ev_per_contract / max(cost_pc, 0.05)
            dv_bonus = min(3.0, math.log1p(dv_by_ticker.get(p.market_ticker, 0.0)))
            vol_bonus = min(2.0, 0.25 * math.log1p(cur_vol_by_ticker.get(p.market_ticker, 0.0)))
            act_mult = 1.0 + max(dv_bonus, vol_bonus)
            return roc * (1.0 + 0.5 * win_p) * act_mult

        actionable.sort(key=lambda p: (1 if p.is_maker else 0, -_roc_score(p)))

        summary.markets_evaluated = len(all_proposals)

        # Audit-log SKIP decisions
        for p in skips:
            self.storage.insert_trade_decision(
                {
                    "decision_ts": now_iso,
                    "market_ticker": p.market_ticker,
                    "series_ticker": p.series_ticker,
                    "event_ticker": p.event_ticker,
                    "station_icao": p.station_icao,
                    "region": p.region,
                    "target_date_lst": p.target_date_lst,
                    "model_prob": p.model_prob,
                    "yes_bid": p.yes_bid,
                    "yes_ask": p.yes_ask,
                    "fair_edge": p.fair_edge,
                    "fee_estimate": p.fee_estimate,
                    "net_ev_per_contract": p.net_ev_per_contract,
                    "action": p.action,
                    "side": p.side,
                    "is_maker": 1 if p.is_maker else 0,
                    "limit_price": p.limit_price,
                    "contracts": p.contracts,
                    "max_loss_dollars": p.max_loss_dollars,
                    "reason": ("PUBLIC_MAKER " if mirror else "") + p.reason,
                    "order_id": None,
                    "dry_run": 1 if self.dry_run else 0,
                    "inputs_json": None,
                }
            )

        # Execute (or dry-run log) ranked actionable proposals while updating live regional/total budgets.
        maker_submitted_this_cycle = 0
        max_makers_per_cycle, max_total_resting = self._maker_quote_limits(
            full_alpha=full_alpha, use_prod_oracle=use_prod_oracle,
            total_exposure=total_exposure, effective_max_exposure=effective_max_exposure,
            ladder_levels=effective_ladder_levels,
        )
        # Only count OPENING/ADDING maker orders against max_total_resting so $0-collateral passive
        # closing orders on held positions never starve out new $0-fee opening maker quotes!
        current_resting_count = sum(
            1
            for ro in active_resting
            if not self._resting_exit(
                ro,
                pos_qty_by_ticker_live.get(str(ro.get("ticker") or ro.get("market_ticker") or ""), 0.0),
            )
        )

        def _refine_taker_l2(
            prop: TradeProposal,
            *,
            rem_mkt_budget: float,
            rem_reg_budget: float,
            rem_tot_budget: float,
            rem_cash_budget: float,
        ) -> tuple[int, float, float, float] | None:
            """Check live L2 orderbook before firing a TAKER IOC order.

            Returns `(contracts, sweep_limit_price, max_loss_dollars, model_probability)` or `None` if liquidity vanished.
            Walks up to 5 book levels to capture all +EV depth in 1 single IOC order with price improvement.
            """
            if self.dry_run:
                return (prop.contracts, float(prop.limit_price or 0.5), prop.max_loss_dollars, prop.model_prob)
            try:
                ob = self.demo_public.get_orderbook(prop.market_ticker, depth=5)
            except Exception:
                return (prop.contracts, float(prop.limit_price or 0.5), prop.max_loss_dollars, prop.model_prob)

            fee_type, fee_mult = series_fee_map.get(prop.series_ticker, ("quadratic", 1.0))
            is_phys_locked = bool(phys_locked_by_ticker.get(prop.market_ticker, False))

            pref: tuple[float, float] | None = None
            has_tight_pref = False
            pmid: float | None = None
            live_book_spread = (
                (ob.best_yes_ask - ob.best_yes_bid)
                if (ob.best_yes_bid is not None and ob.best_yes_ask is not None)
                else 1.0
            )
            eff_model_prob = prop.model_prob

            if use_prod_oracle:
                pref = prod_ref_map.get(prop.market_ticker)
                try:
                    live_pm = self.prod_public.get_market(prop.market_ticker)
                    lpb = parse_float(live_pm.get("yes_bid_dollars"))
                    lpa = parse_float(live_pm.get("yes_ask_dollars"))
                    if lpb is not None and lpa is not None and 0.0 <= lpb <= lpa <= 1.0 and (lpb > 0.0 or lpa < 1.0):
                        pref = (lpb, lpa)
                except Exception:
                    pass
                has_tight_pref = pref is not None and (pref[1] - pref[0]) <= 0.12
                pmid = 0.5 * (pref[0] + pref[1]) if has_tight_pref and pref is not None else None
                if has_tight_pref and pref is not None:
                    eff_model_prob = self._blend_bayesian_fair_prob(
                        prop.model_prob,
                        pref,
                        is_post_cutoff=(pref[1] - pref[0]) <= 0.05,
                    )
            else:
                quote_moved = (
                    (prop.yes_bid is not None and ob.best_yes_bid is not None and abs(ob.best_yes_bid - prop.yes_bid) > 0.015)
                    or (prop.yes_ask is not None and ob.best_yes_ask is not None and abs(ob.best_yes_ask - prop.yes_ask) > 0.015)
                    or (ob.best_yes_bid is None) != (prop.yes_bid is None)
                    or (ob.best_yes_ask is None) != (prop.yes_ask is None)
                )
                raw_pw = pure_model_prob_by_ticker.get(prop.market_ticker)
                if quote_moved and raw_pw is not None:
                    eff_model_prob = shrink_prob_with_traded_book(
                        p_weather=raw_pw,
                        traded_bid=ob.best_yes_bid,
                        traded_ask=ob.best_yes_ask,
                        has_highres_nwp=has_highres_by_ticker.get(prop.market_ticker, False),
                        obs_physically_locked=is_phys_locked,
                    )
                if ob.best_yes_bid is not None and ob.best_yes_ask is not None and live_book_spread <= 0.12:
                    pmid = 0.5 * (ob.best_yes_bid + ob.best_yes_ask)
            budget = min(rem_mkt_budget, rem_reg_budget, rem_tot_budget, max(rem_cash_budget - 0.50, 0.0))
            if budget < 0.25:
                return None
            max_cts = self.settings.safety.max_contracts_per_order
            raw_ob = ob.raw_orderbook or {}
            fp_ob = raw_ob.get("orderbook_fp") or raw_ob.get("orderbook") or raw_ob

            if prop.side == "bid":
                if not is_phys_locked and pmid is not None and pmid < 0.12:
                    return None
                levels = fp_ob.get("no_dollars") or []
                total_qty = 0
                worst_px: float | None = None
                for lvl in reversed(levels):
                    no_px = parse_float(lvl[0])
                    sz = parse_float(lvl[1]) or 0.0
                    if no_px is None or sz < 1.0:
                        continue
                    yes_ask = round(1.0 - no_px, 2)
                    if not (0.08 <= yes_ask <= 0.96):
                        break
                    if use_prod_oracle and pmid is not None and yes_ask > pmid - 0.03:
                        break
                    ev = net_ev_per_contract(
                        model_prob_yes=eff_model_prob,
                        yes_price=yes_ask,
                        side="bid",
                        contracts=1,
                        is_maker=False,
                        fee_type=fee_type,
                        fee_multiplier=fee_mult,
                    )
                    is_cross = has_tight_pref and pref is not None and yes_ask <= pref[0] - 0.03
                    if (is_cross or is_phys_locked) and eff_model_prob >= 0.90:
                        req_margin = min(self.settings.strategy.taker_safety_margin, 0.035)
                    elif not has_tight_pref and not is_phys_locked and live_book_spread > 0.12:
                        req_margin = max(self.settings.strategy.taker_safety_margin, 0.10)
                    else:
                        req_margin = self.settings.strategy.taker_safety_margin
                    if ev < req_margin:
                        break
                    lvl_budget = (
                        budget
                        if (((is_cross or is_phys_locked) and eff_model_prob >= 0.85) or ev >= 0.15)
                        else min(budget, prop.max_loss_dollars if not use_prod_oracle else max(prop.max_loss_dollars * 1.5, 6.0))
                    )
                    fee_1 = float(compute_fee(1, yes_ask, is_maker=False, fee_type=fee_type, fee_multiplier=fee_mult))
                    affordable = int(lvl_budget // (yes_ask + fee_1))
                    new_qty = min(max_cts, affordable, total_qty + int(sz))
                    if new_qty <= total_qty:
                        break
                    total_qty = new_qty
                    worst_px = yes_ask
                    if total_qty >= max_cts:
                        break
                if total_qty <= 0 or worst_px is None:
                    return None
                fee = float(compute_fee(total_qty, worst_px, is_maker=False, fee_type=fee_type, fee_multiplier=fee_mult))
                return (total_qty, worst_px, round(total_qty * worst_px + fee, 4), eff_model_prob)
            else:
                if not is_phys_locked and pmid is not None and pmid > 0.88:
                    return None
                levels = fp_ob.get("yes_dollars") or []
                total_qty = 0
                worst_px = None
                for lvl in reversed(levels):
                    yes_bid = parse_float(lvl[0])
                    sz = parse_float(lvl[1]) or 0.0
                    if yes_bid is None or sz < 1.0:
                        continue
                    yes_bid = round(yes_bid, 2)
                    if not (0.04 <= yes_bid <= 0.92):
                        break
                    if use_prod_oracle and pmid is not None and yes_bid < pmid + 0.03:
                        break
                    ev = net_ev_per_contract(
                        model_prob_yes=eff_model_prob,
                        yes_price=yes_bid,
                        side="ask",
                        contracts=1,
                        is_maker=False,
                        fee_type=fee_type,
                        fee_multiplier=fee_mult,
                    )
                    is_cross = has_tight_pref and pref is not None and yes_bid >= pref[1] + 0.03
                    if (is_cross or is_phys_locked) and (1.0 - eff_model_prob) >= 0.90:
                        req_margin = min(self.settings.strategy.taker_safety_margin, 0.035)
                    elif not has_tight_pref and not is_phys_locked and live_book_spread > 0.12:
                        req_margin = max(self.settings.strategy.taker_safety_margin, 0.10)
                    else:
                        req_margin = self.settings.strategy.taker_safety_margin
                    if ev < req_margin:
                        break
                    cost_pc = round(1.0 - yes_bid, 4)
                    lvl_budget = (
                        budget
                        if (((is_cross or is_phys_locked) and (1.0 - eff_model_prob) >= 0.85) or ev >= 0.15)
                        else min(budget, prop.max_loss_dollars if not use_prod_oracle else max(prop.max_loss_dollars * 1.5, 6.0))
                    )
                    fee_1 = float(compute_fee(1, yes_bid, is_maker=False, fee_type=fee_type, fee_multiplier=fee_mult))
                    affordable = int(lvl_budget // (cost_pc + fee_1))
                    new_qty = min(max_cts, affordable, total_qty + int(sz))
                    if new_qty <= total_qty:
                        break
                    total_qty = new_qty
                    worst_px = yes_bid
                    if total_qty >= max_cts:
                        break
                if total_qty <= 0 or worst_px is None:
                    return None
                cost_pc = round(1.0 - worst_px, 4)
                fee = float(compute_fee(total_qty, worst_px, is_maker=False, fee_type=fee_type, fee_multiplier=fee_mult))
                return (total_qty, worst_px, round(total_qty * cost_pc + fee, 4), eff_model_prob)

        for item in recycle_pool:
            rtk = str(item["ticker"])
            p_shrunk_yes = rw_shrunk_by_ticker.get(rtk)
            if p_shrunk_yes is not None:
                item["shrunk_hold_val"] = p_shrunk_yes if item["is_yes"] else (1.0 - p_shrunk_yes)

        for p in actionable:
            if self._fill_wakeup and self._fill_wakeup.pending:
                return summary
            if getattr(self, "_full_strategy", False) and self._snapshot_too_old():
                self._record_dropped_actionable_proposal(
                    p, decision_ts=now_iso, reason="Account snapshot expired. Reprice on the next scan."
                )
                continue
            if p.is_maker and entry_ids is None:
                self._record_dropped_actionable_proposal(
                    p, decision_ts=now_iso, reason="Maker entry feedback unavailable."
                )
                continue
            if p.is_maker and (maker_submitted_this_cycle >= max_makers_per_cycle or current_resting_count >= max_total_resting):
                # Live HOU T49 / SEA D0 proposals vanished from cycle 55 with no SKIP row.
                self._record_dropped_actionable_proposal(
                    p,
                    decision_ts=now_iso,
                    reason=(
                        "Skipped maker after cycle quote cap "
                        f"(submitted={maker_submitted_this_cycle}/{max_makers_per_cycle}, "
                        f"resting={current_resting_count}/{max_total_resting})."
                    ),
                )
                continue
            rem_mkt = self.settings.strategy.max_dollars_per_trade - exposure_by_ticker[p.market_ticker]
            is_phys_lock_bond = bool(phys_locked_by_ticker.get(p.market_ticker, False)) and (
                p.model_prob >= 0.95 or p.model_prob <= 0.05
            )
            eff_reg_cap = (
                self.settings.strategy.max_region_exposure_dollars * 2.0
                if is_phys_lock_bond
                else self.settings.strategy.max_region_exposure_dollars
            )
            rem_reg = eff_reg_cap - exposure_by_region[p.region]
            rem_tot = effective_max_exposure - total_exposure
            p_evt_key = self._event_exposure_key(
                p.market_ticker,
                event_ticker=p.event_ticker,
                series_ticker=p.series_ticker,
            )
            p_city_day = (p.station_icao.upper(), p.target_date_lst) if (p.station_icao and p.target_date_lst) else None
            if self.settings.enable_diversified_maker and not is_phys_lock_bond:
                max_evt_cap = round(
                    float(self.settings.diversified_max_event_exposure_pct) * account_equity, 2
                )
                max_cd_cap = round(
                    float(self.settings.diversified_max_city_day_exposure_pct) * account_equity, 2
                )
                rem_evt = max(0.0, max_evt_cap - exposure_by_event[p_evt_key])
                rem_cd = (
                    max(0.0, max_cd_cap - exposure_by_city_day[p_city_day])
                    if p_city_day is not None
                    else math.inf
                )
            else:
                rem_evt = math.inf
                rem_cd = math.inf

            # Smart Collateral Preemption: if a high-EV immediate TAKER (>= +12c/ct) is starved
            # by unfilled passive opening makers (not closing/TP orders), cancel those opening
            # makers first to reclaim cash & global exposure budget immediately!
            if (
                not p.is_maker
                and not self.dry_run
                and p.net_ev_per_contract >= 0.12
                and rem_mkt >= 2.0
                and rem_reg >= 2.0
                and unfilled_opening_orders
                and hourly_orders_used < self.settings.safety.max_orders_per_hour
                and (rem_tot < min(p.max_loss_dollars, 4.0) or balance < min(p.max_loss_dollars + 0.50, 4.50))
            ):
                needed_exp = max(min(p.max_loss_dollars, rem_mkt, rem_reg) - rem_tot, 0.0)
                needed_cash = max(min(p.max_loss_dollars, rem_mkt, rem_reg) + 0.50 - balance, 0.0)
                target_free = max(needed_exp, needed_cash)
                freed = 0.0
                for ro, r_exp, rtk, r_reg in list(unfilled_opening_orders):
                    if freed >= target_free:
                        break
                    roid = str(ro.get("order_id") or "")
                    if not roid:
                        continue
                    try:
                        order_receipts.cancel_observed(self.demo_client, ro)
                        self.storage.upsert_demo_order(
                            {
                                "order_id": roid,
                                "client_order_id": ro.get("client_order_id"),
                                "market_ticker": rtk,
                                "side": str(ro.get("book_side") or ro.get("side") or "bid"),
                                "price": parse_float(ro.get("yes_price_dollars") or ro.get("price")) or 0.0,
                                "count": parse_float(ro.get("initial_count_fp") or ro.get("count")) or 0.0,
                                "fill_count": parse_float(ro.get("fill_count_fp") or ro.get("fill_count")) or 0.0,
                                "remaining_count": 0.0,
                                "status": "canceled",
                                "canceled_reason": f"Preempted for high-EV TAKER {p.market_ticker} (+{p.net_ev_per_contract:.2f}/ct)",
                            },
                            trading_env=self._trading_env,
                        )
                        summary.orders_canceled += 1
                        freed += r_exp
                    except Exception as exc:
                        logger.warning("Preemption cancellation uncertain: %s", exc)
                        return summary
                if freed:
                    # Wait for a fresh balance and positions after any cancellation.
                    # Released exposure is not a credit to available cash.
                    return summary

            # Opportunistic Capital Recycling: if a verified high-ROI immediate TAKER (>= +45% ROI,
            # >= +15c/ct, >= 3 live L2 contracts) is still starved by cash/total exposure, liquidate
            # low-remaining-ROI (<= +12%, non-locked) open holdings into live top-of-book bids!
            if (
                not p.is_maker
                and not self.dry_run
                and self.demo_client is not None
                and p.net_ev_per_contract >= 0.15
                and rem_mkt >= 2.0
                and rem_reg >= 2.0
                and recycle_pool
                and hourly_orders_used + 2 <= self.settings.safety.max_orders_per_hour
                and (rem_tot < min(p.max_loss_dollars, 4.0) or balance < min(p.max_loss_dollars + 0.50, 4.50))
            ):
                probe = _refine_taker_l2(
                    p,
                    rem_mkt_budget=rem_mkt,
                    rem_reg_budget=rem_reg,
                    rem_tot_budget=max(rem_tot, 15.0),
                    rem_cash_budget=max(balance, 15.0),
                )
                if probe is not None:
                    probe_cts, probe_px, probe_cost, _ = probe
                    p_ft, p_fm = series_fee_map.get(p.series_ticker, ("quadratic", 1.0))
                    probe_cost_pc = probe_px if p.side == "bid" else max(1.0 - probe_px, 0.05)
                    probe_ev = net_ev_per_contract(
                        model_prob_yes=p.model_prob,
                        yes_price=probe_px,
                        side=p.side,
                        contracts=1,
                        is_maker=False,
                        fee_type=p_ft,
                        fee_multiplier=p_fm,
                    )
                    probe_roi = probe_ev / probe_cost_pc
                    if probe_cts >= 3 and probe_ev >= 0.15 and probe_roi >= 0.45 and probe_cost >= 1.50:
                        needed_exp = max(min(probe_cost, rem_mkt, rem_reg) - rem_tot, 0.0)
                        needed_cash = max(min(probe_cost, rem_mkt, rem_reg) + 0.50 - balance, 0.0)
                        target_free = max(needed_exp, needed_cash)
                        cands = select_capital_recycle_candidates(
                            recycle_pool,
                            target_ticker=p.market_ticker,
                            target_roi=probe_roi,
                            max_contracts_per_order=self.settings.safety.max_contracts_per_order,
                        )
                        # At most one liquidation before reassessing the original
                        # opportunity on fresh quotes, cash and positions.
                        for cand in cands[:1]:
                            if target_free <= 0:
                                break
                            ctk = str(cand["ticker"])
                            c_qty = int(cand["sell_qty"])
                            c_side = str(cand["exit_side"])
                            c_lim = float(cand["limit_yes"])
                            c_net = float(cand["net_exit_val"])
                            # Guarded 1c IOC tick cushion: Kalshi still gives exact price improvement
                            # at the top bid, while avoiding 0-fill misses if a thin top quote flickers
                            # by 1c into deep L2 liquidity (only applied if 1c-worse ROI still passes).
                            c_exec_lim = c_lim
                            c_alt_net = c_net - 0.01
                            if c_alt_net >= 0.20:
                                alt_roi = (float(cand["eff_hold_val"]) - c_alt_net) / c_alt_net
                                if alt_roi <= 0.12 and probe_roi >= alt_roi + 0.40:
                                    c_exec_lim = (
                                        round(max(0.02, c_lim - 0.01), 2)
                                        if bool(cand["is_yes"])
                                        else round(min(0.98, c_lim + 0.01), 2)
                                    )
                            # Cancel any resting closing order on ctk before sending reduce_only IOC
                            for ro in list(resting_by_ticker.get(ctk, [])):
                                roid = str(ro.get("order_id") or "")
                                if not roid:
                                    continue
                                try:
                                    order_receipts.cancel_observed(self.demo_client, ro)
                                    self.storage.upsert_demo_order(
                                        {
                                            "order_id": roid,
                                            "client_order_id": ro.get("client_order_id"),
                                            "market_ticker": ctk,
                                            "side": str(ro.get("book_side") or ro.get("side") or c_side),
                                            "price": parse_float(ro.get("yes_price_dollars") or ro.get("price")) or 0.0,
                                            "count": parse_float(ro.get("initial_count_fp") or ro.get("count")) or 0.0,
                                            "fill_count": parse_float(ro.get("fill_count_fp") or ro.get("fill_count")) or 0.0,
                                            "remaining_count": 0.0,
                                            "status": "canceled",
                                            "canceled_reason": f"Capital recycle into {p.market_ticker} ({probe_roi*100:.0f}% ROI)",
                                        },
                                        trading_env=self._trading_env,
                                    )
                                    summary.orders_canceled += 1
                                except Exception as exc:
                                    logger.warning("Exit cancellation uncertain: %s", exc)
                                    return summary
                            resting_by_ticker[ctk] = []

                            exit_ctx = OrderSafetyContext(
                                contracts=c_qty,
                                order_max_loss_dollars=0.0,
                                current_open_exposure_dollars=0.0,
                                orders_placed_last_hour=hourly_orders_used,
                                realized_daily_loss_dollars=realized_loss_today,
                                is_reduce_only=True,
                            )
                            try:
                                resp = self._submit_order_idempotent(
                                    ticker=ctk,
                                    series_ticker=ctk.split("-", 1)[0],
                                    side=c_side,
                                    contracts=c_qty,
                                    yes_price=c_exec_lim,
                                    post_only=False,
                                    reduce_only=True,
                                    safety_ctx=exit_ctx,
                                    cycle_bucket=f"{cycle_bucket}-recycle",
                                )
                                hourly_orders_used += 1
                                summary.orders_submitted += 1
                                order_obj = resp.get("order") if isinstance(resp.get("order"), dict) else resp
                                fill_cnt = parse_float(order_obj.get("fill_count_fp") or order_obj.get("fill_count")) or 0.0
                                if fill_cnt > 0:
                                    summary.orders_filled_immediately += 1
                                logger.info(
                                    "CAPITAL-RECYCLE %s limit=%.2f filled=%.2f. Awaiting reconciliation.",
                                    ctk, c_exec_lim, fill_cnt,
                                )
                            except Exception as exc:
                                logger.warning("Capital recycle exit failed for %s: %s", ctk, exc)
                            return summary

            eff_contracts = p.contracts
            eff_limit = float(p.limit_price or 0.5)
            eff_max_loss = p.max_loss_dollars
            dispatch_probability = p.model_prob

            # Live post-fill markout feedback loop: automatically shrink or disable negative-markout segments.
            # Exclude historical taker fills (which cross spreads immediately) when evaluating passive maker segments.
            seg_name = classify_strategy_segment(
                series_ticker=p.series_ticker,
                side=str(p.side or "bid"),
                limit_price=eff_limit,
                obs_physically_locked=bool(phys_locked_by_ticker.get(p.market_ticker, False)),
                is_taker=(not p.is_maker),
            )
            seg_throttle = self.markout_monitor.entry_throttle(
                seg_name, price=eff_limit, alpha=policy.pooled_feedback and p.is_maker,
                sizing_only=full_alpha,
                include_fill_ids=entry_ids if p.is_maker else None,
                loss_bounds=loss_bounds if p.is_maker else None,
                now=now,
                cooldown_probe_hours=2.0,
            )
            seg_name = seg_throttle.segment
            if seg_throttle.status == "DISABLED" or seg_throttle.size_multiplier <= 0.0:
                logger.warning(
                    "MARKOUT AUTO-DISABLE skipped %s (%s): rolling markout=$%.4f/ct across %d fills",
                    p.market_ticker,
                    seg_name,
                    seg_throttle.mean_markout_dollars,
                    seg_throttle.sample_count,
                )
                self._record_dropped_actionable_proposal(
                    p,
                    decision_ts=now_iso,
                    reason=(
                        f"MARKOUT AUTO-DISABLE {seg_name}: rolling markout="
                        f"${seg_throttle.mean_markout_dollars:.4f}/ct across {seg_throttle.sample_count} fills."
                    ),
                )
                continue
            if seg_throttle.size_multiplier < 1.0:
                # Only the newer pooled feedback path waives the additional EV hurdle.
                extra_margin_blocks = self._markout_extra_margin_blocks(
                    use_live_informed_alpha=policy.pooled_feedback,
                    net_ev_per_contract=p.net_ev_per_contract,
                    extra_margin_dollars=seg_throttle.extra_margin_dollars,
                )
                if extra_margin_blocks:
                    logger.info(
                        "MARKOUT extra-margin skipped %s (%s): ev=$%.4f < $%.4f status=%s",
                        p.market_ticker,
                        seg_name,
                        p.net_ev_per_contract,
                        seg_throttle.extra_margin_dollars,
                        seg_throttle.status,
                    )
                    self._record_dropped_actionable_proposal(
                        p,
                        decision_ts=now_iso,
                        reason=(
                            f"MARKOUT extra-margin {seg_name}: ev=${p.net_ev_per_contract:.4f} "
                            f"< ${seg_throttle.extra_margin_dollars:.4f} ({seg_throttle.status})."
                        ),
                    )
                    continue
                scaled_cts = max(1, int(eff_contracts * seg_throttle.size_multiplier))
                if scaled_cts < eff_contracts:
                    ratio = scaled_cts / max(eff_contracts, 1)
                    eff_contracts = scaled_cts
                    eff_max_loss = round(eff_max_loss * ratio, 4)
                    logger.info(
                        "MARKOUT %s scaled %s to %dx (mult=%.2f, ev=$%.4f)",
                        seg_throttle.status,
                        p.market_ticker,
                        eff_contracts,
                        seg_throttle.size_multiplier,
                        p.net_ev_per_contract,
                    )

            after_feedback_contracts = eff_contracts
            if not p.is_maker and not self.dry_run:
                # Only query L2 orderbook if we have hourly order slots AND enough cash/exposure for >=1 contract
                min_1ct_cost = (eff_limit if p.side == "bid" else max(1.0 - eff_limit, 0.01)) + 0.02
                if (
                    hourly_orders_used < self.settings.safety.max_orders_per_hour
                    and min(rem_mkt, rem_reg, rem_tot, max(balance - 0.50, 0.0)) >= min_1ct_cost
                ):
                    refined = _refine_taker_l2(
                        p,
                        rem_mkt_budget=rem_mkt,
                        rem_reg_budget=rem_reg,
                        rem_tot_budget=rem_tot,
                        rem_cash_budget=balance,
                    )
                    if refined is None:
                        logger.info("Skipping TAKER on %s: live L2 depth vanished or repriced.", p.market_ticker)
                        self._record_dropped_actionable_proposal(
                            p,
                            decision_ts=now_iso,
                            reason="Skipped TAKER: live L2 depth vanished or repriced.",
                        )
                        continue
                    eff_contracts, eff_limit, eff_max_loss, dispatch_probability = refined
                    # Preserve hourly order slots (40/hr safety cap) for meaningful dollar-EV trades:
                    # avoid burning slots on 1-2 contract scraps or tiny top-ups to already-held tickers.
                    est_total_ev = eff_contracts * max(p.net_ev_per_contract, 0.0)
                    is_tiny_topup = (exposure_by_ticker[p.market_ticker] >= 1.0 and eff_contracts <= 2)
                    if is_tiny_topup or (hourly_orders_used >= 15 and est_total_ev < 0.25):
                        logger.info(
                            "Skipping low-slot-value TAKER on %s (%dx, total_ev=$%.2f, hourly=%d/%d).",
                            p.market_ticker,
                            eff_contracts,
                            est_total_ev,
                            hourly_orders_used,
                            self.settings.safety.max_orders_per_hour,
                        )
                        self._record_dropped_actionable_proposal(
                            p,
                            decision_ts=now_iso,
                            reason=(
                                f"Skipped low-slot-value TAKER ({eff_contracts}x, "
                                f"total_ev=${est_total_ev:.2f}, hourly={hourly_orders_used}/"
                                f"{self.settings.safety.max_orders_per_hour})."
                            ),
                        )
                        continue

            cash_reserve = float(self.settings.safety.min_cash_reserve_dollars)
            avail_budget = min(rem_mkt, rem_reg, rem_tot, rem_evt, rem_cd, max(balance - cash_reserve, 0.0))
            if p.is_maker and eff_max_loss > avail_budget + 1e-6 and avail_budget > 0.0:
                cost_pc = eff_limit if p.side == "bid" else max(1.0 - eff_limit, 0.01)
                resized_cts = self._resize_maker_for_budget(
                    eff_contracts,
                    cost_pc,
                    avail_budget,
                    enable_diversified_maker=bool(self.settings.enable_diversified_maker),
                )
                if resized_cts >= 1:
                    eff_contracts = resized_cts
                    eff_max_loss = round(resized_cts * cost_pc, 4)

            if (
                eff_max_loss > rem_mkt + 1e-6
                or eff_max_loss > rem_reg + 1e-6
                or eff_max_loss > rem_tot + 1e-6
                or eff_max_loss > rem_evt + 1e-6
                or eff_max_loss > rem_cd + 1e-6
                or eff_max_loss > max(balance - cash_reserve, 0.0) + 1e-6
            ):
                self.storage.insert_trade_decision(
                    {
                        "decision_ts": now_iso,
                        "market_ticker": p.market_ticker,
                        "series_ticker": p.series_ticker,
                        "event_ticker": p.event_ticker,
                        "station_icao": p.station_icao,
                        "region": p.region,
                        "target_date_lst": p.target_date_lst,
                        "model_prob": p.model_prob,
                        "yes_bid": p.yes_bid,
                        "yes_ask": p.yes_ask,
                        "fair_edge": p.fair_edge,
                        "fee_estimate": p.fee_estimate,
                        "net_ev_per_contract": p.net_ev_per_contract,
                        "action": "SKIP",
                        "side": p.side,
                        "is_maker": 1 if p.is_maker else 0,
                        "limit_price": p.limit_price,
                        "contracts": 0,
                        "max_loss_dollars": 0.0,
                        "reason": (
                            f"Skipped after higher-EV trades consumed budget "
                            f"(rem_region=${rem_reg:.2f}, rem_total=${rem_tot:.2f}"
                            + (
                                f", rem_event=${rem_evt:.2f}, rem_city_day=${rem_cd:.2f}"
                                if math.isfinite(rem_evt)
                                else ""
                            )
                            + ")."
                        ),
                        "order_id": None,
                        "dry_run": 1 if self.dry_run else 0,
                        "inputs_json": None,
                    }
                )
                continue

            safety_ctx = OrderSafetyContext(
                contracts=eff_contracts,
                order_max_loss_dollars=eff_max_loss,
                current_open_exposure_dollars=total_exposure,
                orders_placed_last_hour=hourly_orders_used,
                realized_daily_loss_dollars=realized_loss_today,
                current_market_exposure_dollars=exposure_by_ticker[p.market_ticker],
                is_reduce_only=False,
                data_stale_reason=data_stale_reason,
                intraday_drawdown_dollars=intraday_drawdown_today,
                reconciliation_failed_reason=self._last_reconciliation_error,
            )

            order_id: str | None = None
            final_action = p.action
            final_reason = p.reason
            if p.is_maker and not mirror:
                final_reason = self._maker_size_reason(
                    p.reason, proposed=p.contracts, after_feedback=after_feedback_contracts, final=eff_contracts,
                )
            expiry = None
            mirror_inputs = None
            if mirror:
                valid_until = station_deadlines.get((p.station_icao, p.target_date_lst))
                if valid_until is None or not public_makers.fresh_station(self.storage.conn, p, self.settings.safety):
                    logger.warning("Skipping %s due to stale station data", p.market_ticker)
                    self._record_dropped_actionable_proposal(
                        p,
                        decision_ts=now_iso,
                        reason="Skipped after stale station data.",
                    )
                    continue
                event = by_evt_recs[p.event_ticker]
                check = {}
                expiry = public_makers.confirm_ask(
                    p, demo_market_by_ticker[p.market_ticker],
                    self.settings.strategy.min_minutes_to_close,
                    self.settings.strategy.stale_order_minutes,
                    event=event, capture=check,
                )
                if expiry is None:
                    logger.info("Skipping %s after public maker recheck", p.market_ticker)
                    self._record_dropped_actionable_proposal(
                        p,
                        decision_ts=now_iso,
                        reason="Skipped after public maker recheck.",
                    )
                    continue
                try:
                    expiry = min(expiry, int(valid_until.timestamp()))
                    mirror_inputs = mirror_evidence.build(
                        event, p, now, valid_until, check, expiry, eff_contracts,
                        self.settings.strategy.min_minutes_to_close,
                    )
                    safety_ctx = replace(safety_ctx, quote_deadline_monotonic=check["anchor"] + 5)
                except (SafetyViolationError, KeyError, TypeError, ValueError, OverflowError) as exc:
                    logger.warning("Skipping %s after mirror evidence check (%s)", p.market_ticker, exc)
                    self._record_dropped_actionable_proposal(
                        p,
                        decision_ts=now_iso,
                        reason=f"Skipped after mirror evidence check ({exc}).",
                    )
                    continue
                final_reason = f"PUBLIC_MAKER expires={expiry} {p.reason}"

            try:
                self.safety_guard.check_order_allowed(safety_ctx)
                summary.orders_proposed += 1
                if p.is_maker:
                    maker_submitted_this_cycle += 1

                if not self.dry_run and self.demo_client is not None:
                    assert p.side is not None
                    resp = self._submit_order_idempotent(
                        ticker=p.market_ticker,
                        series_ticker=p.series_ticker,
                        side=p.side,
                        contracts=eff_contracts,
                        yes_price=eff_limit,
                        model_prob=dispatch_probability,
                        post_only=p.is_maker,
                        safety_ctx=safety_ctx,
                        cycle_bucket=cycle_bucket,
                        reduce_only=False,
                        level_index=1,
                        entry_book=EntryBookCheck(
                            alpha_cfg, p.yes_bid, p.yes_ask, decision_meta_by_ticker[p.market_ticker],
                        ) if (p.is_maker and overnight and alpha_cfg.require_displayed_depth
                              and self._trading_env == "production") else None,
                        **({"expiration_time": expiry, "mirror_inputs": mirror_inputs} if mirror_inputs else {}),
                    )
                    if mirror_inputs:
                        final_reason = f"PUBLIC_MAKER expires={mirror_inputs['expires']} {p.reason}"
                    order_id = str(resp.get("order_id") or "")
                    fill_cnt = parse_float(resp.get("fill_count_fp") or resp.get("fill_count")) or 0.0
                    rem_cnt = parse_float(resp.get("remaining_count_fp") or resp.get("remaining_count")) or 0.0
                    summary.orders_submitted += 1
                    if fill_cnt > 0:
                        summary.orders_filled_immediately += 1
                    if rem_cnt > 0:
                        current_resting_count += 1
                    hourly_orders_used += 1
                    effective_cnt = fill_cnt + rem_cnt
                    if effective_cnt > 0:
                        cost_pc = eff_limit if p.side == "bid" else (1.0 - eff_limit)
                        actual_exp = round(effective_cnt * cost_pc, 4)
                        ft, fm = series_fee_map.get(p.series_ticker, ("quadratic", 1.0))
                        actual_fee = float(
                            compute_fee(
                                int(round(effective_cnt)),
                                eff_limit,
                                is_maker=p.is_maker,
                                fee_type=ft,
                                fee_multiplier=fm,
                            )
                        )
                        total_exposure += actual_exp
                        exposure_by_ticker[p.market_ticker] += actual_exp
                        exposure_by_region[p.region] += actual_exp
                        exposure_by_event[p_evt_key] += actual_exp
                        if p_city_day is not None:
                            exposure_by_city_day[p_city_day] += actual_exp
                        balance = max(0.0, balance - actual_exp - actual_fee)
                        if rem_cnt > 0:
                            resting_tickers.add(p.market_ticker)

                    if rem_cnt > 0 and order_id and self.ws_supervisor is not None:
                        self.ws_supervisor.register_resting_order(
                            RestingOrderWatch(
                                order_id=order_id,
                                remaining_contracts=order_receipts.quantity(resp, "remaining_count"),
                                market_ticker=p.market_ticker,
                                side=p.side,
                                limit_price=eff_limit,
                                fair_prob_yes=p.model_prob,
                                station_icao=p.station_icao,
                            )
                        )

                    # Optional L2/L3 passive ladder rungs when KALSHI_LADDER_LEVELS > 1.
                    # Uses queue-priority-preserving reconciliation (keep matching rungs, amend small
                    # shifts, batch-cancel stale rungs) with every rung guarded by SafetyGuard.
                    if p.is_maker and effective_ladder_levels > 1 and p.side in ("bid", "ask"):
                        scale_prof = ScalingProfile.for_bankroll(
                            account_equity,
                            ladder_levels=effective_ladder_levels,
                        )
                        alpha_tier_cap_l: float | None = None
                        if use_live_informed_alpha:
                            alpha_tier_cap_l = float(
                                compute_alpha_market_budget(
                                    eff_bankroll=account_equity,
                                    fair_prob_yes=p.model_prob,
                                    side=p.side,
                                    limit_price=eff_limit,
                                    series_ticker=p.series_ticker,
                                    segment=alpha_seg_by_ticker.get(p.market_ticker, ""),
                                    alpha_cfg=alpha_cfg,
                                )
                            )
                        ladder_mkt_cap = self._compute_ladder_single_market_cap(
                            hard_single_market_cap=self.settings.safety.max_single_market_exposure_dollars,
                            max_dollars_per_trade=self.settings.strategy.max_dollars_per_trade,
                            alpha_tier_budget=alpha_tier_cap_l,
                        )
                        scale_alloc = PortfolioScaleAllocator(
                            equity_dollars=account_equity,
                            profile=scale_prof,
                            hard_max_open_exposure=effective_max_exposure,
                            hard_max_single_market_exposure=ladder_mkt_cap,
                            hard_max_contracts_per_order=self.settings.safety.max_contracts_per_order,
                            total_exposure=total_exposure,
                        )
                        scale_alloc.market_exposure[p.market_ticker] = exposure_by_ticker[p.market_ticker]
                        scale_alloc.region_exposure[p.region] = exposure_by_region[p.region]
                        ft_l, fm_l = series_fee_map.get(p.series_ticker, ("quadratic", 1.0))
                        rungs = build_passive_ladder(
                            proposal=p,
                            yes_bid=p.yes_bid,
                            yes_ask=p.yes_ask,
                            fee_type=ft_l,
                            fee_multiplier=fm_l,
                            min_net_ev=(
                                alpha_cfg.fav_min_fair_edge
                                if (use_live_informed_alpha and p.side == "bid")
                                else min(self.settings.strategy.maker_safety_margin, 0.02)
                            ),
                            allocator=scale_alloc,
                            profile=scale_prof,
                            markout_monitor=self.markout_monitor,
                            max_price_cap=(0.65 if p.series_ticker == "KXRAIN" else None),
                        )
                        deeper_rungs = [
                            r for r in rungs if r.level_index > 1 and abs(r.limit_price - eff_limit) >= 0.005
                        ]
                        if self.settings.enable_diversified_maker and not is_phys_lock_bond and deeper_rungs:
                            rem_evt_l = max(
                                0.0,
                                round(float(self.settings.diversified_max_event_exposure_pct) * account_equity, 2)
                                - exposure_by_event[p_evt_key],
                            )
                            rem_cd_l = (
                                max(
                                    0.0,
                                    round(float(self.settings.diversified_max_city_day_exposure_pct) * account_equity, 2)
                                    - exposure_by_city_day[p_city_day],
                                )
                                if p_city_day is not None
                                else math.inf
                            )
                            cap_l = min(rem_evt_l, rem_cd_l)
                            capped_rungs = []
                            for r_l in deeper_rungs:
                                cost_l = r_l.limit_price if r_l.side == "bid" else max(1.0 - r_l.limit_price, 0.01)
                                use_cts_l = self._resize_maker_for_budget(
                                    r_l.contracts,
                                    cost_l,
                                    cap_l,
                                    enable_diversified_maker=True,
                                )
                                if use_cts_l >= 1:
                                    capped_rungs.append(replace(r_l, contracts=use_cts_l))
                                    cap_l = max(0.0, cap_l - use_cts_l * cost_l)
                            deeper_rungs = capped_rungs
                        if deeper_rungs:
                            existing_deeper = [
                                ro
                                for ro in resting_by_ticker.get(p.market_ticker, [])
                                if str(ro.get("order_id") or "") != order_id
                            ]
                            l_res = self._reconcile_market_ladder(
                                proposal=p,
                                desired_rungs=deeper_rungs,
                                existing_resting=existing_deeper,
                                cycle_bucket=cycle_bucket,
                                now_iso=now_iso,
                                total_exposure=total_exposure,
                                market_exposure=exposure_by_ticker[p.market_ticker],
                                hourly_orders_used=hourly_orders_used,
                                realized_loss_today=realized_loss_today,
                                intraday_drawdown_today=intraday_drawdown_today,
                                data_stale_reason=data_stale_reason,
                                balance=balance,
                            )
                            summary.orders_canceled += int(l_res["canceled"])
                            summary.orders_submitted += int(l_res["submitted"])
                            summary.orders_filled_immediately += int(l_res["filled"])
                            hourly_orders_used += int(l_res["submitted"]) + int(l_res["amended"])
                            total_exposure += float(l_res["exposure_delta"])
                            exposure_by_ticker[p.market_ticker] += float(l_res["exposure_delta"])
                            exposure_by_region[p.region] += float(l_res["exposure_delta"])
                            exposure_by_event[p_evt_key] += float(l_res["exposure_delta"])
                            if p_city_day is not None:
                                exposure_by_city_day[p_city_day] += float(l_res["exposure_delta"])
                            balance = max(0.0, balance - float(l_res["cash_delta"]))
                            current_resting_count += max(0, int(l_res["submitted"]) - int(l_res["filled"]))
                else:
                    # Dry-run still tracks simulated budget consumption cleanly
                    total_exposure += eff_max_loss
                    exposure_by_ticker[p.market_ticker] += eff_max_loss
                    exposure_by_region[p.region] += eff_max_loss
                    exposure_by_event[p_evt_key] += eff_max_loss
                    if p_city_day is not None:
                        exposure_by_city_day[p_city_day] += eff_max_loss
                    if p.is_maker:
                        resting_tickers.add(p.market_ticker)
            except EntryBookMoved as exc:
                maker_submitted_this_cycle -= 1
                final_action = "SKIP_BOOK_MOVED"
                eff_contracts, eff_limit, eff_max_loss = 0, None, 0.0
                final_reason = str(exc)
                logger.info("Skipped opening maker on %s after book recheck: %s", p.market_ticker, exc)
            except SafetyViolationError as exc:
                summary.safety_blocks += 1
                final_action = "BLOCKED_SAFETY"
                final_reason = str(exc)
                logger.warning("SafetyGuard blocked order on %s: %s", p.market_ticker, exc)
                if "max_orders_per_hour" in final_reason:
                    self.storage.insert_trade_decision(
                        {
                            "decision_ts": now_iso,
                            "market_ticker": p.market_ticker,
                            "series_ticker": p.series_ticker,
                            "event_ticker": p.event_ticker,
                            "station_icao": p.station_icao,
                            "region": p.region,
                            "target_date_lst": p.target_date_lst,
                            "model_prob": p.model_prob,
                            "yes_bid": p.yes_bid,
                            "yes_ask": p.yes_ask,
                            "fair_edge": p.fair_edge,
                            "fee_estimate": p.fee_estimate,
                            "net_ev_per_contract": p.net_ev_per_contract,
                            "action": final_action,
                            "side": p.side,
                            "is_maker": 1 if p.is_maker else 0,
                            "limit_price": p.limit_price,
                            "contracts": p.contracts,
                            "max_loss_dollars": p.max_loss_dollars,
                            "reason": final_reason,
                            "order_id": None,
                            "dry_run": 1 if self.dry_run else 0,
                            "inputs_json": None,
                        }
                    )
                    break
            except Exception as exc:
                if p.is_maker and self._is_confirmed_post_only_cross(exc):
                    maker_submitted_this_cycle = max(0, maker_submitted_this_cycle - 1)
                    final_action = "SKIP_POST_ONLY_CROSS"
                    final_reason = f"Post-only maker skipped (book moved/crossed): {exc}"
                    logger.info(
                        "Post-only maker order on %s would cross a moved book. Continuing cycle.",
                        p.market_ticker,
                    )
                else:
                    final_action = "ERROR"
                    final_reason = f"Demo order submission error: {exc}"
                    logger.error("Order submission failed on %s: %s", p.market_ticker, exc)
                    if "503" in final_reason or "service_unavailable" in final_reason:
                        logger.warning("Kalshi Demo exchange appears paused/503; deferring remaining submissions to next cycle.")
                        break

            decision_inputs_json: str | None
            if mirror_inputs:
                decision_inputs_json = mirror_evidence.encode(
                    mirror_inputs if self.dry_run else {"digest": mirror_evidence.digest(mirror_inputs),
                                                       "version": mirror_inputs["version"]}
                )
            else:
                meta = dict(decision_meta_by_ticker.get(p.market_ticker) or {})
                if p.is_maker:
                    meta["after_feedback_contracts"] = after_feedback_contracts
                meta.update(
                    {
                        "proposed_contracts": p.contracts,
                        "submitted_contracts": eff_contracts,
                        "submitted_limit_price": eff_limit,
                        "submitted_max_loss": eff_max_loss,
                    }
                )
                decision_inputs_json = json.dumps(meta, sort_keys=True)

            self.storage.insert_trade_decision(
                {
                    "decision_ts": mirror_inputs["decision"] if mirror_inputs else now_iso,
                    "market_ticker": p.market_ticker,
                    "series_ticker": p.series_ticker,
                    "event_ticker": p.event_ticker,
                    "station_icao": p.station_icao,
                    "region": p.region,
                    "target_date_lst": p.target_date_lst,
                    "model_prob": p.model_prob,
                    "yes_bid": p.yes_bid,
                    "yes_ask": p.yes_ask,
                    "fair_edge": p.fair_edge,
                    "fee_estimate": p.fee_estimate,
                    "net_ev_per_contract": p.net_ev_per_contract,
                    "action": final_action,
                    "side": p.side,
                    "is_maker": 1 if p.is_maker else 0,
                    "limit_price": eff_limit,
                    "contracts": eff_contracts,
                    "max_loss_dollars": eff_max_loss,
                    "reason": final_reason,
                    "order_id": order_id,
                    "dry_run": 1 if self.dry_run else 0,
                    "inputs_json": decision_inputs_json,
                }
            )

            if final_action == "ERROR" or (order_id and not p.is_maker):
                return summary

        return summary

    def run_loop(
        self,
        *,
        interval_minutes: int = 10,
        max_cycles: int | None = None,
        max_consecutive_failures: int = 3,
    ) -> None:
        """Continuously run demo trading cycles with graceful SIGINT/SIGTERM handling and fail-safe cancel-all."""
        def _stop(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d; stopping demo trader after current cycle.", signum)
            self._stop_requested = True

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        lock_path = self.settings.db_path.parent / f".trader_{self._trading_env}.lock"
        with ProcessLock(lock_path):
            cycle = 0
            self._consecutive_cycle_failures = 0
            while not self._stop_requested:
                start = time.monotonic()
                try:
                    res = self.run_cycle()
                    self._consecutive_cycle_failures = 0
                    logger.info("Demo cycle %d finished: %s", cycle + 1, res)
                except SafetyViolationError as exc:
                    logger.error("HARD SAFETY STOP: %s — canceling all resting orders before exit.", exc)
                    self.cancel_all_resting_orders(reason=f"SafetyViolationError: {exc}")
                    break
                except Exception as exc:
                    self._consecutive_cycle_failures += 1
                    logger.exception(
                        "Demo cycle %d encountered an error (%d/%d consecutive failures)",
                        cycle + 1,
                        self._consecutive_cycle_failures,
                        max_consecutive_failures,
                    )
                    if self._consecutive_cycle_failures >= max(1, int(max_consecutive_failures)):
                        logger.error(
                            "Reached %d consecutive cycle failures; triggering emergency cancel-all and halting loop.",
                            self._consecutive_cycle_failures,
                        )
                        self.cancel_all_resting_orders(
                            reason=f"{self._consecutive_cycle_failures} consecutive cycle failures (last: {exc})"
                        )
                        break

                cycle += 1
                if max_cycles is not None and cycle >= max_cycles:
                    break
                sleep_for = max(5.0, interval_minutes * 60 - (time.monotonic() - start))
                deadline = time.monotonic() + sleep_for
                while not self._stop_requested and time.monotonic() < deadline:
                    time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))


# ----------------------------------------------------------------------
# Stage 3 Daily Report (Orders, Fills, PnL, Calibration)
# ----------------------------------------------------------------------
def generate_demo_daily_report(
    db_path: Path | str,
    *,
    trading_env: str = "demo",
) -> dict[str, Any]:
    """Summarize account balance, orders, fills, PnL, and calibration for `trading_env`."""
    env = (trading_env or "demo").strip().lower()
    if env not in ("demo", "production"):
        raise ValueError(f"Unsupported trading_env: {trading_env!r}")
    conn = sqlite3.connect(Path(db_path).resolve().as_uri()+"?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        latest_acct = conn.execute(
            "SELECT * FROM demo_account_snapshots WHERE trading_env=? ORDER BY snapshot_ts DESC LIMIT 1",
            (env,),
        ).fetchone()

        orders_by_status = {
            r["status"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM demo_orders WHERE trading_env=? GROUP BY status",
                (env,),
            ).fetchall()
        }
        fills_agg = conn.execute(
            """
            SELECT COUNT(*) AS cnt,
                   COALESCE(SUM(count), 0) AS total_contracts,
                   COALESCE(SUM(fee_dollars), 0) AS total_fees
            FROM demo_fills WHERE trading_env=?
            """,
            (env,),
        ).fetchone()
        settle_agg = conn.execute(
            """
            SELECT COUNT(*) AS cnt,
                   COALESCE(SUM(revenue_dollars), 0) AS revenue,
                   COALESCE(SUM(MIN(yes_count, no_count)), 0) AS paired_payout,
                   COALESCE(SUM(yes_total_cost_dollars + no_total_cost_dollars), 0) AS cost,
                   COALESCE(SUM(fee_cost_dollars), 0) AS fees,
                   COALESCE(SUM(net_pnl_dollars), 0) AS net_pnl
            FROM demo_settlements WHERE trading_env=?
            """,
            (env,),
        ).fetchone()

        decisions_by_action = {
            r["action"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT action, COUNT(*) AS cnt FROM trade_decisions GROUP BY action"
            ).fetchall()
        }

        # Calibration of logged model decisions vs settled outcomes
        cal_rows = conn.execute(
            """
            SELECT td.model_prob, td.yes_bid, td.yes_ask, s.result
            FROM trade_decisions td
            JOIN settlements s ON s.market_ticker = td.market_ticker
            WHERE s.result IN ('yes', 'no') AND td.model_prob IS NOT NULL
            """
        ).fetchall()
        cal_summary = None
        if cal_rows:
            m_probs = [float(r["model_prob"]) for r in cal_rows]
            outs = [1 if r["result"] == "yes" else 0 for r in cal_rows]
            mkt_probs = []
            for r in cal_rows:
                yb, ya = r["yes_bid"], r["yes_ask"]
                mid = 0.5 * (float(yb or 0.0) + float(ya if ya is not None else 1.0))
                mkt_probs.append(min(max(mid, 0.005), 0.995))
            cal_summary = {
                "settled_decisions": len(cal_rows),
                "model_log_loss": round(log_loss(m_probs, outs), 5),
                "market_log_loss": round(log_loss(mkt_probs, outs), 5),
            }

        top_recent_proposals = [
            dict(r)
            for r in conn.execute(
                """
                SELECT decision_ts, market_ticker, region, model_prob, yes_bid, yes_ask,
                       action, side, limit_price, contracts, net_ev_per_contract, dry_run, reason
                FROM trade_decisions
                WHERE action != 'SKIP'
                ORDER BY decision_id DESC
                LIMIT 15
                """
            ).fetchall()
        ]

        return {
            "trading_env": env,
            "latest_account": dict(latest_acct) if latest_acct else None,
            "orders_by_status": orders_by_status,
            "fills": dict(fills_agg) if fills_agg else {},
            "settlements": dict(settle_agg) if settle_agg else {},
            "decisions_by_action": decisions_by_action,
            "decision_calibration": cal_summary,
            "recent_non_skip_decisions": top_recent_proposals,
        }
    finally:
        conn.close()


def format_demo_report_markdown(report: dict[str, Any]) -> str:
    env_label = str(report.get("trading_env") or "demo").strip().upper()
    title = (
        "# Live Production Trading Report"
        if env_label == "PRODUCTION"
        else "# Stage 3 Demo Trading Report"
    )
    lines = [title, ""]
    acct = report.get("latest_account")
    if acct:
        lines.extend(
            [
                f"## Account Snapshot ({env_label})",
                f"- Timestamp: `{acct['snapshot_ts']}`",
                f"- Cash Balance: **${acct['balance_dollars']:.2f}** | Portfolio Value: **${acct['portfolio_value_dollars']:.2f}**",
                f"- Open Positions: **{acct['open_positions_count']}** | Resting Orders: **{acct['resting_orders_count']}** | Est. Exposure: **${acct['estimated_open_exposure_dollars']:.2f}**",
                f"- Daily loss used by the risk limit is **${acct['realized_daily_loss_dollars']:.2f}**. "
                "This can include a decline in the marked value of open positions.",
                "",
            ]
        )
    if acct and acct.get("intraday_drawdown_dollars") is not None:
        lines.insert(-1, f"- Drawdown from the UTC-day equity peak is **${acct['intraday_drawdown_dollars']:.2f}**.")
    s = report.get("settlements") or {}
    f = report.get("fills") or {}
    lines.extend(
        [
            "## Demo executions and settlements across all dates",
            f"- Orders by status: `{report.get('orders_by_status')}`",
            f"- Fills: **{f.get('cnt', 0)}** ({f.get('total_contracts', 0)} contracts, fees **${float(f.get('total_fees') or 0):.2f}**)",
            f"- The {s.get('cnt', 0)} settled markets returned **${float(s.get('revenue') or 0):.2f}** at settlement "
            f"and **${float(s.get('paired_payout') or 0):.2f}** from offsetting contracts. "
            f"After **${float(s.get('cost') or 0):.2f}** in contract costs and **${float(s.get('fees') or 0):.2f}** in fees, "
            f"net P&L was **${float(s.get('net_pnl') or 0):+.2f}**.",
            "",
            "## Strategy decisions across all runs",
            "The decision history can include dry runs and has no account environment field.",
            f"- Audit Decisions by action: `{report.get('decisions_by_action')}`",
        ]
    )
    if report.get("decision_calibration"):
        c = report["decision_calibration"]
        lines.append(
            f"- Decision Calibration ({c['settled_decisions']} settled): Model Log Loss **{c['model_log_loss']:.5f}** vs Market **{c['market_log_loss']:.5f}**"
        )
    recent = report.get("recent_non_skip_decisions") or []
    if recent:
        lines.extend(
            [
                "",
                "## Recent Trade Proposals / Submissions (Top 15)",
                "| Ticker | Region | Model P | Bid/Ask | Action | Side | Limit | Qty | Net EV/ct | DryRun |",
                "|---|---|---:|---|---|---|---:|---:|---:|---|",
            ]
        )
        for r in recent:
            lines.append(
                f"| `{r['market_ticker']}` | {r['region']} | {r['model_prob']:.3f} | "
                f"{r['yes_bid']}/{r['yes_ask']} | `{r['action']}` | {r['side']} | "
                f"${r['limit_price']:.2f} | {r['contracts']} | ${r['net_ev_per_contract']:.3f} | "
                f"{'yes' if r['dry_run'] else 'LIVE_DEMO'} |"
            )
    return "\n".join(lines)


def run_production_readiness_audit(settings: BotSettings) -> dict[str, Any]:
    """Read-only engineering checks. No promotion, profitability or order authorization."""
    from math import isfinite
    from kalshi_weather.account_audit import compare, number
    from kalshi_weather.account_review import stable_history

    checks: list[dict[str, Any]] = []
    env = settings.safety.trading_env.strip().lower()
    evidence = None
    reconciliation = None
    current_equity = None
    safe = False

    def _add(name: str, passed: bool, detail: str, *, blocker: bool = True) -> None:
        checks.append(
            {
                "check": name,
                "status": "PASS" if passed else ("FAIL" if blocker else "WARN"),
                "blocker": blocker,
                "detail": detail,
            }
        )

    # 1. Safety guard & host lock
    try:
        guard = SafetyGuard(settings.trading_base_url, settings.safety)
        guard.assert_startup_safe()
        safe = True
        _add(
            "safety_guard_and_host_lock",
            True,
            f"env={settings.safety.trading_env}, host={settings.trading_base_url}, kill_switch=off",
        )
    except Exception as exc:
        _add("safety_guard_and_host_lock", False, str(exc))

    # 2. Real-World Mode enforced (zero external oracle peeking)
    rw_ok = not settings.strategy.use_prod_reference_oracle
    _add(
        "real_world_mode_no_oracle",
        rw_ok,
        "use_prod_reference_oracle=False (100% physical meteorology + traded book)"
        if rw_ok
        else "KALSHI_USE_PROD_REFERENCE_ORACLE must be False for real-money production!",
    )

    # 3. API credentials configured & private key readable
    api_key = settings.api_key_id.get_secret_value().strip() if settings.api_key_id else ""
    key_ok = bool(api_key) and settings.private_key_path is not None and settings.private_key_path.is_file()
    _add(
        "api_credentials_present",
        key_ok,
        f"key_configured={bool(api_key)}, pem_exists={settings.private_key_path is not None and settings.private_key_path.is_file()}",
    )

    # 4. Authenticated API connectivity + live equity reconciliation
    equity_info: dict[str, Any] = {}
    if key_ok and safe:
        try:
            with KalshiDemoClient(
                trading_base_url=settings.trading_base_url,
                api_key_id=api_key,
                private_key_path=settings.private_key_path,  # type: ignore[arg-type]
                safety_guard=guard,
            ) as client:
                active = client.is_trading_active(require_fresh=True)
                evidence, history_tiers = stable_history(client)
                guard.assert_startup_safe()
                guard.assert_venue(settings.trading_base_url)
                bal = client.get_balance(subaccount=0)
            pos, ords = evidence.positions, evidence.resting
            current_equity = float(number(bal.balance_dollars) + number(bal.portfolio_value_dollars))
            tot_eq = round(current_equity, 2)
            equity_info = {
                "history_tiers": history_tiers,
                "cash_dollars": round(bal.balance_dollars, 4),
                "portfolio_value_dollars": round(bal.portfolio_value_dollars, 2),
                "total_equity_dollars": tot_eq,
                "open_positions": len(pos),
                "resting_orders": len(ords),
                "exchange_trading_active": active,
            }
            _add(
                "authenticated_exchange_active",
                active is True,
                f"cash=${bal.balance_dollars:.2f}, pv=${bal.portfolio_value_dollars:.2f}, total=${tot_eq:.2f}, pos={len(pos)}, resting={len(ords)}, active={active}",
            )
        except Exception as exc:
            _add("authenticated_exchange_active", False, f"Account read failed ({type(exc).__name__}).")
    else:
        _add("authenticated_exchange_active", False, "Credentials or startup safety checks failed.")

    # 5. Live meteorological data freshness (ASOS obs, Open-Meteo ensembles, NOAA MOS)
    try:
        st = WeatherStorage(settings.db_path, read_only=True)
        try:
            if evidence is not None:
                try:
                    reconciliation, _ = compare(st.conn, env, evidence)
                    _add("authenticated_api_reconciliation", reconciliation["matched"],
                         f"Ledger discrepancies by type {reconciliation['errors']}")
                    _add("empty_cancel_history", not reconciliation["warnings"],
                         f"Unmatched cancellations with zero fills {reconciliation['warnings']}")
                except Exception as exc:
                    _add("authenticated_api_reconciliation", False, f"Invalid account evidence ({type(exc).__name__}).")
            else:
                _add("authenticated_api_reconciliation", False, "Exchange records unavailable.")
            fresh = st.get_latest_data_freshness()
            n_series = len(st.get_active_series_tickers())
            cals = load_empirical_calibrations(st.conn)
            settled_days_row = st.conn.execute(
                "SELECT COUNT(DISTINCT target_date) FROM settlements WHERE result IN ('yes','no')"
            ).fetchone()
            settled_days = int(settled_days_row[0] or 0) if settled_days_row else 0
            loss_today = st.realized_demo_loss_today_dollars(trading_env=env, current_equity_dollars=current_equity)
            orders_hr = st.count_demo_orders_last_hour(trading_env=env)
        finally:
            st.close()

        obs_m = fresh.get("obs_age_minutes")
        fc_h = fresh.get("forecast_age_hours")
        mos_h = fresh.get("mos_age_hours")
        fresh_ok = (
            obs_m is not None
            and obs_m <= settings.safety.max_obs_age_minutes
            and fc_h is not None
            and fc_h <= settings.safety.max_forecast_age_hours
        )
        _add(
            "meteorological_data_freshness",
            fresh_ok,
            f"obs_age={obs_m}m (max {settings.safety.max_obs_age_minutes}m), ens_age={fc_h}h (max {settings.safety.max_forecast_age_hours}h), mos_age={mos_h}h, active_series={n_series}",
        )
        cal_ok = cals["high"].sample_count >= 50 and cals["low"].sample_count >= 50
        _add(
            "empirical_calibration_sample",
            cal_ok,
            f"high_n={cals['high'].sample_count} (bias={cals['high'].bias_f:+.2f}, scale={cals['high'].spread_scale:.2f}), low_n={cals['low'].sample_count} (bias={cals['low'].bias_f:+.2f}, scale={cals['low'].spread_scale:.2f}), settled_days={settled_days}",
        )
        _add(
            "statistical_sample_maturity",
            settled_days >= 20,
            f"{settled_days} historical settlement days. Forward performance requires separate validation.",
            blocker=False,
        )
        headroom_ok = (
            loss_today < settings.safety.max_daily_loss_dollars
            and orders_hr < settings.safety.max_orders_per_hour
        )
        _add(
            "daily_loss_and_hourly_headroom",
            headroom_ok,
            f"env={env}, effective_loss_today=${loss_today:.2f}/${settings.safety.max_daily_loss_dollars:.2f}, orders_last_hr={orders_hr}/{settings.safety.max_orders_per_hour}",
        )
    except Exception as exc:
        _add("meteorological_data_freshness", False, f"DB check failed: {exc}")

    # 6. Risk limits sanity
    risk_ok = (
        all(isfinite(v) for v in (settings.safety.max_daily_loss_dollars,
            settings.safety.max_open_exposure_dollars, settings.safety.max_single_market_exposure_dollars,
            settings.safety.min_cash_reserve_dollars, settings.strategy.max_dollars_per_trade,
            settings.strategy.max_region_exposure_dollars))
        and settings.safety.max_daily_loss_dollars > 0
        and settings.safety.max_open_exposure_dollars > 0
        and settings.safety.max_single_market_exposure_dollars > 0
        and settings.safety.max_contracts_per_order > 0
        and settings.safety.max_orders_per_hour > 0
        and 0 < settings.strategy.max_dollars_per_trade <= settings.safety.max_open_exposure_dollars
    )
    _add(
        "risk_limits_configured",
        risk_ok,
        f"max_exp=${settings.safety.max_open_exposure_dollars:.2f}, max_single_mkt=${settings.safety.max_single_market_exposure_dollars:.2f}, max_trade=${settings.strategy.max_dollars_per_trade:.2f}, max_region=${settings.strategy.max_region_exposure_dollars:.2f}, max_daily_loss=${settings.safety.max_daily_loss_dollars:.2f}, max_cts={settings.safety.max_contracts_per_order}, max_hr={settings.safety.max_orders_per_hour}, cash_reserve=${settings.safety.min_cash_reserve_dollars:.2f}",
    )

    blockers_failed = [c for c in checks if c["status"] == "FAIL" and c["blocker"]]
    warnings = [c for c in checks if c["status"] == "WARN"]
    return {
        "environment": env,
        "scope": "engineering_only",
        "live_authorized": False,
        "reconciliation": reconciliation,
        "production_ready_engineering": len(blockers_failed) == 0,
        "blockers_failed": len(blockers_failed),
        "warnings": len(warnings),
        "equity": equity_info,
        "checks": checks,
    }
