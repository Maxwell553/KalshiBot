"""Production runner with mandatory pilot review and read-only smoke checks.

Strictly isolated from `demo-trade` / `DemoTrader`:
- `DemoTrader` continues to refuse `trading_env != "demo"` via `assert_demo_execution`.
- `LiveTrader` refuses `trading_env != "production"`, requires the two-key production lock
  (`KALSHI_TRADING_ENV=production` + `KALSHI_ALLOW_LIVE_PRODUCTION_TRADING=I_UNDERSTAND_REAL_MONEY_RISK`
  + official Kalshi production HTTPS V2 host), forbids demo-only oracle/mirror flags, verifies
  host clock sync against Kalshi's ±30s auth window, cancels all resting orders on stop/error,
  and dispatches optional webhook alerts.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar
from dataclasses import asdict, replace
import json
import logging
import os
import signal
import stat
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from kalshi_weather import order_receipts, order_transitions
from kalshi_weather.collector import parse_event_target_date
from kalshi_weather.config import BotSettings, LIVE_PRODUCTION_CONFIRM_PHRASE
from kalshi_weather.demo_trader import (
    DemoCycleSummary,
    DemoTrader,
    run_production_readiness_audit,
)
from kalshi_weather.execution_health import ExecutionHealth
from kalshi_weather.fill_wakeup import FillWakeup
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.kalshi_public import KalshiPublicClient, parse_float
from kalshi_weather.kalshi_ws import KalshiWebSocketClient
from kalshi_weather.model import CalibrationParams
from kalshi_weather.strategy import TradeProposal
from kalshi_weather.observation_index import decision_time, latest_usable_temperature
from kalshi_weather.pilot100 import launch_review
from kalshi_weather.pilot100.policy import LIMITS
from kalshi_weather.ops import AlertConfig, AlertDispatcher, check_clock_sync
from kalshi_weather.safety import (
    OrderSafetyContext,
    ProcessLock,
    SafetyGuard,
    SafetyViolationError,
    assert_trading_url_allowed,
)
from kalshi_weather.stations import is_celsius_contract, lst_day_utc_bounds
from kalshi_weather.storage import WeatherStorage, utc_now_iso

logger = logging.getLogger(__name__)
_opening_deadline: ContextVar[tuple[str, int] | None] = ContextVar("live_opening_deadline", default=None)


def assert_production_execution(settings: BotSettings, *, dry_run: bool = False) -> None:
    """Enforce every hard safety invariant required before touching Kalshi production."""
    limits = settings.safety
    env = (limits.trading_env or "").strip().lower()
    if env != "production":
        raise SafetyViolationError(
            f"live-trade requires KALSHI_TRADING_ENV=production (got {limits.trading_env!r}). "
            "Use `demo-trade` for Kalshi demo."
        )
    if (limits.live_production_confirmation or "").strip() != LIVE_PRODUCTION_CONFIRM_PHRASE:
        raise SafetyViolationError(
            "HARD SAFETY BLOCK: live-trade requires explicit confirmation "
            f"KALSHI_ALLOW_LIVE_PRODUCTION_TRADING={LIVE_PRODUCTION_CONFIRM_PHRASE!r}."
        )
    assert_trading_url_allowed(settings.trading_base_url, limits)
    if urlparse(settings.trading_base_url).path.rstrip("/") != "/trade-api/v2":
        raise SafetyViolationError("live-trade requires the Kalshi V2 trading API root (/trade-api/v2)")

    if settings.mirror_public_makers:
        raise SafetyViolationError(
            "KALSHI_MIRROR_PUBLIC_MAKERS is demo-only and strictly forbidden in production."
        )
    if settings.strategy.use_prod_reference_oracle:
        raise SafetyViolationError(
            "KALSHI_USE_PROD_REFERENCE_ORACLE must be false in production."
        )
    if limits.max_single_market_exposure_dollars <= 0.0:
        raise SafetyViolationError(
            "Production requires a positive KALSHI_MAX_SINGLE_MARKET_EXPOSURE_DOLLARS cap."
        )

    guard = SafetyGuard(settings.trading_base_url, limits)
    guard.assert_startup_safe()

    if not dry_run:
        api_key = settings.api_key_id.get_secret_value().strip() if settings.api_key_id else ""
        if not api_key:
            raise SafetyViolationError(
                "KALSHI_API_KEY_ID is required for live production trading (or pass --dry-run)."
            )
        if settings.private_key_path is None or not settings.private_key_path.is_file():
            raise SafetyViolationError(
                f"KALSHI_PRIVATE_KEY_PATH file not found for live production trading: {settings.private_key_path}"
            )
        try:
            mode = stat.S_IMODE(os.stat(settings.private_key_path).st_mode)
            if mode & 0o077:
                raise SafetyViolationError("Production private key must be accessible only to its owner")
        except OSError as exc:
            raise SafetyViolationError("Could not verify production key permissions") from exc


def _sync_fill_wakeup(trader, health) -> int:
    """Persist confirmed fills without retaining authority to dispatch orders."""
    wakeup = trader._fill_wakeup
    health.publish("syncing", pending=True, fill_stream=wakeup.online.is_set())
    try:
        *_, count, _ = trader._reconcile_account()
        logger.info("Fill wakeup reconciled=%s new=%d pending=%s",
                    trader._last_reconciliation_ok, count, wakeup.pending)
        return count
    except Exception as exc:
        trader._last_reconciliation_ok = False
        logger.error("Fill sync failed (%s)", type(exc).__name__)
        return 0
    finally:
        trader._account_session = trader._account_started = None


class LiveTrader(DemoTrader):
    """Evaluate public books. Require independent qualification before any order-capable session."""

    settlement_only = True

    def __init__(
        self,
        settings: BotSettings,
        *,
        dry_run: bool = False,
        calibration: CalibrationParams | None = None,
        verify_clock: bool = True,
        alerts: AlertDispatcher | None = None,
        full_strategy: bool = False,
        allow_real_world_taker: bool = False,
    ) -> None:
        if (
            type(dry_run) is not bool
            or type(full_strategy) is not bool
            or type(allow_real_world_taker) is not bool
            or (not dry_run and verify_clock is not True)
        ):
            raise SafetyViolationError("Live pilot requires clock sync and an explicit execution mode")
        self._verify_clock = verify_clock
        self._full_strategy = full_strategy
        if not dry_run:
            assert_production_execution(settings)
            if not full_strategy:
                launch_review.require_launch(settings)
            clk = check_clock_sync(allow_http_fallback=True)
            if clk.healthy is not True:
                raise SafetyViolationError(f"Host clock sync failed Kalshi auth tolerance check: {clk.detail}")
        super().__init__(settings, dry_run=dry_run, calibration=calibration)
        if full_strategy:
            self.settlement_only = False
            # Keep real-world taker entries disabled by default even in full_strategy mode;
            # require an explicit opt-in flag (`allow_real_world_taker=True` or
            # `KALSHI_ALLOW_LIVE_REAL_WORLD_TAKER=true`) in addition to `KALSHI_ALLOW_TAKER=true`.
            explicit_rw_taker = bool(allow_real_world_taker or settings.allow_live_real_world_taker)
            self._allow_real_world_taker = bool(
                explicit_rw_taker
                and settings.strategy.allow_taker
                and not settings.strategy.enable_live_informed_alpha
            )
            if settings.strategy.enable_live_informed_alpha:
                if settings.strategy.enable_overnight_alpha:
                    logger.info(
                        "Live-Informed Alpha strategy ENABLED with overnight profile 2026-12-19 "
                        "(1-rung post-only, 24%% favorites, DSM-locked temp asks, rain, "
                        "entry filter=%s, segment feedback, max_per_trade=$%.2f).",
                        settings.strategy.overnight_entry_filter,
                        settings.strategy.max_dollars_per_trade,
                    )
                elif settings.strategy.enable_scaled_capacity:
                    logger.info(
                        "Live-Informed Alpha strategy ENABLED with scaled-capacity profile "
                        "(post-only maker, bankroll-aware clips, 1-rung maker, hard caps unchanged, "
                        "max_per_trade=$%.2f).",
                        settings.strategy.max_dollars_per_trade,
                    )
                else:
                    logger.info(
                        "Live-Informed Alpha strategy ENABLED (post-only maker, KXHIGH/KXLOWT fav buy 55-96c, "
                        "DSM-locked temp asks only, 24%% favorite clip, 1-rung maker, KXRAIN gamma=1.18 / 4c raw hurdle, max_per_trade=$%.2f).",
                        settings.strategy.max_dollars_per_trade,
                    )
        self.alerts = alerts or AlertDispatcher(AlertConfig.from_env())
        self._live_close_by_ticker: dict[str, str | None] = {}
        self._pricing_observations: dict[str, tuple[datetime, datetime]] = {}

    def _assert_execution_environment(self) -> None:
        assert_production_execution(self.settings, dry_run=self.dry_run)
        if not self.dry_run and not self._full_strategy:
            launch_review.require_launch(self.settings)

    def _send_alert(
        self,
        *,
        category: str,
        title: str,
        message: str,
        severity: str = "INFO",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        try:
            self.alerts.send(
                category=category,
                title=title,
                message=message,
                severity=severity,
                metadata=metadata,
            )
        except Exception as exc:
            logger.debug("Alert dispatch suppressed error: %s", exc)

    def _get_latest_station_obs_age_minutes(self, station_icao: str, as_of: datetime) -> float | None:
        if not self._full_strategy or not self.settings.strategy.enable_live_informed_alpha:
            return super()._get_latest_station_obs_age_minutes(station_icao, as_of)
        station = station_icao.upper()
        cutoff = as_of.astimezone(timezone.utc)
        observed = latest_usable_temperature(self.storage.conn, cutoff, station)
        if observed is None:
            self._pricing_observations.pop(station, None)
            return None
        self._pricing_observations[station] = (cutoff, observed)
        return (cutoff - observed).total_seconds() / 60

    def _temperature_opening_expiry(self, ticker: str, expiry: int) -> int:
        """A live maker must not outlast the observation used to price it.

        Expire a pre-gate quote at the gate for a fresh evaluation. After the
        gate, a later poll cannot extend the life of an already priced quote.
        The HTTP client checks the resulting deadline again on each POST.
        """
        series = ticker.split("-", 1)[0]
        base_limit = self.settings.d0_max_obs_age_minutes
        if not (
            self.settings.strategy.enable_live_informed_alpha
            and base_limit > 0
            and series.startswith(("KXHIGH", "KXLOWT"))
        ):
            return expiry
        mapping = self.storage.get_station_mapping_by_target(series)
        target = parse_event_target_date("-".join(ticker.split("-")[:2]))
        if not target or not mapping or not mapping.get("icao_station") or not mapping.get("timezone"):
            raise SafetyViolationError("Missing temperature market date, station or time zone")
        try:
            start, _ = lst_day_utc_bounds(date.fromisoformat(target), mapping["timezone"])
        except (KeyError, ValueError, TypeError) as exc:
            raise SafetyViolationError("Invalid temperature market date or time zone") from exc
        # Match the same-day alpha freshness windows in local standard time.
        gate = start + timedelta(hours=10 if series.startswith("KXHIGH") else 4)
        if expiry <= gate.timestamp():
            return expiry
        station = mapping["icao_station"].upper()
        snapshot = self._pricing_observations.get(station)
        if snapshot is None:
            raise SafetyViolationError("Missing temperature observation at pricing")
        cutoff, observed = snapshot
        if cutoff < gate:
            return int(gate.timestamp())
        row = self.storage.conn.execute(
            """
            SELECT o.obs_time_utc, o.fetched_at, r.recorded_at,
                   (o.temp_f IS r.temp_f AND o.raw_text IS r.raw_text
                    AND o.precip_last_hour_mm IS r.precip_last_hour_mm) AS matches
            FROM nws_observations o LEFT JOIN nws_observation_receipts r
              USING (station_icao, obs_time_utc)
            WHERE o.station_icao = ? AND o.temp_f IS NOT NULL
            ORDER BY o.obs_time_utc DESC LIMIT 1
            """, (station,),
        ).fetchone()
        try:
            matches = (
                row and row["matches"] and decision_time(row["obs_time_utc"]) == observed
                and observed <= decision_time(row["fetched_at"]) <= decision_time(row["recorded_at"])
                <= cutoff - timedelta(seconds=1)
            )
        except ValueError:
            matches = False
        if not matches:
            raise SafetyViolationError("Temperature observation changed or lacks a matching receipt at pricing")
        # Limit the exchange lifetime independently of the next local cancel
        # sweep. The station helper still allows one cycle for hourly METARs.
        limit = self._d0_obs_age_limit_for_station(station, cutoff, min(base_limit, 30))
        if not limit or limit <= 0:
            raise SafetyViolationError("Missing station freshness limit")
        return min(expiry, int(observed.timestamp() + limit * 60))

    def _check_opening_dispatch(self, ticker: str) -> None:
        super()._check_opening_dispatch(ticker)
        pending = _opening_deadline.get()
        if pending is None:
            return
        expected, deadline = pending
        if ticker != expected:
            raise SafetyViolationError("Live opening ticker changed before dispatch")
        # Recheck after intent persistence, HTTP pacing and stream checks.
        if self._temperature_opening_expiry(ticker, deadline) < deadline or deadline <= time.time():
            raise SafetyViolationError("Live opening deadline changed or expired before dispatch")

    def _compute_deadman_expiry(self, ticker: str, *, is_closing: bool = False) -> int | None:
        """Compute a conservative exchange-enforced GTC expiry as a dead-man's-switch backup.

        Normal stale-order management cancels orderly orders via `_cancel_stale_orders`;
        this backup ensures orders cannot linger indefinitely if the host loses power/network.
        In `full_strategy` mode, opening makers use a 65m backup (5m past DemoTrader's 60m
        FIFO stale cutoff) and passive closing orders use up to 4h so Kalshi never races
        local cancellation with 15m auto-expirations. Isolated `cost-pilot` stays at 15m.
        """
        close_iso = self._live_close_by_ticker.get(ticker)
        if not close_iso:
            return None
        try:
            close_dt = datetime.fromisoformat(close_iso.replace("Z", "+00:00"))
            if close_dt.tzinfo is None:
                return None
        except ValueError:
            return None
        now_ts = int(time.time())
        cfg = self.settings.strategy
        if self._full_strategy:
            if is_closing:
                ttl_sec = 4 * 3600
            else:
                opening_stale_s = int(max(float(cfg.stale_order_minutes), 60.0) * 60)
                ttl_sec = opening_stale_s + 300
        else:
            ttl_sec = min(LIMITS.ttl_seconds, int(cfg.stale_order_minutes * 60))
        close_cutoff = int(close_dt.timestamp()) - int(cfg.min_minutes_to_close * 60)
        expiry = min(now_ts + ttl_sec, close_cutoff)
        # Passive exits already use the five-second minimum in _passive_exit_expiry.
        margin = 5 if self._full_strategy and is_closing else 30
        return expiry if expiry > now_ts + margin else None

    def _checked_opening_expiry(self, ticker: str, expiry: int | None) -> int:
        if expiry is None:
            raise SafetyViolationError("Missing or unsafe live opening order deadline")
        expiry = self._temperature_opening_expiry(ticker, expiry)
        if expiry <= time.time() + 30:
            raise SafetyViolationError("Entry or station freshness deadline too close for live opening order")
        return expiry

    def _screen_alpha_entry(self, proposal: TradeProposal) -> TradeProposal:
        """A physical lock does not extend the exchange lifetime of the pricing evidence."""
        if not self._full_strategy or proposal.action != "PLACE_MAKER":
            return proposal
        tk = proposal.market_ticker
        try:
            self._checked_opening_expiry(tk, self._compute_deadman_expiry(tk))
        except SafetyViolationError as exc:
            # The normal SKIP audit path persists the exact reason. Recompute
            # independently at submission even when this early check succeeds.
            return replace(proposal, action="SKIP", contracts=0, max_loss_dollars=0.0,
                           fee_estimate=0.0, reason=f"Opening deadline preflight: {exc}")
        return proposal

    def _submit_order_idempotent(self, **kwargs: Any) -> dict[str, Any]:
        if self.dry_run:
            raise SafetyViolationError("Dry run cannot submit an order")
        self._assert_execution_environment()
        tk = kwargs.get("ticker")
        if self._full_strategy:
            tif = kwargs.get("time_in_force")
            if tif == "good_till_canceled" or (tif is None and kwargs.get("post_only", True)):
                is_closing = bool(kwargs.get("reduce_only", False)) or str(
                    kwargs.get("cycle_bucket") or ""
                ).endswith("-passivetp")
                expiry = self._compute_deadman_expiry(tk, is_closing=is_closing)
                requested = kwargs.get("expiration_time")
                if requested is not None and type(requested) is not int:
                    raise SafetyViolationError("Invalid requested order deadline")
                if expiry is not None and requested is not None:
                    expiry = min(expiry, requested)
                if not is_closing:
                    expiry = self._checked_opening_expiry(tk, expiry)
                    token = _opening_deadline.set((tk, expiry))
                    try:
                        kwargs["expiration_time"] = expiry
                        return super()._submit_order_idempotent(**kwargs)
                    finally:
                        _opening_deadline.reset(token)
                if expiry is None or expiry <= time.time() + 5:
                    raise SafetyViolationError("Missing or unsafe live closing order deadline")
                kwargs["expiration_time"] = expiry
            return super()._submit_order_idempotent(**kwargs)
        launch_review.require_order_scope(
            side=kwargs.get("side"), price=kwargs.get("yes_price"), contracts=kwargs.get("contracts"),
            post_only=kwargs.get("post_only"), reduce_only=kwargs.get("reduce_only", False), ticker=tk,
        )
        expiry = self._compute_deadman_expiry(tk)
        requested = kwargs.get("expiration_time")
        if (expiry is None or type(requested) is not int or requested <= time.time()
                or kwargs.get("time_in_force") not in (None, "good_till_canceled")):
            raise SafetyViolationError("Missing or invalid pilot order deadline")
        kwargs["expiration_time"] = min(expiry, requested)
        return super()._submit_order_idempotent(**kwargs)

    def _record_live_activity(self, summary: DemoCycleSummary) -> None:
        """Append a lossless structured JSONL record of cycle state, orders, fills, fees, and PnL."""
        if self.dry_run:
            return
        try:
            conn = self.storage.conn
            order_stats = conn.execute(
                """
                SELECT COUNT(*) AS total_orders,
                       SUM(CASE WHEN status = 'resting' THEN 1 ELSE 0 END) AS resting_orders,
                       SUM(CASE WHEN post_only = 1 THEN 1 ELSE 0 END) AS maker_orders,
                       SUM(CASE WHEN post_only = 0 THEN 1 ELSE 0 END) AS taker_orders
                FROM demo_orders WHERE trading_env = 'production'
                """
            ).fetchone()
            fill_stats = conn.execute(
                """
                SELECT COUNT(*) AS total_fills,
                       COALESCE(SUM(count), 0.0) AS total_contracts,
                       COALESCE(SUM(CASE WHEN is_taker = 0 THEN count ELSE 0.0 END), 0.0) AS maker_contracts,
                       COALESCE(SUM(CASE WHEN is_taker = 1 THEN count ELSE 0.0 END), 0.0) AS taker_contracts,
                       COALESCE(SUM(fee_dollars), 0.0) AS total_fees_dollars
                FROM demo_fills WHERE trading_env = 'production'
                """
            ).fetchone()
            settle_stats = conn.execute(
                """
                SELECT COUNT(*) AS total_settlements,
                       COALESCE(SUM(net_pnl_dollars), 0.0) AS settled_net_pnl_dollars,
                       COALESCE(SUM(fee_cost_dollars), 0.0) AS settled_fees_dollars
                FROM demo_settlements WHERE trading_env = 'production'
                """
            ).fetchone()
            recent_orders = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT order_id, market_ticker, side, price, count, fill_count, remaining_count,
                           status, post_only, avg_fill_price, fee_dollars, created_at, canceled_reason
                    FROM demo_orders WHERE trading_env = 'production'
                    ORDER BY rowid DESC LIMIT 10
                    """
                ).fetchall()
            ]
            recent_fills = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT fill_id, order_id, market_ticker, side, action, count, yes_price,
                           fee_dollars, is_taker, created_time
                    FROM demo_fills WHERE trading_env = 'production'
                    ORDER BY rowid DESC LIMIT 10
                    """
                ).fetchall()
            ]
            record = {
                "ts_utc": utc_now_iso(),
                "summary": asdict(summary),
                "total_equity_dollars": round(
                    float(summary.balance_dollars) + float(summary.portfolio_value_dollars), 4
                ),
                "reconciliation_ok": bool(self._last_reconciliation_ok),
                "reconciliation_error": self._last_reconciliation_error,
                "cumulative": {
                    "orders": dict(order_stats) if order_stats else {},
                    "fills": dict(fill_stats) if fill_stats else {},
                    "settlements": dict(settle_stats) if settle_stats else {},
                },
                "recent_orders": recent_orders,
                "recent_fills": recent_fills,
            }
            log_path = self.settings.db_path.parent / "live_activity.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        except Exception as exc:
            logger.debug("Live activity JSONL write suppressed error: %s", exc)

    def _observe_market_close(self, ticker: str, close: str | None) -> None:
        """A new listing can precede the collector. Never extend an existing deadline."""
        if not self._full_strategy:
            return
        known = self._live_close_by_ticker
        try:
            fresh = datetime.fromisoformat(close)
            prior = datetime.fromisoformat(known[ticker]) if ticker in known else fresh
            if fresh.tzinfo is None or prior.tzinfo is None:
                raise ValueError("Missing time zone")
            known[ticker] = min(fresh, prior).isoformat()
        except (TypeError, ValueError):
            known[ticker] = None

    def run_cycle(self) -> DemoCycleSummary:
        self._live_close_by_ticker = {}
        self._pricing_observations.clear()
        try:
            for row in self.storage.conn.execute(
                "SELECT ticker, close_time FROM markets WHERE close_time IS NOT NULL"
            ).fetchall():
                self._live_close_by_ticker[str(row["ticker"])] = str(row["close_time"])
        except Exception as exc:
            logger.warning("Failed loading market close times for deadman expiry: %s", exc)
        self._weather_fills = 0
        summary = super().run_cycle()
        summary.fills_reconciled += self._weather_fills
        self._record_live_activity(summary)
        if not self._last_reconciliation_ok:
            self._send_alert(
                category="API_ERROR",
                title="Live reconciliation failed (entries paused)",
                message=str(self._last_reconciliation_error or "Unknown reconciliation failure"),
                severity="CRITICAL",
                metadata={"trading_env": "production"},
            )
        return summary

    def _drain_resting_quotes(self):
        """Keep the last confirmed ledger state until order history and fills agree."""
        reason = "Live trader graceful shutdown"
        result = self.cancel_all_resting_orders(reason=reason)
        if not self._full_strategy:
            return result
        logger.info("Shutdown cancellation requests finished. Checking terminal orders and fills.")
        for attempt in range(2):
            if attempt:
                time.sleep(1)
            _, _, _, resting, _, _ = self._reconcile_account()
            if not self._last_reconciliation_ok or resting:
                continue
            # An unowned, missing or still-working order cannot pass on ACK alone.
            terminal = {row[0] for row in self.storage.conn.execute(
                """SELECT order_id FROM demo_orders WHERE trading_env=?
                   AND status IN ('canceled','executed') AND remaining_count=0""",
                (self._trading_env,))}
            if not result.failed and terminal.issuperset(result.order_ids_canceled):
                with self.storage.conn:
                    self.storage.conn.executemany(
                        """UPDATE demo_orders SET canceled_reason=?
                           WHERE trading_env=? AND order_id=? AND status='canceled'
                           AND canceled_reason IS NULL""",
                        [(f"EMERGENCY_CANCEL_ALL: {reason}", self._trading_env, oid)
                         for oid in result.order_ids_canceled],
                    )
                logger.info("Shutdown verified against terminal history, fills and positions.")
                return result
        raise SafetyViolationError("Shutdown cancellation or final account reconciliation unverified")

    def _cycle_result(self, summary):
        if not self._last_reconciliation_ok:
            return "account"
        if self._fill_wakeup.pending:
            return "fills"
        if self._exchange_unavailable:
            return "exchange"
        if summary.safety_blocks:
            return "blocked"
        if getattr(self, "_snapshot_expired", False):
            return "expired"
        if self._incomplete_markets:
            return "partial"
        if not summary.markets_evaluated:
            return "skipped"
        return None

    def _refresh_cycle_weather(self) -> None:
        if getattr(self, "_scan_health", None) is None or not self._fill_wakeup:
            return super()._refresh_cycle_weather()
        # A single worker keeps the original ordering, pacing and timeouts.
        # Join before the normal full account read, even on a weather error.
        self._weather_sync_at = 0.
        self._weather_backoff = 3.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="weather-read") as pool:
            self._weather_pool = pool
            try:
                super()._refresh_cycle_weather()
            finally:
                self._weather_pool = None

    def _weather_read(self, fetch, /, *args, **kwargs):
        pool = getattr(self, "_weather_pool", None)
        if pool is None:
            return super()._weather_read(fetch, *args, **kwargs)
        future = pool.submit(fetch, *args, **kwargs)
        wakeup = self._fill_wakeup
        while True:
            if wakeup.pending and not self._stop_requested and time.monotonic() >= self._weather_sync_at:
                self._weather_fills += _sync_fill_wakeup(self, self._scan_health)
                self._weather_sync_at = time.monotonic() + (self._weather_backoff if wakeup.pending else .5)
                self._weather_backoff = min(60., self._weather_backoff * 2) if wakeup.pending else 3.
                self._scan_health.publish("scanning", pending=wakeup.pending,
                                          reconciled=self._last_reconciliation_ok,
                                          fill_stream=wakeup.online.is_set())
            if future.done():
                return future.result()
            wait([future], timeout=.25)

    def _wait_for_scan(self, delay, health):
        """Serialize fill reconciliation with trading. Never submit on a wakeup."""
        wakeup = self._fill_wakeup
        deadline = time.monotonic() + delay
        last_check = time.monotonic()
        retry_pending = retry_used = False
        sync_at = publish_at = 0.
        backoff = 3.
        if health:
            health.state["next_scan"] = time.time() + delay
        while not self._stop_requested and (now := time.monotonic()) < deadline:
            if wakeup:
                # Keep the signed connection usable inside its 60s idle lifetime.
                interval = 55 if wakeup.online.is_set() and not retry_pending else 15
                if now - last_check >= interval and not wakeup.pending and deadline - now > 10:
                    retry_pending = False
                    try:
                        # Cover silent stream loss. This page can only trigger a full read.
                        for row in self.demo_client.get_fills(limit=100, paginate=False):
                            wakeup.notify(row)
                    except Exception as exc:
                        # Expedite one transport failure per idle period. The next
                        # poll still uses the shared budget and yields to a scan.
                        if (wakeup.online.is_set() and not retry_used
                                and isinstance(exc, (httpx.TimeoutException, httpx.NetworkError,
                                                     httpx.RemoteProtocolError))):
                            retry_pending = retry_used = True
                        logger.warning("Fill fallback unavailable (%s)", type(exc).__name__)
                    last_check = time.monotonic()
                if wakeup.pending and now >= sync_at and not self._stop_requested:
                    retry_pending = False
                    _sync_fill_wakeup(self, health)
                    last_check = time.monotonic()
                    sync_at = last_check + (backoff if wakeup.pending else .5)
                    backoff = min(60., backoff * 2) if wakeup.pending else 3.
                    publish_at = 0.
                if now >= publish_at:
                    health.publish("waiting", pending=wakeup.pending,
                                   reconciled=self._last_reconciliation_ok,
                                   fill_stream=wakeup.online.is_set())
                    publish_at = time.monotonic() + 5
            time.sleep(min(.5, max(0., deadline - time.monotonic())))

    def run_loop(
        self,
        *,
        interval_minutes: int = 3,
        max_cycles: int | None = None,
        max_consecutive_failures: int = 3,
    ) -> None:
        """Run production live trading continuously with fail-safe cancel-all on exit or error."""
        self._assert_execution_environment()

        def _stop(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d; stopping live trader cleanly after current cycle.", signum)
            self._stop_requested = True

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        lock_path = self.settings.db_path.parent / ".trader_production.lock"
        with ProcessLock(lock_path):
            self._send_alert(
                category="DAILY_DIGEST",
                title="Live production trader started",
                message=(
                    f"interval={interval_minutes}m dry_run={self.dry_run} "
                    f"max_open=${self.settings.safety.max_open_exposure_dollars:.2f} "
                    f"daily_stop=${self.settings.safety.max_daily_loss_dollars:.2f}"
                ),
                severity="INFO",
            )
            cycle = 0
            health = None
            if self._full_strategy and not self.dry_run:
                health = ExecutionHealth(self.settings.db_path)
                self._fill_wakeup = FillWakeup()
                self.demo_client.live_read_timeout = httpx.Timeout(8., connect=6.)
                self.demo_client.fill_pending = lambda: self._fill_wakeup.pending
                self._fill_wakeup.start(self.settings)
            self._consecutive_cycle_failures = 0
            try:
                while not self._stop_requested:
                    start = time.monotonic()
                    transient = False
                    if health:
                        health.publish("scanning", next_scan=None)
                    try:
                        self._scan_health = health
                        try:
                            res = self.run_cycle()
                        finally:
                            self._scan_health = None
                        if health:
                            reason = self._cycle_result(res)
                            health.finish(res.markets_evaluated, reason)
                            # An account read interrupted by a private fill still
                            # reports the account failure. Schedule a fresh scan
                            # after reconciliation without replaying any writes.
                            fill_race = reason == "fills" or (
                                reason == "account" and self._fill_wakeup.pending)
                            # Never retry a write. Reprice from scratch after the existing
                            # backoff only when the expired cycle did not change orders.
                            expired = reason == "expired" and not res.orders_canceled
                            transient = (reason is not None and (self._transport_failure or fill_race or expired)
                                         and not res.orders_submitted and not res.safety_blocks)
                            if reason:
                                logger.warning("Scan degraded (%s), consecutive=%d", reason, health.state["misses"])
                        self._consecutive_cycle_failures = 0
                        logger.info("Live production cycle %d finished: %s", cycle + 1, res)
                    except SafetyViolationError as exc:
                        logger.error(
                            "LIVE HARD SAFETY STOP: %s — canceling all resting orders before exit.",
                            exc,
                        )
                        cancel_res = self.cancel_all_resting_orders(reason=f"SafetyViolationError: {exc}")
                        self._send_alert(
                            category="SAFETY_STOP",
                            title="Live trader halted on SafetyViolationError",
                            message=str(exc),
                            severity="CRITICAL",
                            metadata={
                                "canceled": cancel_res.canceled,
                                "failed": cancel_res.failed,
                            },
                        )
                        break
                    except Exception as exc:
                        if health:
                            health.finish(0, "error")
                        self._consecutive_cycle_failures += 1
                        logger.exception(
                            "Live cycle %d error (%d/%d consecutive failures)",
                            cycle + 1,
                            self._consecutive_cycle_failures,
                            max_consecutive_failures,
                        )
                        if self._consecutive_cycle_failures >= max(1, int(max_consecutive_failures)):
                            reason = f"{self._consecutive_cycle_failures} consecutive cycle failures (last: {exc})"
                            logger.error("Triggering emergency cancel-all and halting live loop: %s", reason)
                            cancel_res = self.cancel_all_resting_orders(reason=reason)
                            self._send_alert(
                                category="API_ERROR",
                                title="Live trader halted after consecutive failures",
                                message=reason,
                                severity="CRITICAL",
                                metadata={
                                    "canceled": cancel_res.canceled,
                                    "failed": cancel_res.failed,
                                },
                            )
                            break

                    cycle += 1
                    if max_cycles is not None and cycle >= max_cycles:
                        break
                    normal = interval_minutes * 60
                    elapsed = time.monotonic() - start
                    delay = health.delay(normal, elapsed, transient) if health else max(5., normal - elapsed)
                    self._wait_for_scan(delay, health)
            finally:
                if health:
                    self._fill_wakeup.close()
                    health.publish("stopped", next_scan=None)
                if self._stop_requested and not self.dry_run:
                    try:
                        cancel_res = self._drain_resting_quotes()
                    except Exception:
                        logger.error("Live shutdown unverified. Reconcile before restarting.")
                        self._send_alert(category="SAFETY_STOP", title="Live shutdown unverified",
                                         message="Check resting orders, fills and positions before restart.",
                                         severity="ERROR")
                        raise
                    logger.info(
                        "Live trader graceful shutdown cancel-all: attempted=%d canceled=%d failed=%d",
                        cancel_res.attempted,
                        cancel_res.canceled,
                        cancel_res.failed,
                    )
                    self._send_alert(
                        category="DAILY_DIGEST",
                        title="Live production trader stopped gracefully",
                        message=f"Canceled {cancel_res.canceled}/{cancel_res.attempted} resting orders.",
                        severity="INFO",
                    )


def _pick_smoke_test_market(
    public_client: KalshiPublicClient,
    storage: WeatherStorage,
    *,
    explicit_ticker: str | None = None,
) -> dict[str, Any] | None:
    """Pick an open US Fahrenheit weather market suitable for a $0.01 post-only bid smoke test."""
    if explicit_ticker:
        if is_celsius_contract(explicit_ticker):
            raise SafetyViolationError("Refusing Celsius contract for smoke test")
        mkt = public_client.get_market(explicit_ticker)
        return mkt if mkt and str(mkt.get("status") or "").lower() == "active" else None

    series = [
        s
        for s in storage.get_active_series_tickers()
        if (s.startswith("KXHIGH") or s.startswith("KXLOWT")) and not is_celsius_contract(s)
    ] or ["KXHIGHNY", "KXHIGHCHI", "KXHIGHLAX"]
    for st in series:
        try:
            mkts = public_client.list_markets(series_ticker=st, status="open", limit=50, max_pages=1)
        except Exception:
            continue
        for m in mkts:
            tk = str(m.get("ticker") or "")
            if not tk or is_celsius_contract(tk, m):
                continue
            bid = parse_float(m.get("yes_bid_dollars"))
            ask = parse_float(m.get("yes_ask_dollars"))
            # Ensure $0.01 YES bid is far below touch so post-only cannot cross or fill.
            if bid is not None and ask is not None and bid >= 0.05 and ask <= 0.95:
                return m
    return None


def _run_ws_smoke_check(
    settings: BotSettings,
    ticker: str,
    *,
    ws_seconds: float = 5.0,
) -> dict[str, Any]:
    """Connect to Kalshi's authenticated production WebSocket and verify live messages."""
    async def _probe() -> dict[str, Any]:
        client = KalshiWebSocketClient(
            trading_base_url=settings.trading_base_url,
            safety_limits=settings.safety,
            api_key_id=settings.api_key_id,
            private_key_path=settings.private_key_path,
        )
        await client.stream_once(
            market_tickers=[ticker],
            channels=("orderbook_delta", "ticker"),
            max_seconds=max(1.0, float(ws_seconds)),
        )
        bk = client.books.get(ticker)
        return {
            "passed": client.messages_received > 0,
            "ticker": ticker,
            "messages_received": client.messages_received,
            "best_yes_bid": bk.best_yes_bid if bk else None,
            "best_yes_ask": bk.best_yes_ask if bk else None,
            "has_snapshot": bk.has_snapshot if bk else False,
        }

    try:
        return asyncio.run(_probe())
    except Exception as exc:
        return {
            "passed": False,
            "ticker": ticker,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_live_smoke_test(
    settings: BotSettings,
    *,
    check_ws: bool = True,
    execute_order_test: bool = False,
    test_ticker: str | None = None,
    ws_seconds: float = 5.0,
) -> dict[str, Any]:
    """Check connectivity only. A penny bid is outside the approved strategy."""
    if execute_order_test:
        _require_smoke_scope(test_ticker)
    if check_ws is not True:
        raise SafetyViolationError("Production preflight requires the WebSocket check")
    assert_production_execution(settings, dry_run=False)

    clock = check_clock_sync(allow_http_fallback=True)
    readiness = run_production_readiness_audit(settings)

    equity = readiness.get("equity") or {}
    cash = float(equity.get("cash_dollars") or 0.0)
    min_reserve = float(settings.safety.min_cash_reserve_dollars)
    funded_above_reserve = cash >= (min_reserve + 1.0)

    ws_result: dict[str, Any] | None = None
    dry_run_cycle: dict[str, Any] | None = None
    order_test_result: dict[str, Any] | None = None

    with WeatherStorage(settings.db_path) as storage, KalshiPublicClient(
        base_url=settings.trading_base_url
    ) as pub:
        sample_mkt = _pick_smoke_test_market(pub, storage, explicit_ticker=test_ticker)

        if check_ws:
            if sample_mkt is not None:
                ws_result = _run_ws_smoke_check(
                    settings,
                    str(sample_mkt["ticker"]),
                    ws_seconds=ws_seconds,
                )
            else:
                ws_result = {
                    "passed": False,
                    "error": "No open US Fahrenheit temperature market found for WS probe.",
                }

    # Run a full dry-run live strategy cycle to prove observation + pricing + proposal pipeline
    try:
        with LiveTrader(settings, dry_run=True, verify_clock=False) as dry_trader:
            cyc = dry_trader.run_cycle()
            dry_run_cycle = {
                "passed": cyc.markets_evaluated > 0,
                "markets_evaluated": cyc.markets_evaluated,
                "orders_proposed": cyc.orders_proposed,
                "safety_blocks": cyc.safety_blocks,
            }
    except Exception as exc:
        dry_run_cycle = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

    # Optional real $0.01 1-contract post_only bid submit -> verify resting -> immediate cancel
    if execute_order_test:
        if not readiness.get("production_ready_engineering"):
            order_test_result = {
                "passed": False,
                "error": "Refusing live order smoke test while prod-readiness blockers exist.",
            }
        elif not clock.healthy:
            order_test_result = {
                "passed": False,
                "error": f"Refusing live order smoke test while host clock is unhealthy: {clock.detail}",
            }
        elif cash < 1.0:
            order_test_result = {
                "passed": False,
                "error": f"Account cash (${cash:.2f}) is below $1.00; deposit funds first.",
            }
        elif sample_mkt is None:
            order_test_result = {
                "passed": False,
                "error": "No eligible US Fahrenheit temperature market found with yes_bid >= $0.05.",
            }
        else:
            order_test_result = _execute_penny_order_roundtrip(settings, sample_mkt)

    all_passed = (
        clock.healthy
        and bool(readiness.get("production_ready_engineering"))
        and bool(dry_run_cycle and dry_run_cycle.get("passed"))
        and (not check_ws or bool(ws_result and ws_result.get("passed")))
        and (not execute_order_test or bool(order_test_result and order_test_result.get("passed")))
    )

    return {
        "environment": "production",
        "ready_to_trade_live": False,
        "live_authorized": False,
        "scope": "connectivity_only",
        "checks_passed": all_passed,
        "funded_above_cash_reserve": funded_above_reserve,
        "cash_dollars": cash,
        "min_cash_reserve_dollars": min_reserve,
        "clock_sync": clock.__dict__,
        "prod_readiness": readiness,
        "ws_check": ws_result,
        "dry_run_cycle": dry_run_cycle,
        "order_roundtrip_test": order_test_result,
    }


def _require_smoke_scope(ticker):
    launch_review.require_order_scope(
        side="bid", price=0.01, contracts=1, post_only=True, reduce_only=False, ticker=ticker,
    )


def _execute_penny_order_roundtrip(
    settings: BotSettings,
    market: dict[str, Any],
) -> dict[str, Any]:
    """Place a single 1-contract $0.01 post_only YES bid, verify resting + balance, then cancel."""
    ticker = str(market["ticker"])
    _require_smoke_scope(ticker)
    series_ticker = ticker.split("-", 1)[0]
    guard = SafetyGuard(settings.trading_base_url, settings.safety)
    api_key = settings.api_key_id.get_secret_value().strip() if settings.api_key_id else ""
    assert settings.private_key_path is not None

    with WeatherStorage(settings.db_path) as storage, KalshiDemoClient(
        trading_base_url=settings.trading_base_url,
        api_key_id=api_key,
        private_key_path=settings.private_key_path,
        safety_guard=guard,
    ) as client:
        bal_before = client.get_balance(subaccount=0)
        resting_before = client.list_orders(status="resting")
        positions_before = client.get_positions(count_filter="position")
        hourly_used = storage.count_demo_orders_last_hour(trading_env="production")
        current_exp = sum(
            order_transitions.position_risk(p) for p in positions_before
        ) + sum(
            float(o.get("remaining_count_fp") or o.get("remaining_count") or 0.0)
            * float(o.get("yes_price_dollars") or 0.5)
            for o in resting_before
        )

        ctx = OrderSafetyContext(
            contracts=1,
            order_max_loss_dollars=0.01,
            current_open_exposure_dollars=current_exp,
            orders_placed_last_hour=hourly_used,
            realized_daily_loss_dollars=0.0,
            current_market_exposure_dollars=0.0,
            is_reduce_only=False,
        )
        cycle_bucket = f"smoke-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        coid = storage.make_deterministic_client_order_id(
            trading_env="production",
            market_ticker=ticker,
            side="bid",
            price=0.01,
            contracts=1,
            cycle_bucket=cycle_bucket,
            reduce_only=False,
            level_index=1,
        )
        storage.create_order_intent(
            client_order_id=coid,
            trading_env="production",
            market_ticker=ticker,
            series_ticker=series_ticker,
            side="bid",
            price=0.01,
            count=1,
            post_only=True,
            reduce_only=False,
            intent_key=f"{ticker}:bid:0.0100:1:L1:O:{cycle_bucket}",
        )

        order_id: str | None = None
        seen_resting = False
        bal_while_resting: float | None = None
        canceled_ok = False
        still_resting_after = True
        try:
            resp = client.create_order(
                ticker=ticker,
                side="bid",
                contracts=1,
                yes_price=0.01,
                post_only=True,
                reduce_only=False,
                client_order_id=coid,
                safety_ctx=ctx,
            )
            recorded = order_receipts.record_create(
                storage,
                resp,
                trading_env="production",
                ticker=ticker,
                series_ticker=series_ticker,
                client_id=coid,
                side="bid",
                price=0.01,
                contracts=1,
                post_only=True,
                immediate=False,
                now=utc_now_iso(),
            )
            order_id = str(recorded.get("order_id") or "")
            resting_mid = client.list_orders(status="resting")
            matched_resting = next((o for o in resting_mid if o.get("order_id") == order_id), None)
            seen_resting = matched_resting is not None
            bal_while_resting = client.get_balance(subaccount=0).balance_dollars
        finally:
            if order_id:
                cancel_row = {
                    "order_id": order_id,
                    "ticker": ticker,
                    "book_side": "bid",
                    "yes_price_dollars": "0.0100",
                    "initial_count_fp": "1.00",
                    "fill_count_fp": "0.00",
                    "remaining_count_fp": "1.00",
                }
                order_receipts.cancel_observed(client, cancel_row)
                canceled_ok = True
                storage.upsert_demo_order(
                    {
                        "order_id": order_id,
                        "client_order_id": coid,
                        "market_ticker": ticker,
                        "series_ticker": series_ticker,
                        "side": "bid",
                        "price": 0.01,
                        "count": 1.0,
                        "fill_count": 0.0,
                        "remaining_count": 0.0,
                        "status": "canceled",
                        "post_only": True,
                        "canceled_reason": "live-smoke-test immediate cancel",
                    },
                    trading_env="production",
                )

        resting_after = client.list_orders(status="resting")
        still_resting_after = any(o.get("order_id") == order_id for o in resting_after)
        bal_after = client.get_balance(subaccount=0)

        # Verify local production ledger reconciles cleanly with exchange after round-trip
        fills_after = client.get_fills(limit=100)
        positions_after = client.get_positions(count_filter="position")
        settlements_after = client.get_settlements(limit=100)
        order_transitions.check_account(
            client,
            storage.conn,
            "production",
            resting_after,
            fills_after,
            positions_after,
            settlements_after,
        )

        cash_reserved_delta = (
            round(bal_before.balance_dollars - bal_while_resting, 4)
            if bal_while_resting is not None
            else None
        )
        return {
            "passed": bool(order_id and seen_resting and canceled_ok and not still_resting_after),
            "ticker": ticker,
            "order_id": order_id,
            "price_dollars": 0.01,
            "contracts": 1,
            "seen_resting": seen_resting,
            "canceled_ok": canceled_ok,
            "still_resting_after_cancel": still_resting_after,
            "cash_before_dollars": round(bal_before.balance_dollars, 4),
            "cash_while_resting_dollars": round(bal_while_resting, 4) if bal_while_resting is not None else None,
            "cash_reserved_by_exchange_dollars": cash_reserved_delta,
            "cash_after_cancel_dollars": round(bal_after.balance_dollars, 4),
            "reconciled_clean": True,
        }
