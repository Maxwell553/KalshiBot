"""Stage 3 Demo Trading Runner: reconcile account, cancel stale orders, evaluate, trade, and report."""

from __future__ import annotations

import json
import logging
import signal
import sqlite3
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from kalshi_weather.backtest import log_loss
from kalshi_weather.collector import parse_event_target_date
from kalshi_weather.config import BotSettings
from kalshi_weather import public_makers
from kalshi_weather.fees import compute_fee, net_ev_per_contract
from kalshi_weather.kalshi_demo import KalshiDemoClient
from kalshi_weather.kalshi_public import KalshiPublicClient, parse_float
from kalshi_weather.model import (
    BracketSpec,
    CalibrationParams,
    build_temp_distribution,
    is_temp_physically_locked,
    load_empirical_calibrations,
    load_intraday_dsm_confirmed_flags,
    load_intraday_observed_extremes_detailed,
    load_latest_ensemble_members,
    load_latest_mos_guidance,
    load_latest_nws_point_forecast,
    load_remaining_day_nowcast_extreme,
    load_remaining_day_rain_guidance,
    load_rolling_model_station_biases,
    load_station_bias_adjustments,
    price_rain_probability,
    price_temperature_brackets,
    settled_before_date_lst,
    shrink_event_probs_with_traded_books,
    shrink_prob_with_traded_book,
)
from kalshi_weather.weather_mos import fetch_live_mos_bulletins
from kalshi_weather.weather_nws import (
    fetch_live_asos_metars,
    fetch_live_nws_cli_reports,
    fetch_live_nws_dsm_reports,
)
from kalshi_weather.weather_open_meteo import OpenMeteoEnsembleClient
from kalshi_weather.safety import (
    OrderSafetyContext,
    ProcessLock,
    SafetyGuard,
    SafetyViolationError,
)
from kalshi_weather.scaling import (
    PortfolioScaleAllocator,
    ScalingProfile,
    build_passive_ladder,
)
from kalshi_weather.stations import build_target_key, lst_day_utc_bounds
from kalshi_weather.storage import WeatherStorage, utc_now_iso
from kalshi_weather.strategy import (
    TradeProposal,
    evaluate_market_opportunity,
    get_station_region,
    minutes_until_close,
)

logger = logging.getLogger(__name__)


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

    def __init__(
        self,
        settings: BotSettings,
        *,
        dry_run: bool = False,
        calibration: CalibrationParams | None = None,
    ) -> None:
        self.settings = settings
        if settings.mirror_public_makers:
            public_makers.require_demo_profile(settings)
        self.dry_run = dry_run
        self._explicit_calibration = calibration
        self.calibration = calibration or CalibrationParams()
        self.safety_guard = SafetyGuard(settings.trading_base_url, settings.safety)
        # Always assert demo host & kill switch on startup
        self.safety_guard.assert_startup_safe()

        self.storage = WeatherStorage(settings.db_path)
        # Read open demo books via public DEMO read-only client
        self.demo_public = KalshiPublicClient(base_url=settings.trading_base_url)
        # Strictly read-only public Production market data client for fresh Bayesian reference priors
        self.prod_public = KalshiPublicClient(base_url=settings.market_data_base_url)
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
            )
        self._stop_requested = False
        self._trading_env = (settings.safety.trading_env or "demo").strip().lower()
        self._last_mos_refresh_monotonic: float = 0.0
        self._prev_mids: dict[str, float] = {}

    def close(self) -> None:
        self.demo_public.close()
        self.prod_public.close()
        if self.demo_client is not None:
            self.demo_client.close()
        self.storage.close()

    def __enter__(self) -> DemoTrader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _reconcile_account(self) -> tuple[float, float, list[dict[str, Any]], list[dict[str, Any]], int, int]:
        """Fetch live demo balance, positions, resting orders, fills, and settlements."""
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

        bal = self.demo_client.get_balance(subaccount=0)
        positions = self.demo_client.get_positions(count_filter="position")
        resting_orders = self.demo_client.list_orders(status="resting")
        fills_raw = self.demo_client.get_fills(limit=100)
        settlements_raw = self.demo_client.get_settlements(limit=100)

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

        # Keep local demo_orders table in sync with live resting orders & fills
        live_resting_ids = {str(o.get("order_id") or "") for o in resting_orders if o.get("order_id")}
        filled_order_ids = {str(f.get("order_id") or "") for f in norm_fills if f.get("order_id")}
        local_resting = self.storage.conn.execute(
            "SELECT order_id FROM demo_orders WHERE status = 'resting' AND trading_env = ?",
            (self._trading_env,),
        ).fetchall()
        now_sync = utc_now_iso()
        for r in local_resting:
            oid = str(r["order_id"])
            if oid not in live_resting_ids:
                new_status = "executed" if oid in filled_order_ids else "canceled"
                self.storage.conn.execute(
                    "UPDATE demo_orders SET status = ?, remaining_count = 0.0, updated_at = ? WHERE order_id = ?",
                    (new_status, now_sync, oid),
                )
        self.storage.conn.commit()

        return (
            bal.balance_dollars,
            bal.portfolio_value_dollars,
            positions,
            resting_orders,
            fills_new,
            settles_new,
        )

    def _refresh_highres_conus_forecasts(self) -> int:
        """Fetch latest hourly NOAA NBM 2.5km + HRRR 3km CONUS forecasts in 1 batched call (<0.5s)."""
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
            with OpenMeteoEnsembleClient() as om:
                batch = om.fetch_highres_conus_batch(
                    stations=stations, forecast_days=3, include_hourly=True
                )
            for mid, items in batch.items():
                for st, summaries, init_iso, compact_hourly in items:
                    self.storage.insert_open_meteo_run(
                        station_icao=str(st["icao_station"]),
                        model_id=mid,
                        init_time_utc=init_iso,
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
            logger.info("Refreshed high-res CONUS forecasts (NBM 2.5km + HRRR 3km): %d station-days stored", stored)
        except Exception as exc:
            logger.warning("High-res CONUS forecast refresh failed (falling back to cached runs): %s", exc)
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
            obs = fetch_live_asos_metars(icaos, hours=6, timeout_seconds=10.0)
            stored = 0
            if obs:
                stored = self.storage.insert_nws_observations(obs)
                logger.info(
                    "Refreshed live 0.1°C ASOS METARs: %d obs fetched across %d stations (%d upserted)",
                    len(obs),
                    len({o["station_icao"] for o in obs}),
                    stored,
                )
            dsm_rows = fetch_live_nws_dsm_reports(icaos, timeout_seconds=8.0)
            if dsm_rows:
                dsm_stored = self.storage.upsert_nws_dsm_reports(dsm_rows)
                logger.info(
                    "Refreshed official NWS ASOS DSM reports: %d bulletins across %d stations (%d upserted)",
                    len(dsm_rows),
                    len({r["station_icao"] for r in dsm_rows}),
                    dsm_stored,
                )
            cli_rows = fetch_live_nws_cli_reports(icaos, timeout_seconds=10.0)
            if cli_rows:
                cli_stored = self.storage.upsert_nws_dsm_reports(cli_rows)
                logger.info(
                    "Refreshed official NWS CLI reports: %d bulletins across %d stations (%d upserted)",
                    len(cli_rows),
                    len({r["station_icao"] for r in cli_rows}),
                    cli_stored,
                )
            return stored
        except Exception as exc:
            logger.warning("Live ASOS METAR/DSM refresh failed (falling back to cached obs): %s", exc)
        return 0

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
            mos_rows = fetch_live_mos_bulletins(icaos, models=("NBS", "GFS", "LAV"), timeout_seconds=12.0)
            if mos_rows:
                stored = self.storage.upsert_mos_forecasts(mos_rows)
                self._last_mos_refresh_monotonic = now_m
                logger.info("Refreshed live NOAA MOS (NBS/GFS/LAV): %d rows upserted", stored)
                return stored
        except Exception as exc:
            logger.warning("Live NOAA MOS refresh failed (falling back to cached runs): %s", exc)
        return 0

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

            rem = parse_float(o.get("remaining_count_fp") or o.get("remaining_count")) or 0.0
            action = str(o.get("action") or "").lower()
            side = str(o.get("side") or "bid").lower()
            is_sell_yes = (action == "sell") or (side == "ask")
            pos_qty = pos_qty_by_ticker.get(tk, 0.0)
            is_closing_order = (pos_qty > 0 and is_sell_yes and rem <= pos_qty + 1e-6) or (
                pos_qty < 0 and (not is_sell_yes) and rem <= abs(pos_qty) + 1e-6
            )

            cancel_reason: str | None = None
            if mins_left is not None and mins_left < cfg.min_minutes_to_close:
                cancel_reason = f"Inside close window ({mins_left:.1f}m < {cfg.min_minutes_to_close}m)."
            elif (not is_closing_order) and (not budget_tight) and age_m >= opening_stale_mins:
                cancel_reason = f"Stale opening order ({age_m:.1f}m >= {opening_stale_mins:.0f}m)."

            if cancel_reason and oid and tk:
                try:
                    self.demo_client.cancel_order(order_id=oid, market_ticker=tk)
                    canceled += 1
                    self.storage.upsert_demo_order(
                        {
                            "order_id": oid,
                            "client_order_id": o.get("client_order_id"),
                            "market_ticker": tk,
                            "side": str(o.get("side") or "bid"),
                            "price": parse_float(o.get("price")) or 0.0,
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

    def run_cycle(self) -> DemoCycleSummary:
        """Execute one full demo trading cycle with full audit logging."""
        self.safety_guard.assert_startup_safe()
        now = datetime.now(timezone.utc)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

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
        close_by_ticker: dict[str, str | None] = {}
        for st in series_tickers:
            if st == "KXRAIN" and not self.settings.strategy.trade_rain_markets:
                continue
            try:
                mkts = self.demo_public.list_markets(
                    series_ticker=st, status="open", limit=200, max_pages=1
                )
            except Exception as exc:
                logger.warning("Market fetch failed for %s: %s", st, exc)
                continue
            if mkts:
                demo_markets_by_series[st] = mkts
                for m in mkts:
                    mtk = str(m["ticker"])
                    demo_market_by_ticker[mtk] = m
                    close_by_ticker[mtk] = m.get("close_time")

        trading_active = (
            True
            if (self.dry_run or self.demo_client is None)
            else self.demo_client.is_trading_active()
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
        total_exposure = 0.0

        def _ticker_region(ticker: str) -> str:
            series_part = ticker.split("-", 1)[0]
            tkey = build_target_key(series_part, {"ticker": ticker})
            mp = self.storage.get_station_mapping_by_target(tkey)
            return get_station_region(mp["icao_station"] if mp else None)

        for p in positions:
            tk = str(p.get("ticker") or "")
            if not tk:
                continue
            qty = parse_float(p.get("position_fp") or p.get("position")) or 0.0
            pos_qty_by_ticker[tk] = qty
            exp = _estimate_position_exposure(p)
            total_exposure += exp
            exposure_by_ticker[tk] += exp
            exposure_by_region[_ticker_region(tk)] += exp

        for o in active_resting:
            tk = str(o.get("ticker") or "")
            if not tk:
                continue
            resting_by_ticker[tk].append(o)
            rem = parse_float(o.get("remaining_count_fp") or o.get("remaining_count")) or 0.0
            px = parse_float(o.get("yes_price_dollars") or o.get("price")) or 0.50
            action = str(o.get("action") or "").lower()
            side = str(o.get("side") or "bid").lower()
            is_sell_yes = (action == "sell") or (side == "ask")
            # Position-reducing closing orders consume $0.00 collateral on Kalshi — do not double-count!
            pos_qty = pos_qty_by_ticker.get(tk, 0.0)
            is_closing_order = (pos_qty > 0 and is_sell_yes and rem <= pos_qty + 1e-6) or (
                pos_qty < 0 and (not is_sell_yes) and rem <= abs(pos_qty) + 1e-6
            )
            if is_closing_order:
                continue
            resting_tickers.add(tk)
            cost_pc = (1.0 - px) if is_sell_yes else px
            exp = rem * cost_pc
            total_exposure += exp
            exposure_by_ticker[tk] += exp
            exposure_by_region[_ticker_region(tk)] += exp

        # Dynamic equity-scaled exposure ceiling: compound up to 85% of live account equity
        # (never exceeding configured hard safety cap or available cash collateral).
        account_equity = max(balance + portfolio_val, balance, 10.0)
        effective_max_exposure = min(
            self.settings.safety.max_open_exposure_dollars,
            round(0.85 * account_equity, 2),
        )

        realized_loss_today = self.storage.realized_demo_loss_today_dollars(trading_env=self._trading_env)
        self.storage.insert_demo_account_snapshot(
            {
                "snapshot_ts": now_iso,
                "balance_dollars": balance,
                "portfolio_value_dollars": portfolio_val,
                "open_positions_count": len(positions),
                "resting_orders_count": len(active_resting),
                "estimated_open_exposure_dollars": round(total_exposure, 2),
                "realized_daily_loss_dollars": round(realized_loss_today, 2),
            },
            trading_env=self._trading_env,
        )

        # Refresh live 0.1°C ASOS METARs (<0.4s) + hourly elite Open-Meteo models (<0.6s) + NOAA MOS (every 30m)
        self._refresh_live_asos_metars()
        self._refresh_highres_conus_forecasts()
        self._refresh_live_mos_bulletins()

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

        # Auto-fit empirical high/low calibration + per-station microclimate biases
        if self._explicit_calibration is not None:
            cal_by_metric = {
                "high": self._explicit_calibration,
                "low": self._explicit_calibration,
            }
        else:
            cal_by_metric = load_empirical_calibrations(self.storage.conn)
            logger.info(
                "Active calibration: high(n=%d, bias=%+.2f, scale=%.2f) low(n=%d, bias=%+.2f, scale=%.2f)",
                cal_by_metric["high"].sample_count,
                cal_by_metric["high"].bias_f,
                cal_by_metric["high"].spread_scale,
                cal_by_metric["low"].sample_count,
                cal_by_metric["low"].bias_f,
                cal_by_metric["low"].spread_scale,
            )
        station_biases = load_station_bias_adjustments(
            self.storage.conn,
            calibrations=cal_by_metric,
        )
        rolling_model_biases_cache: dict[str, dict[tuple[str, str], dict[str, float]]] = {}

        # Real-World Mode (default: use_prod_reference_oracle=False):
        # Strictly ZERO peeking at external Production quotes! Trade purely off real-world physical
        # meteorology (NBM 2.5km + HRRR 3km + ECMWF + NWS + exact 0.1°C ASOS METAR + remaining-day
        # physical envelope) and the traded exchange's own live orderbook.
        use_prod_oracle = bool(self.settings.strategy.use_prod_reference_oracle)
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
            logger.info("Kalshi Demo exchange maintenance (trading_active=False); skipping order actions this cycle.")
            return summary

        # --- Step A: Compute Pure Physical Meteorology Probabilities Across All Active Markets ---
        # Computed BEFORE exits so Real-World Mode manages exits strictly from physical meteorology
        # and live 0.1°C ASOS observations without touching any external exchange quotes!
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
                    if not mp:
                        continue
                    icao = str(mp["icao_station"])
                    tz_name = str(mp.get("timezone") or "America/New_York")
                    metric = "high" if is_high else "low"
                    ens = load_latest_ensemble_members(
                        self.storage.conn,
                        station_icao=icao,
                        target_date_lst=target_date,
                        as_of_utc=now_iso,
                    )
                    members = ens["max_temp_f"] if is_high else ens["min_temp_f"]
                    if not members:
                        continue
                    nws_temp, _ = load_latest_nws_point_forecast(
                        self.storage.conn,
                        station_icao=icao,
                        target_date_lst=target_date,
                        metric=metric,
                        as_of_utc=now_iso,
                        tz_name=tz_name,
                    )
                    obs_max, obs_min, _, obs_exact = load_intraday_observed_extremes_detailed(
                        self.storage.conn,
                        station_icao=icao,
                        target_date_lst=target_date,
                        tz_name=tz_name,
                        as_of_utc=now_iso,
                    )
                    dsm_max_conf, dsm_min_conf = load_intraday_dsm_confirmed_flags(
                        self.storage.conn,
                        station_icao=icao,
                        target_date_lst=target_date,
                        tz_name=tz_name,
                        as_of_utc=now_iso,
                        obs_max_f=obs_max,
                        obs_min_f=obs_min,
                    )
                    obs_dsm_conf = dsm_max_conf if is_high else dsm_min_conf
                    rem_ext, hrs_to_end = load_remaining_day_nowcast_extreme(
                        self.storage.conn,
                        station_icao=icao,
                        target_date_lst=target_date,
                        metric=metric,
                        as_of_utc=now_iso,
                        tz_name=tz_name,
                    )
                    obs_constraint = obs_max if is_high else obs_min
                    metric_cal = cal_by_metric[metric]
                    hr_pts = ens.get("highres_max_f" if is_high else "highres_min_f") or {}
                    mos_g = load_latest_mos_guidance(
                        self.storage.conn,
                        station_icao=icao,
                        target_date_lst=target_date,
                        metric=metric,
                        as_of_utc=now_iso,
                        tz_name=tz_name,
                    )
                    bias_cutoff = settled_before_date_lst(now_iso, target_date)
                    if bias_cutoff not in rolling_model_biases_cache:
                        rolling_model_biases_cache[bias_cutoff] = load_rolling_model_station_biases(
                            self.storage.conn,
                            before_date_lst=bias_cutoff,
                        )
                    model_st_biases = rolling_model_biases_cache[bias_cutoff].get((icao, metric))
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
                    obs_covers_start = True
                    if is_low and obs_constraint is not None:
                        try:
                            d_start, _ = lst_day_utc_bounds(date.fromisoformat(target_date), tz_name)
                            fo_row = self.storage.conn.execute(
                                """
                                SELECT MIN(obs_time_utc) FROM nws_observations
                                WHERE station_icao = ? AND obs_time_utc >= ? AND obs_time_utc <= ?
                                """,
                                (icao, d_start.strftime("%Y-%m-%dT%H:%M:%SZ"), now_iso),
                            ).fetchone()
                            if fo_row and fo_row[0]:
                                fo_dt = datetime.fromisoformat(str(fo_row[0]).replace("Z", "+00:00")).astimezone(timezone.utc)
                                obs_covers_start = (fo_dt - d_start).total_seconds() <= 7500
                            else:
                                obs_covers_start = False
                        except Exception:
                            obs_covers_start = False
                    is_phys_locked = is_temp_physically_locked(
                        metric=metric,
                        obs_constraint_f=obs_constraint,
                        obs_is_exact=obs_exact,
                        remaining_extreme_f=rem_ext,
                        remaining_sigma_f=dist.remaining_sigma_f,
                        hours_to_day_end=hrs_to_end,
                        obs_covers_day_start=obs_covers_start,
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
                        # Also treat individual brackets already physically eliminated by exact 0.1°C ASOS as locked
                        tk_locked = is_phys_locked or (
                            obs_exact and obs_constraint is not None and (p_w <= 0.015 or p_w >= 0.96)
                        )
                        pure_model_prob_by_ticker[tk] = p_w
                        phys_locked_by_ticker[tk] = tk_locked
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
                                "is_phys_locked": tk_locked,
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
                        if not mp:
                            continue
                        icao = str(mp["icao_station"])
                        tz_name = str(mp.get("timezone") or "America/New_York")
                        ens = load_latest_ensemble_members(
                            self.storage.conn,
                            station_icao=icao,
                            target_date_lst=target_date,
                            as_of_utc=now_iso,
                        )
                        if not ens["precip_in"]:
                            continue
                        rain_g = load_remaining_day_rain_guidance(
                            self.storage.conn,
                            station_icao=icao,
                            target_date_lst=target_date,
                            as_of_utc=now_iso,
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
                        p_rain = price_rain_probability(
                            member_precips_in=ens["precip_in"],
                            calibration=self.calibration,
                            nws_pop_pct=rain_g.nws_rem_pop_pct,
                            nbs_pop=rain_g.nbs_rem_pop,
                            gfs_pop=rain_g.gfs_rem_pop,
                            already_rained=rain_g.already_rained,
                            ecmwf_ifs_precips_in=ifs_p,
                            ecmwf_aifs_precips_in=aifs_p,
                            is_same_day=rain_g.is_same_day,
                            hours_to_day_end=rain_g.hours_to_day_end,
                            use_logit_blend=True,
                        )
                        is_post_cut = self._is_past_intraday_cutoff(st, target_date, tz_name, now)
                        pure_model_prob_by_ticker[tk] = p_rain
                        phys_locked_by_ticker[tk] = bool(rain_g.already_rained)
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
                                "is_phys_locked": bool(rain_g.already_rained),
                                "is_dsm_confirmed": bool(rain_g.already_rained),
                                "has_highres": rain_has_hr,
                                "sample_count": self.calibration.sample_count,
                            }
                        )

        # --- Step B: Automated Position Exits & $0-Fee Passive Closing Ladder (runs BEFORE new entries) ---
        # In Real-World Mode (use_prod_oracle=False), all exits and passive TP/salvage prices are computed
        # strictly from our pure physical weather model + live 0.1°C ASOS observations!
        recycle_pool: list[dict[str, Any]] = []
        if not self.dry_run and self.demo_client is not None and positions:
            sorted_positions = sorted(
                positions,
                key=lambda p: abs(parse_float(p.get("position_fp") or p.get("position")) or 0.0),
                reverse=True,
            )
            passive_submitted_this_cycle = 0
            exchange_unavailable = False
            for pos in sorted_positions:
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

                salvage_edge = net_exit_val - hold_val
                profit_vs_cost = net_exit_val - avg_cost
                is_salvage = has_live_exit and salvage_edge >= salvage_thresh
                is_take_profit = has_live_exit and net_exit_val >= 0.96 and hold_val >= 0.95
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
                if is_salvage or is_take_profit or is_convergence:
                    exit_tag = (
                        "MODEL-SALVAGE"
                        if is_salvage
                        else ("MODEL-TAKE_PROFIT" if is_take_profit else "MODEL-CONVERGENCE")
                    )
                    for ro in list(resting_by_ticker.get(tk, [])):
                        roid = str(ro.get("order_id") or "")
                        if roid:
                            try:
                                self.demo_client.cancel_order(order_id=roid, market_ticker=tk)
                                summary.orders_canceled += 1
                            except Exception:
                                pass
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
                        resp = self.demo_client.create_order(
                            ticker=tk,
                            side=exit_side,
                            contracts=close_qty,
                            yes_price=limit_yes,
                            post_only=False,
                            reduce_only=True,
                            safety_ctx=exit_ctx,
                        )
                        hourly_orders_used += 1
                        summary.orders_submitted += 1
                        fill_cnt = parse_float(resp.get("fill_count_fp") or resp.get("fill_count")) or 0.0
                        if fill_cnt > 0:
                            summary.orders_filled_immediately += 1
                            freed_exp = _estimate_position_exposure(pos) * (fill_cnt / abs(qty))
                            total_exposure = max(0.0, total_exposure - freed_exp)
                            exposure_by_ticker[tk] = max(0.0, exposure_by_ticker[tk] - freed_exp)
                            exposure_by_region[_ticker_region(tk)] = max(
                                0.0, exposure_by_region[_ticker_region(tk)] - freed_exp
                            )
                            balance += fill_cnt * net_exit_val
                            logger.info(
                                "AUTO-EXIT (%s) %s %dx @ yes=$%.2f (net_exit=$%.2f vs model_hold=$%.2f, cost=$%.2f, edge=%+.2f, filled=%.0f)",
                                exit_tag,
                                tk,
                                close_qty,
                                limit_yes,
                                net_exit_val,
                                hold_val,
                                avg_cost,
                                salvage_edge,
                                fill_cnt,
                            )
                    except Exception as exc:
                        logger.warning("Auto-exit failed for %s: %s", tk, exc)
                    continue

                if has_live_exit and net_exit_val >= 0.20:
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

                # --- $0-Fee, $0-Collateral Passive Closing Ladder (3 Modes, 100% Pure-Model Priced) ---
                existing_closes = resting_by_ticker.get(tk, [])
                tp_expiry = _passive_exit_expiry(
                    close_by_ticker.get(tk), self.settings.strategy.min_minutes_to_close
                )
                if tp_expiry is None:
                    continue
                tp_mode = ""
                target_tp_yes = 0.0
                valid_tp = False
                tp_side = "ask" if qty > 0 else "bid"

                if hold_val >= 0.95 and avg_cost <= 0.94:
                    tp_mode = "PASSIVE-TP-LOCKED"
                    target_tp_yes = 0.98 if qty > 0 else 0.02
                    valid_tp = (
                        (best_yes_bid is None or target_tp_yes > best_yes_bid)
                        if qty > 0
                        else (best_yes_ask is None or target_tp_yes < best_yes_ask)
                    )
                elif hold_val >= avg_cost + 0.03 and hold_val < 0.95:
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
                    elif hold_val >= avg_cost + 0.05:
                        # Real-World Mode strictly +EV $0-fee/$0-collateral passive exit:
                        # Require >= +6c above BOTH physical model AND market-shrunk posterior,
                        # and >= +8c above average cost basis so any fill strictly beats holding.
                        p_shrunk_tp = shrink_prob_with_traded_book(
                            p_weather=fair_yes,
                            traded_bid=best_yes_bid,
                            traded_ask=best_yes_ask,
                            obs_physically_locked=bool(phys_locked_by_ticker.get(tk)),
                        )
                        shrunk_hold = p_shrunk_tp if qty > 0 else (1.0 - p_shrunk_tp)
                        safe_hold_floor = max(hold_val, shrunk_hold)
                        target_exit_val = round(
                            min(0.96, max(safe_hold_floor + 0.06, avg_cost + 0.08)),
                            2,
                        )
                        if target_exit_val >= safe_hold_floor + 0.055 and target_exit_val <= 0.96:
                            tp_mode = "PASSIVE-TP-RW"
                            if qty > 0:
                                target_tp_yes = target_exit_val
                                valid_tp = (
                                    0.10 <= target_tp_yes <= 0.96
                                    and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                                )
                            else:
                                target_tp_yes = round(1.0 - target_exit_val, 2)
                                valid_tp = (
                                    0.04 <= target_tp_yes <= 0.90
                                    and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                                )
                elif hold_val < avg_cost - 0.03:
                    tp_mode = "PASSIVE-SALVAGE"
                    salvage_exit_val = round(min(0.94, max(0.06, hold_val + 0.05)), 2)
                    if qty > 0:
                        target_tp_yes = salvage_exit_val
                        valid_tp = (
                            0.06 <= target_tp_yes <= 0.94
                            and (best_yes_bid is None or target_tp_yes > best_yes_bid)
                        )
                    else:
                        target_tp_yes = round(1.0 - salvage_exit_val, 2)
                        valid_tp = (
                            0.06 <= target_tp_yes <= 0.94
                            and (best_yes_ask is None or target_tp_yes < best_yes_ask)
                        )

                # A cancel may race a fill. Reconcile quantity on the next cycle
                # before placing any replacement, even on a successful cancel.
                had_resting_order = bool(existing_closes)
                for ro in list(existing_closes):
                    roid = str(ro.get("order_id") or "")
                    ro_px = parse_float(ro.get("yes_price_dollars") or ro.get("price"))
                    ro_rem = parse_float(ro.get("remaining_count_fp") or ro.get("remaining_count")) or 0.0
                    stale_or_bad = (not valid_tp) or (ro_px is None) or (ro_rem > abs(qty) + 1e-6)
                    if not stale_or_bad and ro_px is not None:
                        if qty > 0:
                            stale_or_bad = (ro_px < target_tp_yes - 0.06) or (ro_px > target_tp_yes + 0.08)
                        else:
                            stale_or_bad = (ro_px > target_tp_yes + 0.06) or (ro_px < target_tp_yes - 0.08)
                    if stale_or_bad and roid:
                        try:
                            self.demo_client.cancel_order(order_id=roid, market_ticker=tk)
                            summary.orders_canceled += 1
                            existing_closes.remove(ro)
                        except Exception as exc:
                            logger.warning("Unconfirmed passive exit cancel on %s: %s", tk, exc)

                # Reserve >=45% of max_orders_per_hour strictly for urgent AUTO-EXITs & Step C entries
                # so resting $0-collateral passive TP orders can NEVER starve high-EV entries or salvage.
                passive_slot_cap = max(int(self.settings.safety.max_orders_per_hour * 0.55), 5)
                tp_qty = min(int(abs(qty)), self.settings.safety.max_contracts_per_order)
                expected_exit_val = target_tp_yes if qty > 0 else (1.0 - target_tp_yes)
                worth_passive_slot = (tp_qty >= 4) or ((tp_qty * expected_exit_val) >= 3.00)
                if (
                    valid_tp
                    and worth_passive_slot
                    and not had_resting_order
                    and passive_submitted_this_cycle < 3
                    and hourly_orders_used < passive_slot_cap
                ):
                    tp_ctx = OrderSafetyContext(
                        contracts=tp_qty,
                        order_max_loss_dollars=0.0,
                        current_open_exposure_dollars=0.0,
                        orders_placed_last_hour=hourly_orders_used,
                        realized_daily_loss_dollars=realized_loss_today,
                        is_reduce_only=True,
                    )
                    try:
                        resp = self.demo_client.create_order(
                            ticker=tk,
                            side=tp_side,
                            contracts=tp_qty,
                            yes_price=target_tp_yes,
                            post_only=True,
                            reduce_only=False,
                            safety_ctx=tp_ctx,
                            expiration_time=tp_expiry,
                        )
                        hourly_orders_used += 1
                        passive_submitted_this_cycle += 1
                        summary.orders_submitted += 1
                        tp_oid = str(resp.get("order_id") or "")
                        if tp_oid:
                            resting_by_ticker.setdefault(tk, []).append(resp)
                            self.storage.upsert_demo_order(
                                {
                                    "order_id": tp_oid,
                                    "client_order_id": resp.get("client_order_id"),
                                    "market_ticker": tk,
                                    "series_ticker": st_part,
                                    "side": tp_side,
                                    "price": target_tp_yes,
                                    "count": tp_qty,
                                    "fill_count": 0.0,
                                    "remaining_count": float(tp_qty),
                                    "status": "resting",
                                    "post_only": True,
                                    "created_at": now_iso,
                                },
                                trading_env=self._trading_env,
                            )
                        logger.info(
                            "%s %s %s %dx @ yes=$%.2f (cost=$%.2f, model_hold=$%.2f, $0 fee/$0 collateral)",
                            tp_mode,
                            tp_side.upper(),
                            tk,
                            tp_qty,
                            target_tp_yes,
                            avg_cost,
                            hold_val,
                        )
                    except Exception as exc:
                        if "503" in str(exc) or "service_unavailable" in str(exc):
                            logger.warning("Kalshi Demo order engine returned 503; pausing passive closes for this cycle.")
                            exchange_unavailable = True
                        else:
                            logger.debug("Passive TP skipped on %s: %s", tk, exc)

        # --- Step C: Build Entry Proposals (Real-World Event-Normalized Shrunk Posterior vs Traded Book) ---
        mirror = self.settings.mirror_public_makers
        if mirror:
            # Replace only the entry book. No comparisons against a reference midpoint
            # or taker trades across venues. Exits still manage actual demo inventory.
            market_eval_records = public_makers.entry_records(market_eval_records)
        rw_shrunk_by_ticker: dict[str, float] = {}
        event_mid_sum_by_evt: dict[str, float] = {}
        if not use_prod_oracle:
            by_evt_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in market_eval_records:
                by_evt_recs[rec["event_ticker"]].append(rec)
            for evt_k, recs in by_evt_recs.items():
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
                e_probs, e_mid_sum = shrink_event_probs_with_traded_books(
                    entries, is_partition=is_temp_evt
                )
                rw_shrunk_by_ticker.update(e_probs)
                event_mid_sum_by_evt[evt_k] = e_mid_sum

        # Identify unfilled opening maker orders (strictly excluding $0-collateral closing/TP orders
        # on held positions) so high-EV immediate TAKER sweeps (>= +12c/ct) can reclaim collateral
        # rather than being starved by unfilled passive makers when near effective_max_exposure.
        held_pos_tickers = {
            str(pos.get("ticker") or "")
            for pos in positions
            if abs(parse_float(pos.get("position_fp") or pos.get("position")) or 0.0) >= 1.0
        }
        unfilled_opening_orders: list[tuple[dict[str, Any], float, str, str]] = []
        reclaimable_maker_exposure = 0.0
        for ro in active_resting:
            rtk = str(ro.get("ticker") or ro.get("market_ticker") or "")
            if not rtk or rtk in held_pos_tickers:
                continue
            r_rem = parse_float(ro.get("remaining_count_fp") or ro.get("remaining_count")) or 0.0
            r_px = parse_float(ro.get("yes_price_dollars") or ro.get("price")) or 0.50
            r_act = str(ro.get("action") or "").lower()
            r_side = str(ro.get("side") or "bid").lower()
            r_is_sell_yes = (r_act == "sell") or (r_side == "ask")
            r_exp = r_rem * ((1.0 - r_px) if r_is_sell_yes else r_px)
            r_reg = _ticker_region(rtk)
            unfilled_opening_orders.append((ro, r_exp, rtk, r_reg))
            reclaimable_maker_exposure += r_exp

        eval_total_exposure = max(0.0, total_exposure - reclaimable_maker_exposure)

        all_proposals: list[TradeProposal] = []
        for rec in market_eval_records:
            m = rec["market"]
            tk = str(m["ticker"])
            st = rec["series_ticker"]
            evt = rec["event_ticker"]
            icao = rec["station_icao"]
            reg = get_station_region(icao)
            y_bid = parse_float(m.get("yes_bid_dollars"))
            y_ask = parse_float(m.get("yes_ask_dollars"))
            y_bid_sz = parse_float(m.get("yes_bid_size_fp"))
            y_ask_sz = parse_float(m.get("yes_ask_size_fp"))
            prev_mid = self._prev_mids.get(tk)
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
                obs_is_dsm_confirmed=bool(rec.get("is_dsm_confirmed", False)),
                max_clip_contracts=(
                    self.settings.strategy.max_clip_contracts_per_level
                    if self.settings.strategy.enable_scaled_channels or mirror
                    else None
                ),
            )
            if y_bid is not None and y_ask is not None and 0.0 <= y_bid <= y_ask <= 1.0:
                self._prev_mids[tk] = 0.5 * (y_bid + y_ask)
            all_proposals.append(prop)

        # Rank actionable proposals: confirmed immediate TAKER fills FIRST by risk-adjusted Return on Capital (ROC),
        # so high-ROC (+25-50%) trades get funded first and locked-in overnight bonds (+10-15%) soak up remaining cash!
        actionable = [p for p in all_proposals if p.action != "SKIP"]
        skips = [p for p in all_proposals if p.action == "SKIP"]

        def _roc_score(p: TradeProposal) -> float:
            px = float(p.limit_price or 0.5)
            cost_pc = px if p.side == "bid" else max(1.0 - px, 0.05)
            win_p = p.model_prob if p.side == "bid" else (1.0 - p.model_prob)
            roc = p.net_ev_per_contract / max(cost_pc, 0.05)
            return roc * (1.0 + 0.5 * win_p)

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
        # In Real-World Mode (use_prod_oracle=False), $0-fee passive MAKER quotes are a primary source of
        # edge on wide spreads (avoiding both taker fees and crossing 10-30c spreads), so we allow up to
        # 4 new makers/cycle and 10 resting makers total!
        maker_submitted_this_cycle = 0
        if use_prod_oracle:
            max_makers_per_cycle = 2 if total_exposure < (0.30 * effective_max_exposure) else 0
            max_total_resting = 2
        else:
            max_makers_per_cycle = 4
            max_total_resting = 10
        # Only count OPENING maker orders against max_total_resting so $0-collateral passive
        # closing orders on held positions never starve out new $0-fee opening maker quotes!
        held_pos_tickers = {
            str(pos.get("ticker") or "")
            for pos in positions
            if abs(parse_float(pos.get("position_fp") or pos.get("position")) or 0.0) >= 1.0
        }
        current_resting_count = sum(
            1
            for ro in active_resting
            if str(ro.get("ticker") or ro.get("market_ticker") or "") not in held_pos_tickers
        )

        def _refine_taker_l2(
            prop: TradeProposal,
            *,
            rem_mkt_budget: float,
            rem_reg_budget: float,
            rem_tot_budget: float,
            rem_cash_budget: float,
        ) -> tuple[int, float, float] | None:
            """Check live L2 orderbook before firing a TAKER IOC order.

            Returns `(contracts, sweep_limit_price, max_loss_dollars)` or `None` if liquidity vanished.
            Walks up to 5 book levels to capture all +EV depth in 1 single IOC order with price improvement.
            """
            if self.dry_run:
                return (prop.contracts, float(prop.limit_price or 0.5), prop.max_loss_dollars)
            try:
                ob = self.demo_public.get_orderbook(prop.market_ticker, depth=5)
            except Exception:
                return (prop.contracts, float(prop.limit_price or 0.5), prop.max_loss_dollars)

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
                        else min(budget, max(prop.max_loss_dollars * 1.5, 6.0))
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
                return (total_qty, worst_px, round(total_qty * worst_px + fee, 4))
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
                        else min(budget, max(prop.max_loss_dollars * 1.5, 6.0))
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
                return (total_qty, worst_px, round(total_qty * cost_pc + fee, 4))

        for item in recycle_pool:
            rtk = str(item["ticker"])
            p_shrunk_yes = rw_shrunk_by_ticker.get(rtk)
            if p_shrunk_yes is not None:
                item["shrunk_hold_val"] = p_shrunk_yes if item["is_yes"] else (1.0 - p_shrunk_yes)
        recycled_positions_this_cycle = 0
        recycled_dollars_this_cycle = 0.0

        for p in actionable:
            if p.is_maker and (maker_submitted_this_cycle >= max_makers_per_cycle or current_resting_count >= max_total_resting):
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
                        self.demo_client.cancel_order(order_id=roid, market_ticker=rtk)
                        self.storage.upsert_demo_order(
                            {
                                "order_id": roid,
                                "client_order_id": ro.get("client_order_id"),
                                "market_ticker": rtk,
                                "side": str(ro.get("side") or "bid"),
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
                        unfilled_opening_orders.remove((ro, r_exp, rtk, r_reg))
                        total_exposure = max(0.0, total_exposure - r_exp)
                        exposure_by_ticker[rtk] = max(0.0, exposure_by_ticker[rtk] - r_exp)
                        exposure_by_region[r_reg] = max(0.0, exposure_by_region[r_reg] - r_exp)
                        balance += r_exp
                        current_resting_count = max(0, current_resting_count - 1)
                        freed += r_exp
                        logger.info(
                            "PREEMPTED unfilled maker %s ($%.2f freed) for high-EV TAKER %s (ev=+$%.2f/ct)",
                            rtk,
                            r_exp,
                            p.market_ticker,
                            p.net_ev_per_contract,
                        )
                    except Exception:
                        pass
                rem_reg = eff_reg_cap - exposure_by_region[p.region]
                rem_tot = effective_max_exposure - total_exposure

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
                and recycled_positions_this_cycle < 2
                and recycled_dollars_this_cycle < 15.0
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
                    probe_cts, probe_px, probe_cost = probe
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
                        freed_cash = 0.0
                        for cand in cands:
                            if (
                                freed_cash >= target_free
                                or recycled_positions_this_cycle >= 2
                                or recycled_dollars_this_cycle >= 15.0
                                or hourly_orders_used + 2 > self.settings.safety.max_orders_per_hour
                            ):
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
                                    self.demo_client.cancel_order(order_id=roid, market_ticker=ctk)
                                    self.storage.upsert_demo_order(
                                        {
                                            "order_id": roid,
                                            "client_order_id": ro.get("client_order_id"),
                                            "market_ticker": ctk,
                                            "side": str(ro.get("side") or c_side),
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
                                except Exception:
                                    pass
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
                                resp = self.demo_client.create_order(
                                    ticker=ctk,
                                    side=c_side,
                                    contracts=c_qty,
                                    yes_price=c_exec_lim,
                                    post_only=False,
                                    reduce_only=True,
                                    safety_ctx=exit_ctx,
                                )
                                hourly_orders_used += 1
                                summary.orders_submitted += 1
                                order_obj = resp.get("order") if isinstance(resp.get("order"), dict) else resp
                                fill_cnt = parse_float(order_obj.get("fill_count_fp") or order_obj.get("fill_count")) or 0.0
                                if fill_cnt > 0:
                                    summary.orders_filled_immediately += 1
                                    orig_qty = max(float(cand["qty"]), 1.0)
                                    freed_exp = float(cand["pos_exp"]) * min(fill_cnt / orig_qty, 1.0)
                                    reclaimed = fill_cnt * max(c_net - 0.01 if c_exec_lim != c_lim else c_net, 0.0)
                                    total_exposure = max(0.0, total_exposure - freed_exp)
                                    exposure_by_ticker[ctk] = max(0.0, exposure_by_ticker[ctk] - freed_exp)
                                    c_reg = str(cand["region"])
                                    exposure_by_region[c_reg] = max(0.0, exposure_by_region[c_reg] - freed_exp)
                                    balance += reclaimed
                                    realized_loss_today += max(0.0, freed_exp - reclaimed)
                                    freed_cash += reclaimed
                                    recycled_positions_this_cycle += 1
                                    recycled_dollars_this_cycle += reclaimed
                                    recycle_pool[:] = [x for x in recycle_pool if str(x.get("ticker")) != ctk]
                                    logger.info(
                                        "CAPITAL-RECYCLE %s %dx @ yes=$%.2f (lim=$%.2f, hold_roi=%+.1f%% -> %s target_roi=%+.1f%%, cash_freed=$%.2f)",
                                        ctk,
                                        int(fill_cnt),
                                        c_lim,
                                        c_exec_lim,
                                        cand["roi_hold"] * 100.0,
                                        p.market_ticker,
                                        probe_roi * 100.0,
                                        reclaimed,
                                    )
                                else:
                                    logger.info(
                                        "CAPITAL-RECYCLE %s %dx @ lim=$%.2f returned 0 fills (status=%s)",
                                        ctk,
                                        c_qty,
                                        c_exec_lim,
                                        order_obj.get("status"),
                                    )
                            except Exception as exc:
                                logger.warning("Capital recycle exit failed for %s: %s", ctk, exc)
                        rem_reg = eff_reg_cap - exposure_by_region[p.region]
                        rem_tot = effective_max_exposure - total_exposure

            eff_contracts = p.contracts
            eff_limit = float(p.limit_price or 0.5)
            eff_max_loss = p.max_loss_dollars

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
                        continue
                    eff_contracts, eff_limit, eff_max_loss = refined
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
                        continue

            cash_reserve = float(self.settings.safety.min_cash_reserve_dollars)
            avail_budget = min(rem_mkt, rem_reg, rem_tot, max(balance - cash_reserve, 0.0))
            if p.is_maker and eff_max_loss > avail_budget + 1e-6 and avail_budget > 0.0:
                cost_pc = eff_limit if p.side == "bid" else max(1.0 - eff_limit, 0.01)
                resized_cts = min(eff_contracts, int(avail_budget / cost_pc))
                if resized_cts >= 1:
                    eff_contracts = resized_cts
                    eff_max_loss = round(resized_cts * cost_pc, 4)

            if eff_max_loss > rem_mkt + 1e-6 or eff_max_loss > rem_reg + 1e-6 or eff_max_loss > rem_tot + 1e-6 or eff_max_loss > max(balance - cash_reserve, 0.0) + 1e-6:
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
                            f"(rem_region=${rem_reg:.2f}, rem_total=${rem_tot:.2f})."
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
            )

            order_id: str | None = None
            final_action = p.action
            final_reason = p.reason
            expiry = None
            if mirror:
                if not public_makers.fresh_station(self.storage.conn, p, self.settings.safety):
                    logger.warning("Skipping %s due to stale station data", p.market_ticker)
                    continue
                expiry = public_makers.confirm_ask(
                    p, demo_market_by_ticker[p.market_ticker],
                    self.settings.strategy.min_minutes_to_close,
                    self.settings.strategy.stale_order_minutes,
                )
                if expiry is None:
                    logger.info("Skipping %s after public maker recheck", p.market_ticker)
                    continue
                final_reason = f"PUBLIC_MAKER expires={expiry} {p.reason}"

            try:
                self.safety_guard.check_order_allowed(safety_ctx)
                summary.orders_proposed += 1
                if p.is_maker:
                    maker_submitted_this_cycle += 1

                if not self.dry_run and self.demo_client is not None:
                    assert p.side is not None
                    resp = self.demo_client.create_order(
                        ticker=p.market_ticker,
                        side=p.side,
                        contracts=eff_contracts,
                        yes_price=eff_limit,
                        post_only=p.is_maker,
                        safety_ctx=safety_ctx,
                        **({"expiration_time": expiry} if expiry is not None else {}),
                    )
                    order_id = str(resp.get("order_id") or "")
                    fill_cnt = parse_float(resp.get("fill_count_fp") or resp.get("fill_count")) or 0.0
                    rem_cnt = parse_float(resp.get("remaining_count_fp") or resp.get("remaining_count")) or 0.0
                    status = str(resp.get("status") or "").lower()
                    if status not in ("executed", "resting", "canceled"):
                        status = "executed" if rem_cnt == 0 and fill_cnt > 0 else ("resting" if rem_cnt > 0 else "canceled")

                    self.storage.upsert_demo_order(
                        {
                            "order_id": order_id,
                            "client_order_id": resp.get("client_order_id"),
                            "market_ticker": p.market_ticker,
                            "series_ticker": p.series_ticker,
                            "side": p.side,
                            "price": eff_limit,
                            "count": eff_contracts,
                            "fill_count": fill_cnt,
                            "remaining_count": rem_cnt,
                            "status": status,
                            "post_only": p.is_maker,
                            "created_at": now_iso,
                        },
                        trading_env=self._trading_env,
                    )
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
                        balance = max(0.0, balance - actual_exp - actual_fee)
                        if rem_cnt > 0:
                            resting_tickers.add(p.market_ticker)

                    # Optional L2/L3 passive ladder rungs when KALSHI_LADDER_LEVELS > 1.
                    # Every deeper rung still goes through `self.safety_guard.check_order_allowed`.
                    if p.is_maker and self.settings.strategy.ladder_levels > 1 and p.side in ("bid", "ask"):
                        scale_prof = ScalingProfile.for_bankroll(
                            account_equity,
                            ladder_levels=self.settings.strategy.ladder_levels,
                        )
                        scale_alloc = PortfolioScaleAllocator(
                            equity_dollars=account_equity,
                            profile=scale_prof,
                            hard_max_open_exposure=effective_max_exposure,
                            hard_max_single_market_exposure=self.settings.safety.max_single_market_exposure_dollars,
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
                            min_net_ev=min(self.settings.strategy.maker_safety_margin, 0.02),
                            allocator=scale_alloc,
                            profile=scale_prof,
                            max_price_cap=(0.65 if p.series_ticker == "KXRAIN" else None),
                        )
                        for rung in rungs:
                            if rung.level_index <= 1 or abs(rung.limit_price - eff_limit) < 0.005:
                                continue
                            if balance - rung.max_loss_dollars < self.settings.safety.min_cash_reserve_dollars:
                                continue
                            rung_ctx = OrderSafetyContext(
                                contracts=rung.contracts,
                                order_max_loss_dollars=rung.max_loss_dollars,
                                current_open_exposure_dollars=total_exposure,
                                orders_placed_last_hour=hourly_orders_used,
                                realized_daily_loss_dollars=realized_loss_today,
                                current_market_exposure_dollars=exposure_by_ticker[p.market_ticker],
                                is_reduce_only=False,
                                data_stale_reason=data_stale_reason,
                            )
                            try:
                                self.safety_guard.check_order_allowed(rung_ctx)
                                r_resp = self.demo_client.create_order(
                                    ticker=p.market_ticker,
                                    side=p.side,
                                    contracts=rung.contracts,
                                    yes_price=rung.limit_price,
                                    post_only=True,
                                    safety_ctx=rung_ctx,
                                )
                                r_oid = str(r_resp.get("order_id") or "")
                                r_fill = parse_float(r_resp.get("fill_count_fp") or r_resp.get("fill_count")) or 0.0
                                r_rem = parse_float(r_resp.get("remaining_count_fp") or r_resp.get("remaining_count")) or 0.0
                                r_stat = str(r_resp.get("status") or "").lower()
                                if r_stat not in ("executed", "resting", "canceled"):
                                    r_stat = "executed" if r_rem == 0 and r_fill > 0 else ("resting" if r_rem > 0 else "canceled")
                                self.storage.upsert_demo_order(
                                    {
                                        "order_id": r_oid,
                                        "client_order_id": r_resp.get("client_order_id"),
                                        "market_ticker": p.market_ticker,
                                        "series_ticker": p.series_ticker,
                                        "side": p.side,
                                        "price": rung.limit_price,
                                        "count": rung.contracts,
                                        "fill_count": r_fill,
                                        "remaining_count": r_rem,
                                        "status": r_stat,
                                        "post_only": True,
                                        "created_at": now_iso,
                                    },
                                    trading_env=self._trading_env,
                                )
                                summary.orders_submitted += 1
                                hourly_orders_used += 1
                                r_eff = r_fill + r_rem
                                if r_eff > 0:
                                    r_cpc = rung.limit_price if p.side == "bid" else (1.0 - rung.limit_price)
                                    r_exp = round(r_eff * r_cpc, 4)
                                    total_exposure += r_exp
                                    exposure_by_ticker[p.market_ticker] += r_exp
                                    exposure_by_region[p.region] += r_exp
                                    balance = max(0.0, balance - r_exp)
                                    if r_rem > 0:
                                        current_resting_count += 1
                            except SafetyViolationError as r_exc:
                                logger.debug("Ladder rung L%d blocked by SafetyGuard on %s: %s", rung.level_index, p.market_ticker, r_exc)
                                break
                            except Exception as r_exc:
                                logger.warning("Ladder rung L%d submission failed on %s: %s", rung.level_index, p.market_ticker, r_exc)
                                break
                else:
                    # Dry-run still tracks simulated budget consumption cleanly
                    total_exposure += eff_max_loss
                    exposure_by_ticker[p.market_ticker] += eff_max_loss
                    exposure_by_region[p.region] += eff_max_loss
                    if p.is_maker:
                        resting_tickers.add(p.market_ticker)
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
                final_action = "ERROR"
                final_reason = f"Demo order submission error: {exc}"
                logger.error("Order submission failed on %s: %s", p.market_ticker, exc)
                if "503" in final_reason or "service_unavailable" in final_reason:
                    logger.warning("Kalshi Demo exchange appears paused/503; deferring remaining submissions to next cycle.")
                    break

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
                    "order_id": order_id,
                    "dry_run": 1 if self.dry_run else 0,
                    "inputs_json": None,
                }
            )

        return summary

    def run_loop(self, *, interval_minutes: int = 10, max_cycles: int | None = None) -> None:
        """Continuously run demo trading cycles with graceful SIGINT/SIGTERM handling."""
        def _stop(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d; stopping demo trader after current cycle.", signum)
            self._stop_requested = True

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)

        lock_path = self.settings.db_path.parent / f".trader_{self._trading_env}.lock"
        with ProcessLock(lock_path):
            cycle = 0
            while not self._stop_requested:
                start = time.monotonic()
                try:
                    res = self.run_cycle()
                    logger.info("Demo cycle %d finished: %s", cycle + 1, res)
                except SafetyViolationError as exc:
                    logger.error("HARD SAFETY STOP: %s", exc)
                    break
                except Exception:
                    logger.exception("Demo cycle %d encountered an error", cycle + 1)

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
def generate_demo_daily_report(db_path: Path | str) -> dict[str, Any]:
    """Summarize Stage 3 demo account balance, orders, fills, PnL, and calibration."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        latest_acct = conn.execute(
            "SELECT * FROM demo_account_snapshots ORDER BY snapshot_ts DESC LIMIT 1"
        ).fetchone()

        orders_by_status = {
            r["status"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM demo_orders GROUP BY status"
            ).fetchall()
        }
        fills_agg = conn.execute(
            """
            SELECT COUNT(*) AS cnt,
                   COALESCE(SUM(count), 0) AS total_contracts,
                   COALESCE(SUM(fee_dollars), 0) AS total_fees
            FROM demo_fills
            """
        ).fetchone()
        settle_agg = conn.execute(
            """
            SELECT COUNT(*) AS cnt,
                   COALESCE(SUM(revenue_dollars), 0) AS revenue,
                   COALESCE(SUM(yes_total_cost_dollars + no_total_cost_dollars), 0) AS cost,
                   COALESCE(SUM(fee_cost_dollars), 0) AS fees,
                   COALESCE(SUM(net_pnl_dollars), 0) AS net_pnl
            FROM demo_settlements
            """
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
    lines = ["# Stage 3 Demo Trading Report", ""]
    acct = report.get("latest_account")
    if acct:
        lines.extend(
            [
                "## Account Snapshot (DEMO)",
                f"- Timestamp: `{acct['snapshot_ts']}`",
                f"- Cash Balance: **${acct['balance_dollars']:.2f}** | Portfolio Value: **${acct['portfolio_value_dollars']:.2f}**",
                f"- Open Positions: **{acct['open_positions_count']}** | Resting Orders: **{acct['resting_orders_count']}** | Est. Exposure: **${acct['estimated_open_exposure_dollars']:.2f}**",
                f"- Realized Daily Loss: **${acct['realized_daily_loss_dollars']:.2f}**",
                "",
            ]
        )
    s = report.get("settlements") or {}
    f = report.get("fills") or {}
    lines.extend(
        [
            "## Execution & PnL Summary",
            f"- Orders by status: `{report.get('orders_by_status')}`",
            f"- Fills: **{f.get('cnt', 0)}** ({f.get('total_contracts', 0)} contracts, fees **${float(f.get('total_fees') or 0):.2f}**)",
            f"- Settled Markets: **{s.get('cnt', 0)}** | Revenue: **${float(s.get('revenue') or 0):.2f}** | Cost: **${float(s.get('cost') or 0):.2f}** | Fees: **${float(s.get('fees') or 0):.2f}** | **Net Realized PnL: ${float(s.get('net_pnl') or 0):+.2f}**",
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
    """Run an end-to-end Go/No-Go production-readiness audit against live config, DB, and API."""
    checks: list[dict[str, Any]] = []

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
    if key_ok:
        try:
            guard = SafetyGuard(settings.trading_base_url, settings.safety)
            with KalshiDemoClient(
                trading_base_url=settings.trading_base_url,
                api_key_id=api_key,
                private_key_path=settings.private_key_path,  # type: ignore[arg-type]
                safety_guard=guard,
            ) as client:
                bal = client.get_balance(subaccount=0)
                pos = client.get_positions(count_filter="position")
                ords = client.list_orders(status="resting")
                active = client.is_trading_active()
            tot_eq = round(bal.balance_dollars + bal.portfolio_value_dollars, 2)
            equity_info = {
                "cash_dollars": round(bal.balance_dollars, 4),
                "portfolio_value_dollars": round(bal.portfolio_value_dollars, 2),
                "total_equity_dollars": tot_eq,
                "open_positions": len(pos),
                "resting_orders": len(ords),
                "exchange_trading_active": active,
            }
            _add(
                "authenticated_api_reconciliation",
                True,
                f"cash=${bal.balance_dollars:.2f}, pv=${bal.portfolio_value_dollars:.2f}, total=${tot_eq:.2f}, pos={len(pos)}, resting={len(ords)}, active={active}",
            )
        except Exception as exc:
            _add("authenticated_api_reconciliation", False, f"API check failed: {exc}")
    else:
        _add("authenticated_api_reconciliation", False, "Skipped because credentials are missing.")

    # 5. Live meteorological data freshness (ASOS obs, Open-Meteo ensembles, NOAA MOS)
    try:
        st = WeatherStorage(settings.db_path)
        try:
            env = settings.safety.trading_env.strip().lower()
            fresh = st.get_latest_data_freshness()
            n_series = len(st.get_active_series_tickers())
            cals = load_empirical_calibrations(st.conn)
            settled_days_row = st.conn.execute(
                "SELECT COUNT(DISTINCT target_date) FROM settlements WHERE result IN ('yes','no')"
            ).fetchone()
            settled_days = int(settled_days_row[0] or 0) if settled_days_row else 0
            loss_today = st.realized_demo_loss_today_dollars(trading_env=env)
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
            f"{settled_days} settled calendar days collected (recommended >=20 days for full seasonal confidence; start real money with small initial cap and scale up)",
            blocker=False,
        )
        headroom_ok = (
            loss_today < settings.safety.max_daily_loss_dollars
            and orders_hr < settings.safety.max_orders_per_hour
        )
        _add(
            "daily_loss_and_hourly_headroom",
            headroom_ok,
            f"env={env}, realized_loss_today=${loss_today:.2f}/${settings.safety.max_daily_loss_dollars:.2f}, orders_last_hr={orders_hr}/{settings.safety.max_orders_per_hour}",
        )
    except Exception as exc:
        _add("meteorological_data_freshness", False, f"DB check failed: {exc}")

    # 6. Risk limits sanity
    risk_ok = (
        settings.safety.max_daily_loss_dollars > 0
        and settings.safety.max_open_exposure_dollars > 0
        and settings.safety.max_single_market_exposure_dollars > 0
        and settings.safety.max_contracts_per_order > 0
        and settings.safety.max_orders_per_hour > 0
        and settings.strategy.max_dollars_per_trade <= settings.safety.max_open_exposure_dollars
    )
    _add(
        "risk_limits_configured",
        risk_ok,
        f"max_exp=${settings.safety.max_open_exposure_dollars:.2f}, max_single_mkt=${settings.safety.max_single_market_exposure_dollars:.2f}, max_trade=${settings.strategy.max_dollars_per_trade:.2f}, max_region=${settings.strategy.max_region_exposure_dollars:.2f}, max_daily_loss=${settings.safety.max_daily_loss_dollars:.2f}, max_cts={settings.safety.max_contracts_per_order}, max_hr={settings.safety.max_orders_per_hour}, cash_reserve=${settings.safety.min_cash_reserve_dollars:.2f}",
    )

    blockers_failed = [c for c in checks if c["status"] == "FAIL" and c["blocker"]]
    warnings = [c for c in checks if c["status"] == "WARN"]
    return {
        "production_ready_engineering": len(blockers_failed) == 0,
        "blockers_failed": len(blockers_failed),
        "warnings": len(warnings),
        "equity": equity_info,
        "checks": checks,
    }
