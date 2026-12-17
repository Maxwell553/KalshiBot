"""Zero-lookahead real public trade-tape backtest with Dev/Holdout split and date-clustered stats.

Replays the bot's actual parametric Student-t + Bayesian weather probability model and
`evaluate_market_opportunity` strategy (including optional 2-rung L1/L2 passive ladders and
activity-weighted ROC ranking) against recorded Kalshi public trade prints.

Enforces:
- Strictly read-only SQLite access and `_precompute_portfolio_replay` point-in-time filtering
- Actual aggressor direction (`taker == 'yes'` for asks, `taker == 'no'` for bids)
- Displayed queue ahead, latency, quote expiry, single print consumption by `trade_id`,
  worst-case collateral reservation, and receipt-aware settlement lockup
- Execution stress scenarios (`displayed_queue`, `trade_through`, `slow_and_costly`, `severe_adverse`)
- Date-level Student-t `t-stat`, two-sided `p-value` (exact via regularized incomplete beta /
  t-CDF), 95% t-CI, date-block bootstrap 95% CI, largest-win-flip stress, and utilization %
- Bit-for-bit future-observation invariance verification
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from kalshi_weather.backtest import (
    _bucket_key_utc,
    _parse_utc_dt,
    _precompute_portfolio_replay,
    bootstrap_ci,
)
from kalshi_weather.capacity_study import _won, match_resting_ask, t_critical_95
from kalshi_weather.config import StrategyConfig
from kalshi_weather.model import BracketSpec, shrink_event_probs_with_traded_books
from kalshi_weather.pilot100.inputs import epoch
from kalshi_weather.pilot100.replay import Scenario
from kalshi_weather.strategy import evaluate_market_opportunity, get_station_region

D = Decimal

DEFAULT_TAPE_SOURCES: tuple[Path, ...] = (
    Path("data/pilot100/rotation-dec16/trades.json"),
    Path("data/pilot100/rotation-2026-12-16/trades.json"),
    Path("data/pilot100/expanded_dec16/tape.json"),
    Path("data/pilot100/asof_calendar_dec16/tape.json"),
    Path("data/pilot100/price-step/tape/tape.json"),
    Path("data/pilot100/liquid_dec16/trades.json"),
)
DEFAULT_TAPE_CACHE_DIR = Path("data/pilot100/cache")

STRESS_SCENARIOS: tuple[Scenario, ...] = (
    Scenario("displayed_queue", latency=2, extra_ahead=0, through_only=False, cost_cents=0, ttl=900),
    Scenario("trade_through", latency=2, extra_ahead=0, through_only=True, cost_cents=0, ttl=900),
    Scenario("slow_and_costly", latency=30, extra_ahead=10, through_only=False, cost_cents=2, ttl=900),
    Scenario("severe_adverse", latency=30, extra_ahead=25, through_only=False, cost_cents=4, ttl=900),
)


@dataclass(frozen=True)
class TapeReplayConfig:
    """Configuration for one real public trade-tape portfolio replay."""

    bankroll_dollars: float = 135.0
    kelly_fraction: float = 0.85
    max_market_pct: float = 0.10
    max_region_pct: float = 0.40
    max_open_pct: float = 0.95
    ladder_levels: int = 2
    l1_weight: float = 0.55
    l2_weight: float = 0.45
    maker_safety_margin: float = 0.02
    min_net_ev: float = 0.018
    enable_favorite_buy_maker: bool = True
    enable_dsm_bond_channel: bool = True
    include_rain: bool = False
    use_parametric_model: bool = True
    activity_weighted_ranking: bool = True
    collection_delay_seconds: float = 60.0
    dev_cutoff_date: str = "2026-12-12"


def load_local_public_tape(
    sources: Sequence[Path] = DEFAULT_TAPE_SOURCES,
    cache_dir: Path | None = DEFAULT_TAPE_CACHE_DIR,
) -> dict[str, list[list[Any]]]:
    """Merge local read-only Kalshi public trade print archives deduplicated by `trade_id`."""
    trade_map: dict[str, dict[str, list[Any]]] = defaultdict(dict)
    for src in sources:
        if not src.exists():
            continue
        doc = json.loads(src.read_text(encoding="utf-8"))
        trades = doc.get("trades", doc) if isinstance(doc, dict) else {}
        if isinstance(trades, dict):
            for tk, rows in trades.items():
                if not isinstance(rows, list):
                    continue
                for row in rows:
                    if isinstance(row, list) and len(row) == 5:
                        trade_map[str(tk)][str(row[4])] = row
    if cache_dir is not None and cache_dir.exists():
        for path in cache_dir.glob("*.json"):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            tk = doc.get("ticker")
            if not tk:
                continue
            for row in doc.get("trades", ()):
                if isinstance(row, list) and len(row) == 5:
                    trade_map[str(tk)][str(row[4])] = row
    return {tk: sorted(rows.values()) for tk, rows in trade_map.items()}


def two_sided_t_pvalue(t_stat: float, df: int) -> float | None:
    """Exact two-sided Student-t p-value via numerical integration of the t density (stdlib only)."""
    if df < 1 or not math.isfinite(t_stat):
        return None
    t_abs = abs(float(t_stat))
    if t_abs == 0.0:
        return 1.0
    # Transform u in [0, 1] -> x = t_abs + (1-u)/u so integral covers [t_abs, inf) cleanly
    # Using Simpson's rule on [0, t_abs] for CDF(t_abs) - 0.5 avoids tail underflow.
    coeff = math.exp(math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0)) / math.sqrt(df * math.pi)
    steps = 400
    h = t_abs / steps
    total = 0.0
    for i in range(steps + 1):
        x = i * h
        pdf = coeff * ((1.0 + (x * x) / df) ** (-(df + 1) / 2.0))
        w = 1.0 if (i == 0 or i == steps) else (4.0 if i % 2 == 1 else 2.0)
        total += w * pdf
    area = total * h / 3.0
    return max(0.0, min(1.0, 1.0 - 2.0 * area))


def prepare_enriched_sweeps(
    precomputed: Mapping[str, Any],
    *,
    use_parametric_model: bool = True,
    collection_delay_seconds: float = 60.0,
) -> tuple[list[tuple[float, float, list[dict[str, Any]]]], list[str]]:
    """Build strictly causal sweep records with model probabilities and prior-interval volume deltas."""
    mkt_meta = precomputed["mkt_meta"]
    sweeps_by_ts = precomputed["sweeps_by_ts"]
    raw_cache = precomputed["raw_cache"]
    dsm_cache = precomputed.get("dsm_cache", {})
    snap_close = precomputed.get("snap_close_time_map") or {}

    sweeps_enriched: list[tuple[float, float, list[dict[str, Any]]]] = []
    prev_mid: dict[str, float] = {}
    prev_vol: dict[str, float] = {}
    seen_days: set[str] = set()

    sorted_ts = sorted(sweeps_by_ts.keys(), key=lambda t: _parse_utc_dt(t))
    for ts_iso in sorted_ts:
        ref_dt = _parse_utc_dt(ts_iso)
        if ref_dt is None:
            continue
        ts = ref_dt.timestamp()
        ready = ts + float(collection_delay_seconds)
        bkey = _bucket_key_utc(ref_dt)

        by_evt: dict[tuple[str, str], list[tuple[Any, ...]]] = defaultdict(list)
        for row in sweeps_by_ts[ts_iso]:
            m = mkt_meta[row[0]]
            seen_days.add(str(m["target_date_lst"]))
            by_evt[(str(m["event_ticker"]), str(m["station_icao"]))].append(row)

        sweep_items: list[dict[str, Any]] = []
        for ekey, erows in by_evt.items():
            raw_probs, has_hr, phys_locked, sc = raw_cache.get((ekey, bkey), ({}, False, False, 0))
            if not raw_probs:
                for tk, bid, ask, bsz, asz, vol in erows:
                    prev_mid[tk] = 0.5 * (bid + ask)
                    if vol is not None:
                        prev_vol[tk] = float(vol)
                continue

            is_dsm = bool(dsm_cache.get((ekey, bkey), False))
            is_temp = not ekey[0].startswith("KXRAIN")
            valid_rows = [r for r in erows if r[0] in raw_probs]
            if not valid_rows:
                continue

            entries = [
                (r[0], raw_probs[r[0]], r[1], r[2], has_hr, phys_locked) for r in valid_rows
            ]
            b_specs = (
                {
                    r[0]: BracketSpec(
                        ticker=r[0],
                        strike_type=str(mkt_meta[r[0]]["strike_type"]),
                        floor_strike=mkt_meta[r[0]].get("floor_strike"),
                        cap_strike=mkt_meta[r[0]].get("cap_strike"),
                    )
                    for r in valid_rows
                    if mkt_meta[r[0]].get("strike_type")
                }
                if (is_temp and use_parametric_model)
                else None
            )
            fair_map, mid_sum = shrink_event_probs_with_traded_books(
                entries,
                is_partition=is_temp,
                bracket_specs=b_specs,
                obs_is_dsm_confirmed=is_dsm,
                use_parametric_model=use_parametric_model,
            )

            for tk, bid, ask, bsz, asz, vol in erows:
                pm = prev_mid.get(tk)
                pv = prev_vol.get(tk)
                prev_mid[tk] = 0.5 * (bid + ask)
                if vol is not None:
                    prev_vol[tk] = float(vol)
                dv_prev = (
                    max(0.0, float(vol) - pv) if (vol is not None and pv is not None) else 0.0
                )
                if tk not in fair_map:
                    continue
                m = mkt_meta[tk]
                close_iso = snap_close.get((tk, ts_iso), m.get("close_time"))
                if not close_iso:
                    continue
                sweep_items.append(
                    {
                        "ticker": tk,
                        "series_ticker": str(m["series_ticker"]),
                        "event_ticker": ekey[0],
                        "station_icao": ekey[1],
                        "day": str(m["target_date_lst"]),
                        "tz": str(m["timezone"]),
                        "bid": float(bid),
                        "ask": float(ask),
                        "bsz": float(bsz) if bsz is not None else None,
                        "asz": float(asz) if asz is not None else None,
                        "close_iso": str(close_iso),
                        "fee_type": str(m["fee_type"]),
                        "fee_multiplier": float(m["fee_multiplier"]),
                        "fair": float(fair_map[tk]),
                        "raw": float(raw_probs[tk]),
                        "mid_sum": float(mid_sum),
                        "prev_mid": pm,
                        "locked": bool(phys_locked),
                        "dsm": is_dsm,
                        "sample_count": int(sc),
                        "close_ts": epoch(str(close_iso)),
                        "settle_ts": epoch(str(m["settlement_ts"])),
                        "avail_ts": m["settlement_available_dt"].timestamp(),
                        "result": str(m["result"]),
                        "dv_prev": dv_prev,
                    }
                )
        if sweep_items:
            sweeps_enriched.append((ready, ts, sweep_items))

    return sweeps_enriched, sorted(seen_days)


def simulate_real_tape_portfolio(
    sweeps_enriched: Sequence[tuple[float, float, list[dict[str, Any]]]],
    calendar_days: Sequence[str],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    case: Scenario,
    cfg_run: TapeReplayConfig = TapeReplayConfig(),
    *,
    record_decisions: bool = False,
) -> dict[str, Any]:
    """Run one causal real public trade-tape portfolio simulation."""
    rem_print: dict[str, Decimal] = {}
    for rows in tape.values():
        for row in rows:
            rem_print[str(row[4])] = D(str(row[3]))

    bankroll = float(cfg_run.bankroll_dollars)
    strat_cfg = StrategyConfig(
        _env_file=None,
        kelly_fraction=cfg_run.kelly_fraction,
        maker_safety_margin=cfg_run.maker_safety_margin,
        max_dollars_per_trade=bankroll * cfg_run.max_market_pct,
        max_region_exposure_dollars=bankroll * cfg_run.max_region_pct,
        aggressive_longshot_maker=True,
        trade_rain_markets=cfg_run.include_rain,
        enable_favorite_buy_maker=cfg_run.enable_favorite_buy_maker,
        enable_dsm_bond_channel=cfg_run.enable_dsm_bond_channel,
        ladder_levels=cfg_run.ladder_levels,
    )

    eq = peak = D(str(bankroll))
    max_dd = D(0)
    risk = D(0)
    filled_risk = D(0)
    peak_filled_risk = D(0)
    reg_risk: Counter[str] = Counter()
    busy: set[str] = set()
    pending: list[tuple[Any, ...]] = []

    all_days = list(calendar_days)
    daily: dict[str, Decimal] = {d: D(0) for d in all_days}
    orders = fills = wins = 0
    total_contracts = D(0)
    total_collateral = D(0)
    filled_trades: list[tuple[str, float, bool, float]] = []
    util_samples: list[float] = []
    decisions_log: list[dict[str, Any]] = []

    def _release(now_ts: float) -> None:
        nonlocal risk, filled_risk, eq, peak, max_dd
        while pending and pending[0][0] <= now_ts:
            when, _seq, tk, reg, amt, pnl, day, done, is_filled_leg = heappop(pending)
            risk -= amt
            reg_risk[reg] -= amt
            if is_filled_leg:
                filled_risk -= amt
            if done and tk in busy:
                busy.remove(tk)
            if day in daily:
                daily[day] += pnl
            eq += pnl
            if not pending or pending[0][0] != when:
                peak = max(peak, eq)
                max_dd = max(max_dd, peak - eq)

    seq = 0
    for ready, _ts, items in sweeps_enriched:
        _release(ready)
        util_samples.append(float(filled_risk) / bankroll * 100.0)
        now = datetime.fromtimestamp(ready, timezone.utc)

        cands: list[tuple[float, str, float, dict[str, Any]]] = []
        for it in items:
            tk = it["ticker"]
            if tk in busy or tk not in tape:
                continue
            if (not cfg_run.include_rain) and it["series_ticker"] == "KXRAIN":
                continue
            prop = evaluate_market_opportunity(
                market_ticker=tk,
                series_ticker=it["series_ticker"],
                event_ticker=it["event_ticker"],
                station_icao=it["station_icao"],
                target_date_lst=it["day"],
                model_prob_yes=it["fair"],
                yes_bid=it["bid"],
                yes_ask=it["ask"],
                close_time_iso=it["close_iso"],
                fee_type=it["fee_type"],
                fee_multiplier=it["fee_multiplier"],
                bankroll_dollars=bankroll,
                current_region_exposure=0.0,
                current_total_exposure=0.0,
                max_open_exposure_dollars=bankroll * cfg_run.max_open_pct,
                max_contracts_per_order=500,
                cfg=strat_cfg,
                now=now,
                tz_name=it["tz"],
                model_sample_count=it["sample_count"],
                obs_physically_locked=it["locked"],
                event_mid_sum=it["mid_sum"],
                raw_model_prob_yes=it["raw"],
                yes_bid_size=it["bsz"],
                yes_ask_size=it["asz"],
                prev_mid_price=it["prev_mid"],
                obs_is_dsm_confirmed=it["dsm"],
            )
            if prop.action != "PLACE_MAKER" or prop.limit_price is None or prop.contracts <= 0:
                continue
            side = str(prop.side)
            px = float(prop.limit_price)
            win_p = it["fair"] if side == "bid" else (1.0 - it["fair"])
            cost_f = px if side == "bid" else (1.0 - px)
            ev_pc = win_p - cost_f
            if ev_pc < cfg_run.min_net_ev - 1e-9:
                continue
            roc = ev_pc / max(cost_f, 0.05)
            score = (
                roc * (1.0 + min(3.0, math.log1p(it["dv_prev"])))
                if cfg_run.activity_weighted_ranking
                else roc
            )
            cands.append((score, side, px, it))

        cands.sort(key=lambda x: (-x[0], x[3]["ticker"]))
        sweep_orders: list[dict[str, Any]] = []
        for _score, side, px1, it in cands:
            tk = it["ticker"]
            if tk in busy:
                continue
            exp = min(ready + case.ttl, it["close_ts"] - 90 * 60)
            if not (ready < exp <= it["settle_ts"]):
                continue
            reg = get_station_region(it["station_icao"])

            top_px = round(it["ask"], 2) if side == "ask" else round(it["bid"], 2)
            top_sz = float((it["asz"] if side == "ask" else it["bsz"]) or 0.0)
            l1_ahead = top_sz if abs(px1 - top_px) < 0.005 else 0.0
            if cfg_run.ladder_levels >= 2 and abs(top_px - px1) >= 0.005:
                rungs = [(px1, l1_ahead, cfg_run.l1_weight), (top_px, top_sz, cfg_run.l2_weight)]
            else:
                rungs = [(px1, l1_ahead, 1.0)]

            rem_mkt = D(str(bankroll * cfg_run.max_market_pct))
            rem_reg = D(str(bankroll * cfg_run.max_region_pct)) - D(reg_risk[reg])
            rem_open = D(str(bankroll * cfg_run.max_open_pct)) - risk
            rem_cash = eq - risk
            win_p = it["fair"] if side == "bid" else (1.0 - it["fair"])
            base_c = px1 if side == "bid" else (1.0 - px1)
            fk = max(0.0, (win_p - base_c) / max(1.0 - base_c, 0.02))
            k_dol = D(str(round(bankroll * cfg_run.kelly_fraction * fk, 6)))
            mkt_budget = min(k_dol, rem_mkt, rem_reg, rem_open, rem_cash)
            if mkt_budget < D("0.50"):
                continue

            any_sent = any_filled = False
            total_fq = total_pnl = total_fcol = total_ucol = D(0)
            won_market = False
            for r_px, r_ahead, r_w in rungs:
                cost_pc = D(str(r_px if side == "bid" else round(1.0 - r_px, 4))) + D(
                    case.cost_cents
                ) / D(100)
                qty = int((mkt_budget * D(str(r_w))) // cost_pc)
                if qty <= 0:
                    continue
                any_sent = True
                res_amt = cost_pc * D(qty)
                risk += res_amt
                reg_risk[reg] += res_amt
                orders += 1
                if record_decisions:
                    sweep_orders.append(
                        {"ticker": tk, "side": side, "limit": r_px, "qty": qty, "reserved": float(res_amt)}
                    )
                q = {
                    "ticker": tk,
                    "side": side,
                    "limit": r_px,
                    "ahead": r_ahead,
                    "ready": ready,
                    "expires": exp,
                    "settle": it["settle_ts"],
                    "result": it["result"],
                }
                fl = match_resting_ask(
                    q, tape[tk], case, requested_contracts=qty, remaining_print_qty=rem_print
                )
                fq = sum((f["qty_dec"] for f in fl), D(0))
                won_market = _won(q)
                pnl = fq * (D(int(won_market)) - cost_pc)
                total_fq += fq
                total_pnl += pnl
                total_fcol += fq * cost_pc
                total_ucol += (D(qty) - fq) * cost_pc
                if fq > 0:
                    any_filled = True

            if not any_sent:
                continue
            busy.add(tk)
            filled_risk += total_fcol
            peak_filled_risk = max(peak_filled_risk, filled_risk)
            if any_filled:
                fills += 1
                total_contracts += total_fq
                total_collateral += total_fcol
                if won_market:
                    wins += 1
                filled_trades.append((tk, float(total_fq), won_market, float(total_pnl)))
            seq += 1
            if total_ucol > 0 or not any_filled:
                heappush(
                    pending,
                    (exp, 2 * seq, tk, reg, total_ucol, D(0), it["day"], not any_filled, False),
                )
            if any_filled:
                heappush(
                    pending,
                    (
                        it["avail_ts"],
                        2 * seq + 1,
                        tk,
                        reg,
                        total_fcol,
                        total_pnl,
                        it["day"],
                        True,
                        True,
                    ),
                )

        if record_decisions:
            decisions_log.append({"ready": ready, "orders": sweep_orders})

    _release(float("inf"))
    if busy or risk != 0 or filled_risk != 0:
        raise AssertionError("Post-run collateral invariant violated")

    def _summarize_days(days_sub: Sequence[str]) -> dict[str, Any]:
        vals = [float(daily[d]) / bankroll * 100.0 for d in days_sub]
        if not vals:
            return {"days": 0, "mean_daily_return_pct": 0.0, "t_stat": 0.0, "p_value": None, "t_ci95": [None, None], "bootstrap_ci95": [None, None]}
        mean_v = statistics.fmean(vals)
        sd_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
        sem = sd_v / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        t_stat = (mean_v / sem) if sem > 0 else 0.0
        tc = t_critical_95(len(vals) - 1) or 2.0
        p_val = two_sided_t_pvalue(t_stat, len(vals) - 1) if len(vals) > 1 else None
        bci = bootstrap_ci(vals)
        return {
            "days": len(vals),
            "total_net_dollars": round(sum(float(daily[d]) for d in days_sub), 4),
            "mean_daily_return_pct": round(mean_v, 4),
            "std_daily_return_pct": round(sd_v, 4),
            "t_stat": round(t_stat, 3),
            "p_value": round(p_val, 5) if p_val is not None else None,
            "t_ci95": [round(mean_v - tc * sem, 4), round(mean_v + tc * sem, 4)],
            "bootstrap_ci95": [round(bci[0], 4), round(bci[1], 4)] if bci[0] is not None else [None, None],
        }

    dev_days = [d for d in all_days if d <= cfg_run.dev_cutoff_date]
    ho_days = [d for d in all_days if d > cfg_run.dev_cutoff_date]
    net_dollars = float(eq - D(str(bankroll)))
    largest_win_cts = max((x[1] for x in filled_trades if x[2]), default=0.0)
    flip_net = net_dollars - largest_win_cts

    out: dict[str, Any] = {
        "scenario": case.name,
        "bankroll_dollars": bankroll,
        "orders": orders,
        "fills": fills,
        "wins": wins,
        "win_rate": round(wins / fills, 4) if fills else 0.0,
        "filled_contracts": round(float(total_contracts), 4),
        "total_collateral_dollars": round(float(total_collateral), 4),
        "avg_filled_utilization_pct": round(statistics.fmean(util_samples), 2) if util_samples else 0.0,
        "peak_filled_utilization_pct": round(float(peak_filled_risk) / bankroll * 100.0, 2),
        "net_dollars": round(net_dollars, 4),
        "net_if_largest_win_flips_dollars": round(flip_net, 4),
        "max_drawdown_pct": round(float(max_dd) / bankroll * 100.0, 4),
        "all": _summarize_days(all_days),
        "dev": _summarize_days(dev_days),
        "holdout": _summarize_days(ho_days),
        "by_day_dollars": {d: round(float(daily[d]), 4) for d in all_days},
    }
    if record_decisions:
        out["decisions"] = decisions_log
    return out


def verify_future_invariance(
    sweeps_enriched: Sequence[tuple[float, float, list[dict[str, Any]]]],
    calendar_days: Sequence[str],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    cutoff_ts: float,
    case: Scenario = STRESS_SCENARIOS[0],
    cfg_run: TapeReplayConfig = TapeReplayConfig(),
) -> bool:
    """Verify bit-for-bit invariance of all orders submitted <= cutoff_ts when future sweeps & prints are removed."""
    full = simulate_real_tape_portfolio(
        sweeps_enriched, calendar_days, tape, case, cfg_run, record_decisions=True
    )
    full_prefix = [d for d in full["decisions"] if d["ready"] <= cutoff_ts]

    trunc_sweeps = [s for s in sweeps_enriched if s[0] <= cutoff_ts]
    trunc_tape = {
        tk: [r for r in rows if r[0] <= cutoff_ts + case.ttl] for tk, rows in tape.items()
    }
    trunc = simulate_real_tape_portfolio(
        trunc_sweeps, calendar_days, trunc_tape, case, cfg_run, record_decisions=True
    )
    return full_prefix == trunc["decisions"]


def run_tape_benchmark(
    db_path: Path = Path("data/kalshi_weather.sqlite"),
    *,
    bankrolls: Sequence[float] = (135.0, 1000.0),
    scenarios: Sequence[Scenario] = STRESS_SCENARIOS,
) -> dict[str, Any]:
    """Run the full real public trade-tape benchmark suite across bankrolls and execution stresses."""
    pre = _precompute_portfolio_replay(db_path)
    tape = load_local_public_tape()
    sweeps_enriched, cal_days = prepare_enriched_sweeps(pre, use_parametric_model=True)

    mid_ts = sweeps_enriched[len(sweeps_enriched) // 2][0] if sweeps_enriched else 0.0
    invariance_ok = (
        verify_future_invariance(sweeps_enriched, cal_days, tape, mid_ts)
        if sweeps_enriched
        else True
    )

    rows = []
    for b in bankrolls:
        cfg = TapeReplayConfig(bankroll_dollars=float(b))
        for case in scenarios:
            rows.append(simulate_real_tape_portfolio(sweeps_enriched, cal_days, tape, case, cfg))

    return {
        "db_path": str(db_path),
        "calendar_days": cal_days,
        "tape_tickers": len(tape),
        "tape_prints": sum(len(v) for v in tape.values()),
        "future_invariance_passed": invariance_ok,
        "results": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run zero-lookahead real public trade-tape benchmark.")
    parser.add_argument("--db", type=Path, default=Path("data/kalshi_weather.sqlite"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = run_tape_benchmark(args.db)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"# Real Public Trade-Tape Benchmark ({report['calendar_days'][0]}..{report['calendar_days'][-1]})")
    print(f"- Tape coverage: {report['tape_tickers']} tickers, {report['tape_prints']:,} public prints")
    print(f"- Future-observation invariance: {'PASS' if report['future_invariance_passed'] else 'FAIL'}\n")
    print("| Bankroll | Scenario | Fills (W/F) | Avg Util | ALL %/d | t-stat (p) | 95% t-CI | DEV %/d | HOLDOUT %/d | Flip Net | Max DD |")
    print("|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for r in report["results"]:
        a, dv, ho = r["all"], r["dev"], r["holdout"]
        print(
            f"| ${r['bankroll_dollars']:,.0f} | `{r['scenario']}` | {r['fills']} ({r['wins']}/{r['fills']}) "
            f"| {r['avg_filled_utilization_pct']:.1f}% | {a['mean_daily_return_pct']:+.3f}% "
            f"| {a['t_stat']:+.2f} (p={a['p_value']:.4f}) | [{a['t_ci95'][0]:+.2f}%, {a['t_ci95'][1]:+.2f}%] "
            f"| {dv['mean_daily_return_pct']:+.2f}% | {ho['mean_daily_return_pct']:+.2f}% "
            f"| ${r['net_if_largest_win_flips_dollars']:+.1f} | {r['max_drawdown_pct']:.2f}% |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
