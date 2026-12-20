"""Read-only diagnosis of why the $100 tape candidate loses edge as bankroll grows."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import statistics
from typing import Any

from kalshi_weather.alpha_strategy import (
    AlphaStrategyConfig,
    evaluate_alpha_opportunity,
    simulate_alpha_tape_portfolio,
)
from kalshi_weather.config import StrategyConfig
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_search_cache.pkl")
OUT = Path("data/research/scale_alpha_diagnose.json")


def _series_group(ticker: str) -> str:
    t = ticker.upper()
    if t.startswith("KXRAIN"):
        return "KXRAIN"
    if t.startswith("KXHIGH"):
        return "KXHIGH"
    if t.startswith("KXLOWT"):
        return "KXLOWT"
    return "OTHER"


def _load() -> tuple[Any, list[str], dict[str, Any]]:
    with CACHE.open("rb") as fh:
        payload = pickle.load(fh)
    return payload["sweeps"], payload["days"], payload["tape"]


def tape_liquidity(tape: dict[str, Any]) -> dict[str, Any]:
    by_grp: dict[str, dict[str, float]] = defaultdict(lambda: {"tickers": 0, "prints": 0, "contracts": 0.0, "notional": 0.0})
    print_sizes: list[float] = []
    ticker_vol: list[tuple[float, str]] = []
    by_day: dict[str, float] = defaultdict(float)
    for tk, rows in tape.items():
        grp = _series_group(tk)
        by_grp[grp]["tickers"] += 1
        vol = 0.0
        for row in rows:
            qty = float(row[3])
            px = float(row[2])
            vol += qty
            print_sizes.append(qty)
            by_grp[grp]["prints"] += 1
            by_grp[grp]["contracts"] += qty
            by_grp[grp]["notional"] += qty * px
            day = datetime.fromtimestamp(float(row[0]), timezone.utc).date().isoformat()
            by_day[day] += qty
        ticker_vol.append((vol, tk))
    ticker_vol.sort(reverse=True)
    print_sizes.sort()
    n = len(print_sizes)
    return {
        "tickers": len(tape),
        "prints": n,
        "contracts": round(sum(print_sizes), 2),
        "by_group": {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in by_grp.items()},
        "by_day_contracts": {k: round(v, 2) for k, v in sorted(by_day.items())},
        "print_size_p50": print_sizes[n // 2] if n else 0,
        "print_size_p90": print_sizes[int(n * 0.9)] if n else 0,
        "print_size_p99": print_sizes[int(n * 0.99)] if n else 0,
        "top_tickers": [{"ticker": tk, "contracts": round(vol, 2)} for vol, tk in ticker_vol[:15]],
        "ticker_vol_p50": ticker_vol[len(ticker_vol) // 2][0] if ticker_vol else 0,
        "ticker_vol_p90": ticker_vol[max(0, int(len(ticker_vol) * 0.1) - 1)][0] if ticker_vol else 0,
    }


def opportunity_census(sweeps: list[Any], tape: dict[str, Any], bankroll: float) -> dict[str, Any]:
    cfg = AlphaStrategyConfig(bankroll_dollars=bankroll)
    strat = StrategyConfig(
        _env_file=None,
        kelly_fraction=cfg.temp_ask_kelly,
        maker_safety_margin=0.02,
        max_dollars_per_trade=bankroll * cfg.max_market_pct,
        max_region_exposure_dollars=bankroll * cfg.max_region_pct,
        aggressive_longshot_maker=True,
        trade_rain_markets=True,
        enable_favorite_buy_maker=True,
        enable_dsm_bond_channel=True,
        ladder_levels=1,
        enable_live_informed_alpha=True,
    )
    cand_counts: list[int] = []
    by_seg: Counter[str] = Counter()
    displayed: list[float] = []
    tape_hits = 0
    missing_tape = 0
    for ready, _ts, items in sweeps:
        now = datetime.fromtimestamp(ready, timezone.utc)
        n = 0
        for it in items:
            tk = it["ticker"]
            if tk not in tape:
                missing_tape += 1
                continue
            tape_hits += 1
            prop, seg = evaluate_alpha_opportunity(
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
                max_open_exposure_dollars=bankroll * cfg.max_open_pct,
                max_contracts_per_order=500,
                cfg=strat,
                alpha_cfg=cfg,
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
            if prop.action == "PLACE_MAKER" and prop.contracts > 0:
                n += 1
                by_seg[seg] += 1
                top_sz = it["asz"] if prop.side == "ask" else it["bsz"]
                if top_sz is not None:
                    displayed.append(float(top_sz))
        cand_counts.append(n)
    displayed.sort()
    return {
        "bankroll": bankroll,
        "sweeps": len(sweeps),
        "mean_candidates_per_sweep": round(statistics.fmean(cand_counts), 2) if cand_counts else 0,
        "max_candidates_per_sweep": max(cand_counts) if cand_counts else 0,
        "total_candidate_quotes": sum(cand_counts),
        "by_segment": dict(by_seg),
        "displayed_p50": displayed[len(displayed) // 2] if displayed else 0,
        "displayed_p90": displayed[int(len(displayed) * 0.9)] if displayed else 0,
        "tape_item_hits": tape_hits,
        "missing_tape_items": missing_tape,
    }


def replay_summary(sweeps, days, tape, bankroll: float, **cfg_kw) -> dict[str, Any]:
    cfg = AlphaStrategyConfig(bankroll_dollars=bankroll, **cfg_kw)
    out = {}
    for sc in STRESS_SCENARIOS:
        r = simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg)
        by_day = r["by_day_dollars"]
        active = [v for v in by_day.values() if abs(v) > 1e-9]
        out[sc.name] = {
            "net": r["net_dollars"],
            "roi_pct": round(r["net_dollars"] / bankroll * 100.0, 2),
            "dd": r["max_drawdown_pct"],
            "fills": r["fills"],
            "contracts": r["filled_contracts"],
            "collateral": r["total_collateral_dollars"],
            "util": r["avg_filled_utilization_pct"],
            "peak_util": r["peak_filled_utilization_pct"],
            "ho": r["holdout"]["total_net_dollars"],
            "worst_day": min(by_day.values()) if by_day else 0,
            "best_day": max(by_day.values()) if by_day else 0,
            "mean_active_day": round(statistics.fmean(active), 2) if active else 0,
            "segments": r["segments"],
            "by_day": by_day,
        }
    return out


def main() -> None:
    sweeps, days, tape = _load()
    report: dict[str, Any] = {
        "days": days,
        "sweeps": len(sweeps),
        "tape": tape_liquidity(tape),
        "opportunities_100": opportunity_census(sweeps, tape, 100.0),
        "opportunities_10000": opportunity_census(sweeps, tape, 10000.0),
    }
    # Clip-size curve at $10k: keep 24% favorite logic but cap market pct.
    clip_curve = {}
    for pct in (0.02, 0.04, 0.06, 0.08, 0.12, 0.24):
        clip_curve[str(pct)] = replay_summary(
            sweeps,
            days,
            tape,
            10000.0,
            max_market_pct=pct,
            fav_target_pct=pct,
            rain_target_pct=min(0.15, pct),
        )
        print(f"clip {pct:.2f} $10k displayed net={clip_curve[str(pct)]['displayed_queue']['net']:+.2f} "
              f"severe={clip_curve[str(pct)]['severe_adverse']['net']:+.2f}")
    report["clip_curve_10k"] = clip_curve

    # Absolute dollar clips: keep $24 favorite clips while bankroll grows, raise concurrency via lower pct.
    abs_curve = {}
    for bankroll in (100, 250, 500, 1000, 2500, 5000, 10000):
        pct = min(0.24, 24.0 / bankroll)
        abs_curve[str(bankroll)] = replay_summary(
            sweeps,
            days,
            tape,
            float(bankroll),
            max_market_pct=pct,
            fav_target_pct=pct,
            rain_target_pct=min(0.15, max(pct, 15.0 / bankroll)),
        )
        d = abs_curve[str(bankroll)]["displayed_queue"]
        s = abs_curve[str(bankroll)]["severe_adverse"]
        print(f"abs$24 bankroll={bankroll} displayed={d['net']:+.2f} severe={s['net']:+.2f} fills={d['fills']}")
    report["abs_24_dollar_clip"] = abs_curve

    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
