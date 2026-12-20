"""Read-only search for a tape strategy whose edge survives bankroll growth toward $10k.

Does not touch live trading, credentials, or account endpoints.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import statistics
import time
from typing import Any

from kalshi_weather.alpha_strategy import (
    AlphaStrategyConfig,
    evaluate_alpha_opportunity,
    simulate_alpha_tape_portfolio,
)
from kalshi_weather.config import StrategyConfig
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_search_cache.pkl")
OUT = Path("data/research/scale_alpha_search.json")

BANKROLLS = (100, 250, 500, 1000, 2500, 5000, 10000)


def _load() -> tuple[Any, list[str], dict[str, Any]]:
    with CACHE.open("rb") as fh:
        payload = pickle.load(fh)
    return payload["sweeps"], payload["days"], payload["tape"]


def _summarize(result: dict[str, Any], bankroll: float) -> dict[str, Any]:
    by_day = result["by_day_dollars"]
    return {
        "net": result["net_dollars"],
        "roi_pct": round(result["net_dollars"] / bankroll * 100.0, 2),
        "dd": result["max_drawdown_pct"],
        "fills": result["fills"],
        "contracts": result["filled_contracts"],
        "collateral": result["total_collateral_dollars"],
        "util": result["avg_filled_utilization_pct"],
        "peak_util": result["peak_filled_utilization_pct"],
        "dev": result["dev"]["total_net_dollars"],
        "ho": result["holdout"]["total_net_dollars"],
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "best_day": max(by_day.values()) if by_day else 0.0,
        "segments": result["segments"],
        "by_day": by_day,
    }


def replay(sweeps, days, tape, bankroll: float, cfg_kw: dict[str, Any], scenarios=None) -> dict[str, Any]:
    cfg = AlphaStrategyConfig(bankroll_dollars=bankroll, **cfg_kw)
    out = {}
    for sc in scenarios or STRESS_SCENARIOS:
        out[sc.name] = _summarize(simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg), bankroll)
    return out


def displayed_by_segment(sweeps, tape) -> dict[str, Any]:
    cfg = AlphaStrategyConfig()
    strat = StrategyConfig(
        _env_file=None,
        kelly_fraction=cfg.temp_ask_kelly,
        maker_safety_margin=0.02,
        max_dollars_per_trade=24.0,
        max_region_exposure_dollars=50.0,
        aggressive_longshot_maker=True,
        trade_rain_markets=True,
        enable_favorite_buy_maker=True,
        enable_dsm_bond_channel=True,
        ladder_levels=1,
        enable_live_informed_alpha=True,
    )
    sizes: dict[str, list[float]] = defaultdict(list)
    unique: dict[str, set[str]] = defaultdict(set)
    for ready, _ts, items in sweeps:
        now = datetime.fromtimestamp(ready, timezone.utc)
        for it in items:
            if it["ticker"] not in tape:
                continue
            prop, seg = evaluate_alpha_opportunity(
                market_ticker=it["ticker"],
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
                bankroll_dollars=100.0,
                current_region_exposure=0.0,
                current_total_exposure=0.0,
                max_open_exposure_dollars=95.0,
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
            if prop.action != "PLACE_MAKER":
                continue
            top = it["asz"] if prop.side == "ask" else it["bsz"]
            if top is not None:
                sizes[seg].append(float(top))
            unique[seg].add(it["ticker"])
    out = {}
    for seg, vals in sizes.items():
        vals = sorted(vals)
        out[seg] = {
            "n": len(vals),
            "unique_tickers": len(unique[seg]),
            "p50": vals[len(vals) // 2],
            "p90": vals[int(len(vals) * 0.9)],
            "mean": round(statistics.fmean(vals), 2),
        }
    return out


VARIANTS: list[dict[str, Any]] = [
    {"name": "current_24", "cfg": {}},
    {"name": "clip_06", "cfg": {"max_market_pct": 0.06, "fav_target_pct": 0.06, "rain_target_pct": 0.06}},
    {"name": "clip_04", "cfg": {"max_market_pct": 0.04, "fav_target_pct": 0.04, "rain_target_pct": 0.04}},
    {
        "name": "rain_only_08",
        "cfg": {
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.08,
            "fav_target_pct": 0.08,
            "rain_target_pct": 0.08,
        },
    },
    {
        "name": "rain_only_12",
        "cfg": {
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.12,
            "fav_target_pct": 0.12,
            "rain_target_pct": 0.12,
        },
    },
    {
        "name": "rain_only_20",
        "cfg": {
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.20,
            "fav_target_pct": 0.20,
            "rain_target_pct": 0.20,
        },
    },
    {
        "name": "rain_only_30",
        "cfg": {
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.30,
            "fav_target_pct": 0.30,
            "rain_target_pct": 0.30,
            "max_region_pct": 0.70,
        },
    },
    {
        "name": "fav02_rain12",
        "cfg": {"max_market_pct": 0.12, "fav_target_pct": 0.02, "rain_target_pct": 0.12},
    },
    {
        "name": "fav04_rain16",
        "cfg": {"max_market_pct": 0.16, "fav_target_pct": 0.04, "rain_target_pct": 0.16, "max_region_pct": 0.70},
    },
    {
        "name": "rain_wide_12",
        "cfg": {
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.12,
            "rain_target_pct": 0.12,
            "rain_ask_max_price": 0.70,
            "rain_ask_min_raw_edge": 0.03,
            "rain_ask_max_raw_prob": 0.55,
        },
    },
    {
        "name": "rain_strict_12",
        "cfg": {
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.12,
            "rain_target_pct": 0.12,
            "rain_ask_max_price": 0.45,
            "rain_ask_min_raw_edge": 0.06,
            "rain_ask_min_fair_edge": 0.025,
        },
    },
    {
        "name": "div_04_region70",
        "cfg": {
            "max_market_pct": 0.04,
            "fav_target_pct": 0.04,
            "rain_target_pct": 0.04,
            "max_region_pct": 0.70,
        },
    },
    {
        "name": "ladder2_clip06",
        "cfg": {
            "max_market_pct": 0.06,
            "fav_target_pct": 0.06,
            "rain_target_pct": 0.06,
            "ladder_levels": 2,
        },
    },
    {
        "name": "looser_fav_clip04",
        "cfg": {
            "max_market_pct": 0.04,
            "fav_target_pct": 0.04,
            "rain_target_pct": 0.08,
            "fav_min_price": 0.50,
            "fav_min_fair_edge": 0.008,
            "fav_max_price": 0.97,
        },
    },
]


def _score(row: dict[str, Any]) -> tuple:
    d = row["bankrolls"]["10000"]["displayed_queue"]
    s = row["bankrolls"]["10000"]["severe_adverse"]
    # Prefer $10k severe profit, then holdout, then displayed net, then $100 displayed.
    return (
        s["net"] > 0,
        d["ho"] > 0,
        s["ho"] > 0,
        s["net"],
        d["net"],
        row["bankrolls"]["100"]["displayed_queue"]["net"],
    )


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    displayed = displayed_by_segment(sweeps, tape)
    print("displayed sizes", json.dumps(displayed, indent=2))

    # Cheap screen at $100 and $10k, displayed + severe only.
    screen_scenarios = (STRESS_SCENARIOS[0], STRESS_SCENARIOS[3])
    screened = []
    for variant in VARIANTS:
        row = {"name": variant["name"], "cfg": variant["cfg"], "bankrolls": {}}
        for bankroll in (100, 10000):
            row["bankrolls"][str(bankroll)] = replay(
                sweeps, days, tape, float(bankroll), variant["cfg"], scenarios=screen_scenarios
            )
        d10 = row["bankrolls"]["10000"]["displayed_queue"]
        s10 = row["bankrolls"]["10000"]["severe_adverse"]
        d100 = row["bankrolls"]["100"]["displayed_queue"]
        print(
            f"{variant['name']:20s} $100 {d100['net']:+8.1f}  "
            f"$10k dq {d10['net']:+8.1f} ho {d10['ho']:+8.1f}  "
            f"sev {s10['net']:+8.1f} ho {s10['ho']:+8.1f} dd {s10['dd']:5.1f}"
        )
        screened.append(row)

    screened.sort(key=_score, reverse=True)
    survivors = [r["name"] for r in screened[:6]]
    print("survivors", survivors)

    full = []
    by_name = {v["name"]: v for v in VARIANTS}
    for name in survivors:
        variant = by_name[name]
        curve = {}
        for bankroll in BANKROLLS:
            curve[str(bankroll)] = replay(sweeps, days, tape, float(bankroll), variant["cfg"])
            d = curve[str(bankroll)]["displayed_queue"]
            s = curve[str(bankroll)]["severe_adverse"]
            print(
                f"  {name} ${bankroll:<5d} dq {d['net']:+8.1f} sev {s['net']:+8.1f} "
                f"dd {s['dd']:5.1f} worst {s['worst_day']:+8.1f}"
            )
        full.append({"name": name, "cfg": variant["cfg"], "bankrolls": curve})

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "displayed_sizes": displayed,
        "screen": screened,
        "full_curves": full,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
