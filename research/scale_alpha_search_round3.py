"""Round-3 scaling search: liquidity clips, extra channels, bankroll-aware profiles."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import pickle
import time
from typing import Any

from kalshi_weather.alpha_strategy import AlphaStrategyConfig, simulate_alpha_tape_portfolio
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_search_cache.pkl")
OUT = Path("data/research/scale_alpha_search_round3.json")
BANKROLLS = (100, 250, 500, 1000, 2500, 5000, 10000)
STRICT = {
    "rain_ask_max_price": 0.45,
    "rain_ask_min_raw_edge": 0.06,
    "rain_ask_min_fair_edge": 0.025,
}


def _load():
    with CACHE.open("rb") as fh:
        payload = pickle.load(fh)
    return payload["sweeps"], payload["days"], payload["tape"]


def _summ(result: dict[str, Any], bankroll: float) -> dict[str, Any]:
    by_day = result["by_day_dollars"]
    return {
        "net": result["net_dollars"],
        "roi_pct": round(result["net_dollars"] / bankroll * 100.0, 2),
        "dd": result["max_drawdown_pct"],
        "fills": result["fills"],
        "util": result["avg_filled_utilization_pct"],
        "peak_util": result["peak_filled_utilization_pct"],
        "dev": result["dev"]["total_net_dollars"],
        "ho": result["holdout"]["total_net_dollars"],
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "segments": {k: v["net_dollars"] for k, v in result["segments"].items()},
        "by_day": by_day,
    }


def replay_cfg(sweeps, days, tape, cfg, scenarios):
    b = float(cfg.bankroll_dollars)
    return {sc.name: _summ(simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg), b) for sc in scenarios}


def cfg_for(bankroll: float, spec: dict[str, Any]) -> AlphaStrategyConfig:
    if spec.get("factory") == "scaled_capacity":
        return AlphaStrategyConfig.scaled_capacity(bankroll)
    kw = dict(spec.get("cfg") or {})
    return AlphaStrategyConfig(bankroll_dollars=bankroll, **kw)


VARIANTS = [
    {"name": "scaled_capacity", "factory": "scaled_capacity"},
    {
        "name": "rain_strict_06",
        "cfg": {**STRICT, "enable_temp_favorite_buy": False, "max_market_pct": 0.06, "rain_target_pct": 0.06},
    },
    {
        "name": "rain_strict_08",
        "cfg": {**STRICT, "enable_temp_favorite_buy": False, "max_market_pct": 0.08, "rain_target_pct": 0.08},
    },
    {
        "name": "hyb_f04_r08",
        "cfg": {**STRICT, "max_market_pct": 0.08, "fav_target_pct": 0.04, "rain_target_pct": 0.08},
    },
    {
        "name": "liq_hyb_f04_r08",
        "cfg": {
            **STRICT,
            "max_market_pct": 0.08,
            "fav_target_pct": 0.04,
            "rain_target_pct": 0.08,
            "liquidity_clip_mult": 2.0,
            "rain_liquidity_clip_mult": 4.0,
            "min_liquidity_clip_contracts": 5,
        },
    },
    {
        "name": "liq_rain08_buy_mid",
        "cfg": {
            **STRICT,
            "max_market_pct": 0.08,
            "fav_target_pct": 0.04,
            "rain_target_pct": 0.08,
            "enable_rain_buy_expansion": True,
            "enable_temp_mid_buy": True,
            "liquidity_clip_mult": 2.0,
            "rain_liquidity_clip_mult": 4.0,
            "min_liquidity_clip_contracts": 5,
            "fav_max_dollars": 40.0,
            "rain_max_dollars": 400.0,
        },
    },
    {
        "name": "breadth_liq_06",
        "cfg": {
            **STRICT,
            "max_market_pct": 0.06,
            "fav_target_pct": 0.03,
            "rain_target_pct": 0.08,
            "fav_min_price": 0.50,
            "enable_rain_buy_expansion": True,
            "enable_temp_mid_buy": True,
            "liquidity_clip_mult": 2.0,
            "rain_liquidity_clip_mult": 5.0,
            "min_liquidity_clip_contracts": 5,
            "max_region_pct": 0.70,
        },
    },
    {
        "name": "rain_liq_deep",
        "cfg": {
            **STRICT,
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.12,
            "rain_target_pct": 0.12,
            "enable_rain_buy_expansion": True,
            "rain_liquidity_clip_mult": 4.0,
            "liquidity_clip_mult": 2.0,
            "min_liquidity_clip_contracts": 5,
            "rain_max_dollars": 600.0,
        },
    },
    {
        "name": "dollar_cap_fav24_rain",
        "cfg": {
            **STRICT,
            "max_market_pct": 0.24,
            "fav_target_pct": 0.24,
            "rain_target_pct": 0.12,
            "fav_max_dollars": 24.0,
            "rain_max_dollars": 250.0,
            "liquidity_clip_mult": 2.0,
            "rain_liquidity_clip_mult": 4.0,
        },
    },
]


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    screen_sc = (STRESS_SCENARIOS[0], STRESS_SCENARIOS[3])
    screened = []
    for variant in VARIANTS:
        row = {"name": variant["name"], "spec": variant, "b100": {}, "b10000": {}}
        row["b100"] = replay_cfg(sweeps, days, tape, cfg_for(100.0, variant), screen_sc)
        row["b10000"] = replay_cfg(sweeps, days, tape, cfg_for(10000.0, variant), screen_sc)
        d = row["b10000"]["displayed_queue"]
        s = row["b10000"]["severe_adverse"]
        h = row["b100"]["displayed_queue"]
        print(
            f"{variant['name']:22s} $100 {h['net']:+7.1f} ho {h['ho']:+7.1f} | "
            f"$10k {d['net']:+8.1f} ho {d['ho']:+8.1f} sev {s['net']:+8.1f} dd {s['dd']:5.1f} util {d['util']:5.1f}"
        )
        screened.append(row)

    def score(r):
        d = r["b10000"]["displayed_queue"]
        s = r["b10000"]["severe_adverse"]
        h = r["b100"]["displayed_queue"]
        # Prefer $10k severe profit and non-collapsing ROI, then holdout, then $100.
        return (s["net"] > 0, d["net"] > 0, d["ho"] > -50, s["net"], d["roi_pct"], h["net"])

    screened.sort(key=score, reverse=True)
    names = [r["name"] for r in screened[:5]]
    print("survivors", names)
    by_name = {v["name"]: v for v in VARIANTS}
    full = []
    for name in names:
        curve = {}
        for b in BANKROLLS:
            curve[str(b)] = replay_cfg(sweeps, days, tape, cfg_for(float(b), by_name[name]), STRESS_SCENARIOS)
            d = curve[str(b)]["displayed_queue"]
            s = curve[str(b)]["severe_adverse"]
            print(
                f"  {name} ${b:<5d} dq {d['net']:+8.1f} roi {d['roi_pct']:6.1f} ho {d['ho']:+7.1f} "
                f"sev {s['net']:+8.1f} dd {s['dd']:5.1f}"
            )
        full.append({"name": name, "spec": by_name[name], "bankrolls": curve})

    OUT.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "screen": screened, "full": full}, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
