"""Round-2 scaling search: rain-strict clips, favorite hybrids, holdout repair."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time
from typing import Any

from kalshi_weather.alpha_strategy import AlphaStrategyConfig, simulate_alpha_tape_portfolio
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_search_cache.pkl")
OUT = Path("data/research/scale_alpha_search_round2.json")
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
        "best_day": max(by_day.values()) if by_day else 0.0,
        "segments": {k: v["net_dollars"] for k, v in result["segments"].items()},
        "by_day": by_day,
    }


def replay(sweeps, days, tape, bankroll, cfg_kw, scenarios):
    cfg = AlphaStrategyConfig(bankroll_dollars=bankroll, **cfg_kw)
    return {
        sc.name: _summ(simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg), bankroll)
        for sc in scenarios
    }


VARIANTS = []
for pct in (0.04, 0.06, 0.08, 0.10, 0.12, 0.16):
    VARIANTS.append({
        "name": f"rain_strict_{int(pct*100):02d}",
        "cfg": {
            **STRICT,
            "enable_temp_favorite_buy": False,
            "max_market_pct": pct,
            "rain_target_pct": pct,
            "fav_target_pct": pct,
        },
    })

for fav, rain in ((0.04, 0.08), (0.06, 0.10), (0.08, 0.12), (0.10, 0.12), (0.12, 0.12), (0.24, 0.12)):
    VARIANTS.append({
        "name": f"hyb_f{int(fav*100):02d}_r{int(rain*100):02d}",
        "cfg": {
            **STRICT,
            "max_market_pct": max(fav, rain),
            "fav_target_pct": fav,
            "rain_target_pct": rain,
        },
    })

VARIANTS.extend([
    {
        "name": "hyb_current_rainstrict",
        "cfg": {**STRICT, "fav_target_pct": 0.24, "max_market_pct": 0.24, "rain_target_pct": 0.15},
    },
    {
        "name": "rain_strict_12_gamma118",
        "cfg": {
            **STRICT,
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.12,
            "rain_target_pct": 0.12,
            "rain_flb_gamma": 1.18,
        },
    },
    {
        "name": "rain_strict_12_gamma124",
        "cfg": {
            **STRICT,
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.12,
            "rain_target_pct": 0.12,
            "rain_flb_gamma": 1.24,
        },
    },
    {
        "name": "rain_strict_08_region70",
        "cfg": {
            **STRICT,
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.08,
            "rain_target_pct": 0.08,
            "max_region_pct": 0.70,
        },
    },
    {
        "name": "rain_vstrict_12",
        "cfg": {
            "enable_temp_favorite_buy": False,
            "max_market_pct": 0.12,
            "rain_target_pct": 0.12,
            "rain_ask_max_price": 0.40,
            "rain_ask_min_raw_edge": 0.08,
            "rain_ask_min_fair_edge": 0.03,
            "rain_ask_max_raw_prob": 0.35,
        },
    },
    {
        "name": "current_plus_strict_rain",
        "cfg": {**STRICT},
    },
])


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    screen_sc = (STRESS_SCENARIOS[0], STRESS_SCENARIOS[3])
    screened = []
    for variant in VARIANTS:
        row = {"name": variant["name"], "cfg": variant["cfg"], "b100": {}, "b10000": {}}
        row["b100"] = replay(sweeps, days, tape, 100.0, variant["cfg"], screen_sc)
        row["b10000"] = replay(sweeps, days, tape, 10000.0, variant["cfg"], screen_sc)
        d = row["b10000"]["displayed_queue"]
        s = row["b10000"]["severe_adverse"]
        h = row["b100"]["displayed_queue"]
        print(
            f"{variant['name']:24s} $100 {h['net']:+7.1f} ho {h['ho']:+7.1f} | "
            f"$10k {d['net']:+8.1f} ho {d['ho']:+8.1f} sev {s['net']:+8.1f} ho {s['ho']:+8.1f} dd {s['dd']:5.1f}"
        )
        screened.append(row)

    def score(r):
        d = r["b10000"]["displayed_queue"]
        s = r["b10000"]["severe_adverse"]
        h = r["b100"]["displayed_queue"]
        return (s["net"] > 0, d["ho"] > 0, s["ho"] > 0, h["ho"] > 0, s["net"], d["net"], h["net"])

    screened.sort(key=score, reverse=True)
    names = [r["name"] for r in screened[:5]]
    print("survivors", names)
    by_name = {v["name"]: v for v in VARIANTS}
    full = []
    for name in names:
        curve = {}
        for b in BANKROLLS:
            curve[str(b)] = replay(sweeps, days, tape, float(b), by_name[name]["cfg"], STRESS_SCENARIOS)
            d = curve[str(b)]["displayed_queue"]
            s = curve[str(b)]["severe_adverse"]
            print(f"  {name} ${b:<5d} dq {d['net']:+8.1f} ho {d['ho']:+7.1f} sev {s['net']:+8.1f} dd {s['dd']:5.1f}")
        full.append({"name": name, "cfg": by_name[name]["cfg"], "bankrolls": curve})

    OUT.write_text(json.dumps({"elapsed_s": round(time.time()-t0,1), "screen": screened, "full": full}, indent=2)+"\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
