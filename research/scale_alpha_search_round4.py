"""Round-4 search: remove scaled-capacity downsides versus the $100 default.

Looks for a profile that matches or beats the 24% book at small bankrolls and
still scales through $10k. Read-only; no live trading.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time
from typing import Any

from kalshi_weather.alpha_strategy import AlphaStrategyConfig, simulate_alpha_tape_portfolio
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_search_cache.pkl")
OUT = Path("data/research/scale_alpha_search_round4.json")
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
        "ho": result["holdout"]["total_net_dollars"],
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "fills": result["fills"],
        "util": result["avg_filled_utilization_pct"],
    }


def replay(sweeps, days, tape, cfg, scenarios):
    b = float(cfg.bankroll_dollars)
    return {sc.name: _summ(simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg), b) for sc in scenarios}


def default_cfg(bankroll: float) -> AlphaStrategyConfig:
    return AlphaStrategyConfig(bankroll_dollars=bankroll)


def scaled_cfg(bankroll: float) -> AlphaStrategyConfig:
    return AlphaStrategyConfig.scaled_capacity(bankroll)


def aware_cfg(bankroll: float, spec: dict[str, Any]) -> AlphaStrategyConfig:
    b = float(bankroll)
    fav_dollars = float(spec["fav_dollars"])
    rain_pct = float(spec["rain_pct"])
    fav_pct = min(0.24, fav_dollars / b) if spec.get("fav_dollar_cap", True) else float(spec.get("fav_pct", 0.24))
    if spec.get("fav_pct_floor") is not None:
        fav_pct = max(float(spec["fav_pct_floor"]), fav_pct)
    rain_dollars = spec.get("rain_dollars")
    kw: dict[str, Any] = {
        "bankroll_dollars": b,
        "max_market_pct": max(fav_pct, rain_pct, 0.24 if b <= 100 else 0.0),
        "fav_target_pct": fav_pct,
        "rain_target_pct": rain_pct,
        "compound_equity": bool(spec.get("compound", False)),
        "fav_allow_lowt": bool(spec.get("fav_allow_lowt", True)),
    }
    if spec.get("strict_rain"):
        kw.update(STRICT)
    if spec.get("strict_rain_above") is not None and b >= float(spec["strict_rain_above"]):
        kw.update(STRICT)
    if rain_dollars is not None:
        kw["rain_max_dollars"] = float(rain_dollars)
        kw["rain_target_pct"] = min(rain_pct, float(rain_dollars) / b)
        kw["max_market_pct"] = max(kw["fav_target_pct"], kw["rain_target_pct"])
    if spec.get("fav_max_dollars") is not None:
        kw["fav_max_dollars"] = float(spec["fav_max_dollars"])
    if spec.get("max_market_pct") is not None:
        kw["max_market_pct"] = float(spec["max_market_pct"])
    if spec.get("ladder_levels") is not None:
        kw["ladder_levels"] = int(spec["ladder_levels"])
    return AlphaStrategyConfig(**kw)


VARIANTS: list[dict[str, Any]] = [
    {"name": "default_24", "kind": "default"},
    {"name": "scaled_v1", "kind": "scaled"},
    {"name": "fav24_rain15_compound", "kind": "aware", "fav_dollars": 24, "fav_dollar_cap": False, "fav_pct": 0.24, "rain_pct": 0.15, "compound": True, "max_market_pct": 0.24},
    {"name": "favcap24_rain15", "kind": "aware", "fav_dollars": 24, "rain_pct": 0.15, "max_market_pct": 0.24},
    {"name": "favcap24_rain15_strict", "kind": "aware", "fav_dollars": 24, "rain_pct": 0.15, "strict_rain": True, "max_market_pct": 0.24},
    {"name": "favcap36_rain15", "kind": "aware", "fav_dollars": 36, "rain_pct": 0.15, "max_market_pct": 0.24},
    {"name": "favcap48_rain15", "kind": "aware", "fav_dollars": 48, "rain_pct": 0.15, "max_market_pct": 0.24},
    {"name": "favcap24_rain08_strict", "kind": "aware", "fav_dollars": 24, "rain_pct": 0.08, "strict_rain": True, "max_market_pct": 0.24},
    {"name": "favcap48_rain08_strict", "kind": "aware", "fav_dollars": 48, "rain_pct": 0.08, "strict_rain": True, "max_market_pct": 0.24},
    {"name": "favcap24_rain12_strict", "kind": "aware", "fav_dollars": 24, "rain_pct": 0.12, "strict_rain": True, "max_market_pct": 0.24},
    {"name": "favpct_decay", "kind": "aware", "fav_dollars": 24, "fav_dollar_cap": False, "rain_pct": 0.15,
     "fav_pct": 0.24, "max_market_pct": 0.24},  # placeholder, replaced below
    {"name": "switch_500", "kind": "switch", "cut": 500},
    {"name": "switch_1000", "kind": "switch", "cut": 1000},
    {"name": "switch_2500", "kind": "switch", "cut": 2500},
    {"name": "default_strict_rain_above_1000", "kind": "aware", "fav_dollars": 24, "fav_dollar_cap": False, "fav_pct": 0.24, "rain_pct": 0.15, "strict_rain_above": 1000, "max_market_pct": 0.24},
    {"name": "favcap24_rain15_compound", "kind": "aware", "fav_dollars": 24, "rain_pct": 0.15, "compound": True, "max_market_pct": 0.24},
    {"name": "kxhigh_only_favcap24", "kind": "aware", "fav_dollars": 24, "rain_pct": 0.15, "fav_allow_lowt": False, "max_market_pct": 0.24},
]


def cfg_for(bankroll: float, variant: dict[str, Any]) -> AlphaStrategyConfig:
    kind = variant["kind"]
    if kind == "default":
        return default_cfg(bankroll)
    if kind == "scaled":
        return scaled_cfg(bankroll)
    if kind == "switch":
        return default_cfg(bankroll) if bankroll <= variant["cut"] else scaled_cfg(bankroll)
    if variant["name"] == "favpct_decay":
        # Keep $24 favorites at $100, then shrink percent toward 4% by $10k.
        b = float(bankroll)
        fav_pct = min(0.24, max(0.04, 24.0 / b * (100.0 / b) ** 0.0))
        # Use a slower decay: 24% at 100, ~12% at 500, ~8% at 1000, ~4% at 10k.
        fav_pct = min(0.24, max(0.04, 0.24 * (100.0 / b) ** 0.4))
        rain_pct = min(0.15, max(0.08, 0.15 * (100.0 / b) ** 0.15))
        return AlphaStrategyConfig(
            bankroll_dollars=b,
            max_market_pct=max(fav_pct, rain_pct),
            fav_target_pct=fav_pct,
            rain_target_pct=rain_pct,
        )
    return aware_cfg(bankroll, variant)


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    screen_sc = (STRESS_SCENARIOS[0], STRESS_SCENARIOS[3])
    screen_banks = (100, 1000, 10000)
    screened = []
    for variant in VARIANTS:
        row = {"name": variant["name"], "variant": variant, "screen": {}}
        bits = []
        for b in screen_banks:
            row["screen"][str(b)] = replay(sweeps, days, tape, cfg_for(float(b), variant), screen_sc)
            d = row["screen"][str(b)]["displayed_queue"]
            s = row["screen"][str(b)]["severe_adverse"]
            bits.append(f"${b} dq {d['net']:+7.1f} dd {d['dd']:4.1f} sev {s['net']:+7.1f}")
        print(f"{variant['name']:28s} " + " | ".join(bits))
        screened.append(row)

    # Baselines for dominance scoring.
    base = {r["name"]: r for r in screened}
    default = base["default_24"]["screen"]
    scaled = base["scaled_v1"]["screen"]

    def score(row):
        # Prefer no $100 downside, then $10k profit, then $1k not collapsing vs default.
        d100 = row["screen"]["100"]["displayed_queue"]
        d1k = row["screen"]["1000"]["displayed_queue"]
        d10 = row["screen"]["10000"]["displayed_queue"]
        s10 = row["screen"]["10000"]["severe_adverse"]
        no_100_downside = d100["net"] + 1e-6 >= default["100"]["displayed_queue"]["net"] - 1.0
        beats_default_10k = d10["net"] > default["10000"]["displayed_queue"]["net"]
        return (
            no_100_downside,
            beats_default_10k,
            s10["net"] > 0,
            d10["net"],
            d1k["net"],
            d100["net"],
            -d100["dd"],
        )

    screened.sort(key=score, reverse=True)
    names = [r["name"] for r in screened[:6]]
    print("survivors", names)
    by_name = {v["name"]: v for v in VARIANTS}
    full = []
    for name in names:
        curve = {}
        print("CURVE", name)
        for b in BANKROLLS:
            curve[str(b)] = replay(sweeps, days, tape, cfg_for(float(b), by_name[name]), STRESS_SCENARIOS)
            d = curve[str(b)]["displayed_queue"]
            s = curve[str(b)]["severe_adverse"]
            print(
                f"  ${b:<5d} dq {d['net']:+8.1f} roi {d['roi_pct']:6.1f} dd {d['dd']:5.1f} "
                f"worst {d['worst_day']:+7.1f} | sev {s['net']:+8.1f} dd {s['dd']:5.1f}"
            )
        full.append({"name": name, "variant": by_name[name], "bankrolls": curve})

    OUT.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "screen": screened, "full": full}, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
