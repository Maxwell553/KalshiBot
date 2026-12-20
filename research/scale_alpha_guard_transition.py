"""Check guarded-top-up transitions at $750 and $20k+.

Read-only. Does not touch live trading.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time
from typing import Any

from kalshi_weather.alpha_strategy import AlphaStrategyConfig, simulate_alpha_tape_portfolio
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_long_cache.pkl")
OUT = Path("data/research/scale_alpha_guard_transition.json")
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
    all_stats = result["all"]
    return {
        "net": result["net_dollars"],
        "dd": result["max_drawdown_pct"],
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "p_value": all_stats["p_value"],
        "bootstrap_ci95": all_stats["bootstrap_ci95"],
        "ho": result["holdout"]["total_net_dollars"],
    }


def _sig(row: dict[str, Any]) -> bool:
    p_value = row["p_value"]
    boot0 = row["bootstrap_ci95"][0]
    return p_value is not None and p_value < 0.05 and boot0 is not None and boot0 > 0.0


def with_overrides(cfg: AlphaStrategyConfig, **overrides: Any) -> AlphaStrategyConfig:
    return AlphaStrategyConfig(**{**cfg.__dict__, **overrides})


def small_guard(bankroll: float) -> AlphaStrategyConfig:
    return AlphaStrategyConfig(
        bankroll_dollars=bankroll,
        max_region_pct=0.23,
        liquidity_clip_mult=3.0,
        rain_liquidity_clip_mult=6.0,
        min_liquidity_clip_contracts=3,
        allow_partial_topup=True,
        topup_require_non_worsening_price=True,
    )


def large_guard(bankroll: float, *, region: float, rain_only: bool) -> AlphaStrategyConfig:
    return AlphaStrategyConfig(
        bankroll_dollars=bankroll,
        max_market_pct=0.25,
        rain_target_pct=0.25,
        fav_target_pct=0.02,
        fav_allow_lowt=False,
        rain_flb_gamma=1.19,
        max_region_pct=region,
        enable_temp_favorite_buy=not rain_only,
        allow_partial_topup=True,
        topup_require_non_worsening_price=True,
        **STRICT,
    )


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    specs: list[tuple[float, str, AlphaStrategyConfig]] = []
    for bankroll in (600.0, 750.0, 1000.0):
        specs.append((bankroll, "small guard", small_guard(bankroll)))
        specs.append((bankroll, "large guard r0.22", large_guard(bankroll, region=0.22, rain_only=False)))
        specs.append((bankroll, "current factory", AlphaStrategyConfig.scaled_capacity(bankroll)))
    for bankroll in (12500.0, 15000.0, 20000.0, 25000.0):
        specs.append((bankroll, "fav2 r0.17 guard", large_guard(bankroll, region=0.17, rain_only=False)))
        specs.append((bankroll, "fav2 r0.22 guard", large_guard(bankroll, region=0.22, rain_only=False)))
        specs.append((bankroll, "rain r0.16 guard", large_guard(bankroll, region=0.16, rain_only=True)))
        specs.append((bankroll, "rain r0.22 guard", large_guard(bankroll, region=0.22, rain_only=True)))
        specs.append((bankroll, "current factory", AlphaStrategyConfig.scaled_capacity(bankroll)))
        specs.append((bankroll, "default", AlphaStrategyConfig(bankroll_dollars=bankroll)))

    report: dict[str, Any] = {"rows": {}}
    for bankroll, name, cfg in specs:
        rows = {}
        all_sig = True
        parts = []
        for sc in STRESS_SCENARIOS:
            row = _summ(simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg), bankroll)
            rows[sc.name] = row
            all_sig = all_sig and _sig(row)
            parts.append(f"{sc.name[:4]} {row['net']:+.1f} p={row['p_value']} dd={row['dd']}")
        report["rows"][f"{name}|{int(bankroll)}"] = rows
        mark = "ALL" if all_sig else "   "
        print(f"{mark} {name:20s} ${int(bankroll):5d} " + " | ".join(parts), flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
