"""Neighborhood checks for the guarded-top-up schedule.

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
OUT = Path("data/research/scale_alpha_guard_neighborhood.json")
STRICT = {
    "rain_ask_max_price": 0.45,
    "rain_ask_min_raw_edge": 0.06,
    "rain_ask_min_fair_edge": 0.025,
}


def _load():
    with CACHE.open("rb") as fh:
        payload = pickle.load(fh)
    return payload["sweeps"], payload["days"], payload["tape"]


def _summ(result: dict[str, Any]) -> dict[str, Any]:
    all_stats = result["all"]
    by_day = result["by_day_dollars"]
    return {
        "net": result["net_dollars"],
        "dd": result["max_drawdown_pct"],
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "p_value": all_stats["p_value"],
        "bootstrap_ci95": all_stats["bootstrap_ci95"],
    }


def _sig(row: dict[str, Any]) -> bool:
    p_value = row["p_value"]
    boot0 = row["bootstrap_ci95"][0]
    return p_value is not None and p_value < 0.05 and boot0 is not None and boot0 > 0.0


def small(bankroll: float, *, region: float, liq: float, rain_liq: float) -> AlphaStrategyConfig:
    return AlphaStrategyConfig(
        bankroll_dollars=bankroll,
        max_region_pct=region,
        liquidity_clip_mult=liq,
        rain_liquidity_clip_mult=rain_liq,
        min_liquidity_clip_contracts=3,
        allow_partial_topup=True,
        topup_require_non_worsening_price=True,
    )


def large(bankroll: float, *, region: float, rain_only: bool) -> AlphaStrategyConfig:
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
    for region in (0.21, 0.23, 0.25):
        for liq, rain_liq in ((2.5, 5.0), (3.0, 6.0), (3.5, 7.0)):
            specs.append((750.0, f"small r{region:.2f} liq{liq:.1f}", small(750.0, region=region, liq=liq, rain_liq=rain_liq)))
    for bankroll in (800.0, 900.0):
        specs.append((bankroll, "small", small(bankroll, region=0.23, liq=3.0, rain_liq=6.0)))
        specs.append((bankroll, "large", large(bankroll, region=0.22, rain_only=False)))
    for region in (0.20, 0.22, 0.24):
        specs.append((1000.0, f"large r{region:.2f}", large(1000.0, region=region, rain_only=False)))
    for region in (0.15, 0.16, 0.17, 0.18):
        specs.append((20000.0, f"rain r{region:.2f}", large(20000.0, region=region, rain_only=True)))
        specs.append((25000.0, f"rain r{region:.2f}", large(25000.0, region=region, rain_only=True)))

    report: dict[str, Any] = {"rows": {}}
    for bankroll, name, cfg in specs:
        rows = {}
        all_sig = True
        parts = []
        for sc in STRESS_SCENARIOS:
            row = _summ(simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg))
            rows[sc.name] = row
            all_sig = all_sig and _sig(row)
            parts.append(f"{sc.name[:4]} {row['net']:+.1f} p={row['p_value']}")
        report["rows"][f"{name}|{int(bankroll)}"] = rows
        mark = "ALL" if all_sig else "   "
        print(f"{mark} {name:22s} ${int(bankroll):5d} " + " | ".join(parts), flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
