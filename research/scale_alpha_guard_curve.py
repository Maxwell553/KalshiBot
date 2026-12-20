"""Four-stress long-tape curve for conservative top-up variants.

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
OUT = Path("data/research/scale_alpha_guard_curve.json")
BANKROLLS = (
    100, 250, 375, 500, 600, 750, 1000, 1500, 2000, 2500, 3500, 5000,
    7500, 10000, 12500, 15000, 20000, 25000,
)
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
        "roi_pct": round(result["net_dollars"] / bankroll * 100.0, 2),
        "dd": result["max_drawdown_pct"],
        "ho": result["holdout"]["total_net_dollars"],
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "p_value": all_stats["p_value"],
        "bootstrap_ci95": all_stats["bootstrap_ci95"],
    }


def _sig(row: dict[str, Any]) -> bool:
    p_value = row["p_value"]
    boot0 = row["bootstrap_ci95"][0]
    return p_value is not None and p_value < 0.05 and boot0 is not None and boot0 > 0.0


def with_overrides(cfg: AlphaStrategyConfig, **overrides: Any) -> AlphaStrategyConfig:
    payload = {**cfg.__dict__, **overrides}
    return AlphaStrategyConfig(**payload)


def first_scaled(bankroll: float) -> AlphaStrategyConfig:
    return AlphaStrategyConfig(
        bankroll_dollars=bankroll,
        fav_target_pct=0.02,
        rain_target_pct=0.08,
        max_market_pct=0.08,
        **STRICT,
    )


def profiles(bankroll: float) -> dict[str, AlphaStrategyConfig]:
    factory = AlphaStrategyConfig.scaled_capacity(bankroll)
    guard = with_overrides(
        factory,
        allow_partial_topup=True,
        topup_require_non_worsening_price=True,
    )
    rainbuy = with_overrides(
        guard,
        enable_rain_buy_expansion=True,
    )
    return {
        "factory": factory,
        "default": AlphaStrategyConfig(bankroll_dollars=bankroll),
        "guard": guard,
        "guard_rainbuy": rainbuy,
        "first_scaled": first_scaled(bankroll),
    }


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    report: dict[str, Any] = {"days": days, "rows": {}}
    print(
        f"{'bank':>6} {'profile':14} {'stress':16} {'net':>8} {'p':>8} {'dd':>6} "
        f"{'worst':>8} {'sig':>3} {'vsDef':>7} {'vsFac':>7}",
        flush=True,
    )
    for bankroll in BANKROLLS:
        nets: dict[str, dict[str, dict[str, Any]]] = {}
        for name, cfg in profiles(float(bankroll)).items():
            nets[name] = {}
            for sc in STRESS_SCENARIOS:
                row = _summ(
                    simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg),
                    float(bankroll),
                )
                nets[name][sc.name] = row
        report["rows"][str(bankroll)] = nets
        for name in ("factory", "default", "guard", "guard_rainbuy", "first_scaled"):
            all_sig = all(_sig(nets[name][sc.name]) for sc in STRESS_SCENARIOS)
            for sc in STRESS_SCENARIOS:
                row = nets[name][sc.name]
                vs_def = row["net"] - nets["default"][sc.name]["net"]
                vs_fac = row["net"] - nets["factory"][sc.name]["net"]
                print(
                    f"{bankroll:6d} {name:14} {sc.name:16} {row['net']:+8.1f} "
                    f"{row['p_value']!s:>8} {row['dd']:6.2f} {row['worst_day']:+8.1f} "
                    f"{'Y' if _sig(row) else 'n':>3} {vs_def:+7.1f} {vs_fac:+7.1f}",
                    flush=True,
                )
            print(f"{bankroll:6d} {name:14} all_sig={all_sig}", flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
