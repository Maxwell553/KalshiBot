"""Search conservative top-up variants that might close the $20k+ displayed gap.

Read-only. Uses the long full-universe tape cache. Does not touch live trading.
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
OUT = Path("data/research/scale_alpha_search_topup_guard.json")
BANKROLLS = (15000.0, 20000.0, 25000.0)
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
        "fills": result["fills"],
        "p_value": all_stats["p_value"],
        "bootstrap_ci95": all_stats["bootstrap_ci95"],
        "by_day": by_day,
    }


def _sig(row: dict[str, Any]) -> bool:
    p_value = row["p_value"]
    boot0 = row["bootstrap_ci95"][0]
    return p_value is not None and p_value < 0.05 and boot0 is not None and boot0 > 0.0


def replay(sweeps, days, tape, cfg, scenarios):
    b = float(cfg.bankroll_dollars)
    return {sc.name: _summ(simulate_alpha_tape_portfolio(sweeps, days, tape, sc, cfg), b) for sc in scenarios}


def factory_like(bankroll: float, **overrides: Any) -> AlphaStrategyConfig:
    cfg = AlphaStrategyConfig.scaled_capacity(bankroll)
    if not overrides:
        return cfg
    payload = {**cfg.__dict__, **overrides, "bankroll_dollars": bankroll}
    return AlphaStrategyConfig(**payload)


def variants(bankroll: float) -> list[tuple[str, AlphaStrategyConfig]]:
    rows = [
        ("factory", factory_like(bankroll)),
        ("default", AlphaStrategyConfig(bankroll_dollars=bankroll)),
        (
            "guard topup",
            factory_like(
                bankroll,
                allow_partial_topup=True,
                topup_require_non_worsening_price=True,
            ),
        ),
        (
            "open topup",
            factory_like(bankroll, allow_partial_topup=True),
        ),
    ]
    for region in (0.16, 0.18, 0.20, 0.24, 0.28):
        rows.append(
            (
                f"guard topup region {region:.2f}",
                factory_like(
                    bankroll,
                    allow_partial_topup=True,
                    topup_require_non_worsening_price=True,
                    max_region_pct=region,
                ),
            )
        )
    for rain in (0.20, 0.22, 0.28, 0.30):
        rows.append(
            (
                f"guard topup rain {rain:.2f}",
                factory_like(
                    bankroll,
                    allow_partial_topup=True,
                    topup_require_non_worsening_price=True,
                    rain_target_pct=rain,
                    max_market_pct=max(0.25, rain),
                ),
            )
        )
    rows.extend(
        [
            (
                "guard topup liq2",
                factory_like(
                    bankroll,
                    allow_partial_topup=True,
                    topup_require_non_worsening_price=True,
                    liquidity_clip_mult=2.0,
                    rain_liquidity_clip_mult=4.0,
                    min_liquidity_clip_contracts=3,
                ),
            ),
            (
                "guard topup fav2",
                factory_like(
                    bankroll,
                    allow_partial_topup=True,
                    topup_require_non_worsening_price=True,
                    enable_temp_favorite_buy=True,
                    fav_target_pct=0.02,
                    fav_allow_lowt=False,
                ),
            ),
            (
                "guard topup rainbuy",
                factory_like(
                    bankroll,
                    allow_partial_topup=True,
                    topup_require_non_worsening_price=True,
                    enable_rain_buy_expansion=True,
                ),
            ),
            (
                "guard topup default rain",
                factory_like(
                    bankroll,
                    allow_partial_topup=True,
                    topup_require_non_worsening_price=True,
                    rain_ask_max_price=0.50,
                    rain_ask_min_raw_edge=0.04,
                    rain_ask_min_fair_edge=0.015,
                ),
            ),
            (
                "notop rain 0.30 region 0.22",
                factory_like(
                    bankroll,
                    rain_target_pct=0.30,
                    max_market_pct=0.30,
                    max_region_pct=0.22,
                ),
            ),
            (
                "notop rain 0.28 region 0.24",
                factory_like(
                    bankroll,
                    rain_target_pct=0.28,
                    max_market_pct=0.28,
                    max_region_pct=0.24,
                ),
            ),
            (
                "notop default rain",
                factory_like(
                    bankroll,
                    rain_ask_max_price=0.50,
                    rain_ask_min_raw_edge=0.04,
                    rain_ask_min_fair_edge=0.015,
                ),
            ),
        ]
    )
    return rows


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    displayed = (STRESS_SCENARIOS[0],)
    report: dict[str, Any] = {"days": days, "screen": {}, "four_stress": {}}
    print("=== displayed screen ===", flush=True)
    survivors: list[tuple[float, str, AlphaStrategyConfig, dict[str, Any]]] = []
    for bankroll in BANKROLLS:
        default_net = None
        factory_net = None
        for name, cfg in variants(bankroll):
            row = replay(sweeps, days, tape, cfg, displayed)["displayed_queue"]
            report["screen"][f"{name}|{int(bankroll)}"] = row
            mark = "SIG" if _sig(row) else "   "
            print(
                f"{mark} {name:28s} ${int(bankroll):5d} disp {row['net']:+7.1f} "
                f"p={row['p_value']} dd={row['dd']} worst={row['worst_day']:+.1f}",
                flush=True,
            )
            if name == "default":
                default_net = row["net"]
            if name == "factory":
                factory_net = row["net"]
            if (
                name not in {"default", "factory"}
                and _sig(row)
                and default_net is not None
                and row["net"] + 1e-9 >= default_net
            ):
                survivors.append((bankroll, name, cfg, row))
        print(
            f"  bankroll ${int(bankroll)} factory {factory_net:+.1f} default {default_net:+.1f}",
            flush=True,
        )

    print("\n=== four-stress survivors that beat default displayed ===", flush=True)
    if not survivors:
        print("none", flush=True)
    for bankroll, name, cfg, _screen in survivors:
        rows = replay(sweeps, days, tape, cfg, STRESS_SCENARIOS)
        report["four_stress"][f"{name}|{int(bankroll)}"] = rows
        all_sig = all(_sig(rows[sc.name]) for sc in STRESS_SCENARIOS)
        mark = "ALL" if all_sig else "   "
        parts = " | ".join(
            f"{sc.name[:4]} {rows[sc.name]['net']:+.1f} p={rows[sc.name]['p_value']}"
            for sc in STRESS_SCENARIOS
        )
        print(f"{mark} {name:28s} ${int(bankroll):5d} {parts}", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {OUT} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
