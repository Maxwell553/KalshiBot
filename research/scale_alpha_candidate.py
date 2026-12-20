"""Replay the opt-in scaled-capacity candidate on the long full-universe tape.

Read-only. Does not touch live trading, credentials, or account endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import time
from typing import Any

from kalshi_weather.alpha_strategy import (
    AlphaStrategyConfig,
    simulate_alpha_tape_portfolio,
    verify_alpha_future_invariance,
)
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_long_cache.pkl")
OUT = Path("data/research/scale_alpha_candidate.json")
BANKROLLS = (
    100, 250, 375, 500, 600, 750, 800, 900, 1000, 1500, 2000, 2500, 3500, 5000,
    7500, 10000, 12500, 15000, 20000, 25000,
)


def _load() -> tuple[Any, list[str], dict[str, Any]]:
    with CACHE.open("rb") as fh:
        payload = pickle.load(fh)
    return payload["sweeps"], payload["days"], payload["tape"]


def _summ(result: dict[str, Any], bankroll: float) -> dict[str, Any]:
    by_day = result["by_day_dollars"]
    active = [v for v in by_day.values() if abs(v) > 1e-9]
    all_stats = result["all"]
    return {
        "net": result["net_dollars"],
        "roi_pct": round(result["net_dollars"] / bankroll * 100.0, 2),
        "dd": result["max_drawdown_pct"],
        "fills": result["fills"],
        "util": result["avg_filled_utilization_pct"],
        "peak_util": result["peak_filled_utilization_pct"],
        "dev": result["dev"]["total_net_dollars"],
        "ho": result["holdout"]["total_net_dollars"],
        "best_day": max(by_day.values()) if by_day else 0.0,
        "worst_day": min(by_day.values()) if by_day else 0.0,
        "mean_active_day": round(sum(active) / len(active), 2) if active else 0.0,
        "t_stat": all_stats["t_stat"],
        "p_value": all_stats["p_value"],
        "bootstrap_ci95": all_stats["bootstrap_ci95"],
        "holdout_p_value": result["holdout"]["p_value"],
        "by_day": by_day,
        "segments": result["segments"],
    }


def _significant(row: dict[str, Any]) -> bool:
    p_value = row["p_value"]
    boot0 = row["bootstrap_ci95"][0]
    return p_value is not None and p_value < 0.05 and boot0 is not None and boot0 > 0.0


def main() -> None:
    t0 = time.time()
    sweeps, days, tape = _load()
    report: dict[str, Any] = {
        "cache": str(CACHE),
        "days": days,
        "bankrolls": {},
        "baseline_default": {},
        "invariance": {},
        "significance": {},
    }
    for bankroll in BANKROLLS:
        default_cfg = AlphaStrategyConfig(bankroll_dollars=float(bankroll))
        scaled_cfg = AlphaStrategyConfig.scaled_capacity(float(bankroll))
        report["baseline_default"][str(bankroll)] = {}
        report["bankrolls"][str(bankroll)] = {}
        scaled_sig = True
        for sc in STRESS_SCENARIOS:
            default_row = _summ(
                simulate_alpha_tape_portfolio(sweeps, days, tape, sc, default_cfg),
                float(bankroll),
            )
            scaled_row = _summ(
                simulate_alpha_tape_portfolio(sweeps, days, tape, sc, scaled_cfg),
                float(bankroll),
            )
            report["baseline_default"][str(bankroll)][sc.name] = default_row
            report["bankrolls"][str(bankroll)][sc.name] = scaled_row
            scaled_sig = scaled_sig and _significant(scaled_row)
            print(
                f"${bankroll:<5d} {sc.name:16s} "
                f"scaled={scaled_row['net']:+8.1f} dd={scaled_row['dd']:5.1f} "
                f"p={scaled_row['p_value']} "
                f"default={default_row['net']:+8.1f} dd={default_row['dd']:5.1f} "
                f"p={default_row['p_value']} "
                f"ho={scaled_row['ho']:+7.1f} worst={scaled_row['worst_day']:+7.1f}"
            )
        report["significance"][str(bankroll)] = scaled_sig
        print(f"${bankroll:<5d} all_stress_significant={scaled_sig}")
    report["invariance"]["100"] = verify_alpha_future_invariance(
        sweeps, days, tape, AlphaStrategyConfig.scaled_capacity(100.0)
    )
    report["invariance"]["10000"] = verify_alpha_future_invariance(
        sweeps, days, tape, AlphaStrategyConfig.scaled_capacity(10000.0)
    )
    report["invariance"]["25000"] = verify_alpha_future_invariance(
        sweeps, days, tape, AlphaStrategyConfig.scaled_capacity(25000.0)
    )
    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print("invariance", report["invariance"])
    print(f"wrote {OUT} in {report['elapsed_s']}s")
    base100 = report["baseline_default"]["100"]["displayed_queue"]
    print("baseline $100 displayed", base100["net"], "dd", base100["dd"], "p", base100["p_value"])


if __name__ == "__main__":
    main()
