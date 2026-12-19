"""Round-2 read-only live-informed tape search.

Baselines the actually deployed $11 / 15% Live-Informed Alpha process, then
searches variants using live fill, markout, and settlement lessons. Does not
touch the live trader, credentials, or account endpoints.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import time
from typing import Any, Callable
from zoneinfo import ZoneInfo

from kalshi_weather.alpha_strategy import (
    AlphaStrategyConfig,
    simulate_alpha_tape_portfolio,
    verify_alpha_future_invariance,
)
from kalshi_weather.tape_backtest import STRESS_SCENARIOS

CACHE = Path("data/research/live_alpha_search_cache.pkl")
OUT = Path("data/research/live_alpha_search_round2.json")

# Deployed live process: worktree alpha defaults 15% plus a binding $11 clip.
LIVE_DEPLOYED_CFG = {
    "fav_target_pct": 0.11,
    "max_market_pct": 0.11,
    "rain_target_pct": 0.11,
    "temp_ask_max_pct": 0.08,
    "max_region_pct": 0.40,
    "require_dsm_lock_for_temp_asks": False,
    "block_late_d0_temp_ask_hour": 14.0,
}

# Prior on-disk tape candidate, not loaded by the running live process.
PRIOR_24_DSM_CFG = {
    "fav_target_pct": 0.24,
    "max_market_pct": 0.24,
    "rain_target_pct": 0.15,
    "require_dsm_lock_for_temp_asks": True,
}


def _load_cache() -> tuple[Any, list[str], dict[str, Any]]:
    with CACHE.open("rb") as fh:
        payload = pickle.load(fh)
    return payload["sweeps"], payload["days"], payload["tape"]


def _skip_like(prop: Any, reason: str) -> Any:
    return replace(prop, action="SKIP", side=None, limit_price=None, contracts=0, reason=reason)


FilterFn = Callable[[Any, str, dict[str, Any]], bool]


def _is_temp_ask(seg: str, ticker: str) -> bool:
    return seg.endswith("_ASK_BASE") and (ticker.startswith("KXHIGH") or ticker.startswith("KXLOWT"))


def _is_threshold(ticker: str) -> bool:
    parts = ticker.split("-")
    return len(parts) >= 3 and parts[-1].startswith("T")


def _local_day(now_utc: datetime, tz_name: str | None) -> str | None:
    if not tz_name:
        return None
    try:
        return now_utc.astimezone(ZoneInfo(tz_name)).date().isoformat()
    except Exception:
        return None


def _simulate(
    sweeps: Any,
    days: list[str],
    tape: dict[str, Any],
    case: Any,
    alpha_cfg: AlphaStrategyConfig,
    keep: FilterFn | None,
) -> dict[str, Any]:
    import kalshi_weather.alpha_strategy as alpha_mod

    original = alpha_mod.evaluate_alpha_opportunity

    def wrapped(**kwargs: Any) -> tuple[Any, str]:
        prop, seg = original(**kwargs)
        if keep is None or prop.action != "PLACE_MAKER":
            return prop, seg
        now = kwargs.get("now") or datetime.now(timezone.utc)
        local_day = _local_day(now, kwargs.get("tz_name"))
        target = str(kwargs["target_date_lst"])
        item = {
            "ticker": kwargs["market_ticker"],
            "series_ticker": kwargs["series_ticker"],
            "day": target,
            "dsm": bool(kwargs.get("obs_is_dsm_confirmed")),
            "locked": bool(kwargs.get("obs_physically_locked")),
            "d0": bool(local_day and local_day == target),
            "d1": bool(local_day and local_day < target),
            "price": float(prop.limit_price or 0.0),
            "fair": float(kwargs["model_prob_yes"]),
            "raw": float(kwargs["raw_model_prob_yes"])
            if kwargs.get("raw_model_prob_yes") is not None
            else float(kwargs["model_prob_yes"]),
            "edge": float(prop.fair_edge or 0.0),
        }
        if keep(prop, seg, item):
            return prop, seg
        return _skip_like(prop, f"Filtered round2 variant ({seg})."), "SKIP"

    alpha_mod.evaluate_alpha_opportunity = wrapped  # type: ignore[assignment]
    try:
        return simulate_alpha_tape_portfolio(sweeps, days, tape, case, alpha_cfg)
    finally:
        alpha_mod.evaluate_alpha_opportunity = original  # type: ignore[assignment]


def _compact(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "scenario": result["scenario"],
        "orders": result["orders"],
        "fills": result["fills"],
        "wins": result["wins"],
        "win_rate": result["win_rate"],
        "net_dollars": result["net_dollars"],
        "max_drawdown_pct": result["max_drawdown_pct"],
        "avg_filled_utilization_pct": result["avg_filled_utilization_pct"],
        "t_stat": result["all"]["t_stat"],
        "p_value": result["all"]["p_value"],
        "dev_net": result["dev"]["total_net_dollars"],
        "holdout_net": result["holdout"]["total_net_dollars"],
        "flip_net": result.get("net_if_largest_market_win_flips_dollars"),
        "leave_best_day_out": result.get("net_leave_best_day_out_dollars"),
        "segments": result.get("segments", {}),
        "by_day_dollars": result.get("by_day_dollars", {}),
    }


VARIANTS: list[dict[str, Any]] = [
    {
        "name": "live_deployed_11_cap",
        "cfg": LIVE_DEPLOYED_CFG,
        "keep": None,
        "why": "Actual running live process: 15% alpha clipped by the $11 / 40% region caps.",
    },
    {
        "name": "live_alpha_15_uncapped",
        "cfg": {
            "fav_target_pct": 0.15,
            "max_market_pct": 0.15,
            "require_dsm_lock_for_temp_asks": False,
        },
        "keep": None,
        "why": "Worktree alpha defaults without the live $11 clip.",
    },
    {
        "name": "prior_24_dsm",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": None,
        "why": "Previous tape candidate already written on disk but not loaded live.",
    },
    {
        "name": "live11_dsm_asks_only",
        "cfg": {**LIVE_DEPLOYED_CFG, "require_dsm_lock_for_temp_asks": True},
        "keep": None,
        "why": "Keep live $11 sizing; drop blind temp asks that lost money live.",
    },
    {
        "name": "live11_drop_temp_asks",
        "cfg": LIVE_DEPLOYED_CFG,
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Live longshot sells marked out adversely; recycle that collateral under the $11 cap.",
    },
    {
        "name": "fav24_dsm_kxhigh_only",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_allow_lowt": False},
        "keep": None,
        "why": "Tape favorite PnL is almost entirely KXHIGH; live KXLOWT favorites filled but one settled badly.",
    },
    {
        "name": "fav24_dsm_d0_only",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: (not ("FAV_BUY" in seg)) or it["d0"],
        "why": "Live favorite fills clustered on same-day books; test D0-only favorites.",
    },
    {
        "name": "fav24_dsm_d1_only",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: (not ("FAV_BUY" in seg)) or it["d1"],
        "why": "Next-day favorites may be less adversely selected than D0 heating-hour fills.",
    },
    {
        "name": "fav24_dsm_fav_70_96",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_min_price": 0.70},
        "keep": None,
        "why": "Live 55-69c favorites had mixed 30m markouts; 70c+ is the older DSM-bond band.",
    },
    {
        "name": "fav24_dsm_fav_55_80",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_max_price": 0.80},
        "keep": None,
        "why": "High-priced favorites risk large dollar losses when wrong; keep the cheaper favorite band.",
    },
    {
        "name": "fav24_dsm_fav_60_90",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_min_price": 0.60, "fav_max_price": 0.90},
        "keep": None,
        "why": "Trim both the cheap uncertain favorites and the expensive near-certain ones.",
    },
    {
        "name": "fav24_dsm_edge_025",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_min_fair_edge": 0.025},
        "keep": None,
        "why": "Live favorites with 1-3c modeled edge marked out poorly on several fills.",
    },
    {
        "name": "fav24_dsm_edge_008",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_min_fair_edge": 0.008},
        "keep": None,
        "why": "A slightly lower favorite hurdle may add high-ROI fills after DSM-only asks.",
    },
    {
        "name": "fav24_dsm_raw_sanity_40",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_min_raw_sanity": 0.40},
        "keep": None,
        "why": "Tighten the physical sanity floor after live favorites with weak raw support.",
    },
    {
        "name": "fav24_dsm_drop_threshold_fav",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: not ("FAV_BUY" in seg and _is_threshold(it["ticker"])),
        "why": "Live threshold favorite KXLOWTCHI T23 settled against the YES buy.",
    },
    {
        "name": "fav24_dsm_brackets_only",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: not _is_threshold(it["ticker"]),
        "why": "Live losses concentrated on threshold T contracts for both asks and a favorite.",
    },
    {
        "name": "fav24_drop_asks_rain20",
        "cfg": {
            "fav_target_pct": 0.24,
            "max_market_pct": 0.24,
            "rain_target_pct": 0.20,
            "require_dsm_lock_for_temp_asks": True,
        },
        "keep": None,
        "why": "Live rain sells had the best 30m markout; give rain more size beside 24% favorites.",
    },
    {
        "name": "fav24_rain_only_book",
        "cfg": {**PRIOR_24_DSM_CFG, "enable_temp_favorite_buy": False},
        "keep": lambda prop, seg, it: it["ticker"].startswith("KXRAIN"),
        "why": "Rain was the only live channel with consistently positive markouts and settled PnL.",
    },
    {
        "name": "fav24_favorites_only",
        "cfg": {**PRIOR_24_DSM_CFG, "include_rain": False},
        "keep": lambda prop, seg, it: "FAV_BUY" in seg,
        "why": "Tape favorite buys produced most of current alpha PnL.",
    },
    {
        "name": "fav24_dsm_region60",
        "cfg": {**PRIOR_24_DSM_CFG, "max_region_pct": 0.60},
        "keep": None,
        "why": "Live cash sat idle; relax regional capacity once favorite clips rise.",
    },
    {
        "name": "fav24_dsm_open98",
        "cfg": {**PRIOR_24_DSM_CFG, "max_open_pct": 0.98, "max_region_pct": 0.60},
        "keep": None,
        "why": "Raise open and regional capacity on the $100 book.",
    },
    {
        "name": "fav24_dsm_ladder1",
        "cfg": {**PRIOR_24_DSM_CFG, "ladder_levels": 1},
        "keep": None,
        "why": "Live queue uncertainty may make the second rung less useful than L1 size.",
    },
    {
        "name": "fav24_dsm_close45",
        "cfg": {**PRIOR_24_DSM_CFG, "min_minutes_to_close": 45.0},
        "keep": None,
        "why": "Live D0 books stayed informative inside the 90-minute cutoff.",
    },
    {
        "name": "fav24_dsm_priority_fav",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_priority_mult": 4.0, "rain_priority_mult": 1.0},
        "keep": None,
        "why": "Give favorites first claim on collateral; rain already fills more easily live.",
    },
    {
        "name": "fav24_dsm_locked_fav_only",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: (not ("FAV_BUY" in seg)) or it["locked"] or it["dsm"],
        "why": "Only buy favorites after DSM/physical lock-in, when the live book is less toxic.",
    },
    {
        "name": "fav26_dsm",
        "cfg": {
            "fav_target_pct": 0.26,
            "max_market_pct": 0.26,
            "rain_target_pct": 0.14,
            "require_dsm_lock_for_temp_asks": True,
        },
        "keep": None,
        "why": "Probe just above the prior 24% favorite-size peak.",
    },
    {
        "name": "fav24_dsm_rain_hurdle_6c",
        "cfg": {
            **PRIOR_24_DSM_CFG,
            "rain_ask_min_raw_edge": 0.06,
            "rain_ask_max_price": 0.45,
        },
        "keep": None,
        "why": "Tighten rain after live taker rain buys lost; keep only cheaper maker rain sells.",
    },
    {
        "name": "fav24_dsm_no_rain_bids",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: not (it["ticker"].startswith("KXRAIN") and prop.side == "bid"),
        "why": "Live rain buys, especially taker buys, marked out and settled poorly.",
    },
    {
        "name": "fav22_dsm_d0_kxhigh",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_target_pct": 0.22, "max_market_pct": 0.22, "fav_allow_lowt": False},
        "keep": lambda prop, seg, it: (not ("FAV_BUY" in seg)) or it["d0"],
        "why": "Concentrate 22% clips on same-day KXHIGH favorites.",
    },
    {
        "name": "fav24_dsm_anti_toxic_tight",
        "cfg": {**PRIOR_24_DSM_CFG, "max_mid_delta": 0.005, "max_book_imbalance": 0.20},
        "keep": None,
        "why": "Live favorite fills after upward mid jumps were mixed; tighten anti-toxic guards.",
    },
    {
        "name": "fav24_dsm_anti_toxic_loose",
        "cfg": {**PRIOR_24_DSM_CFG, "max_mid_delta": 0.02, "max_book_imbalance": 0.45},
        "keep": None,
        "why": "Looser microstructure guards may add favorite fills the live book skipped.",
    },
    {
        "name": "fav18_dsm_live_like_size",
        "cfg": {
            "fav_target_pct": 0.18,
            "max_market_pct": 0.18,
            "require_dsm_lock_for_temp_asks": True,
        },
        "keep": None,
        "why": "Intermediate clip between the live $11 cap and the 24% tape candidate.",
    },
    {
        "name": "fav24_dsm_raw_and_fair",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: (not ("FAV_BUY" in seg)) or (it["raw"] >= 0.50 and it["fair"] >= 0.58),
        "why": "Require both raw and shrunk support before buying a live favorite.",
    },
    {
        "name": "fav24_dsm_kxhigh_70_96",
        "cfg": {**PRIOR_24_DSM_CFG, "fav_allow_lowt": False, "fav_min_price": 0.70},
        "keep": None,
        "why": "Combine KXHIGH-only with the 70c+ favorite band.",
    },
    {
        "name": "fav24_dsm_drop_asks_keep_rain_bids",
        "cfg": PRIOR_24_DSM_CFG,
        "keep": lambda prop, seg, it: (not _is_temp_ask(seg, it["ticker"]))
        or (it["dsm"] and it["locked"]),
        "why": "Same as prior 24% DSM candidate; explicit keep for comparison under this harness.",
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default="displayed_queue,trade_through,slow_and_costly,severe_adverse")
    parser.add_argument("--variants", default="")
    parser.add_argument("--invariance", action="store_true")
    args = parser.parse_args(argv)

    sweeps, days, tape = _load_cache()
    wanted = {s.strip() for s in args.scenarios.split(",") if s.strip()}
    scenarios = [sc for sc in STRESS_SCENARIOS if sc.name in wanted]
    names = {v.strip() for v in args.variants.split(",") if v.strip()}
    variants = [v for v in VARIANTS if not names or v["name"] in names]

    report: dict[str, Any] = {
        "cache": str(CACHE),
        "bankroll": 100.0,
        "calendar_days": days,
        "tape_tickers": len(tape),
        "tape_prints": sum(len(v) for v in tape.values()),
        "variants": {},
    }

    t_all = time.time()
    for variant in variants:
        print(f"running {variant['name']}...", flush=True)
        cfg = AlphaStrategyConfig(bankroll_dollars=100.0, **variant["cfg"])
        row: dict[str, Any] = {"why": variant["why"], "cfg": variant["cfg"], "scenarios": {}}
        for sc in scenarios:
            result = _simulate(sweeps, days, tape, sc, cfg, variant["keep"])
            row["scenarios"][sc.name] = _compact(result)
            r = row["scenarios"][sc.name]
            print(
                f"  {variant['name']} {sc.name}: net=${r['net_dollars']:+.2f} "
                f"HO=${r['holdout_net']:+.2f} dd={r['max_drawdown_pct']:.1f}% fills={r['fills']} "
                f"p={r['p_value']}",
                flush=True,
            )
        if args.invariance and variant["name"] in {"live_deployed_11_cap", "prior_24_dsm"}:
            row["invariance"] = verify_alpha_future_invariance(sweeps, days, tape, cfg)
        report["variants"][variant["name"]] = row

    report["elapsed_seconds"] = round(time.time() - t_all, 2)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
