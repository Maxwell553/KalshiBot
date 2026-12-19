"""Read-only live-informed strategy search on the real public trade tape.

Uses a WAL-safe snapshot of the production ledger. Does not touch the live trader,
credentials, or account endpoints.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle
import time
from typing import Any, Callable

from kalshi_weather.alpha_strategy import (
    AlphaStrategyConfig,
    evaluate_alpha_opportunity,
    simulate_alpha_tape_portfolio,
    verify_alpha_future_invariance,
)
from kalshi_weather.backtest import _precompute_portfolio_replay
from kalshi_weather.config import StrategyConfig
from kalshi_weather.fees import net_ev_per_contract
from kalshi_weather.strategy import TradeProposal
from kalshi_weather.tape_backtest import (
    STRESS_SCENARIOS,
    TapeReplayConfig,
    load_local_public_tape,
    prepare_enriched_sweeps,
    simulate_real_tape_portfolio,
)

SNAPSHOT = Path("data/research/live_snapshot_2026-12-19.sqlite")
CACHE = Path("data/research/live_alpha_search_cache.pkl")
OUT = Path("data/research/live_alpha_search_results.json")


def _load_or_build(db_path: Path) -> tuple[Any, list[str], dict[str, Any]]:
    if CACHE.exists():
        with CACHE.open("rb") as fh:
            payload = pickle.load(fh)
        if payload.get("db") == str(db_path) and payload.get("db_mtime") == db_path.stat().st_mtime:
            return payload["sweeps"], payload["days"], payload["tape"]
    t0 = time.time()
    pre = _precompute_portfolio_replay(db_path)
    sweeps, days = prepare_enriched_sweeps(pre, use_parametric_model=True, collection_delay_seconds=60.0)
    tape = load_local_public_tape()
    sweeps_eval = [(r, t, [dict(it, avail_ts=it["settle_ts"]) for it in items]) for r, t, items in sweeps]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("wb") as fh:
        pickle.dump(
            {
                "db": str(db_path),
                "db_mtime": db_path.stat().st_mtime,
                "sweeps": sweeps_eval,
                "days": days,
                "tape": tape,
            },
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"built cache in {time.time() - t0:.1f}s sweeps={len(sweeps_eval)} days={days} tape_tickers={len(tape)}")
    return sweeps_eval, days, tape


def _skip_like(prop: TradeProposal, reason: str) -> TradeProposal:
    return replace(prop, action="SKIP", side=None, limit_price=None, contracts=0, reason=reason)


FilterFn = Callable[[TradeProposal, str, dict[str, Any]], bool]


def _maybe_mid_buy(kwargs: dict[str, Any], prop: TradeProposal) -> tuple[TradeProposal, str] | None:
    """Live TEMP_MID_BUY markouts were positive; offer 35-54c maker bids when alpha skipped."""
    ticker = str(kwargs["market_ticker"])
    series = str(kwargs["series_ticker"])
    if not (ticker.startswith("KXHIGH") or ticker.startswith("KXLOWT")):
        return None
    bid = kwargs.get("yes_bid")
    ask = kwargs.get("yes_ask")
    if bid is None or ask is None:
        return None
    bid_f, ask_f = float(bid), float(ask)
    spread = ask_f - bid_f
    if spread < 0.019:
        return None
    q_bid = round(min(bid_f + 0.01, ask_f - 0.01), 2)
    if not (0.35 <= q_bid <= 0.54):
        return None
    fair = float(kwargs["model_prob_yes"])
    raw = kwargs.get("raw_model_prob_yes")
    raw_f = float(raw) if raw is not None else fair
    if fair - q_bid < 0.03 or raw_f < 0.28:
        return None
    ev = net_ev_per_contract(
        model_prob_yes=fair,
        yes_price=q_bid,
        side="bid",
        contracts=1,
        is_maker=True,
        fee_type=str(kwargs["fee_type"]),
        fee_multiplier=float(kwargs["fee_multiplier"]),
    )
    if ev < 0.025:
        return None
    bankroll = float(kwargs["bankroll_dollars"])
    budget = min(bankroll * 0.12, float(kwargs["max_open_exposure_dollars"]))
    qty = int(budget // max(q_bid, 0.01))
    if qty <= 0:
        return None
    return (
        replace(
            prop,
            action="PLACE_MAKER",
            side="bid",
            is_maker=True,
            limit_price=q_bid,
            contracts=qty,
            model_prob=round(fair, 5),
            fair_edge=round(fair - q_bid, 5),
            net_ev_per_contract=round(ev, 5),
            max_loss_dollars=round(qty * q_bid, 4),
            reason=f"SEARCH TEMP_MID_BUY BID {qty}x @ ${q_bid:.2f} (fair={fair:.3f}, ev=${ev:.3f})",
        ),
        "TEMP_MID_BUY",
    )


def _simulate_filtered(
    sweeps: Any,
    days: list[str],
    tape: dict[str, Any],
    case: Any,
    alpha_cfg: AlphaStrategyConfig,
    keep: FilterFn | None,
    *,
    enable_mid_buy: bool = False,
    join_favorite_bid: bool = False,
) -> dict[str, Any]:
    import kalshi_weather.alpha_strategy as alpha_mod

    original = alpha_mod.evaluate_alpha_opportunity

    def wrapped(**kwargs: Any) -> tuple[TradeProposal, str]:
        prop, seg = original(**kwargs)
        if enable_mid_buy and prop.action != "PLACE_MAKER":
            mid = _maybe_mid_buy(kwargs, prop)
            if mid is not None:
                prop, seg = mid
        if join_favorite_bid and prop.action == "PLACE_MAKER" and "FAV_BUY" in seg:
            bid = kwargs.get("yes_bid")
            ask = kwargs.get("yes_ask")
            if bid is not None and ask is not None and float(bid) < float(ask):
                join_px = round(float(bid), 2)
                if 0.01 <= join_px < float(ask):
                    prop = replace(prop, limit_price=join_px)
        if keep is None or prop.action != "PLACE_MAKER":
            return prop, seg
        item = {
            "ticker": kwargs["market_ticker"],
            "series_ticker": kwargs["series_ticker"],
            "day": kwargs["target_date_lst"],
            "dsm": bool(kwargs.get("obs_is_dsm_confirmed")),
            "locked": bool(kwargs.get("obs_physically_locked")),
        }
        if keep(prop, seg, item):
            return prop, seg
        return _skip_like(prop, f"Filtered live-search variant ({seg})."), "SKIP"

    alpha_mod.evaluate_alpha_opportunity = wrapped  # type: ignore[assignment]
    try:
        return simulate_alpha_tape_portfolio(sweeps, days, tape, case, alpha_cfg)
    finally:
        alpha_mod.evaluate_alpha_opportunity = original  # type: ignore[assignment]


def _is_temp_ask(seg: str, ticker: str) -> bool:
    return seg.endswith("_ASK_BASE") and (ticker.startswith("KXHIGH") or ticker.startswith("KXLOWT"))


def _is_threshold(ticker: str) -> bool:
    # Threshold contracts look like KXHIGHAUS-26DEC18-T69
    parts = ticker.split("-")
    return len(parts) >= 3 and parts[-1].startswith("T")


VARIANTS: list[dict[str, Any]] = [
    {
        "name": "current_live_alpha",
        "cfg": {},
        "keep": None,
        "why": "Currently deployed Live-Informed Alpha defaults.",
    },
    {
        "name": "drop_temp_longshot_asks",
        "cfg": {},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Live TEMP_LONGSHOT_SELL 5m/30m markouts were adverse and caused the two settlement losses.",
    },
    {
        "name": "dsm_or_drop_threshold_asks",
        "cfg": {},
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Live losses clustered on threshold T69 asks that resolved YES.",
    },
    {
        "name": "rain_sells_only",
        "cfg": {"enable_temp_favorite_buy": False, "allow_lowt_ask_base": False},
        "keep": lambda prop, seg, it: it["ticker"].startswith("KXRAIN") and prop.side == "ask",
        "why": "Live KXRAIN_SELL was the only consistently positive markout channel.",
    },
    {
        "name": "tight_favorite_buys",
        "cfg": {
            "fav_min_price": 0.70,
            "fav_min_fair_edge": 0.03,
            "fav_min_raw_sanity": 0.40,
        },
        "keep": None,
        "why": "Live favorite buys at 55-67c with 1-3c modeled edge had mixed/negative 30m markouts.",
    },
    {
        "name": "no_favorite_buys",
        "cfg": {"enable_temp_favorite_buy": False},
        "keep": None,
        "why": "Live TEMP_FAVORITE_BUY settlement sample was negative on a small n.",
    },
    {
        "name": "rain_plus_tight_fav_no_temp_asks",
        "cfg": {
            "fav_min_price": 0.70,
            "fav_min_fair_edge": 0.03,
            "fav_min_raw_sanity": 0.40,
            "temp_ask_max_pct": 0.0,
        },
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Combine the live-positive rain channel with stricter favorites and drop toxic temp asks.",
    },
    {
        "name": "early_d0_temp_ask_guard",
        "cfg": {"block_late_d0_temp_ask_hour": 11.0},
        "keep": None,
        "why": "Live longshot asks filled in the afternoon and marked out adversely before settlement.",
    },
    {
        "name": "rain_heavy_small_temp_asks",
        "cfg": {"rain_target_pct": 0.25, "max_market_pct": 0.25, "temp_ask_max_pct": 0.04, "fav_target_pct": 0.10},
        "keep": None,
        "why": "Live rain fills were higher quality; temp asks consumed collateral for negative markouts.",
    },
    {
        "name": "higher_rain_hurdle",
        "cfg": {"rain_ask_min_raw_edge": 0.06, "rain_ask_max_price": 0.45, "rain_ask_min_fair_edge": 0.025},
        "keep": None,
        "why": "Test whether a stricter rain filter keeps the live-positive rain edge with fewer toxic fills.",
    },
    {
        "name": "fav_and_rain_only",
        "cfg": {},
        "keep": lambda prop, seg, it: ("FAV_BUY" in seg) or it["ticker"].startswith("KXRAIN"),
        "why": "Keep only the two channels alpha already prioritized live.",
    },
    {
        "name": "bracket_temp_asks_plus_rain",
        "cfg": {"enable_temp_favorite_buy": False},
        "keep": lambda prop, seg, it: (
            it["ticker"].startswith("KXRAIN")
            or (_is_temp_ask(seg, it["ticker"]) and not _is_threshold(it["ticker"]))
        ),
        "why": "Drop favorites and threshold asks; keep rain plus bracket longshot sells.",
    },
    {
        "name": "bigger_favorite_size",
        "cfg": {"fav_target_pct": 0.25, "max_market_pct": 0.25, "rain_target_pct": 0.15},
        "keep": None,
        "why": "Tape favorite buys produced most of current alpha PnL; live sizing capped favorites near $11.",
    },
    {
        "name": "favorite_first_rank",
        "cfg": {"fav_priority_mult": 4.0, "rain_priority_mult": 1.5, "fav_target_pct": 0.22, "max_market_pct": 0.22},
        "keep": None,
        "why": "Give the highest-ROI favorite channel first claim on the $100 bankroll.",
    },
    {
        "name": "looser_favorite_band",
        "cfg": {"fav_min_price": 0.50, "fav_min_fair_edge": 0.008, "fav_max_price": 0.97},
        "keep": None,
        "why": "Live 55c favorites with small modeled edges still filled; test a slightly wider band.",
    },
    {
        "name": "drop_threshold_plus_bigger_fav",
        "cfg": {"fav_target_pct": 0.25, "max_market_pct": 0.25},
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Combine the live threshold-ask loss filter with larger favorite sizing.",
    },
    {
        "name": "high_capacity_favorites",
        "cfg": {
            "fav_target_pct": 0.30,
            "max_market_pct": 0.30,
            "max_region_pct": 0.70,
            "max_open_pct": 0.98,
            "rain_target_pct": 0.18,
            "fav_priority_mult": 3.5,
        },
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Live cash sat idle behind many small quotes; raise favorite capacity on a $100 book.",
    },
    {
        "name": "kxhigh_favorites_only",
        "cfg": {"fav_allow_lowt": False, "fav_target_pct": 0.22, "max_market_pct": 0.22},
        "keep": None,
        "why": "Tape KXHIGH favorite buys dominated PnL; live KXLOWT favorites were mixed.",
    },
    {
        "name": "compound_current_alpha",
        "cfg": {"compound_equity": True},
        "keep": None,
        "why": "Reinvest realized tape profits instead of holding a fixed $100 bankroll.",
    },
    {
        "name": "closer_to_expiry",
        "cfg": {"min_minutes_to_close": 45.0, "fav_target_pct": 0.20, "max_market_pct": 0.20},
        "keep": None,
        "why": "Live D0 books stayed informative inside the 90-minute cutoff.",
    },
    {
        "name": "fav25_drop_threshold_close45",
        "cfg": {
            "fav_target_pct": 0.25,
            "max_market_pct": 0.25,
            "min_minutes_to_close": 45.0,
        },
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Stack the three live-informed lifts: larger favorites, skip threshold asks, quote closer to expiry.",
    },
    {
        "name": "fav28_drop_threshold",
        "cfg": {"fav_target_pct": 0.28, "max_market_pct": 0.28, "rain_target_pct": 0.12},
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Push favorite size further while shrinking rain collateral.",
    },
    {
        "name": "fav25_drop_all_temp_asks",
        "cfg": {"fav_target_pct": 0.25, "max_market_pct": 0.25},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Live longshot sells marked out poorly; recycle that collateral into larger favorites.",
    },
    {
        "name": "fav25_kxhigh_only_drop_threshold",
        "cfg": {
            "fav_allow_lowt": False,
            "fav_target_pct": 0.25,
            "max_market_pct": 0.25,
        },
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Concentrate larger size on KXHIGH favorites that dominated tape PnL.",
    },
    {
        "name": "fav25_rain_priority_down",
        "cfg": {
            "fav_target_pct": 0.25,
            "max_market_pct": 0.25,
            "fav_priority_mult": 3.0,
            "rain_priority_mult": 1.0,
        },
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Stop rain quotes from crowding out higher-ROI favorite bids.",
    },
    {
        "name": "ladder1_fav25_drop_threshold",
        "cfg": {
            "ladder_levels": 1,
            "fav_target_pct": 0.25,
            "max_market_pct": 0.25,
        },
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Live queue uncertainty may make the second ladder rung less useful than more L1 favorite size.",
    },
    {
        "name": "fav25_drop_asks_close45",
        "cfg": {
            "fav_target_pct": 0.25,
            "max_market_pct": 0.25,
            "min_minutes_to_close": 45.0,
        },
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Best severe/holdout combo so far, plus quoting closer to expiry.",
    },
    {
        "name": "fav30_drop_asks",
        "cfg": {"fav_target_pct": 0.30, "max_market_pct": 0.30, "max_region_pct": 0.65},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Test whether 30% favorite clips keep lifting PnL after temp asks are removed.",
    },
    {
        "name": "fav25_drop_asks_plus_mid_buy",
        "cfg": {"fav_target_pct": 0.25, "max_market_pct": 0.25},
        "keep": lambda prop, seg, it: (not _is_temp_ask(seg, it["ticker"])) or seg == "TEMP_MID_BUY",
        "enable_mid_buy": True,
        "why": "Live TEMP_MID_BUY markouts were positive; add 35-54c maker bids after dropping temp asks.",
    },
    {
        "name": "current_plus_mid_buy",
        "cfg": {},
        "keep": None,
        "enable_mid_buy": True,
        "why": "Keep current alpha and add the live-positive mid-price temperature bid channel.",
    },
    {
        "name": "fav22_drop_asks",
        "cfg": {"fav_target_pct": 0.22, "max_market_pct": 0.22},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Check whether 22% favorite clips beat 25% after dropping temp asks.",
    },
    {
        "name": "fav25_dsm_asks_only",
        "cfg": {"fav_target_pct": 0.25, "max_market_pct": 0.25},
        "keep": lambda prop, seg, it: (not _is_temp_ask(seg, it["ticker"]))
        or (bool(it.get("dsm")) and bool(it.get("locked"))),
        "why": "Keep DSM-locked temp asks, which are physically settled, and drop blind longshot sells.",
    },
    {
        "name": "fav25_drop_asks_join_bid",
        "cfg": {"fav_target_pct": 0.25, "max_market_pct": 0.25},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "join_favorite_bid": True,
        "why": "Live post-only favorites often improved 1c; joining the bid may improve queue and fill quality.",
    },
    {
        "name": "fav25_drop_asks_rain18",
        "cfg": {
            "fav_target_pct": 0.25,
            "max_market_pct": 0.25,
            "rain_target_pct": 0.18,
        },
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Live rain sells were the most reliable markout channel; give them a bit more size beside larger favorites.",
    },
    {
        "name": "fav25_drop_asks_edge10",
        "cfg": {
            "fav_target_pct": 0.25,
            "max_market_pct": 0.25,
            "fav_min_fair_edge": 0.010,
        },
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "A slightly lower favorite edge hurdle may add high-ROI fills without reopening temp asks.",
    },
    {
        "name": "fav18_drop_asks",
        "cfg": {"fav_target_pct": 0.18, "max_market_pct": 0.18},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Map the favorite-size curve below the 22% peak.",
    },
    {
        "name": "fav20_drop_asks",
        "cfg": {"fav_target_pct": 0.20, "max_market_pct": 0.20},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Map the favorite-size curve around 20% of the $100 bankroll.",
    },
    {
        "name": "fav24_drop_asks",
        "cfg": {"fav_target_pct": 0.24, "max_market_pct": 0.24},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Map the favorite-size curve between 22% and 25%.",
    },
    {
        "name": "fav22_dsm_asks_only",
        "cfg": {"fav_target_pct": 0.22, "max_market_pct": 0.22},
        "keep": lambda prop, seg, it: (not _is_temp_ask(seg, it["ticker"]))
        or (bool(it.get("dsm")) and bool(it.get("locked"))),
        "why": "Keep physically locked DSM temp asks beside 22% favorite clips.",
    },
    {
        "name": "fav22_drop_threshold",
        "cfg": {"fav_target_pct": 0.22, "max_market_pct": 0.22},
        "keep": lambda prop, seg, it: not (_is_temp_ask(seg, it["ticker"]) and _is_threshold(it["ticker"])),
        "why": "Keep bracket temp asks if only threshold contracts were the live problem.",
    },
    {
        "name": "fav22_drop_asks_region60",
        "cfg": {"fav_target_pct": 0.22, "max_market_pct": 0.22, "max_region_pct": 0.60},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Allow a bit more regional capacity once temp-ask collateral is freed.",
    },
    {
        "name": "fav24_dsm_asks_only",
        "cfg": {"fav_target_pct": 0.24, "max_market_pct": 0.24},
        "keep": lambda prop, seg, it: (not _is_temp_ask(seg, it["ticker"]))
        or (bool(it.get("dsm")) and bool(it.get("locked"))),
        "why": "Combine the severe-stress favorite size winner with DSM-locked temp asks.",
    },
    {
        "name": "fav23_drop_asks",
        "cfg": {"fav_target_pct": 0.23, "max_market_pct": 0.23},
        "keep": lambda prop, seg, it: not _is_temp_ask(seg, it["ticker"]),
        "why": "Fine-grid favorite size between 22% and 24%.",
    },
]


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
        "flip_net": result.get(
            "net_if_largest_market_win_flips_dollars",
            result.get("net_if_largest_win_flips_dollars"),
        ),
        "leave_best_day_out": result.get("net_leave_best_day_out_dollars"),
        "segments": result.get("segments", {}),
        "by_day_dollars": result.get("by_day_dollars", {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=SNAPSHOT)
    parser.add_argument("--bankroll", type=float, default=100.0)
    parser.add_argument("--scenarios", default="displayed_queue,severe_adverse")
    parser.add_argument("--variants", default="")
    parser.add_argument("--invariance", action="store_true")
    args = parser.parse_args(argv)

    sweeps, days, tape = _load_or_build(args.db)
    wanted = {s.strip() for s in args.scenarios.split(",") if s.strip()}
    scenarios = [sc for sc in STRESS_SCENARIOS if sc.name in wanted]
    names = {v.strip() for v in args.variants.split(",") if v.strip()}
    variants = [v for v in VARIANTS if not names or v["name"] in names]

    report: dict[str, Any] = {
        "db": str(args.db),
        "bankroll": args.bankroll,
        "calendar_days": days,
        "tape_tickers": len(tape),
        "tape_prints": sum(len(v) for v in tape.values()),
        "legacy_live_rain": {},
        "variants": {},
    }

    print("running legacy live+rain baseline...")
    base_cfg = TapeReplayConfig(bankroll_dollars=args.bankroll, include_rain=True)
    for sc in scenarios:
        report["legacy_live_rain"][sc.name] = _compact(
            simulate_real_tape_portfolio(sweeps, days, tape, sc, base_cfg)
        )
        r = report["legacy_live_rain"][sc.name]
        print(f"  legacy {sc.name}: net=${r['net_dollars']:+.2f} HO=${r['holdout_net']:+.2f} fills={r['fills']}")

    for variant in variants:
        print(f"running {variant['name']}...")
        cfg = AlphaStrategyConfig(bankroll_dollars=args.bankroll, **variant["cfg"])
        row: dict[str, Any] = {"why": variant["why"], "cfg": variant["cfg"], "scenarios": {}}
        for sc in scenarios:
            result = _simulate_filtered(
                sweeps,
                days,
                tape,
                sc,
                cfg,
                variant["keep"],
                enable_mid_buy=bool(variant.get("enable_mid_buy")),
                join_favorite_bid=bool(variant.get("join_favorite_bid")),
            )
            row["scenarios"][sc.name] = _compact(result)
            r = row["scenarios"][sc.name]
            print(
                f"  {variant['name']} {sc.name}: net=${r['net_dollars']:+.2f} "
                f"HO=${r['holdout_net']:+.2f} dd={r['max_drawdown_pct']:.1f}% fills={r['fills']} "
                f"p={r['p_value']}"
            )
        if args.invariance and variant["name"] == "current_live_alpha":
            row["invariance"] = verify_alpha_future_invariance(sweeps, days, tape, cfg)
        report["variants"][variant["name"]] = row

    if OUT.exists():
        try:
            prev = json.loads(OUT.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev = {}
        merged_variants = dict(prev.get("variants") or {})
        merged_variants.update(report["variants"])
        report["variants"] = merged_variants
        if prev.get("legacy_live_rain") and not report.get("legacy_live_rain"):
            report["legacy_live_rain"] = prev["legacy_live_rain"]
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
