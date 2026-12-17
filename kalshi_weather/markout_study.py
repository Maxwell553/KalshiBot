"""Offline adverse-selection & post-fill markout study on frozen `expanded_dec16` maker fills.

Reads frozen `signals.json` and `tape.json` strictly read-only via `capacity_study` and
`expanded_replay`, extracts simulated maker fills for the primary (`displayed_queue`)
`$100` and `$50,000` scenarios, and quantifies signed entry-to-next public trade markouts
at 1, 5, and 15 minutes versus realized settlement P&L—overall and per channel.

Anti-lookahead & data-integrity guarantees:
- Offline and read-only only; never trades, never accesses credentials/network/DBs,
  never tunes strategy parameters, and never writes to the run directory.
- Future post-fill trades are used EXCLUSIVELY for markout evaluation, never for signal
  selection or fill simulation (verified programmatically via invariance checks).
- Strictly after horizon (`trade_time > fill_time + horizon_seconds`), bounded staleness
  (`trade_time <= min(fill_time + horizon_seconds + max_staleness_seconds, settle_time)`),
  self-print exclusion (excludes all `trade_id`s consumed by our own simulated fills on
  that ticker), and explicit coverage reporting. Missing marks remain `None` (never invented).
- Explicitly tracks next-trade aggressor direction (`yes` vs `no` taker) because public
  trade prints are NOT midpoints and contain bid-ask bounce.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from kalshi_weather import capacity_study as cap
from kalshi_weather import expanded_replay as er

DEFAULT_EXPANDED_DIR = Path("data/pilot100/expanded_dec16")
DEFAULT_BANKROLLS: tuple[int, ...] = (100, 50000)
DEFAULT_HORIZONS_SECONDS: tuple[int, ...] = (60, 300, 900)
DEFAULT_MAX_STALENESS_SECONDS: float = 1800.0  # 30 minutes max lag past horizon boundary

MARKOUT_LIMITATIONS: tuple[str, ...] = (
    "Public trade prints are NOT orderbook midpoints: each next-trade mark executes on either "
    "the bid (`taker == 'no'`) or the ask (`taker == 'yes'`), introducing bid-ask bounce "
    "(up to +/- half-spread) into individual markouts—especially on wide-spread weather brackets.",
    "Sparse post-fill trading leaves some fills uncovered within the bounded staleness window "
    "(`trade_time <= fill_time + horizon + max_staleness`). Missing marks are reported as missing "
    "and are never imputed or backfilled with settlement values.",
    "Self-print exclusion removes all trade_ids consumed by our own simulated fills on the same "
    "ticker, preventing an order's multi-print sweep from marking itself, but cannot model "
    "counterfactual market-impact changes that a $50,000 live resting order would induce.",
    "Simulated fills come from historical public tape prints under `displayed_queue` assumptions "
    "(`ahead` at snapshot completion, 2s latency, zero maker fee, no live cancel-race or "
    "post-only rejection proof) over a short historical date window overlapping development.",
    "Small sample sizes in individual channels (e.g., 1–2 filled orders in `TEMP_FAVORITE_BUY` "
    "and `KXRAIN_BUY`) make channel-level averages noisy and sensitive to single outcomes.",
)


@dataclass(frozen=True)
class NextTradeMark:
    """Single post-horizon public trade mark for one simulated fill (never invented)."""

    horizon_seconds: int
    mark_price: float | None
    mark_time: float | None
    mark_trade_id: str | None
    mark_taker: str | None
    staleness_seconds: float | None
    signed_markout_pc: float | None
    missing_reason: str | None


@dataclass(frozen=True)
class FillMarkoutRecord:
    """One simulated fill print paired with its settlement P&L and 1/5/15m next-trade marks."""

    bankroll_dollars: float
    channel: str
    ticker: str
    day: str
    side: str  # "bid" (buy YES) or "ask" (sell YES)
    entry_yes_price: float
    fill_time: float
    fill_qty: float
    fill_trade_id: str
    fill_print_price: float
    settle_time: float
    result: str
    settlement_pnl_pc: float
    settlement_pnl_dollars: float
    marks: dict[int, NextTradeMark]


def signed_markout_per_contract(*, side: str, entry_yes_price: float, mark_yes_price: float) -> float:
    """Return signed markout per contract (`> 0` favorable, `< 0` adverse selection).

    - `side == 'bid'` (long YES at `entry_yes_price`): `mark_yes_price - entry_yes_price`
    - `side == 'ask'` (short YES at `entry_yes_price`): `entry_yes_price - mark_yes_price`
    """
    if side == "bid":
        return float(mark_yes_price) - float(entry_yes_price)
    if side == "ask":
        return float(entry_yes_price) - float(mark_yes_price)
    raise ValueError(f"Unsupported side: {side!r}")


def settlement_pnl_per_contract(*, side: str, entry_yes_price: float, result: str) -> float:
    """Return exact realized settlement P&L per contract (zero maker fee for weather quadratic)."""
    if result not in ("yes", "no"):
        raise ValueError(f"Unsupported settlement result: {result!r}")
    outcome_yes = 1.0 if result == "yes" else 0.0
    return signed_markout_per_contract(
        side=side, entry_yes_price=entry_yes_price, mark_yes_price=outcome_yes
    )


def find_next_public_trade_mark(
    *,
    trades: Sequence[Sequence[Any]],
    trade_timestamps: Sequence[float],
    fill_time: float,
    entry_yes_price: float,
    side: str,
    settle_time: float,
    horizon_seconds: int,
    max_staleness_seconds: float,
    self_trade_ids: set[str],
) -> NextTradeMark:
    """Find the first public trade strictly after `fill_time + horizon_seconds` within bounded staleness.

    Excludes any trade whose `trade_id` is in `self_trade_ids` and never crosses `settle_time`.
    Returns a `NextTradeMark` with `mark_price=None` if no valid trade exists (never invents marks).
    """
    if horizon_seconds <= 0:
        raise ValueError(f"horizon_seconds must be > 0, got {horizon_seconds}")
    if max_staleness_seconds <= 0:
        raise ValueError(f"max_staleness_seconds must be > 0, got {max_staleness_seconds}")

    target_ts = float(fill_time) + float(horizon_seconds)
    if target_ts >= float(settle_time):
        return NextTradeMark(
            horizon_seconds=horizon_seconds,
            mark_price=None,
            mark_time=None,
            mark_trade_id=None,
            mark_taker=None,
            staleness_seconds=None,
            signed_markout_pc=None,
            missing_reason="horizon_at_or_after_settlement",
        )

    max_ts = min(target_ts + float(max_staleness_seconds), float(settle_time))
    # `bisect_right` gives the first index with `stamp > target_ts` (strictly after horizon).
    idx = bisect_right(trade_timestamps, target_ts)
    saw_any_after_horizon = False

    while idx < len(trades):
        stamp, taker, yes_price, _size, trade_id = trades[idx]
        if stamp > max_ts:
            saw_any_after_horizon = True
            break
        if str(trade_id) in self_trade_ids:
            idx += 1
            continue
        mo = signed_markout_per_contract(
            side=side, entry_yes_price=entry_yes_price, mark_yes_price=float(yes_price)
        )
        return NextTradeMark(
            horizon_seconds=horizon_seconds,
            mark_price=float(yes_price),
            mark_time=float(stamp),
            mark_trade_id=str(trade_id),
            mark_taker=str(taker),
            staleness_seconds=round(float(stamp) - target_ts, 6),
            signed_markout_pc=round(mo, 6),
            missing_reason=None,
        )

    reason = (
        "stale_beyond_max_staleness"
        if saw_any_after_horizon
        else "no_subsequent_non_self_trade_before_settlement"
    )
    return NextTradeMark(
        horizon_seconds=horizon_seconds,
        mark_price=None,
        mark_time=None,
        mark_trade_id=None,
        mark_taker=None,
        staleness_seconds=None,
        signed_markout_pc=None,
        missing_reason=reason,
    )


def evaluate_ledger_markouts(
    *,
    ledger: Sequence[Mapping[str, Any]],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    bankroll_dollars: float,
    horizons_seconds: Sequence[int] = DEFAULT_HORIZONS_SECONDS,
    max_staleness_seconds: float = DEFAULT_MAX_STALENESS_SECONDS,
) -> list[FillMarkoutRecord]:
    """Compute post-fill markouts for every simulated fill in `ledger` using future public trades only."""
    # Collect all self-consumed print trade_ids per ticker so no self-print can mark any fill on that ticker.
    self_ids_by_ticker: dict[str, set[str]] = defaultdict(set)
    for order in ledger:
        tk = str(order["ticker"])
        for f in order.get("fills") or ():
            self_ids_by_ticker[tk].add(str(f["trade_id"]))

    # Pre-index timestamps per ticker for fast, deterministic `bisect_right` lookups.
    ts_by_ticker: dict[str, list[float]] = {
        tk: [float(t[0]) for t in rows] for tk, rows in tape.items()
    }

    records: list[FillMarkoutRecord] = []
    for order in ledger:
        fills = order.get("fills") or ()
        if not fills:
            continue
        tk = str(order["ticker"])
        side = str(order["side"])
        entry_px = float(order["limit"])
        settle_ts = float(order["settle"])
        result = str(order["result"])
        channel = er.segment(order)
        day = str(order["day"])
        spnl_pc = settlement_pnl_per_contract(side=side, entry_yes_price=entry_px, result=result)
        trades = tape.get(tk, ())
        trade_ts = ts_by_ticker.get(tk, [])
        self_ids = self_ids_by_ticker[tk]

        for f in fills:
            ft = float(f["time"])
            qty = float(f["qty"])
            tid = str(f["trade_id"])
            ppx = float(f["print_price"])
            marks: dict[int, NextTradeMark] = {}
            for h in horizons_seconds:
                marks[int(h)] = find_next_public_trade_mark(
                    trades=trades,
                    trade_timestamps=trade_ts,
                    fill_time=ft,
                    entry_yes_price=entry_px,
                    side=side,
                    settle_time=settle_ts,
                    horizon_seconds=int(h),
                    max_staleness_seconds=max_staleness_seconds,
                    self_trade_ids=self_ids,
                )
            records.append(
                FillMarkoutRecord(
                    bankroll_dollars=float(bankroll_dollars),
                    channel=channel,
                    ticker=tk,
                    day=day,
                    side=side,
                    entry_yes_price=entry_px,
                    fill_time=ft,
                    fill_qty=qty,
                    fill_trade_id=tid,
                    fill_print_price=ppx,
                    settle_time=settle_ts,
                    result=result,
                    settlement_pnl_pc=round(spnl_pc, 6),
                    settlement_pnl_dollars=round(qty * spnl_pc, 6),
                    marks=marks,
                )
            )
    return records


def _summarize_group(
    records: Sequence[FillMarkoutRecord],
    *,
    horizons_seconds: Sequence[int],
    filled_orders_count: int,
) -> dict[str, Any]:
    """Aggregate fill markouts and settlement P&L for one channel or overall."""
    total_fills = len(records)
    total_contracts = sum(r.fill_qty for r in records)
    total_settle_pnl = sum(r.settlement_pnl_dollars for r in records)
    settle_pnl_pc_weighted = (
        total_settle_pnl / total_contracts if total_contracts > 0.0 else None
    )
    win_contracts = sum(r.fill_qty for r in records if r.settlement_pnl_pc > 0.0)
    win_rate_contracts = (
        win_contracts / total_contracts if total_contracts > 0.0 else None
    )

    horizons_out: dict[str, Any] = {}
    for h in horizons_seconds:
        h_int = int(h)
        label = f"{h_int // 60}m" if h_int % 60 == 0 else f"{h_int}s"
        covered: list[tuple[FillMarkoutRecord, NextTradeMark]] = []
        missing_reasons: dict[str, int] = defaultdict(int)
        for r in records:
            mk = r.marks[h_int]
            if mk.signed_markout_pc is not None and mk.staleness_seconds is not None:
                covered.append((r, mk))
            else:
                missing_reasons[mk.missing_reason or "missing"] += 1

        cov_fills = len(covered)
        cov_contracts = sum(r.fill_qty for r, _ in covered)
        if cov_fills > 0 and cov_contracts > 0.0:
            mo_vals = [float(mk.signed_markout_pc) for _, mk in covered]
            weighted_mo_dollars = sum(r.fill_qty * float(mk.signed_markout_pc) for r, mk in covered)
            weighted_mo_pc = weighted_mo_dollars / cov_contracts
            cov_settle_dollars = sum(r.settlement_pnl_dollars for r, _ in covered)
            cov_settle_pc = cov_settle_dollars / cov_contracts
            adverse_fills = sum(1 for _, mk in covered if float(mk.signed_markout_pc) < 0.0)
            adverse_contracts = sum(r.fill_qty for r, mk in covered if float(mk.signed_markout_pc) < 0.0)
            yes_taker_marks = sum(1 for _, mk in covered if mk.mark_taker == "yes")
            stales = [float(mk.staleness_seconds) for _, mk in covered]
            horizons_out[label] = {
                "horizon_seconds": h_int,
                "covered_fills": cov_fills,
                "total_fills": total_fills,
                "fill_coverage_pct": round((cov_fills / total_fills) * 100.0, 2) if total_fills else 0.0,
                "covered_contracts": round(cov_contracts, 4),
                "total_contracts": round(total_contracts, 4),
                "contract_coverage_pct": round((cov_contracts / total_contracts) * 100.0, 2)
                if total_contracts > 0.0
                else 0.0,
                "contract_weighted_markout_pc": round(weighted_mo_pc, 6),
                "contract_weighted_markout_dollars": round(weighted_mo_dollars, 4),
                "unweighted_mean_markout_pc": round(sum(mo_vals) / cov_fills, 6),
                "median_markout_pc": round(statistics.median(mo_vals), 6),
                "adverse_fill_share": round(adverse_fills / cov_fills, 4),
                "adverse_contract_share": round(adverse_contracts / cov_contracts, 4),
                "covered_settlement_pnl_pc": round(cov_settle_pc, 6),
                "covered_settlement_minus_markout_pc": round(cov_settle_pc - weighted_mo_pc, 6),
                "median_staleness_seconds": round(statistics.median(stales), 2),
                "max_staleness_seconds_observed": round(max(stales), 2),
                "yes_taker_mark_share": round(yes_taker_marks / cov_fills, 4),
                "missing_reasons": dict(sorted(missing_reasons.items())),
            }
        else:
            horizons_out[label] = {
                "horizon_seconds": h_int,
                "covered_fills": 0,
                "total_fills": total_fills,
                "fill_coverage_pct": 0.0,
                "covered_contracts": 0.0,
                "total_contracts": round(total_contracts, 4),
                "contract_coverage_pct": 0.0,
                "contract_weighted_markout_pc": None,
                "contract_weighted_markout_dollars": None,
                "unweighted_mean_markout_pc": None,
                "median_markout_pc": None,
                "adverse_fill_share": None,
                "adverse_contract_share": None,
                "covered_settlement_pnl_pc": None,
                "covered_settlement_minus_markout_pc": None,
                "median_staleness_seconds": None,
                "max_staleness_seconds_observed": None,
                "yes_taker_mark_share": None,
                "missing_reasons": dict(sorted(missing_reasons.items())),
            }

    return {
        "filled_orders": filled_orders_count,
        "fill_events": total_fills,
        "contracts": round(total_contracts, 4),
        "settlement_pnl_dollars": round(total_settle_pnl, 4),
        "settlement_pnl_pc_weighted": round(settle_pnl_pc_weighted, 6)
        if settle_pnl_pc_weighted is not None
        else None,
        "win_rate_by_contracts": round(win_rate_contracts, 4)
        if win_rate_contracts is not None
        else None,
        "horizons": horizons_out,
    }


def verify_future_trade_invariance(
    data: Mapping[str, Any],
    tape: Mapping[str, Sequence[Sequence[Any]]],
    *,
    bankrolls: Sequence[int] = DEFAULT_BANKROLLS,
) -> bool:
    """Verify that appending/modifying post-cancel future trades NEVER changes simulated fills.

    Mutates a deep-copied tape by inserting synthetic extreme trades strictly AFTER every
    quote's `cancel_at` (before `settle`) and confirms `expanded_replay.study` produces
    bit-for-bit identical orders, fills, contracts, and settled P&L.
    """
    primary_case = cap.STUDY_EXECUTION_SCENARIOS[0]
    base_res = er.study(data, tape, bankrolls=bankrolls, cases=(primary_case,))

    max_cancel_by_ticker: dict[str, float] = {}
    min_settle_by_ticker: dict[str, float] = {}
    for q in data["quotes"]:
        tk = str(q["ticker"])
        cancel_at = min(float(q["expires"]), float(q["ready"]) + primary_case.ttl)
        max_cancel_by_ticker[tk] = max(max_cancel_by_ticker.get(tk, -1.0), cancel_at)
        settle = float(q["settle"])
        min_settle_by_ticker[tk] = min(min_settle_by_ticker.get(tk, settle), settle)

    mutated_tape: dict[str, list[list[Any]]] = {
        tk: [list(row) for row in rows] for tk, rows in tape.items()
    }
    for tk, rows in mutated_tape.items():
        c_max = max_cancel_by_ticker.get(tk)
        s_min = min_settle_by_ticker.get(tk)
        if c_max is None or s_min is None or c_max + 2.0 >= s_min:
            continue
        ts_future = min(c_max + 65.0, (c_max + s_min) / 2.0)
        rows.append([ts_future, "yes", 0.99, 500.0, f"synthetic-future-yes-{tk}"])
        rows.append([ts_future + 0.5, "no", 0.01, 500.0, f"synthetic-future-no-{tk}"])
        rows.sort()

    mut_res = er.study(data, mutated_tape, bankrolls=bankrolls, cases=(primary_case,))
    if len(base_res["results"]) != len(mut_res["results"]):
        return False
    for r0, r1 in zip(base_res["results"], mut_res["results"]):
        if (
            r0["fills"] != r1["fills"]
            or r0["orders"] != r1["orders"]
            or r0["filled_contracts"] != r1["filled_contracts"]
            or r0["net_dollars"] != r1["net_dollars"]
        ):
            return False
        # Strip diagnostic `mid_markout` (not a trading decision) and compare exact execution fields
        def _exec_sig(led: Sequence[Mapping[str, Any]]) -> list[tuple[Any, ...]]:
            return [
                (
                    o["ticker"],
                    o["ready"],
                    o["side"],
                    o["limit"],
                    o["requested_contracts"],
                    o["filled"],
                    o["net"],
                    [(f["time"], f["qty"], f["trade_id"], f["print_price"]) for f in o["fills"]],
                )
                for o in led
            ]

        if _exec_sig(r0["ledger"]) != _exec_sig(r1["ledger"]):
            return False
    return True


def run_markout_study(
    run_dir: Path | str = DEFAULT_EXPANDED_DIR,
    *,
    bankrolls: Sequence[int] = DEFAULT_BANKROLLS,
    horizons_seconds: Sequence[int] = DEFAULT_HORIZONS_SECONDS,
    max_staleness_seconds: float = DEFAULT_MAX_STALENESS_SECONDS,
    run_invariance_check: bool = True,
) -> dict[str, Any]:
    """Run the complete offline adverse-selection markout study on frozen `expanded_dec16`."""
    folder = Path(run_dir)
    data, tape, hashes = cap.load_pilot_artifacts(folder, verify_profile=False)
    primary_case = cap.STUDY_EXECUTION_SCENARIOS[0]  # displayed_queue
    study_res = er.study(data, tape, bankrolls=bankrolls, cases=(primary_case,))

    invariance_ok = (
        verify_future_trade_invariance(data, tape, bankrolls=bankrolls)
        if run_invariance_check
        else None
    )

    all_channels = sorted(study_res["signals"].keys())
    scenarios_out: dict[str, Any] = {}

    for row in study_res["results"]:
        bank = int(round(float(row["bankroll_dollars"])))
        ledger = row["ledger"]
        records = evaluate_ledger_markouts(
            ledger=ledger,
            tape=tape,
            bankroll_dollars=float(bank),
            horizons_seconds=horizons_seconds,
            max_staleness_seconds=max_staleness_seconds,
        )

        # Verify exact reconciliation of fill settlement P&L against replay portfolio net_dollars
        total_rec_pnl = sum(r.settlement_pnl_dollars for r in records)
        if abs(total_rec_pnl - float(row["net_dollars"])) > 1e-3:
            raise AssertionError(
                f"Fill settlement P&L ({total_rec_pnl}) disagrees with replay net ({row['net_dollars']})"
            )

        filled_orders_total = sum(1 for o in ledger if o["filled"] > 0)
        filled_orders_by_ch: dict[str, int] = defaultdict(int)
        for o in ledger:
            if o["filled"] > 0:
                filled_orders_by_ch[er.segment(o)] += 1

        by_channel: dict[str, Any] = {}
        recs_by_ch: dict[str, list[FillMarkoutRecord]] = defaultdict(list)
        for r in records:
            recs_by_ch[r.channel].append(r)

        for ch in sorted(set(all_channels) | set(recs_by_ch.keys())):
            by_channel[ch] = _summarize_group(
                recs_by_ch.get(ch, []),
                horizons_seconds=horizons_seconds,
                filled_orders_count=filled_orders_by_ch.get(ch, 0),
            )

        overall = _summarize_group(
            records,
            horizons_seconds=horizons_seconds,
            filled_orders_count=filled_orders_total,
        )

        scenarios_out[f"${bank}"] = {
            "bankroll_dollars": bank,
            "scenario_name": primary_case.name,
            "orders_sent": int(row["orders"]),
            "overall": overall,
            "by_channel": by_channel,
        }

    return {
        "run_dir": str(folder.resolve()),
        "provenance_hashes": hashes,
        "scenario": asdict(primary_case),
        "horizons_seconds": [int(h) for h in horizons_seconds],
        "max_staleness_seconds": float(max_staleness_seconds),
        "future_trade_invariance_passed": invariance_ok,
        "calendar_days": list(study_res["calendar"]),
        "candidate_signals_by_channel": dict(sorted(study_res["signals"].items())),
        "scenarios": scenarios_out,
        "limitations": list(MARKOUT_LIMITATIONS),
    }


def _fmt_pc(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val:+.4f}"


def format_markout_report(result: dict[str, Any]) -> str:
    """Render a compact Markdown report of adverse-selection markouts vs settlement P&L."""
    lines: list[str] = [
        "# Offline Adverse-Selection & Post-Fill Markout Study",
        f"- Frozen dataset (read-only): `{result['run_dir']}`",
        (
            f"- Execution scenario: `{result['scenario']['name']}` "
            f"(latency={result['scenario']['latency']}s, ttl={result['scenario']['ttl']}s, "
            f"max_staleness={result['max_staleness_seconds']:.0f}s)"
        ),
        f"- Future-trade invariance check: `{'PASS' if result['future_trade_invariance_passed'] else 'FAIL'}`",
        f"- Note: Public trade prints are NOT midpoints (marks contain bid-ask bounce); missing marks are never invented.",
    ]

    for label, sc in result["scenarios"].items():
        ov = sc["overall"]
        lines.extend(
            [
                "",
                f"## Primary Scenario: {label} (`orders_sent={sc['orders_sent']}`, `filled_orders={ov['filled_orders']}`, `fill_events={ov['fill_events']}`, `contracts={ov['contracts']:.2f}`, `settlement_net=${ov['settlement_pnl_dollars']:+.2f}`)",
                "",
                "| Scope | Filled Orders (Fills) | Contracts | Settle P&L/ct ($) | 1m Markout/ct (Cov%) | 5m Markout/ct (Cov%) | 15m Markout/ct (Cov%) | 15m Adv Ct% | 15m Med Lag | 15m YES-Taker% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )

        rows_to_render = [("OVERALL", ov)] + [
            (ch, ch_data) for ch, ch_data in sorted(sc["by_channel"].items())
        ]
        for scope, g in rows_to_render:
            h1 = g["horizons"]["1m"]
            h5 = g["horizons"]["5m"]
            h15 = g["horizons"]["15m"]
            spnl_s = (
                f"{_fmt_pc(g['settlement_pnl_pc_weighted'])} (${g['settlement_pnl_dollars']:+.2f})"
                if g["settlement_pnl_pc_weighted"] is not None
                else "n/a ($+0.00)"
            )
            m1_s = f"{_fmt_pc(h1['contract_weighted_markout_pc'])} ({h1['fill_coverage_pct']:.0f}%)"
            m5_s = f"{_fmt_pc(h5['contract_weighted_markout_pc'])} ({h5['fill_coverage_pct']:.0f}%)"
            m15_s = f"{_fmt_pc(h15['contract_weighted_markout_pc'])} ({h15['fill_coverage_pct']:.0f}%)"
            adv15_s = (
                f"{h15['adverse_contract_share'] * 100.0:.1f}%"
                if h15["adverse_contract_share"] is not None
                else "n/a"
            )
            lag15_s = (
                f"{h15['median_staleness_seconds']:.0f}s"
                if h15["median_staleness_seconds"] is not None
                else "n/a"
            )
            yt15_s = (
                f"{h15['yes_taker_mark_share'] * 100.0:.1f}%"
                if h15["yes_taker_mark_share"] is not None
                else "n/a"
            )
            lines.append(
                f"| `{scope}` | {g['filled_orders']} ({g['fill_events']}) | {g['contracts']:.2f} | "
                f"{spnl_s} | {m1_s} | {m5_s} | {m15_s} | {adv15_s} | {lag15_s} | {yt15_s} |"
            )

    lines.append("\n## Limitations")
    for i, lim in enumerate(result["limitations"], start=1):
        lines.append(f"{i}. {lim}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline adverse-selection markout study on frozen expanded_dec16 fills."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_EXPANDED_DIR,
        help="Path to frozen expanded replay directory containing signals.json and tape.json.",
    )
    parser.add_argument(
        "--max-staleness-seconds",
        type=float,
        default=DEFAULT_MAX_STALENESS_SECONDS,
        help="Maximum allowed lag (seconds) past each horizon boundary before marking as missing.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured JSON output instead of Markdown.",
    )
    args = parser.parse_args(argv)
    result = run_markout_study(
        args.run_dir,
        max_staleness_seconds=args.max_staleness_seconds,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_markout_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
