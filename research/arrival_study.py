"""Causal order commitments, execution sensitivity, and an unchanged replay control.

Offline only. Outcomes have no effect on whether a public trade is a pre-entry
touch. The two unfinished dates use no settlement labels or assumed payouts.
"""
from decimal import Decimal as D
from pathlib import Path

from kalshi_weather import capacity_study as cap
from kalshi_weather.liquidity_study import build_study_policy, verify_ledger_budget_accounting
from kalshi_weather.pilot100.inputs import fingerprint
from kalshi_weather.pilot100.tape import windows, write_json
from kalshi_weather.prior_tape import load_prefixes, LOOKBACK
from kalshi_weather.volume_replay import stress_variants
from research import inventory_replay as inv, open_windows

MODES = (None, "transit", "feed_gap", "after_minute", "book")
LIMITED = "limited + stale filter"


def verified_history(pilot, small_tape, expanded, full_tape, prefix):
    """Reuse the wider archive only after matching every overlapping execution print."""
    limits = {tk: (lo-LOOKBACK, hi) for tk, (lo, hi) in windows(expanded).items()}
    history = {tk: prefix.get(tk, []) + rows for tk, rows in full_tape.items()}
    if set(limits) != set(history) or set(prefix) - set(history):
        raise ValueError("Unexpected market coverage")
    for tk, (lo, hi) in windows(pilot).items():
        if tk not in limits or limits[tk][0] > lo-LOOKBACK or limits[tk][1] < hi:
            raise ValueError("Narrow pilot coverage")
        if ([r for r in history[tk] if lo <= r[0] <= hi]
                != [r for r in small_tape[tk] if lo <= r[0] <= hi]):
            raise ValueError("Archived pilot and broader execution prints disagree")
    return history, limits


def independently_check(ledger, history, case, mode):
    """Verify direction, time, exclusion and print conservation from original records."""
    used = {}
    evidence = []
    for row in ledger:
        tk = row["ticker"]
        arrival = row["ready"] + case.latency
        start = {"transit": row["ready"], "feed_gap": row["ready"]-2,
                 "after_minute": row.get("book_received", min(row["ready"], row["snapshot"] + 60)),
                 "book": row.get("book_requested", row["snapshot"]), None: None}[mode]
        buy = row.get("side") == "bid"
        reached = {uid: (t, px, D(str(qty))) for t, direction, px, qty, uid in history[tk]
                   if ((buy and direction == "no" and px <= row["limit"])
                       or (not buy and direction == "yes" and px >= row["limit"]))}
        touched = [] if start is None else [uid for uid, (t, _, _) in reached.items() if start <= t <= arrival]
        if touched != row.get("arrival_touch_ids", []) or (touched and row["fills"]):
            raise AssertionError("Pre-entry audit disagrees")
        if touched:
            evidence.append(dict(ticker=tk, ready=row["ready"], ids=touched))
        for fill in row["fills"]:
            uid = fill["trade_id"]
            ts, px, volume = reached[uid]
            n = D(str(fill["qty"]))
            used[uid] = used.get(uid, D(0)) + n
            if (not arrival < ts < row["cancel_at"] or ts != fill["time"] or px != fill["print_price"]
                    or n <= 0 or used[uid] > volume or (case.through_only and px == row["limit"])):
                raise AssertionError("Ineligible public fill")
    return evidence


def fixed_order_attribution(ledger, history, case):
    """Remove susceptible fills without replacing them or changing other sizes."""
    out = []
    for row in ledger:
        if not row["filled"]:
            continue
        bid = row.get("side") == "bid"
        start = row.get("book_requested", row["snapshot"])
        arrival = row["ready"] + case.latency
        seen = [t for t, side, price, _, _ in history[row["ticker"]]
                if start <= t <= arrival and ((bid and side == "no" and price <= row["limit"])
                or (not bid and side == "yes" and price >= row["limit"]))]
        if not seen:
            continue
        out.append(dict(ticker=row["ticker"], ready=row["ready"], snapshot=row["snapshot"],
                        side=row.get("side", "ask"), limit=row["limit"], quantity=row["filled"],
                        last_touch=seen[-1], prints=len(seen), low=row["net"],
                        high=round(row["net"] + (row["filled"] if row.get("pending_stress") else 0), 6)))
    return out


def score(data, history, bounds, policy, case, mode, pilot):
    scores = []
    for upside in (False, True):
        qs = [dict(q, result="no" if q["result"] == "yes" else "yes")
              if upside and q.get("pending_stress") else q for q in data["quotes"]]
        result = cap.simulate_capacity(dict(data, quotes=qs), history, policy, case,
            calendar_days=data["target_calendar"], verify_profile=pilot, include_ledger=True,
            arrival_stress=mode, coverage=bounds)
        ledger = result.pop("ledger")
        verify_ledger_budget_accounting(result=result, ledger=ledger, policy=policy, case=case)
        evidence = independently_check(ledger, history, case, mode)
        if not upside and mode is None:
            flagged = fixed_order_attribution(ledger, history, case)
        scores.append(dict(net=result["net_dollars"], orders=result["orders"], fills=result["fills"],
            qty=result["filled_contracts"], day_mean=result["mean_daily_dollars"],
            pending=sum(r["filled"] for r in ledger if r.get("pending_stress")),
            decisions=fingerprint([{key:r[key] for key in ("ticker","ready","requested_contracts","fills")}
                                   for r in ledger])))
    a, b = scores
    if (a["decisions"] != b["decisions"] or abs(b["net"]-a["net"]-a["pending"]) > 1e-6):
        raise AssertionError("Unresolved labels changed an order or payout")
    result = dict(**a, high=b["net"], touched=len(evidence), touches=evidence)
    if mode is None:
        result["original_touched_fills"] = flagged
        result["fixed_orders_low"] = round(a["net"] - sum(r["low"] for r in flagged), 6)
        result["fixed_orders_high"] = round(b["net"] - sum(r["high"] for r in flagged), 6)
    return result


def history_runs(root):
    out, frozen, receipt, extra = inv.inputs(root)
    control = inv.read(root/"research/inventory-replay.json")
    if any(control[k] != v for k,v in out.items() if k != "rows"):
        raise ValueError("Historical evidence changed")
    prior = {(r["strategy"], r["bank"], r["case"]): r for r in control["rows"]}
    (_, _, pilot, small), (key, _, expanded, full) = inv.samples(root, frozen, receipt, extra)
    prefix = load_prefixes(root/key, root/"research/prefix-15m.json")
    history, bounds = verified_history(pilot, small, expanded, full, prefix)
    out["history_sha256"] = fingerprint(history)
    out["calendar"] = frozen["calendar"]
    variants = [("pilot", pilot)]
    variants.extend((k, v) for k, v in stress_variants(
        expanded, history, {tk:[r] for tk,r in bounds.items()}) if k in ("baseline", LIMITED))
    for name, data in variants:
        tape = {tk: history[tk] for tk in windows(data)}
        for bank in ((100,) if name == "pilot" else cap.DEFAULT_BANKROLLS):
            policy = cap.build_unchanged_pilot_policy(bank) if name == "pilot" else build_study_policy(bank)
            for case in cap.STUDY_EXECUTION_SCENARIOS[:3]:
                ref = prior[name, bank, case.name]
                for mode in MODES:
                    r = score(data, tape, bounds, policy, case, mode, name == "pilot")
                    if mode is None and (r["decisions"] != ref["low"]["decisions"]
                            or r["net"] != ref["low"]["net"] or r["high"] != ref["high"]["net"]):
                        raise AssertionError("Original strategy changed")
                    out["rows"].append(dict(strategy=name, bank=bank, scenario=case.name,
                                            mode=mode or "original", **r))
    return out


def recent_runs(folder, selections):
    saved = inv.read(folder/"report.json")
    rows = []
    for mode in MODES:
        result = open_windows.study(folder, selections, arrival_stress=mode)
        if mode is None and result != saved:
            raise AssertionError("Unsettled control changed")
        for r in result["runs"]:
            payout = sum((D(str(o["filled"])) for o in r["ledger"]), D(0))
            reserved = sum((D(o["reserved_at_expiry"]) for o in r["ledger"]), D(0))
            if abs(float(reserved)-r["risk"]) > 1e-6:
                raise AssertionError("Unsettled principal mismatch")
            rows.append(dict(strategy=r["strategy"], bank=r["bank"], scenario=r["case"],
                mode=mode or "original", signals=r["signals"], orders=r["orders"],
                fills=r["eligible_orders"], qty=float(payout), open_risk=float(reserved),
                best_case=float(payout-reserved), decisions=fingerprint(r["ledger"]),
                touched=sum(bool(o.get("arrival_touch_ids")) for o in r["ledger"])))
    return dict(selection=saved["selection"], asof=saved["asof"], tape=saved["trade_hash"],
                records=saved["records"], markets=saved["markets"], rows=rows)


def run(root):
    dest = root/"arrival-study"
    return dict(live_authorized=False, eligible_for_promotion=False, actual_fills=False,
                history=history_runs(root),
                dec16=recent_runs(root/"research/dec16-unsettled",root/"selections"),
                dec17=recent_runs(dest/"dec17",dest/"selections"))


if __name__ == "__main__":
    root = Path("data/pilot100")
    report = run(root)
    write_json(root/"arrival-study/results.json", report)
    for group in ("history", "dec16", "dec17"):
        for r in report[group]["rows"]:
            if r["scenario"] == "displayed_queue" and (
                    r["strategy"] == "pilot" or r["bank"] == 50000):
                print(group, r["strategy"], r["mode"], r["orders"], r["touched"], r["fills"],
                      r["qty"], r.get("net",r.get("open_risk")), r.get("high",r.get("best_case")))
