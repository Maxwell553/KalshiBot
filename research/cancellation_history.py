"""Demo-only cancellation evidence. Never substitute this file for exchange history."""
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path

from kalshi_weather.account_audit import compare, keyed, number, timestamp
from kalshi_weather.account_review import ReviewClient, ReviewError, read_history
from kalshi_weather.config import BotSettings
from kalshi_weather.storage import WeatherStorage


UTC = timezone.utc


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def order_terms(row, local):
    """Match common terms without retaining client IDs, user IDs or order IDs."""
    fields = (("market_ticker", "side", "price", "count") if local else
              ("ticker", "book_side", "yes_price_dollars", "initial_count_fp"))
    tk, side, price, size = (row[k] for k in fields)
    return digest([row["order_id"], row["client_order_id"], tk, side,
                   str(number(price).normalize()), str(number(size).normalize())])


def decision_agrees(d, row):
    return (d["dry_run"] == 0 and d["market_ticker"] == row["market_ticker"]
            and d["action"] == ("PLACE_MAKER" if row["post_only"] else "PLACE_TAKER")
            and d["is_maker"] == row["post_only"] and d["side"] == row["side"]
            and d["limit_price"] == row["price"] and d["contracts"] == row["count"]
            and timestamp(d["decision_ts"]) == timestamp(row["created_at"]))


def inventory_context(order, account):
    """Report compatibility with an exit, without inferring ownership or intent."""
    at, tk = timestamp(order["created_time"]), order["ticker"]
    if any(s["ticker"] == tk and timestamp(s["settled_time"]) <= at for s in account.settlements):
        return "already_settled"
    net = Decimal(0)
    for f in account.fills:
        if f["ticker"] != tk:
            continue
        ts = timestamp(f["created_time"])
        if ts == at:
            return "ambiguous_time"
        if ts < at:
            net += number(f["count_fp"]) * (1 if f["book_side"] == "bid" else -1)
    signed = number(order["initial_count_fp"]) * (1 if order["book_side"] == "bid" else -1)
    return "exact_offset" if signed == -net else "other"


def capture(st, account, client):
    if not st.conn.in_transaction or not st.conn.execute("PRAGMA query_only").fetchone()[0]:
        raise ReviewError("Need a read-only demo ledger snapshot")
    if account.venue != client.base_url:
        raise ReviewError("Different history venue")
    review, _ = compare(st.conn, "demo", account)
    if not review["matched"]:
        raise ReviewError("Unresolved inventory or financial discrepancies")
    local = keyed(st.conn.execute("SELECT * FROM demo_orders WHERE trading_env='demo'"), "order_id")
    remote = keyed(account.orders, "order_id")
    owners = {r.get("user_id") for r in remote.values()}
    if len(owners) != 1 or not all(isinstance(x, str) and x.strip() for x in owners):
        raise ReviewError("Cannot isolate one demo account")
    scope = digest([account.venue, owners.pop()])
    lost, extra = local.keys() - remote.keys(), remote.keys() - local.keys()
    if len(lost) + len(extra) != sum(review["warnings"].values()):
        raise ReviewError("Unclassified history gaps")
    decisions = defaultdict(list)
    for d in st.conn.execute("SELECT * FROM trade_decisions WHERE order_id IS NOT NULL"):
        if d["order_id"] in lost:
            decisions[d["order_id"]].append(d)
    exact = sum(len(decisions[k]) == 1 and decision_agrees(decisions[k][0], local[k]) for k in lost)
    days = Counter(timestamp(local[k]["created_at"]).astimezone(UTC).date() for k in lost)
    cutoff = timestamp(client._request_json("GET", "/historical/cutoff")["orders_updated_ts"])
    dated = None
    if days:
        start = datetime.combine(min(days), time.min, UTC)
        end = datetime.combine(max(days) + timedelta(days=1), time.min, UTC)
        # Include boundary seconds and apply the exact half-open UTC window locally.
        rows = client._paginate_cursor("/portfolio/orders", result_key="orders", base_params={
            "min_ts": int(start.timestamp()) - 1, "max_ts": int(end.timestamp()), "limit": 200})
        window = {k:r for k,r in keyed(rows, "order_id").items()
                  if start <= timestamp(r["created_time"]) < end}
        expected = {k:r for k,r in remote.items() if start <= timestamp(r["created_time"]) < end}
        if start >= cutoff and window != expected:
            raise ReviewError("Dated orders disagree with complete history")
        dated = dict(start=start.isoformat(), end_exclusive=end.isoformat(), orders=len(window),
                     statuses=dict(Counter(r["status"] for r in window.values())),
                     entirely_after_cutoff=start >= cutoff, recovered_ids=len(lost & window.keys()))
    # Keep a compact, content-addressed record of independently observed terminal
    # receipts. A later omission must remain visible even if the terms still agree.
    terminal = {}
    for oid, row in remote.items():
        if row["status"] != "canceled" or number(row["fill_count_fp"]):
            continue
        terminal[digest(oid)] = dict(terms=order_terms(row, False), receipt=digest(row),
                                     local_match=oid in local)
    missing = {digest(k): order_terms(local[k], True) for k in lost}
    return dict(scope=scope, reconciliation=review, orders_updated_cutoff=cutoff.isoformat(), dated_read=dated,
                local_only_by_day={d.isoformat():days[d] for d in sorted(days)},
                matching_decisions=exact, local_only_with_cancel_reason=sum(bool(local[k]["canceled_reason"]) for k in lost),
                exchange_only_prior_position=dict(Counter(inventory_context(remote[k], account) for k in extra)),
                exchange_receipts=terminal, local_only_terms=missing, live_authorized=False,
                exchange_writes=0, shared_ledger_writes=0)


def _gaps(snapshot):
    """Index only one-sided zero-fill records. Keep each direction distinct."""
    local = {("local", key): terms for key, terms in snapshot["local_only_terms"].items()}
    remote = {
        ("exchange", key): (row["terms"], row["receipt"])
        for key, row in snapshot["exchange_receipts"].items()
        if not row["local_match"]
    }
    return local | remote


def _gap_activity(current, history):
    """Compare IDs and terms across the same demo account, without clearing any checks."""
    gaps = _gaps(current)
    if not history:
        return {"status": "no_baseline", "current": len(gaps), "prior_snapshots": 0}
    history.sort(key=lambda item: item[0])
    last = history[-1][1]
    unchanged = set(gaps.items())
    for _, prior in history:
        unchanged.intersection_update(prior.items())
    return {
        "status": "unchanged" if all(gaps == prior for _, prior in history) else "changed",
        "prior_snapshots": len(history),
        "first_observed_utc": history[0][0].isoformat(),
        "current": len(gaps),
        "unchanged_across_all": len(unchanged),
        "new_since_previous": len(gaps.keys() - last.keys()),
        "absent_since_previous": len(last.keys() - gaps.keys()),
        "changed_since_previous": sum(gaps[k] != last[k] for k in gaps.keys() & last.keys()),
    }


def previous_summary(folder, current):
    previous = {}
    receipts = defaultdict(set)
    skipped = 0
    history = []
    for path in sorted(folder.glob("*.json")):
        past = json.loads(path.read_bytes())
        if path.stem != digest(past) or past["history"]["environment"] != "demo":
            raise ReviewError("Invalid historical demo snapshot")
        if (past.get("scope") != current["scope"] or
                timestamp(past["history"]["observed_at"]) >= timestamp(current["history"]["observed_at"])):
            skipped += 1
            continue
        history.append((timestamp(past["history"]["observed_at"]), _gaps(past)))
        for key, row in past["exchange_receipts"].items():
            previous.setdefault(key, set()).add(row["terms"])
            receipts[key].add(row["receipt"])
    lost = current["local_only_terms"]
    common = previous.keys() & current["exchange_receipts"].keys()
    return dict(gap_activity=_gap_activity(current, history),
                previously_observed=len(previous), excluded_snapshots=skipped,
                changed_receipts=sum(receipts[k] != {current["exchange_receipts"][k]["receipt"]} for k in common),
                changed_terms=sum(previous[k] != {current["exchange_receipts"][k]["terms"]} for k in common),
                now_absent=len(previous.keys() - current["exchange_receipts"].keys()),
                local_only_with_prior_terms=sum(previous.get(k) == {v} for k,v in lost.items()))


def run(settings, folder):
    account, history = read_history(settings, "demo")
    with ReviewClient(settings, "demo") as client, WeatherStorage(settings.db_path, read_only=True) as st:
        client._paths = frozenset({"/historical/cutoff", "/portfolio/orders"})
        report = capture(st, account, client)
    report["history"] = history
    folder.mkdir(exist_ok=True, parents=True)
    comparison = previous_summary(folder, report)
    path = folder / (digest(report) + ".json")
    with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as f:
        json.dump(report, f, sort_keys=True, indent=2)
    output = {k:v for k,v in report.items() if k not in ("exchange_receipts", "local_only_terms")}
    return dict(output, observed_empty_cancellations=len(report["exchange_receipts"]),
                comparison=comparison, snapshot=str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data/pilot100/cancel-history/evidence"))
    try:
        print(json.dumps(run(BotSettings(), parser.parse_args().folder), indent=2))
    except Exception as exc:
        print(json.dumps(dict(error=str(exc) if isinstance(exc, ReviewError) else type(exc).__name__,
                              live_authorized=False)))
        raise SystemExit(2)
