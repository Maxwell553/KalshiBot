"""Individually inspect disputed demo cancellations. No writes, IDs or credentials in the report."""
from collections import Counter
from datetime import datetime, timezone
import json
from uuid import UUID

from kalshi_weather.account_audit import compare, keyed, number
from kalshi_weather.account_review import ReviewClient, ReviewError, ReviewHTTPError, read_history
from kalshi_weather.config import BotSettings
from kalshi_weather.storage import WeatherStorage


def detail_path(oid):
    if type(oid) is not str or str(UUID(oid)) != oid:
        raise ReviewError("Unrecognized exchange order ID")
    return "/portfolio/orders/"+oid


def outcome(row, original, local):
    if not isinstance(row,dict) or row.get("order_id") != original["order_id"]:
        return "wrong_identity"
    if row.get("status") != "canceled" or any(number(row[k]) != 0 for k in
            ("fill_count_fp","remaining_count_fp","maker_fees_dollars","taker_fees_dollars")):
        return "different_status_or_cost"
    if (row["client_order_id"] != original["client_order_id"] or
            row["ticker"] != original["market_ticker" if local else "ticker"] or
            row["book_side"] != original["side" if local else "book_side"] or
            number(row["initial_count_fp"]) != number(original["count" if local else "initial_count_fp"]) or
            number(row["yes_price_dollars"]) != number(original["price" if local else "yes_price_dollars"]) or
            row.get("subaccount_number",0) != 0):
        return "different_terms"
    return "matching_empty_cancellation"


def inspect(settings):
    account, summary = read_history(settings, "demo")
    with WeatherStorage(settings.db_path, read_only=True) as st:
        report, _ = compare(st.conn, "demo", account)
        # Updates to orders present on both sides cannot enter the symmetric
        # difference below. Keep reporting them as independent blockers.
        if set(report["errors"]) - {"order_status","order_terms"}:
            raise ReviewError("Other inventory or accounting discrepancies")
        local = keyed(st.conn.execute("SELECT * FROM demo_orders WHERE trading_env='demo'"), "order_id")
        remote = keyed(account.orders,"order_id")
        drift = Counter(f'{local[k]["status"]} to {remote[k]["status"]}'
                        for k in local.keys() & remote.keys() if local[k]["status"] != remote[k]["status"])
        ids = sorted(local.keys() ^ remote.keys())
        if len(ids) != sum(report["warnings"].values()):
            raise ReviewError("Unexpected discrepancy set")
        paths = {oid:detail_path(oid) for oid in ids}
        checks = {name:Counter() for name in ("local_only","exchange_only")}
        with ReviewClient(settings, "demo") as client:
            client._paths = frozenset(paths.values())
            for oid,path in paths.items():
                is_local = oid in local
                try:
                    data = client._request_json("GET", path)
                    result = outcome(data["order"],(local if is_local else remote)[oid],is_local)
                except ReviewHTTPError as exc:
                    if exc.status != 404:
                        raise
                    result = "unresolved_404"
                checks["local_only" if is_local else "exchange_only"][result] += 1
    return dict(history=summary, individual_gets=len(ids), observations=checks,
                other_errors=report["errors"], local_to_exchange_status=drift,
                completed_utc=datetime.now(timezone.utc).isoformat(), live_authorized=False,
                changed_records=0, caveat="Missing orders remain unresolved. No receipt was inferred.")


if __name__ == "__main__":
    try:
        print(json.dumps(inspect(BotSettings()), indent=2))
    except Exception as exc:
        print(json.dumps(dict(error=str(exc) if isinstance(exc,ReviewError) else type(exc).__name__,live_authorized=False)))
        raise SystemExit(2)
