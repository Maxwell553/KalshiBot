"""Offline, read-only audit of historical pilot empty-cancellation evidence.

Separates provably corroborated exchange cancellation receipts (still missing
local intent/attribution) from local-only cancellations missing exchange
evidence, checks fees/costs, linked activity, settlement conservation, and
conflicting identifiers across tables, and demonstrates which cases must stay
blocked under cancel_recovery.py, account_review.py, and demo_cancellations.py.

Never makes network or exchange calls, never reads credentials or env files,
never repairs the ledger, never infers missing receipts, and never suppresses
reconciliation warnings.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal as D
from decimal import InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from typing import Any
from uuid import UUID

from kalshi_weather import demo_cancellations as cancel_journal
from kalshi_weather.account_audit import AccountEvidence, compare, number, timestamp
from kalshi_weather.account_review import ReviewError, reconcile_history
from kalshi_weather.cancel_recovery import digest as recovery_digest
from kalshi_weather.cancel_recovery import persist as recovery_persist
from kalshi_weather.cancel_recovery import plan as recovery_plan
from kalshi_weather.order_receipts import UncertainOrder, quantity
from kalshi_weather.storage import WeatherStorage, readonly_snapshot

UTC = timezone.utc

DEFAULT_DB_PATH = Path("data/kalshi_weather.sqlite")
DEFAULT_EVIDENCE_DIR = Path("data/pilot100/cancel-history/evidence")

CATEGORY_EXCHANGE_UNATTRIBUTED = "exchange_unattributed"
CATEGORY_AWAITING_EXCHANGE = "awaiting_exchange"

CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED = "provable_exchange_receipt_unattributed"
CLASS_MISSING_EXCHANGE_EVIDENCE = "missing_exchange_evidence"
CLASS_HARD_BLOCKED = "hard_blocked_discrepancy"

_RECOVERY_TRIGGERS = frozenset({
    "demo_cancel_recovery_no_INSERT",
    "demo_cancel_recovery_no_UPDATE",
    "demo_cancel_recovery_no_DELETE",
})
_RECEIPT_TRIGGERS = frozenset({
    "demo_cancel_no_replace",
    "demo_cancel_no_UPDATE",
    "demo_cancel_no_DELETE",
})
_EXCHANGE_ZERO_MONEY_REQUIRED = (
    "maker_fees_dollars",
    "taker_fees_dollars",
    "maker_fill_cost_dollars",
    "taker_fill_cost_dollars",
)
_EXCHANGE_ZERO_MONEY_OPTIONAL = (
    "maker_fees",
    "taker_fees",
    "maker_fill_cost",
    "taker_fill_cost",
)
_EXCHANGE_FLAG_KEYS = (
    "post_only",
    "reduce_only",
    "time_in_force",
    "expiration_time",
    "cancel_order_on_pause",
)


def _sha256_json(obj: Any) -> str:
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _redact_id(value: str | None) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return sha256(value.encode()).hexdigest()[:16]


def _canonical_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _is_canonical_uuid(value: Any) -> bool:
    if not _canonical_str(value):
        return False
    try:
        return str(UUID(value)) == value
    except (ValueError, AttributeError):
        return False


def _safe_decimal(value: Any, *, signed: bool = False) -> D | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return number(value, signed=signed)
    except (ValueError, TypeError, InvalidOperation):
        return None


def _safe_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return timestamp(value).astimezone(UTC)
    except (ValueError, TypeError):
        return None


def _table_exists(conn: sqlite3.Connection, name: str, kind: str = "table") -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type=? AND name=?",
            (kind, name),
        ).fetchone()
        is not None
    )


def _order_terms_hash(row: dict[str, Any], *, local: bool) -> str | None:
    """Match research/cancellation_history.order_terms without exposing raw IDs."""
    fields = (
        ("market_ticker", "side", "price", "count")
        if local
        else ("ticker", "book_side", "yes_price_dollars", "initial_count_fp")
    )
    try:
        oid = row["order_id"]
        cid = row["client_order_id"]
        tk, side, price, size = (row[k] for k in fields)
        return _sha256_json([
            oid,
            cid,
            tk,
            side,
            str(number(price).normalize()),
            str(number(size).normalize()),
        ])
    except (KeyError, TypeError, ValueError, InvalidOperation):
        return None


def require_readonly_snapshot(conn: sqlite3.Connection) -> None:
    """Fail closed unless the connection is an active read-only snapshot."""
    query_only = conn.execute("PRAGMA query_only").fetchone()
    if not conn.in_transaction or not query_only or query_only[0] != 1:
        raise ValueError("Offline audit requires an active read-only SQLite snapshot")


def verify_immutability_guards(conn: sqlite3.Connection) -> dict[str, Any]:
    """Verify append-only triggers and reconciled-view flag neutrality."""
    require_readonly_snapshot(conn)
    has_recovery = _table_exists(conn, "demo_cancel_recovery")
    has_receipts = _table_exists(conn, "demo_cancel_receipts")
    has_view = _table_exists(conn, "demo_reconciled_history", kind="view")

    recovery_triggers = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='demo_cancel_recovery'"
        )
    }
    receipt_triggers = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='demo_cancel_receipts'"
        )
    }

    view_non_null_unattributed_flags = 0
    view_counts: dict[str, int] = {}
    if has_view:
        for row in conn.execute(
            "SELECT source, count(*) AS n FROM demo_reconciled_history GROUP BY source"
        ):
            view_counts[str(row["source"])] = int(row["n"])
        view_non_null_unattributed_flags = int(
            conn.execute(
                """SELECT count(*) FROM demo_reconciled_history
                   WHERE source=? AND post_only IS NOT NULL""",
                (CATEGORY_EXCHANGE_UNATTRIBUTED,),
            ).fetchone()[0]
        )

    return {
        "has_recovery_table": has_recovery,
        "has_receipts_table": has_receipts,
        "has_reconciled_view": has_view,
        "recovery_triggers_present": sorted(recovery_triggers & _RECOVERY_TRIGGERS),
        "recovery_triggers_missing": sorted(_RECOVERY_TRIGGERS - recovery_triggers),
        "receipt_triggers_present": sorted(receipt_triggers & _RECEIPT_TRIGGERS),
        "receipt_triggers_missing": sorted(_RECEIPT_TRIGGERS - receipt_triggers),
        "view_counts_by_source": view_counts,
        "view_unattributed_non_null_post_only": view_non_null_unattributed_flags,
        "all_guards_intact": (
            has_recovery
            and not (_RECOVERY_TRIGGERS - recovery_triggers)
            and (not has_receipts or not (_RECEIPT_TRIGGERS - receipt_triggers))
            and view_non_null_unattributed_flags == 0
        ),
    }


def load_frozen_snapshots(evidence_dir: Path | None) -> dict[str, Any]:
    """Read and hash-verify frozen cancel-history evidence JSON snapshots."""
    if evidence_dir is None or not evidence_dir.exists():
        return {
            "directory_checked": False,
            "snapshot_count": 0,
            "valid_snapshots": 0,
            "invalid_snapshots": [],
            "observed_exchange_terms": {},
            "observed_exchange_receipts": {},
            "observed_exchange_local_match": {},
            "local_only_term_sets": {},
            "dated_reads_recovered_total": 0,
            "changed_receipt_hashes": [],
            "changed_term_hashes": [],
        }

    paths = sorted(evidence_dir.glob("*.json"))
    invalid_snapshots: list[str] = []
    valid_count = 0
    observed_terms: dict[str, set[str]] = defaultdict(set)
    observed_receipts: dict[str, set[str]] = defaultdict(set)
    observed_local_match: dict[str, set[bool]] = defaultdict(set)
    local_only_terms: dict[str, set[str]] = defaultdict(set)
    dated_recovered_total = 0

    for path in paths:
        try:
            payload = json.loads(path.read_bytes())
            if (
                not isinstance(payload, dict)
                or path.stem != _sha256_json(payload)
                or payload.get("history", {}).get("environment") != "demo"
                or payload.get("live_authorized") is not False
            ):
                invalid_snapshots.append(path.name)
                continue
        except (OSError, ValueError, TypeError):
            invalid_snapshots.append(path.name)
            continue

        valid_count += 1
        dated = payload.get("dated_read") or {}
        if isinstance(dated.get("recovered_ids"), int):
            dated_recovered_total += dated["recovered_ids"]

        for oid_hash, entry in (payload.get("exchange_receipts") or {}).items():
            if not isinstance(entry, dict):
                continue
            if isinstance(entry.get("terms"), str):
                observed_terms[oid_hash].add(entry["terms"])
            if isinstance(entry.get("receipt"), str):
                observed_receipts[oid_hash].add(entry["receipt"])
            if isinstance(entry.get("local_match"), bool):
                observed_local_match[oid_hash].add(entry["local_match"])

        for oid_hash, term_hash in (payload.get("local_only_terms") or {}).items():
            if isinstance(term_hash, str):
                local_only_terms[oid_hash].add(term_hash)

    changed_receipt_hashes = sorted(k for k, v in observed_receipts.items() if len(v) > 1)
    changed_term_hashes = sorted(k for k, v in observed_terms.items() if len(v) > 1)

    return {
        "directory_checked": True,
        "snapshot_count": len(paths),
        "valid_snapshots": valid_count,
        "invalid_snapshots": invalid_snapshots,
        "observed_exchange_terms": {k: sorted(v) for k, v in observed_terms.items()},
        "observed_exchange_receipts": {k: sorted(v) for k, v in observed_receipts.items()},
        "observed_exchange_local_match": {k: sorted(v) for k, v in observed_local_match.items()},
        "local_only_term_sets": {k: sorted(v) for k, v in local_only_terms.items()},
        "dated_reads_recovered_total": dated_recovered_total,
        "changed_receipt_hashes": changed_receipt_hashes,
        "changed_term_hashes": changed_term_hashes,
    }


def _fill_book_side(fill_row: dict[str, Any]) -> str | None:
    raw_json = fill_row.get("raw_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            raw = json.loads(raw_json)
            if isinstance(raw, dict) and raw.get("book_side") in ("bid", "ask"):
                return str(raw["book_side"])
        except ValueError:
            return None
    side = fill_row.get("side")
    action = fill_row.get("action")
    if side in ("yes", "no") and action in ("buy", "sell"):
        return "bid" if (side == "yes" and action == "buy") else "ask"
    return None


def verify_settlement_conservation(conn: sqlite3.Connection, env: str = "demo") -> dict[str, Any]:
    """Verify every local settlement reconciles exactly with local fill totals."""
    require_readonly_snapshot(conn)
    fills = [
        dict(r)
        for r in conn.execute("SELECT * FROM demo_fills WHERE trading_env=?", (env,))
    ] if _table_exists(conn, "demo_fills") else []
    settlements = [
        dict(r)
        for r in conn.execute("SELECT * FROM demo_settlements WHERE trading_env=?", (env,))
    ] if _table_exists(conn, "demo_settlements") else []

    counts: dict[tuple[str, str], D] = defaultdict(D)
    costs: dict[tuple[str, str], D] = defaultdict(D)
    paid: dict[str, D] = defaultdict(D)
    invalid_fills = 0
    total_fill_fees = D(0)

    for f in fills:
        tk = f.get("market_ticker")
        bs = _fill_book_side(f)
        qty = _safe_decimal(f.get("count"))
        yp = _safe_decimal(f.get("yes_price"))
        np = _safe_decimal(f.get("no_price"))
        fee = _safe_decimal(f.get("fee_dollars"))
        if (
            not _canonical_str(tk)
            or bs not in ("bid", "ask")
            or qty is None
            or qty <= 0
            or yp is None
            or np is None
            or yp + np != 1
            or fee is None
            or fee < 0
        ):
            invalid_fills += 1
            continue
        counts[tk, bs] += qty
        costs[tk, bs] += qty * (yp if bs == "bid" else np)
        paid[tk] += fee
        total_fill_fees += fee

    mismatched_tickers: list[str] = []
    total_settlement_fees = D(0)
    for s in settlements:
        tk = s.get("market_ticker")
        result = s.get("market_result")
        yes = _safe_decimal(s.get("yes_count"))
        no = _safe_decimal(s.get("no_count"))
        y_cost = _safe_decimal(s.get("yes_total_cost_dollars"))
        n_cost = _safe_decimal(s.get("no_total_cost_dollars"))
        fee = _safe_decimal(s.get("fee_cost_dollars"))
        rev = _safe_decimal(s.get("revenue_dollars"))
        if (
            not _canonical_str(tk)
            or result not in ("yes", "no")
            or any(v is None for v in (yes, no, y_cost, n_cost, fee, rev))
        ):
            mismatched_tickers.append(str(tk))
            continue
        assert yes is not None and no is not None and y_cost is not None
        assert n_cost is not None and fee is not None and rev is not None
        total_settlement_fees += fee
        expected_payout = max(D(0), yes - no if result == "yes" else no - yes)
        conserved = (
            (counts[tk, "bid"], counts[tk, "ask"], costs[tk, "bid"], costs[tk, "ask"], paid[tk])
            == (yes, no, y_cost, n_cost, fee)
            and rev == expected_payout
        )
        if not conserved:
            mismatched_tickers.append(tk)

    return {
        "total_settlements": len(settlements),
        "conserved_settlements": len(settlements) - len(mismatched_tickers),
        "mismatched_tickers": sorted(mismatched_tickers),
        "fill_count": len(fills),
        "invalid_fill_rows": invalid_fills,
        "total_fill_fees_dollars": str(total_fill_fees),
        "total_settlement_fees_dollars": str(total_settlement_fees),
        "all_conserved": invalid_fills == 0 and not mismatched_tickers,
    }


def _prior_position_context(
    ticker: str,
    book_side: str,
    initial_count: D,
    created_utc: datetime,
    fills_for_ticker: list[dict[str, Any]],
    settlement: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute descriptive prior-position compatibility without inferring intent."""
    if settlement is not None:
        settled_at = _safe_timestamp(settlement.get("settled_time"))
        if settled_at is not None and settled_at <= created_utc:
            return {"classification": "already_settled", "prior_net_contracts": None}

    prior_net = D(0)
    for f in fills_for_ticker:
        fts = _safe_timestamp(f.get("created_time"))
        if fts is None:
            return {"classification": "ambiguous_time", "prior_net_contracts": None}
        if fts == created_utc:
            return {"classification": "ambiguous_time", "prior_net_contracts": None}
        if fts < created_utc:
            bs = _fill_book_side(f)
            qty = _safe_decimal(f.get("count"))
            if bs not in ("bid", "ask") or qty is None:
                return {"classification": "invalid_fill_context", "prior_net_contracts": None}
            prior_net += qty if bs == "bid" else -qty

    signed = initial_count if book_side == "bid" else -initial_count
    kind = "exact_offset" if signed == -prior_net else "other"
    return {"classification": kind, "prior_net_contracts": str(prior_net)}


def _receipt_matches_evidence(ev: dict[str, Any], receipt_row: dict[str, Any]) -> list[str]:
    """Check that demo_cancel_receipts corroborates demo_cancel_recovery exactly."""
    issues: list[str] = []
    oid = receipt_row["order_id"]
    first_seen = receipt_row["first_seen"]
    body_raw = receipt_row["body"]
    expected_digest = cancel_journal._seal(oid, first_seen, body_raw)
    if receipt_row["digest"] != expected_digest:
        issues.append("invalid_receipt_journal_digest")
        return issues
    try:
        body = json.loads(body_raw)
    except ValueError:
        issues.append("malformed_receipt_journal_body")
        return issues

    created_ev = _safe_timestamp(ev.get("created_time"))
    updated_ev = _safe_timestamp(ev.get("last_update_time")) if "last_update_time" in ev else None
    px_ev = _safe_decimal(ev.get("yes_price_dollars"))
    cnt_ev = _safe_decimal(ev.get("initial_count_fp"))
    if (
        body.get("order_id") != ev.get("order_id")
        or body.get("client_order_id") != ev.get("client_order_id")
        or body.get("ticker") != ev.get("ticker")
        or body.get("side") != ev.get("book_side")
        or body.get("status") != "canceled"
        or body.get("filled") != 0
        or body.get("remaining") != 0
        or body.get("fees") != 0
        or px_ev is None
        or _safe_decimal(body.get("price")) != px_ev
        or cnt_ev is None
        or _safe_decimal(body.get("count")) != cnt_ev
        or created_ev is None
        or _safe_timestamp(body.get("created")) != created_ev
        or (updated_ev is not None and _safe_timestamp(body.get("updated")) != updated_ev)
    ):
        issues.append("receipt_journal_terms_mismatch")
    return issues


def _decision_matches_local(decision: dict[str, Any], local: dict[str, Any]) -> bool:
    expected_action = "PLACE_MAKER" if local.get("post_only") else "PLACE_TAKER"
    px_l = _safe_decimal(local.get("price"))
    px_d = _safe_decimal(decision.get("limit_price"))
    cnt_l = _safe_decimal(local.get("count"))
    cnt_d = _safe_decimal(decision.get("contracts"))
    ts_l = _safe_timestamp(local.get("created_at"))
    ts_d = _safe_timestamp(decision.get("decision_ts"))
    ts_match = (
        ts_l == ts_d
        if (ts_l is not None and ts_d is not None)
        else decision.get("decision_ts") == local.get("created_at")
    )
    return (
        decision.get("dry_run") == 0
        and decision.get("market_ticker") == local.get("market_ticker")
        and decision.get("side") == local.get("side")
        and decision.get("is_maker") == local.get("post_only")
        and decision.get("action") == expected_action
        and px_l is not None
        and px_d == px_l
        and cnt_l is not None
        and cnt_d == cnt_l
        and ts_match
    )


def audit_cancel_evidence(
    conn: sqlite3.Connection,
    *,
    evidence_dir: Path | None = None,
    env: str = "demo",
) -> dict[str, Any]:
    """Run the complete offline read-only cancellation evidence audit."""
    require_readonly_snapshot(conn)
    changes_before = conn.total_changes
    if env != "demo":
        raise ValueError("Offline historical cancellation audit is restricted to demo evidence")

    guards = verify_immutability_guards(conn)
    settlements_check = verify_settlement_conservation(conn, env=env)
    snapshots = load_frozen_snapshots(evidence_dir)

    if not guards["has_recovery_table"]:
        raise ValueError("Missing demo_cancel_recovery table in local SQLite snapshot")

    recovery_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM demo_cancel_recovery ORDER BY category, order_id"
        )
    ]
    receipt_rows = (
        {
            r["order_id"]: dict(r)
            for r in conn.execute("SELECT * FROM demo_cancel_receipts")
        }
        if guards["has_receipts_table"]
        else {}
    )
    local_orders = (
        {
            r["order_id"]: dict(r)
            for r in conn.execute("SELECT * FROM demo_orders WHERE trading_env=?", (env,))
        }
        if _table_exists(conn, "demo_orders")
        else {}
    )
    local_fills = (
        [
            dict(r)
            for r in conn.execute("SELECT * FROM demo_fills WHERE trading_env=?", (env,))
        ]
        if _table_exists(conn, "demo_fills")
        else []
    )
    local_settlements = (
        {
            r["market_ticker"]: dict(r)
            for r in conn.execute("SELECT * FROM demo_settlements WHERE trading_env=?", (env,))
        }
        if _table_exists(conn, "demo_settlements")
        else {}
    )
    intents = (
        [
            dict(r)
            for r in conn.execute("SELECT * FROM order_intents WHERE trading_env=?", (env,))
        ]
        if _table_exists(conn, "order_intents")
        else []
    )
    has_decisions = _table_exists(conn, "trade_decisions")

    # Index fills by order_id and market_ticker
    fills_by_order: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fills_by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in local_fills:
        if f.get("order_id"):
            fills_by_order[f["order_id"]].append(f)
        if f.get("market_ticker"):
            fills_by_ticker[f["market_ticker"]].append(f)

    # Index local orders by ticker
    orders_by_ticker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in local_orders.values():
        orders_by_ticker[o["market_ticker"]].append(o)

    # Index intents by order_id and client_order_id
    intents_by_oid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    intents_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in intents:
        if it.get("order_id"):
            intents_by_oid[it["order_id"]].append(it)
        if it.get("client_order_id"):
            intents_by_cid[it["client_order_id"]].append(it)

    # Cross-table client_order_id -> set(order_ids) conflict map
    cid_to_oids: dict[str, set[str]] = defaultdict(set)
    for oid, o in local_orders.items():
        if _canonical_str(o.get("client_order_id")):
            cid_to_oids[o["client_order_id"]].add(oid)
    for oid, rc in receipt_rows.items():
        try:
            body = json.loads(rc["body"])
        except ValueError:
            continue
        if _canonical_str(body.get("client_order_id")):
            cid_to_oids[body["client_order_id"]].add(oid)
    for it in intents:
        if _canonical_str(it.get("client_order_id")) and _canonical_str(it.get("order_id")):
            cid_to_oids[it["client_order_id"]].add(it["order_id"])

    parsed_evidence: dict[str, dict[str, Any] | None] = {}
    account_hashes: set[str] = set()
    for r in recovery_rows:
        oid = r["order_id"]
        account_hashes.add(r["account_hash"])
        try:
            ev = json.loads(r["evidence"])
        except ValueError:
            parsed_evidence[oid] = None
            continue
        parsed_evidence[oid] = ev if isinstance(ev, dict) else None
        if isinstance(ev, dict):
            cid = (
                ev.get("client_order_id")
                if r["category"] == CATEGORY_EXCHANGE_UNATTRIBUTED
                else (ev.get("local") or {}).get("client_order_id")
            )
            if _canonical_str(cid):
                cid_to_oids[cid].add(oid)

    conflicting_cids = {cid for cid, oids in cid_to_oids.items() if len(oids) > 1}
    ambiguous_account_hashes = len(account_hashes) > 1

    # Verify all demo_cancel_receipts digests globally
    invalid_receipt_digests = 0
    for oid, rc in receipt_rows.items():
        if rc["digest"] != cancel_journal._seal(oid, rc["first_seen"], rc["body"]):
            invalid_receipt_digests += 1

    # Check untracked exchange-only receipts (in demo_cancel_receipts, absent from demo_orders & demo_cancel_recovery)
    recovery_ids = {r["order_id"] for r in recovery_rows}
    untracked_exchange_receipts = sorted(
        _redact_id(oid)
        for oid in receipt_rows.keys() - local_orders.keys() - recovery_ids
    )

    mismatched_settlement_set = set(settlements_check["mismatched_tickers"])

    # Per-case audit
    cases: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    blocker_counts: Counter[str] = Counter()

    local_days: Counter[str] = Counter()
    local_reasons: Counter[str] = Counter()
    local_makers = 0
    local_takers = 0
    local_contracts_total = D(0)
    local_notional_total = D(0)
    local_tickers: set[str] = set()
    local_on_filled_ticker = 0
    local_on_settled_ticker = 0
    local_on_other_order_ticker = 0
    local_snapshot_matches = 0

    ex_details: list[dict[str, Any]] = []
    ex_contracts_total = D(0)
    ex_notional_total = D(0)
    ex_offset_counts: Counter[str] = Counter()
    ex_receipt_corroborated = 0
    ex_snapshot_corroborated = 0

    for r in recovery_rows:
        oid = r["order_id"]
        category = r["category"]
        category_counts[category] += 1
        ev = parsed_evidence[oid]
        blockers: list[str] = []
        missing_evidence: list[str] = []
        provable_recovery: list[str] = []
        id_conflicts: list[str] = []
        fees_zero = True
        ticker: str | None = None
        cid: str | None = None

        # 1. Sealed digest and account consistency
        expected_digest = recovery_digest([
            oid,
            r["account_hash"],
            category,
            r["evidence"],
            r["observed_utc"],
        ])
        if r["digest"] != expected_digest:
            blockers.append("invalid_recovery_digest")
        if ambiguous_account_hashes:
            blockers.append("ambiguous_account_hash")
        if not _canonical_str(oid):
            blockers.append("invalid_order_id")
            id_conflicts.append("invalid_order_id")
        observed_dt = _safe_timestamp(r["observed_utc"])
        if observed_dt is None:
            blockers.append("invalid_observed_timestamp")
        if ev is None:
            blockers.append("malformed_recovery_evidence")

        # Direct linked fills & intents
        linked_fills = len(fills_by_order.get(oid, []))
        if linked_fills > 0:
            blockers.append("linked_fill_exists")

        oid_hash_full = _sha256_json(oid)
        ticker_context: dict[str, Any] = {}

        if category == CATEGORY_EXCHANGE_UNATTRIBUTED and ev is not None:
            cid = ev.get("client_order_id")
            ticker = ev.get("ticker")
            if "user_id" in ev:
                blockers.append("raw_user_id_leaked")
            if not _canonical_str(cid):
                blockers.append("missing_client_order_id")
                id_conflicts.append("missing_client_order_id")
            elif cid in conflicting_cids:
                blockers.append("conflicting_client_order_id")
                id_conflicts.append("conflicting_client_order_id")
            if oid in local_orders:
                blockers.append("conflicting_order_id_in_local_orders")
                id_conflicts.append("conflicting_order_id_in_local_orders")

            matched_intent_keys = {
                it["client_order_id"]
                for it in (
                    intents_by_oid.get(oid, [])
                    + (intents_by_cid.get(cid, []) if isinstance(cid, str) else [])
                )
            }
            linked_intents = len(matched_intent_keys)
            if linked_intents > 0:
                blockers.append("linked_order_intent")
                id_conflicts.append("linked_order_intent")

            if has_decisions:
                dec_cnt = int(
                    conn.execute(
                        "SELECT count(*) FROM trade_decisions WHERE order_id=?", (oid,)
                    ).fetchone()[0]
                )
                if dec_cnt > 0:
                    blockers.append("unexpected_local_decision")

            # Fees and fill costs check
            for key in _EXCHANGE_ZERO_MONEY_REQUIRED:
                val = _safe_decimal(ev.get(key))
                if val is None or val != 0:
                    fees_zero = False
            for key in _EXCHANGE_ZERO_MONEY_OPTIONAL:
                if key in ev:
                    val = _safe_decimal(ev.get(key))
                    if val is None or val != 0:
                        fees_zero = False
            if not fees_zero:
                blockers.append("nonzero_fee_or_cost")

            # Quantities, prices, subaccount, side consistency, chronology
            try:
                init_q = quantity(ev, "initial_count")
                fill_q = quantity(ev, "fill_count")
                rem_q = quantity(ev, "remaining_count")
            except (UncertainOrder, KeyError, TypeError, ValueError):
                init_q = fill_q = rem_q = None
            px = _safe_decimal(ev.get("yes_price_dollars"))
            no_px = _safe_decimal(ev.get("no_price_dollars")) if "no_price_dollars" in ev else None
            side_ok = ev.get("book_side") in ("bid", "ask")
            if side_ok and "side" in ev and "action" in ev:
                side_ok = (
                    ev["side"] in ("yes", "no")
                    and ev["action"] in ("buy", "sell")
                    and (ev["book_side"] == "bid") == ((ev["side"] == "yes") == (ev["action"] == "buy"))
                )
            sub_ok = (
                type(ev.get("subaccount_number")) is int
                and ev.get("subaccount_number") == 0
                and type(ev.get("exchange_index", 0)) is int
                and ev.get("exchange_index", 0) == 0
            )
            created_dt = _safe_timestamp(ev.get("created_time"))
            updated_dt = _safe_timestamp(ev.get("last_update_time"))
            chrono_ok = (
                created_dt is not None
                and updated_dt is not None
                and observed_dt is not None
                and created_dt <= updated_dt <= observed_dt
            )
            if (
                ev.get("status") != "canceled"
                or init_q is None
                or init_q <= 0
                or fill_q != 0
                or rem_q != 0
                or px is None
                or not (0 < px < 1)
                or ("no_price_dollars" in ev and (no_px is None or px + no_px != 1))
                or not side_ok
                or not sub_ok
                or not chrono_ok
            ):
                blockers.append("nonempty_or_invalid_terms")

            # Corroborate against demo_cancel_receipts journal
            rc_row = receipt_rows.get(oid)
            receipt_ok = False
            if guards["has_receipts_table"]:
                if rc_row is None:
                    blockers.append("missing_receipt_journal_entry")
                else:
                    rc_issues = _receipt_matches_evidence(ev, rc_row)
                    if rc_issues:
                        blockers.extend(rc_issues)
                    else:
                        receipt_ok = True
                        ex_receipt_corroborated += 1

            # Corroborate against frozen cancel-history snapshots
            snap_ok = False
            if snapshots["directory_checked"]:
                term_hash = _order_terms_hash(ev, local=False)
                seen_terms = snapshots["observed_exchange_terms"].get(oid_hash_full, [])
                seen_rcpts = snapshots["observed_exchange_receipts"].get(oid_hash_full, [])
                seen_match = snapshots["observed_exchange_local_match"].get(oid_hash_full, [])
                if snapshots["invalid_snapshots"]:
                    blockers.append("invalid_frozen_snapshot")
                if not seen_terms or seen_terms != [term_hash] or len(seen_rcpts) != 1 or seen_match != [False]:
                    blockers.append("frozen_snapshot_mismatch")
                else:
                    snap_ok = True
                    ex_snapshot_corroborated += 1

            # Linked ticker activity & conservation
            if ticker in mismatched_settlement_set:
                blockers.append("settlement_conservation_mismatch")

            present_flags = {k: ev[k] for k in _EXCHANGE_FLAG_KEYS if ev.get(k) is not None}
            missing_flags = [k for k in _EXCHANGE_FLAG_KEYS if ev.get(k) is None]
            offset_info = (
                _prior_position_context(
                    ticker,
                    ev["book_side"],
                    init_q,
                    created_dt,
                    fills_by_ticker.get(ticker, []),
                    local_settlements.get(ticker),
                )
                if (ticker and init_q is not None and created_dt is not None and ev.get("book_side") in ("bid", "ask"))
                else {"classification": "unknown", "prior_net_contracts": None}
            )
            ex_offset_counts[offset_info["classification"]] += 1
            elapsed = (
                round((updated_dt - created_dt).total_seconds(), 6)
                if (created_dt is not None and updated_dt is not None)
                else None
            )
            if init_q is not None and px is not None and ev.get("book_side") in ("bid", "ask"):
                ex_contracts_total += init_q
                ex_notional_total += init_q * (px if ev["book_side"] == "bid" else D(1) - px)

            ticker_context = {
                "ticker": ticker,
                "created_day_utc": created_dt.date().isoformat() if created_dt else None,
                "elapsed_seconds": elapsed,
                "prior_position": offset_info,
                "ticker_has_fills": bool(fills_by_ticker.get(ticker)),
                "ticker_is_settled": ticker in local_settlements,
                "local_orders_on_ticker": len(orders_by_ticker.get(ticker, [])),
                "client_id_prefix": cid.split("-")[0] if isinstance(cid, str) and "-" in cid else None,
                "present_exchange_flags": present_flags,
                "missing_exchange_flags": missing_flags,
                "corroborated_by_receipt_journal": receipt_ok,
                "corroborated_by_frozen_snapshots": snap_ok,
            }
            ex_details.append({"order_hash": _redact_id(oid), **ticker_context})

            missing_evidence.extend([
                "missing_local_demo_order_row",
                "missing_local_order_intent",
                "missing_local_trade_decision",
            ])
            if missing_flags:
                missing_evidence.append("missing_exchange_order_flags")

            if not blockers:
                provable_recovery.append("immutable_exchange_zero_fill_zero_fee_cancel_receipt")
                if receipt_ok:
                    provable_recovery.append("corroborated_by_demo_cancel_receipts")
                if snap_ok:
                    provable_recovery.append("corroborated_across_frozen_snapshots")
                classification = CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED
            else:
                classification = CLASS_HARD_BLOCKED

        elif category == CATEGORY_AWAITING_EXCHANGE and ev is not None:
            loc = ev.get("local")
            dec_snap = ev.get("decision")
            if not isinstance(loc, dict) or not isinstance(dec_snap, dict):
                blockers.append("malformed_local_recovery_payload")
                linked_intents = 0
                classification = CLASS_HARD_BLOCKED
            else:
                cid = loc.get("client_order_id")
                ticker = loc.get("market_ticker")
                if not _canonical_str(cid):
                    blockers.append("missing_client_order_id")
                    id_conflicts.append("missing_client_order_id")
                elif cid in conflicting_cids:
                    blockers.append("conflicting_client_order_id")
                    id_conflicts.append("conflicting_client_order_id")

                live_local = local_orders.get(oid)
                if live_local is None:
                    blockers.append("missing_live_local_order")
                    id_conflicts.append("missing_live_local_order")
                elif live_local != loc:
                    blockers.append("local_snapshot_drift")

                if oid in receipt_rows:
                    blockers.append("conflicting_receipt_journal_presence")
                    id_conflicts.append("conflicting_receipt_journal_presence")

                matched_intent_keys = {
                    it["client_order_id"]
                    for it in (
                        intents_by_oid.get(oid, [])
                        + (intents_by_cid.get(cid, []) if isinstance(cid, str) else [])
                    )
                }
                linked_intents = len(matched_intent_keys)
                if linked_intents > 0:
                    blockers.append("linked_order_intent")
                    id_conflicts.append("linked_order_intent")

                # Fees and avg_fill_price check
                fee = _safe_decimal(loc.get("fee_dollars", 0))
                if fee is None or fee != 0 or loc.get("avg_fill_price") is not None:
                    fees_zero = False
                    blockers.append("nonzero_fee_or_cost")

                # Quantities, price, side, post_only, chronology
                cnt = _safe_decimal(loc.get("count"))
                fill_cnt = _safe_decimal(loc.get("fill_count"))
                rem_cnt = _safe_decimal(loc.get("remaining_count"))
                px = _safe_decimal(loc.get("price"))
                created_dt = _safe_timestamp(loc.get("created_at"))
                updated_dt = _safe_timestamp(loc.get("updated_at")) if loc.get("updated_at") else None
                chrono_ok = True
                if created_dt is not None and updated_dt is not None and updated_dt < created_dt:
                    chrono_ok = False
                if created_dt is not None and observed_dt is not None and created_dt > observed_dt:
                    chrono_ok = False
                if (
                    loc.get("status") != "canceled"
                    or loc.get("side") not in ("bid", "ask")
                    or loc.get("post_only") not in (0, 1)
                    or cnt is None
                    or cnt <= 0
                    or fill_cnt != 0
                    or rem_cnt != 0
                    or px is None
                    or not (0 < px < 1)
                    or not chrono_ok
                ):
                    blockers.append("nonempty_or_invalid_terms")

                # Trade decision 1:1 proof
                if not has_decisions:
                    blockers.append("missing_or_conflicting_decision")
                else:
                    live_decs = [
                        dict(d)
                        for d in conn.execute(
                            """SELECT market_ticker,side,limit_price,contracts,is_maker,
                                      action,decision_ts,dry_run
                                 FROM trade_decisions WHERE order_id=?""",
                            (oid,),
                        )
                    ]
                    if (
                        len(live_decs) != 1
                        or live_decs[0] != dec_snap
                        or not _decision_matches_local(live_decs[0], loc)
                    ):
                        blockers.append("missing_or_conflicting_decision")

                # Check frozen snapshots: must NOT have appeared then vanished, and terms should match
                if snapshots["directory_checked"]:
                    if snapshots["invalid_snapshots"]:
                        blockers.append("invalid_frozen_snapshot")
                    if oid_hash_full in snapshots["observed_exchange_receipts"]:
                        blockers.append("vanished_exchange_receipt")
                    term_hash = _order_terms_hash(loc, local=True)
                    seen_loc = snapshots["local_only_term_sets"].get(oid_hash_full, [])
                    if seen_loc == [term_hash]:
                        local_snapshot_matches += 1
                    elif seen_loc:
                        blockers.append("frozen_snapshot_term_mismatch")

                if ticker in mismatched_settlement_set:
                    blockers.append("settlement_conservation_mismatch")

                # Descriptive stats for local-only group
                if ticker:
                    local_tickers.add(ticker)
                    if fills_by_ticker.get(ticker):
                        local_on_filled_ticker += 1
                    if ticker in local_settlements:
                        local_on_settled_ticker += 1
                    if any(o["order_id"] != oid for o in orders_by_ticker.get(ticker, [])):
                        local_on_other_order_ticker += 1
                if created_dt is not None:
                    local_days[created_dt.date().isoformat()] += 1
                reason_label = "recorded" if loc.get("canceled_reason") else "none"
                local_reasons[reason_label] += 1
                if loc.get("post_only") == 1:
                    local_makers += 1
                elif loc.get("post_only") == 0:
                    local_takers += 1
                if cnt is not None and px is not None and loc.get("side") in ("bid", "ask"):
                    local_contracts_total += cnt
                    local_notional_total += cnt * (px if loc["side"] == "bid" else D(1) - px)

                ticker_context = {
                    "ticker": ticker,
                    "created_day_utc": created_dt.date().isoformat() if created_dt else None,
                    "post_only": loc.get("post_only"),
                    "has_canceled_reason": bool(loc.get("canceled_reason")),
                    "ticker_has_fills": bool(fills_by_ticker.get(ticker)),
                    "ticker_is_settled": ticker in local_settlements,
                    "other_local_orders_on_ticker": sum(
                        1 for o in orders_by_ticker.get(ticker, []) if o["order_id"] != oid
                    ),
                }

                missing_evidence.append("missing_exchange_terminal_order_receipt")
                if not loc.get("canceled_reason"):
                    missing_evidence.append("missing_local_canceled_reason")

                if not blockers:
                    provable_recovery.append("local_order_and_decision_match_only_no_exchange_receipt")
                    classification = CLASS_MISSING_EXCHANGE_EVIDENCE
                else:
                    classification = CLASS_HARD_BLOCKED
        else:
            linked_intents = len(intents_by_oid.get(oid, []))
            blockers.append("unknown_recovery_category")
            classification = CLASS_HARD_BLOCKED

        # Global settlement conservation failure also blocks any case on mismatched books
        if not settlements_check["all_conserved"] and "settlement_conservation_mismatch" not in blockers:
            blockers.append("account_settlement_conservation_mismatch")
            classification = CLASS_HARD_BLOCKED

        unique_blockers = sorted(set(blockers))
        for b in unique_blockers:
            blocker_counts[b] += 1
        class_counts[classification] += 1

        cases.append({
            "order_hash": _redact_id(oid),
            "client_hash": _redact_id(cid),
            "uuid_valid": _is_canonical_uuid(oid),
            "category": category,
            "classification": classification,
            "must_stay_blocked": True,
            "provable_recovery": provable_recovery,
            "missing_evidence": missing_evidence,
            "blockers": unique_blockers,
            "fees_zero": fees_zero,
            "linked_fills": linked_fills,
            "linked_intents": linked_intents,
            "identifier_conflicts": sorted(set(id_conflicts)),
            "ticker_context": ticker_context,
        })

    # Dec 13-14 UTC window diagnostic (all local demo orders created in that historical window)
    dec13_14_breakdown: Counter[str] = Counter()
    for oid, o in local_orders.items():
        created = str(o.get("created_at") or "")
        if "2026-12-13" <= created[:10] <= "2026-12-14":
            bucket = (
                f"{o['status']}_filled"
                if (_safe_decimal(o.get("fill_count")) or D(0)) > 0
                else f"{o['status']}_empty"
            )
            dec13_14_breakdown[bucket] += 1

    remaining_blockers: list[str] = []
    if class_counts[CLASS_MISSING_EXCHANGE_EVIDENCE] > 0:
        remaining_blockers.append(
            f"{class_counts[CLASS_MISSING_EXCHANGE_EVIDENCE]} local-only zero-fill cancellations "
            "lack exchange terminal receipts (404/omission is never confirmation of cancellation)"
        )
    if class_counts[CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED] > 0:
        remaining_blockers.append(
            f"{class_counts[CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED]} exchange-only zero-fill "
            "cancellations have corroborated exchange receipts but lack local demo_orders, "
            "order_intents, trade_decisions, and submission flags (post_only/reduce_only)"
        )
    if class_counts[CLASS_HARD_BLOCKED] > 0:
        remaining_blockers.append(
            f"{class_counts[CLASS_HARD_BLOCKED]} disputed cancellation records failed hard "
            f"integrity/fee/activity/identifier checks: {dict(sorted(blocker_counts.items()))}"
        )
    if untracked_exchange_receipts:
        remaining_blockers.append(
            f"{len(untracked_exchange_receipts)} exchange-only receipts in demo_cancel_receipts "
            "are absent from demo_cancel_recovery"
        )
    if not guards["all_guards_intact"]:
        remaining_blockers.append("Immutability triggers or view flag-neutrality guard incomplete")
    if invalid_receipt_digests > 0:
        remaining_blockers.append(f"{invalid_receipt_digests} invalid demo_cancel_receipts digests")

    require_readonly_snapshot(conn)
    if conn.total_changes != changes_before:
        raise ValueError("Read-only audit performed unexpected database writes")

    return {
        "environment": env,
        "offline_only": True,
        "live_authorized": False,
        "ledger_repaired": False,
        "receipts_inferred": False,
        "warnings_suppressed": False,
        "exchange_writes": 0,
        "shared_ledger_writes": 0,
        "summary": {
            "total_cases": len(cases),
            "by_category": {
                CATEGORY_AWAITING_EXCHANGE: category_counts[CATEGORY_AWAITING_EXCHANGE],
                CATEGORY_EXCHANGE_UNATTRIBUTED: category_counts[CATEGORY_EXCHANGE_UNATTRIBUTED],
            },
            "by_classification": {
                CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED: class_counts[CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED],
                CLASS_MISSING_EXCHANGE_EVIDENCE: class_counts[CLASS_MISSING_EXCHANGE_EVIDENCE],
                CLASS_HARD_BLOCKED: class_counts[CLASS_HARD_BLOCKED],
            },
            "provable_full_reconciliations": 0,
            "total_must_stay_blocked": sum(1 for c in cases if c["must_stay_blocked"]),
            "all_fees_zero": all(c["fees_zero"] for c in cases),
            "total_linked_fills": sum(c["linked_fills"] for c in cases),
            "total_linked_intents": sum(c["linked_intents"] for c in cases),
            "conflicting_client_order_ids": len(conflicting_cids),
            "ambiguous_account_hashes": ambiguous_account_hashes,
            "untracked_exchange_receipts": len(untracked_exchange_receipts),
            "invalid_receipt_journal_digests": invalid_receipt_digests,
            "hard_blocker_counts": dict(sorted(blocker_counts.items())),
        },
        "local_only_summary": {
            "count": category_counts[CATEGORY_AWAITING_EXCHANGE],
            "by_created_day_utc": dict(sorted(local_days.items())),
            "maker_orders": local_makers,
            "taker_orders": local_takers,
            "canceled_reason": dict(sorted(local_reasons.items())),
            "distinct_tickers": len(local_tickers),
            "on_ticker_with_fills": local_on_filled_ticker,
            "on_ticker_with_settlement": local_on_settled_ticker,
            "on_ticker_with_other_local_orders": local_on_other_order_ticker,
            "total_contracts": str(local_contracts_total),
            "total_max_loss_notional_dollars": str(local_notional_total),
            "matched_in_frozen_snapshots": local_snapshot_matches,
            "dec13_14_local_orders_breakdown": dict(sorted(dec13_14_breakdown.items())),
        },
        "exchange_only_summary": {
            "count": category_counts[CATEGORY_EXCHANGE_UNATTRIBUTED],
            "corroborated_by_receipt_journal": ex_receipt_corroborated,
            "corroborated_by_frozen_snapshots": ex_snapshot_corroborated,
            "prior_position_context": dict(sorted(ex_offset_counts.items())),
            "total_contracts": str(ex_contracts_total),
            "total_max_loss_notional_dollars": str(ex_notional_total),
            "orders": ex_details,
        },
        "settlement_conservation": settlements_check,
        "immutability_guards": guards,
        "frozen_snapshots": {
            "directory_checked": snapshots["directory_checked"],
            "snapshot_count": snapshots["snapshot_count"],
            "valid_snapshots": snapshots["valid_snapshots"],
            "invalid_snapshots": snapshots["invalid_snapshots"],
            "dated_reads_recovered_total": snapshots["dated_reads_recovered_total"],
            "changed_receipt_hashes": len(snapshots["changed_receipt_hashes"]),
            "changed_term_hashes": len(snapshots["changed_term_hashes"]),
        },
        "remaining_blockers": remaining_blockers,
        "cases": cases,
    }


def _demo_order_row(
    oid: str,
    cid: str,
    *,
    ticker: str = "KXHIGHNY-26DEC14-B50.5",
    side: str = "ask",
    price: float = 0.25,
    count: float = 4.0,
    fill_count: float = 0.0,
    remaining_count: float = 0.0,
    status: str = "canceled",
    post_only: int = 1,
    created_at: str = "2026-12-13T21:00:00Z",
    updated_at: str = "2026-12-13T21:45:00Z",
    fee_dollars: float = 0.0,
    avg_fill_price: float | None = None,
) -> dict[str, Any]:
    return {
        "order_id": oid,
        "client_order_id": cid,
        "market_ticker": ticker,
        "series_ticker": ticker.split("-")[0],
        "side": side,
        "price": price,
        "count": count,
        "fill_count": fill_count,
        "remaining_count": remaining_count,
        "status": status,
        "post_only": post_only,
        "created_at": created_at,
        "updated_at": updated_at,
        "canceled_reason": None,
        "trading_env": "demo",
        "avg_fill_price": avg_fill_price,
        "fee_dollars": fee_dollars,
    }


def _exchange_cancel_row(
    oid: str,
    cid: str,
    *,
    ticker: str = "KXHIGHNY-26DEC16-B57.5",
    book_side: str = "ask",
    yes_price: str = "0.8700",
    no_price: str = "0.1300",
    initial_count: str = "7.00",
    created_time: str = "2026-12-16T17:22:54.978574Z",
    last_update_time: str = "2026-12-16T17:22:54.978574Z",
    **overrides: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "user_id": "synthetic-demo-account",
        "order_id": oid,
        "client_order_id": cid,
        "ticker": ticker,
        "book_side": book_side,
        "side": "yes",
        "action": "buy" if book_side == "bid" else "sell",
        "status": "canceled",
        "subaccount_number": 0,
        "exchange_index": 0,
        "yes_price_dollars": yes_price,
        "no_price_dollars": no_price,
        "initial_count_fp": initial_count,
        "fill_count_fp": "0.00",
        "remaining_count_fp": "0.00",
        "maker_fees_dollars": "0.000000",
        "taker_fees_dollars": "0.000000",
        "maker_fill_cost_dollars": "0.000000",
        "taker_fill_cost_dollars": "0.000000",
        "created_time": created_time,
        "last_update_time": last_update_time,
    }
    row.update(overrides)
    return row


def _insert_local_order(st: WeatherStorage, row: dict[str, Any], *, with_decision: bool = True) -> None:
    st.conn.execute(
        """INSERT INTO demo_orders(
            order_id, client_order_id, market_ticker, series_ticker, side, price, count,
            fill_count, remaining_count, status, post_only, created_at, updated_at,
            canceled_reason, trading_env, avg_fill_price, fee_dollars
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            row["order_id"],
            row["client_order_id"],
            row["market_ticker"],
            row["series_ticker"],
            row["side"],
            row["price"],
            row["count"],
            row["fill_count"],
            row["remaining_count"],
            row["status"],
            row["post_only"],
            row["created_at"],
            row["updated_at"],
            row["canceled_reason"],
            row["trading_env"],
            row["avg_fill_price"],
            row["fee_dollars"],
        ),
    )
    if with_decision:
        action = "PLACE_MAKER" if row["post_only"] else "PLACE_TAKER"
        st.conn.execute(
            """INSERT INTO trade_decisions(
                decision_ts, market_ticker, series_ticker, action, side, is_maker,
                limit_price, contracts, reason, order_id, dry_run
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                row["created_at"],
                row["market_ticker"],
                row["series_ticker"],
                action,
                row["side"],
                row["post_only"],
                row["price"],
                int(row["count"]),
                "synthetic fixture",
                row["order_id"],
                0,
            ),
        )
    st.conn.commit()


def _audit_memory_db(conn: sqlite3.Connection) -> dict[str, Any]:
    conn.execute("PRAGMA query_only=ON")
    conn.execute("BEGIN")
    try:
        return audit_cancel_evidence(conn, evidence_dir=None, env="demo")
    finally:
        conn.rollback()
        conn.execute("PRAGMA query_only=OFF")


def demonstrate_blocked_cases() -> dict[str, Any]:
    """Demonstrate in-memory which cancellation cases stay blocked and why.

    Uses isolated ':memory:' SQLite databases only (zero disk/network writes)
    and exercises real account_audit, account_review, cancel_recovery,
    demo_cancellations, and audit_cancel_evidence gates.
    """
    scenarios: dict[str, dict[str, Any]] = {}

    loc_oid = "00000000-0000-0000-0000-000000000001"
    ex_oid = "00000000-0000-0000-0000-000000000002"
    matched_oid = "00000000-0000-0000-0000-000000000003"

    # 1. Clean baseline with 1 local-only + 1 exchange-only: both MUST stay blocked
    with WeatherStorage(":memory:") as st:
        _insert_local_order(st, _demo_order_row(loc_oid, "kwb-local-1"))
        ex_row = _exchange_cancel_row(ex_oid, "kwb-ex-1")
        remote_orders = {ex_oid: ex_row}
        records = recovery_plan(st.conn, remote_orders, {}, remote_orders.get)
        st.conn.execute("BEGIN IMMEDIATE")
        recovery_persist(st.conn, records)
        st.conn.commit()
        cancel_journal.observe(st.conn, [ex_row], now=datetime(2026, 12, 17, 14, 0, tzinfo=UTC))

        evidence = AccountEvidence([ex_row], [], [], [], [])
        comp, _ = compare(st.conn, "demo", evidence)
        review_summary: dict[str, Any] = {"environment": "demo"}
        review_blocked = False
        review_reason = None
        try:
            reconcile_history(evidence, review_summary, st, None, None, None)
        except ReviewError as exc:
            review_blocked = True
            review_reason = str(exc)

        offline = _audit_memory_db(st.conn)
        by_cat = {c["category"]: c for c in offline["cases"]}

        # Vanished exchange-only receipt check (after journal capture)
        vanished_comp, _ = compare(st.conn, "demo", AccountEvidence([], [], [], [], []))

        scenarios["local_only_missing_exchange_receipt"] = {
            "must_stay_blocked": by_cat[CATEGORY_AWAITING_EXCHANGE]["must_stay_blocked"],
            "classification": by_cat[CATEGORY_AWAITING_EXCHANGE]["classification"],
            "compare_warning_preserved": comp["warnings"].get("missing_exchange_order_empty_cancel") == 1,
            "account_review_blocked": review_blocked,
            "account_review_error": review_reason,
            "blocked_as_expected": (
                by_cat[CATEGORY_AWAITING_EXCHANGE]["classification"] == CLASS_MISSING_EXCHANGE_EVIDENCE
                and by_cat[CATEGORY_AWAITING_EXCHANGE]["must_stay_blocked"]
                and comp["warnings"].get("missing_exchange_order_empty_cancel") == 1
                and review_blocked
            ),
        }
        scenarios["exchange_only_unattributed_receipt"] = {
            "must_stay_blocked": by_cat[CATEGORY_EXCHANGE_UNATTRIBUTED]["must_stay_blocked"],
            "classification": by_cat[CATEGORY_EXCHANGE_UNATTRIBUTED]["classification"],
            "compare_warning_preserved": comp["warnings"].get("missing_local_order_empty_cancel") == 1,
            "view_post_only_is_null": offline["immutability_guards"]["view_unattributed_non_null_post_only"] == 0,
            "account_review_blocked": review_blocked,
            "blocked_as_expected": (
                by_cat[CATEGORY_EXCHANGE_UNATTRIBUTED]["classification"] == CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED
                and by_cat[CATEGORY_EXCHANGE_UNATTRIBUTED]["must_stay_blocked"]
                and comp["warnings"].get("missing_local_order_empty_cancel") == 1
                and offline["immutability_guards"]["view_unattributed_non_null_post_only"] == 0
                and review_blocked
            ),
        }
        scenarios["vanished_exchange_only_receipt"] = {
            "compare_matched": vanished_comp["matched"],
            "compare_errors": vanished_comp["errors"],
            "blocked_as_expected": (
                not vanished_comp["matched"]
                and vanished_comp["errors"].get("changed_demo_cancel_history") == 1
            ),
        }

    # 2. Hard-blocked mutations tested across compare + cancel_recovery.plan + offline audit
    def _check_rejection(
        name: str,
        *,
        local_overrides: dict[str, Any] | None = None,
        exchange_overrides: dict[str, Any] | None = None,
        with_decision: bool = True,
        add_fill: bool = False,
        add_intent: bool = False,
        expected_offline_blocker: str,
        expected_compare_error: str | None = None,
    ) -> None:
        with WeatherStorage(":memory:") as st:
            loc_row = _demo_order_row(loc_oid, "kwb-local-1", **(local_overrides or {}))
            _insert_local_order(st, loc_row, with_decision=with_decision)
            ex_row = _exchange_cancel_row(ex_oid, "kwb-ex-1", **(exchange_overrides or {}))
            if add_fill:
                st.conn.execute(
                    """INSERT INTO demo_fills(
                        fill_id, order_id, market_ticker, side, action, count,
                        yes_price, no_price, fee_dollars, is_taker, created_time, raw_json, trading_env
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        "f-1",
                        loc_oid,
                        loc_row["market_ticker"],
                        "no",
                        "sell",
                        1.0,
                        0.25,
                        0.75,
                        0.0,
                        0,
                        "2026-12-13T21:05:00Z",
                        json.dumps({"book_side": "ask"}),
                        "demo",
                    ),
                )
            if add_intent:
                st.conn.execute(
                    """INSERT INTO order_intents(
                        client_order_id, trading_env, market_ticker, series_ticker, side,
                        price, count, post_only, reduce_only, intent_key, state, order_id,
                        created_at, updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        loc_row["client_order_id"],
                        "demo",
                        loc_row["market_ticker"],
                        loc_row["series_ticker"],
                        loc_row["side"],
                        loc_row["price"],
                        loc_row["count"],
                        loc_row["post_only"],
                        0,
                        "intent-k",
                        "RECONCILED",
                        loc_oid,
                        loc_row["created_at"],
                        loc_row["updated_at"],
                    ),
                )
            st.conn.commit()

            remote = {ex_oid: ex_row}
            plan_rejected = False
            plan_error = None
            try:
                recovery_plan(st.conn, remote, {}, remote.get)
            except ValueError as exc:
                plan_rejected = True
                plan_error = str(exc)

            comp, _ = compare(st.conn, "demo", AccountEvidence([ex_row], [], [], [], []))

            # Also seed an unverified recovery table directly to prove the offline audit catches it too
            st.conn.execute(
                """CREATE TABLE demo_cancel_recovery(
                    order_id TEXT PRIMARY KEY NOT NULL, account_hash TEXT NOT NULL,
                    category TEXT NOT NULL, evidence TEXT NOT NULL,
                    observed_utc TEXT NOT NULL, digest TEXT NOT NULL)"""
            )
            at = "2026-12-17T14:15:00+00:00"
            scope = "a" * 64
            if exchange_overrides is not None:
                body = json.dumps(
                    {k: v for k, v in ex_row.items() if k != "user_id"},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                row_data = [ex_oid, scope, CATEGORY_EXCHANGE_UNATTRIBUTED, body, at]
                st.conn.execute(
                    "INSERT INTO demo_cancel_recovery VALUES(?,?,?,?,?,?)",
                    (*row_data, recovery_digest(row_data)),
                )
            else:
                dec_row = (
                    dict(
                        st.conn.execute(
                            """SELECT market_ticker,side,limit_price,contracts,is_maker,
                                      action,decision_ts,dry_run
                                 FROM trade_decisions WHERE order_id=?""",
                            (loc_oid,),
                        ).fetchone()
                    )
                    if with_decision
                    else {}
                )
                body = json.dumps(
                    {"local": loc_row, "decision": dec_row},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                row_data = [loc_oid, scope, CATEGORY_AWAITING_EXCHANGE, body, at]
                st.conn.execute(
                    "INSERT INTO demo_cancel_recovery VALUES(?,?,?,?,?,?)",
                    (*row_data, recovery_digest(row_data)),
                )
            st.conn.commit()
            offline = _audit_memory_db(st.conn)
            target_case = offline["cases"][0]
            compare_ok = (
                (not comp["matched"] and expected_compare_error in comp["errors"])
                if expected_compare_error
                else True
            )
            scenarios[name] = {
                "cancel_recovery_plan_rejected": plan_rejected,
                "cancel_recovery_error": plan_error,
                "compare_matched": comp["matched"],
                "compare_errors": comp["errors"],
                "offline_classification": target_case["classification"],
                "offline_blockers": target_case["blockers"],
                "blocked_as_expected": (
                    plan_rejected
                    and compare_ok
                    and target_case["classification"] == CLASS_HARD_BLOCKED
                    and expected_offline_blocker in target_case["blockers"]
                    and target_case["must_stay_blocked"]
                ),
            }

    _check_rejection(
        "nonzero_fee_on_exchange_only",
        exchange_overrides={"maker_fees_dollars": "0.010000"},
        expected_offline_blocker="nonzero_fee_or_cost",
        expected_compare_error="missing_local_order",
    )
    _check_rejection(
        "nonzero_fee_on_local_only",
        local_overrides={"fee_dollars": 0.01},
        expected_offline_blocker="nonzero_fee_or_cost",
        expected_compare_error="missing_exchange_order",
    )
    _check_rejection(
        "linked_fill_on_local_only",
        add_fill=True,
        expected_offline_blocker="linked_fill_exists",
        expected_compare_error="missing_exchange_fill",
    )
    _check_rejection(
        "tracked_order_intent_conflict",
        add_intent=True,
        expected_offline_blocker="linked_order_intent",
    )
    _check_rejection(
        "conflicting_client_order_id",
        exchange_overrides={"client_order_id": "kwb-local-1"},
        expected_offline_blocker="conflicting_client_order_id",
        expected_compare_error="missing_local_order",
    )
    _check_rejection(
        "missing_local_decision_proof",
        with_decision=False,
        expected_offline_blocker="missing_or_conflicting_decision",
    )

    # Extra matched order with non-zero fill cost check (ensures matched empty cancel with cost blocks too)
    with WeatherStorage(":memory:") as st:
        _insert_local_order(st, _demo_order_row(matched_oid, "kwb-matched-1"))
        bad_matched = _exchange_cancel_row(
            matched_oid,
            "kwb-matched-1",
            ticker="KXHIGHNY-26DEC14-B50.5",
            yes_price="0.2500",
            no_price="0.7500",
            initial_count="4.00",
            taker_fill_cost_dollars="0.010000",
        )
        comp, _ = compare(st.conn, "demo", AccountEvidence([bad_matched], [], [], [], []))
        scenarios["matched_empty_cancel_with_nonzero_cost"] = {
            "compare_matched": comp["matched"],
            "compare_errors": comp["errors"],
            "blocked_as_expected": not comp["matched"] and comp["errors"].get("empty_cancel_cost") == 1,
        }

    return {
        "all_blocked_as_expected": all(s["blocked_as_expected"] for s in scenarios.values()),
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
        "exchange_writes": 0,
        "shared_ledger_writes": 0,
        "live_authorized": False,
    }


def run_offline_audit(
    db_path: Path = DEFAULT_DB_PATH,
    evidence_dir: Path | None = DEFAULT_EVIDENCE_DIR,
    *,
    include_demonstrations: bool = True,
) -> dict[str, Any]:
    """Entry point for running the read-only offline audit against local files."""
    with closing(readonly_snapshot(db_path)) as conn:
        report = audit_cancel_evidence(conn, evidence_dir=evidence_dir, env="demo")
        if conn.total_changes != 0:
            raise ValueError("Real database snapshot must never incur writes")
    if include_demonstrations:
        report["blocked_case_demonstrations"] = demonstrate_blocked_cases()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--no-evidence-dir", action="store_true")
    parser.add_argument("--no-demo-cases", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    ev_dir = None if args.no_evidence_dir else args.evidence_dir
    report = run_offline_audit(
        db_path=args.db,
        evidence_dir=ev_dir,
        include_demonstrations=not args.no_demo_cases,
    )
    if args.summary_only:
        report = {k: v for k, v in report.items() if k != "cases"}
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
