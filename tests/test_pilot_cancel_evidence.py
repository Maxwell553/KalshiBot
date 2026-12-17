"""Offline tests for pilot historical empty-cancellation evidence audit.

All tests run purely offline against isolated temporary or in-memory SQLite
fixtures (plus one strictly read-only verification if local demo data exists).
No network calls, credentials, env files, or ledger repairs.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import pytest

from kalshi_weather import demo_cancellations as cancel_journal
from kalshi_weather.cancel_recovery import digest as recovery_digest
from kalshi_weather.cancel_recovery import persist as recovery_persist
from kalshi_weather.cancel_recovery import plan as recovery_plan
from kalshi_weather.storage import WeatherStorage, readonly_snapshot
from research import pilot_cancel_evidence as audit

UTC = timezone.utc

LOC_OID = "00000000-0000-0000-0000-000000000101"
EX_OID = "00000000-0000-0000-0000-000000000202"
PRIOR_OID = "00000000-0000-0000-0000-000000000303"


def _write_snapshot(folder: Path, payload: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stem = audit._sha256_json(payload)
    path = folder / f"{stem}.json"
    path.write_text(json.dumps(payload, sort_keys=True, indent=2))
    return path


def _build_clean_fixture(tmp_path: Path, *, with_snapshots: bool = True) -> tuple[Path, Path | None]:
    db_path = tmp_path / "demo.sqlite"
    ev_dir = tmp_path / "evidence" if with_snapshots else None

    loc_row = audit._demo_order_row(
        LOC_OID,
        "kwb-local-101",
        ticker="KXHIGHNY-26DEC14-B50.5",
        side="ask",
        price=0.25,
        count=4.0,
    )
    prior_row = audit._demo_order_row(
        PRIOR_OID,
        "kwb-prior-303",
        ticker="KXHIGHNY-26DEC16-B57.5",
        side="bid",
        price=0.91,
        count=7.0,
        fill_count=7.0,
        remaining_count=0.0,
        status="executed",
        created_at="2026-12-16T16:05:00Z",
        updated_at="2026-12-16T16:05:04Z",
        fee_dollars=0.04,
        avg_fill_price=0.91,
    )
    ex_row = audit._exchange_cancel_row(
        EX_OID,
        "kwb-ex-202",
        ticker="KXHIGHNY-26DEC16-B57.5",
        book_side="ask",
        yes_price="0.8700",
        no_price="0.1300",
        initial_count="7.00",
        created_time="2026-12-16T17:22:54.978574Z",
        last_update_time="2026-12-16T17:22:54.978574Z",
    )
    prior_remote = {
        "user_id": "synthetic-demo-account",
        "order_id": PRIOR_OID,
        "client_order_id": "kwb-prior-303",
        "ticker": "KXHIGHNY-26DEC16-B57.5",
        "book_side": "bid",
        "side": "yes",
        "action": "buy",
        "status": "executed",
        "subaccount_number": 0,
        "exchange_index": 0,
        "yes_price_dollars": "0.9100",
        "no_price_dollars": "0.0900",
        "initial_count_fp": "7.00",
        "fill_count_fp": "7.00",
        "remaining_count_fp": "0.00",
        "maker_fees_dollars": "0.040000",
        "taker_fees_dollars": "0.000000",
        "maker_fill_cost_dollars": "6.370000",
        "taker_fill_cost_dollars": "0.000000",
        "created_time": "2026-12-16T16:05:00Z",
        "last_update_time": "2026-12-16T16:05:04Z",
    }

    with WeatherStorage(db_path) as st:
        audit._insert_local_order(st, loc_row, with_decision=True)
        audit._insert_local_order(st, prior_row, with_decision=True)
        st.conn.execute(
            """INSERT INTO demo_fills(
                fill_id, order_id, market_ticker, side, action, count,
                yes_price, no_price, fee_dollars, is_taker, created_time, raw_json, trading_env
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "fill-prior-1",
                PRIOR_OID,
                "KXHIGHNY-26DEC16-B57.5",
                "yes",
                "buy",
                7.0,
                0.91,
                0.09,
                0.04,
                0,
                "2026-12-16T16:05:04Z",
                json.dumps({"book_side": "bid"}),
                "demo",
            ),
        )
        st.conn.commit()
        remote_orders = {PRIOR_OID: prior_remote, EX_OID: ex_row}
        remote_fills = {"fill-prior-1": {"order_id": PRIOR_OID}}
        records = recovery_plan(st.conn, remote_orders, remote_fills, remote_orders.get)
        st.conn.execute("BEGIN IMMEDIATE")
        assert recovery_persist(st.conn, records) == 2
        st.conn.commit()
        assert cancel_journal.observe(
            st.conn,
            [ex_row],
            now=datetime(2026, 12, 17, 14, 20, tzinfo=UTC),
        ) == 1

    if ev_dir is not None:
        ex_no_uid = {k: v for k, v in ex_row.items() if k != "user_id"}
        snap = {
            "scope": "a" * 64,
            "history": {"environment": "demo", "observed_at": "2026-12-17T14:25:00+00:00"},
            "dated_read": {"recovered_ids": 0},
            "exchange_receipts": {
                audit._sha256_json(EX_OID): {
                    "terms": audit._order_terms_hash(ex_no_uid, local=False),
                    "receipt": audit._sha256_json(ex_row),
                    "local_match": False,
                }
            },
            "local_only_terms": {
                audit._sha256_json(LOC_OID): audit._order_terms_hash(loc_row, local=True),
            },
            "live_authorized": False,
        }
        _write_snapshot(ev_dir, snap)

    return db_path, ev_dir


def _seed_untriggered_recovery_db(
    tmp_path: Path,
    *,
    category: str,
    oid: str,
    evidence: dict,
    account_hash: str = "a" * 64,
    observed_utc: str = "2026-12-17T14:15:00+00:00",
    tamper_digest: bool = False,
) -> Path:
    db_path = tmp_path / "custom.sqlite"
    with WeatherStorage(db_path) as st:
        st.conn.execute(
            """CREATE TABLE demo_cancel_recovery(
                order_id TEXT PRIMARY KEY NOT NULL, account_hash TEXT NOT NULL,
                category TEXT NOT NULL, evidence TEXT NOT NULL,
                observed_utc TEXT NOT NULL, digest TEXT NOT NULL)"""
        )
        encoded = json.dumps(evidence, sort_keys=True, separators=(",", ":"))
        row_data = [oid, account_hash, category, encoded, observed_utc]
        dg = "0" * 64 if tamper_digest else recovery_digest(row_data)
        st.conn.execute("INSERT INTO demo_cancel_recovery VALUES(?,?,?,?,?,?)", (*row_data, dg))
        st.conn.commit()
    return db_path


def test_clean_separation_provable_vs_missing_evidence(tmp_path):
    db_path, ev_dir = _build_clean_fixture(tmp_path, with_snapshots=True)
    report = audit.run_offline_audit(db_path, ev_dir, include_demonstrations=False)

    assert report["offline_only"] is True
    assert report["live_authorized"] is False
    assert report["ledger_repaired"] is False
    assert report["receipts_inferred"] is False
    assert report["warnings_suppressed"] is False
    assert report["exchange_writes"] == 0
    assert report["shared_ledger_writes"] == 0

    summary = report["summary"]
    assert summary["total_cases"] == 2
    assert summary["by_category"] == {
        audit.CATEGORY_AWAITING_EXCHANGE: 1,
        audit.CATEGORY_EXCHANGE_UNATTRIBUTED: 1,
    }
    assert summary["by_classification"] == {
        audit.CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED: 1,
        audit.CLASS_MISSING_EXCHANGE_EVIDENCE: 1,
        audit.CLASS_HARD_BLOCKED: 0,
    }
    assert summary["provable_full_reconciliations"] == 0
    assert summary["total_must_stay_blocked"] == 2
    assert summary["all_fees_zero"] is True
    assert summary["total_linked_fills"] == 0
    assert summary["total_linked_intents"] == 0
    assert summary["conflicting_client_order_ids"] == 0

    assert report["immutability_guards"]["all_guards_intact"] is True
    assert report["immutability_guards"]["view_unattributed_non_null_post_only"] == 0
    assert report["exchange_only_summary"]["corroborated_by_receipt_journal"] == 1
    assert report["exchange_only_summary"]["corroborated_by_frozen_snapshots"] == 1
    assert report["exchange_only_summary"]["prior_position_context"] == {"exact_offset": 1}
    assert report["local_only_summary"]["matched_in_frozen_snapshots"] == 1

    # Raw private IDs must never leak into serialized audit output
    serialized = json.dumps(report)
    for raw_secret in ("synthetic-demo-account", LOC_OID, EX_OID, "kwb-local-101", "kwb-ex-202"):
        assert raw_secret not in serialized


def test_readonly_and_environment_gates_enforced(tmp_path):
    db_path, _ = _build_clean_fixture(tmp_path, with_snapshots=False)
    conn = sqlite3.connect(str(db_path))
    try:
        with pytest.raises(ValueError, match="read-only"):
            audit.audit_cancel_evidence(conn)
        conn.execute("PRAGMA query_only=ON")
        with pytest.raises(ValueError, match="read-only"):
            audit.audit_cancel_evidence(conn)
    finally:
        conn.close()

    with closing(readonly_snapshot(db_path)) as ro:
        with pytest.raises(ValueError, match="demo"):
            audit.audit_cancel_evidence(ro, env="production")

    empty_db = tmp_path / "empty.sqlite"
    with WeatherStorage(empty_db):
        pass
    with closing(readonly_snapshot(empty_db)) as ro:
        with pytest.raises(ValueError, match="demo_cancel_recovery"):
            audit.audit_cancel_evidence(ro)


@pytest.mark.parametrize(
    "override",
    [
        {"maker_fees_dollars": "0.010000"},
        {"taker_fees_dollars": "0.010000"},
        {"maker_fill_cost_dollars": "0.010000"},
        {"taker_fill_cost_dollars": "0.010000"},
        {"maker_fees": 1},
    ],
)
def test_exchange_only_nonzero_fee_or_cost_hard_blocked(tmp_path, override):
    ex_row = {
        k: v
        for k, v in audit._exchange_cancel_row(EX_OID, "kwb-ex-fee", **override).items()
        if k != "user_id"
    }
    db_path = _seed_untriggered_recovery_db(
        tmp_path, category=audit.CATEGORY_EXCHANGE_UNATTRIBUTED, oid=EX_OID, evidence=ex_row
    )
    report = audit.run_offline_audit(db_path, None, include_demonstrations=False)
    case = report["cases"][0]
    assert case["classification"] == audit.CLASS_HARD_BLOCKED
    assert "nonzero_fee_or_cost" in case["blockers"]
    assert case["fees_zero"] is False
    assert case["must_stay_blocked"] is True


@pytest.mark.parametrize("override", [{"fee_dollars": 0.01}, {"avg_fill_price": 0.25}])
def test_local_only_nonzero_fee_or_avg_fill_price_hard_blocked(tmp_path, override):
    loc = audit._demo_order_row(LOC_OID, "kwb-loc-fee", **override)
    dec = {
        "market_ticker": loc["market_ticker"],
        "side": loc["side"],
        "limit_price": loc["price"],
        "contracts": int(loc["count"]),
        "is_maker": loc["post_only"],
        "action": "PLACE_MAKER",
        "decision_ts": loc["created_at"],
        "dry_run": 0,
    }
    db_path = _seed_untriggered_recovery_db(
        tmp_path,
        category=audit.CATEGORY_AWAITING_EXCHANGE,
        oid=LOC_OID,
        evidence={"local": loc, "decision": dec},
    )
    with WeatherStorage(db_path) as st:
        audit._insert_local_order(st, loc, with_decision=True)
    report = audit.run_offline_audit(db_path, None, include_demonstrations=False)
    case = report["cases"][0]
    assert case["classification"] == audit.CLASS_HARD_BLOCKED
    assert "nonzero_fee_or_cost" in case["blockers"]
    assert case["fees_zero"] is False


def test_conflicting_identifiers_and_linked_activity_hard_blocked(tmp_path):
    # Case A: Reused client_order_id + exchange_unattributed order_id present in demo_orders
    ex_row = {
        k: v
        for k, v in audit._exchange_cancel_row(EX_OID, "kwb-shared-cid").items()
        if k != "user_id"
    }
    db_path = _seed_untriggered_recovery_db(
        tmp_path, category=audit.CATEGORY_EXCHANGE_UNATTRIBUTED, oid=EX_OID, evidence=ex_row
    )
    with WeatherStorage(db_path) as st:
        audit._insert_local_order(st, audit._demo_order_row(LOC_OID, "kwb-shared-cid"))
        audit._insert_local_order(st, audit._demo_order_row(EX_OID, "kwb-other-cid"))
        st.conn.execute(
            """INSERT INTO demo_fills(
                fill_id, order_id, market_ticker, side, action, count,
                yes_price, no_price, fee_dollars, is_taker, created_time, raw_json, trading_env
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "fill-bad",
                EX_OID,
                ex_row["ticker"],
                "no",
                "sell",
                1.0,
                0.87,
                0.13,
                0.0,
                0,
                "2026-12-16T17:22:55Z",
                json.dumps({"book_side": "ask"}),
                "demo",
            ),
        )
        st.conn.execute(
            """INSERT INTO order_intents(
                client_order_id, trading_env, market_ticker, series_ticker, side,
                price, count, post_only, reduce_only, intent_key, state, order_id,
                created_at, updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "kwb-shared-cid",
                "demo",
                ex_row["ticker"],
                "KXHIGHNY",
                "ask",
                0.87,
                7.0,
                1,
                0,
                "k-1",
                "PENDING",
                EX_OID,
                "2026-12-16T17:22:54Z",
                "2026-12-16T17:22:54Z",
            ),
        )
        st.conn.commit()

    report = audit.run_offline_audit(db_path, None, include_demonstrations=False)
    case = report["cases"][0]
    assert case["classification"] == audit.CLASS_HARD_BLOCKED
    assert case["linked_fills"] == 1
    assert case["linked_intents"] == 1  # Deduplicated even though matched by both oid and cid
    for expected in (
        "conflicting_client_order_id",
        "conflicting_order_id_in_local_orders",
        "linked_fill_exists",
        "linked_order_intent",
        "unexpected_local_decision",
    ):
        assert expected in case["blockers"]


def test_tampered_digest_and_raw_user_id_leak_hard_blocked(tmp_path):
    ex_row = audit._exchange_cancel_row(EX_OID, "kwb-leak")  # Keeps raw user_id!
    db_path = _seed_untriggered_recovery_db(
        tmp_path,
        category=audit.CATEGORY_EXCHANGE_UNATTRIBUTED,
        oid=EX_OID,
        evidence=ex_row,
        tamper_digest=True,
    )
    report = audit.run_offline_audit(db_path, None, include_demonstrations=False)
    case = report["cases"][0]
    assert case["classification"] == audit.CLASS_HARD_BLOCKED
    assert "invalid_recovery_digest" in case["blockers"]
    assert "raw_user_id_leaked" in case["blockers"]


@pytest.mark.parametrize(
    "override",
    [
        {"status": "resting"},
        {"fill_count_fp": "1.00"},
        {"remaining_count_fp": "1.00"},
        {"no_price_dollars": "0.1400"},
        {"subaccount_number": 1},
        {"last_update_time": "2026-12-16T17:00:00Z"},
    ],
)
def test_invalid_exchange_terms_hard_blocked(tmp_path, override):
    ex_row = {
        k: v
        for k, v in audit._exchange_cancel_row(EX_OID, "kwb-bad-terms", **override).items()
        if k != "user_id"
    }
    db_path = _seed_untriggered_recovery_db(
        tmp_path, category=audit.CATEGORY_EXCHANGE_UNATTRIBUTED, oid=EX_OID, evidence=ex_row
    )
    report = audit.run_offline_audit(db_path, None, include_demonstrations=False)
    case = report["cases"][0]
    assert case["classification"] == audit.CLASS_HARD_BLOCKED
    assert "nonempty_or_invalid_terms" in case["blockers"]


def test_settlement_conservation_mismatch_hard_blocks_cases(tmp_path):
    db_path, ev_dir = _build_clean_fixture(tmp_path, with_snapshots=True)
    with WeatherStorage(db_path) as st:
        st.conn.execute(
            """INSERT INTO demo_settlements(
                market_ticker, event_ticker, market_result, yes_count, no_count,
                yes_total_cost_dollars, no_total_cost_dollars, revenue_dollars,
                fee_cost_dollars, net_pnl_dollars, settled_time, raw_json, trading_env
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "KXHIGHNY-26DEC16-B57.5",
                "KXHIGHNY-26DEC16",
                "yes",
                7.0,
                0.0,
                6.37,
                0.0,
                7.0,
                0.99,  # Disagrees with fill fee 0.04!
                -0.36,
                "2026-12-17T12:00:00Z",
                "{}",
                "demo",
            ),
        )
        st.conn.commit()
    report = audit.run_offline_audit(db_path, ev_dir, include_demonstrations=False)
    assert report["settlement_conservation"]["all_conserved"] is False
    assert report["settlement_conservation"]["mismatched_tickers"] == ["KXHIGHNY-26DEC16-B57.5"]
    assert report["summary"]["by_classification"][audit.CLASS_HARD_BLOCKED] == 2


def test_vanished_snapshot_receipt_and_tampered_snapshot_detected(tmp_path):
    db_path, ev_dir = _build_clean_fixture(tmp_path, with_snapshots=True)
    assert ev_dir is not None

    # Inject a valid second snapshot claiming LOC_OID had an exchange receipt earlier
    earlier_snap = {
        "scope": "a" * 64,
        "history": {"environment": "demo", "observed_at": "2026-12-17T12:00:00+00:00"},
        "dated_read": {"recovered_ids": 0},
        "exchange_receipts": {
            audit._sha256_json(LOC_OID): {
                "terms": "t" * 64,
                "receipt": "r" * 64,
                "local_match": True,
            },
            audit._sha256_json(EX_OID): {
                "terms": "changed-terms",
                "receipt": "changed-receipt",
                "local_match": False,
            },
        },
        "local_only_terms": {},
        "live_authorized": False,
    }
    _write_snapshot(ev_dir, earlier_snap)
    # Also write a tampered snapshot whose filename hash does not match contents
    (ev_dir / ("f" * 64 + ".json")).write_text(json.dumps({"live_authorized": True}))

    report = audit.run_offline_audit(db_path, ev_dir, include_demonstrations=False)
    assert len(report["frozen_snapshots"]["invalid_snapshots"]) == 1
    assert report["frozen_snapshots"]["changed_receipt_hashes"] == 1
    by_cat = {c["category"]: c for c in report["cases"]}
    assert "vanished_exchange_receipt" in by_cat[audit.CATEGORY_AWAITING_EXCHANGE]["blockers"]
    assert "frozen_snapshot_mismatch" in by_cat[audit.CATEGORY_EXCHANGE_UNATTRIBUTED]["blockers"]
    assert "invalid_frozen_snapshot" in by_cat[audit.CATEGORY_AWAITING_EXCHANGE]["blockers"]


def test_local_snapshot_drift_and_conflicting_receipt_presence_blocked(tmp_path):
    db_path, _ = _build_clean_fixture(tmp_path, with_snapshots=False)
    with WeatherStorage(db_path) as st:
        st.conn.execute("UPDATE demo_orders SET canceled_reason='edited' WHERE order_id=?", (LOC_OID,))
        st.conn.commit()
        # Observe LOC_OID into demo_cancel_receipts to simulate conflicting presence
        fake_rcpt = audit._exchange_cancel_row(
            LOC_OID,
            "kwb-local-101",
            ticker="KXHIGHNY-26DEC14-B50.5",
            yes_price="0.2500",
            no_price="0.7500",
            initial_count="4.00",
            created_time="2026-12-13T21:00:00Z",
            last_update_time="2026-12-13T21:45:00Z",
        )
        cancel_journal.observe(
            st.conn,
            [
                audit._exchange_cancel_row(EX_OID, "kwb-ex-202"),
                fake_rcpt,
            ],
            now=datetime(2026, 12, 17, 14, 25, tzinfo=UTC),
        )
    report = audit.run_offline_audit(db_path, None, include_demonstrations=False)
    by_cat = {c["category"]: c for c in report["cases"]}
    assert "local_snapshot_drift" in by_cat[audit.CATEGORY_AWAITING_EXCHANGE]["blockers"]
    assert "conflicting_receipt_journal_presence" in by_cat[audit.CATEGORY_AWAITING_EXCHANGE]["blockers"]


def test_demonstrate_blocked_cases_all_hold_offline():
    demo = audit.demonstrate_blocked_cases()
    assert demo["all_blocked_as_expected"] is True
    assert demo["scenario_count"] == 10
    assert demo["exchange_writes"] == 0
    assert demo["shared_ledger_writes"] == 0
    assert demo["live_authorized"] is False
    for name, scenario in demo["scenarios"].items():
        assert scenario["blocked_as_expected"] is True, f"Scenario failed: {name}"


def test_local_pilot_database_readonly_verification():
    if not audit.DEFAULT_DB_PATH.exists():
        pytest.skip("Local pilot SQLite snapshot not present")
    ev_dir = audit.DEFAULT_EVIDENCE_DIR if audit.DEFAULT_EVIDENCE_DIR.exists() else None
    report = audit.run_offline_audit(
        db_path=audit.DEFAULT_DB_PATH,
        evidence_dir=ev_dir,
        include_demonstrations=False,
    )
    assert report["offline_only"] is True
    assert report["live_authorized"] is False
    assert report["ledger_repaired"] is False
    assert report["receipts_inferred"] is False
    assert report["warnings_suppressed"] is False
    assert report["exchange_writes"] == 0
    assert report["shared_ledger_writes"] == 0

    summary = report["summary"]
    assert summary["by_category"] == {
        audit.CATEGORY_AWAITING_EXCHANGE: 55,
        audit.CATEGORY_EXCHANGE_UNATTRIBUTED: 3,
    }
    assert summary["by_classification"] == {
        audit.CLASS_PROVABLE_EXCHANGE_UNATTRIBUTED: 3,
        audit.CLASS_MISSING_EXCHANGE_EVIDENCE: 55,
        audit.CLASS_HARD_BLOCKED: 0,
    }
    assert summary["provable_full_reconciliations"] == 0
    assert summary["total_must_stay_blocked"] == 58
    assert summary["all_fees_zero"] is True
    assert summary["total_linked_fills"] == 0
    assert summary["total_linked_intents"] == 0
    assert summary["conflicting_client_order_ids"] == 0
    assert report["settlement_conservation"]["all_conserved"] is True
    assert report["immutability_guards"]["all_guards_intact"] is True
    assert report["immutability_guards"]["view_unattributed_non_null_post_only"] == 0
