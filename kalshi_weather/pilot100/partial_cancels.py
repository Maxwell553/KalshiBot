"""Reconcile old demo status labels with terminal exchange records. No order writes.

Default to a private SQLite copy. The optional local update requires the exact
reviewed digest, a matching demo account, no other reconciliation errors, and
rechecks all accounting during the transaction. Never change any amounts.
"""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import sqlite3

from kalshi_weather.account_audit import AccountEvidence, compare, keyed, timestamp
from kalshi_weather.config import BotSettings
from kalshi_weather.storage import readonly_snapshot
from .inputs import fingerprint
from .repair import demo_client
from .tape import write_json

ERROR = "partial_cancellation_marked_executed"


def verified_plan(conn, evidence, now):
    report, partial = compare(conn, "demo", evidence)
    if not partial:
        if report["errors"]:
            raise ValueError("Unresolved account discrepancies")
        return [],report
    if report["errors"]!={ERROR:len(partial)}:
        raise ValueError("Other discrepancies require separate review")
    orders = keyed(evidence.orders,"order_id")
    rows = []
    for oid in sorted(partial):
        o = orders[oid]
        row = dict(conn.execute("SELECT * FROM demo_orders WHERE trading_env='demo' AND order_id=?",(oid,)).fetchone())
        updated = timestamp(o["last_update_time"])
        if (o["status"]!="canceled" or o["subaccount_number"]!=0 or not o["client_order_id"].startswith("kwb-")
                or updated>now-timedelta(hours=1) or updated<timestamp(o["created_time"])
                or any(timestamp(f["created_time"])>updated for f in evidence.fills if f["order_id"]==oid)
                or row["status"]!="executed" or not 0<row["fill_count"]<row["count"] or row["remaining_count"]!=0):
            raise ValueError("Not a historical bot-owned partial cancellation")
        rows.append(dict(before=row,exchange_updated=o["last_update_time"],after_status="canceled"))
    return rows,report


def apply_verified(conn, evidence, digest, now):
    if conn.in_transaction or conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name='demo_orders'").fetchone():
        raise ValueError("Unexpected transaction or order trigger")
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        before,report = verified_plan(conn,evidence,now)
        if not before or fingerprint(before)!=digest:
            raise ValueError("Reviewed order set changed")
        count = conn.total_changes
        for item in before:
            row = item["before"]
            changed = conn.execute("""UPDATE demo_orders SET status='canceled'
                WHERE trading_env='demo' AND order_id=? AND client_order_id=? AND status='executed'
                AND remaining_count=0 AND fill_count>0 AND fill_count<count""",
                (row["order_id"],row["client_order_id"]))
            actual = conn.execute("SELECT * FROM demo_orders WHERE order_id=?",(row["order_id"],)).fetchone()
            if changed.rowcount!=1 or dict(actual)!=dict(row,status="canceled"):
                raise ValueError("Unexpected order change")
        after,_ = compare(conn,"demo",evidence)
        if conn.total_changes-count!=len(before) or not after["matched"]:
            raise ValueError("Unexpected side effects or residual discrepancies")
    return dict(before=report,after=after,changed=len(before),digest=digest,
                only_column="demo_orders.status",exchange_writes=0,live_authorized=False)


def run(settings, folder, *, apply_digest=None):
    with demo_client(settings) as client:
        evidence = AccountEvidence.fetch(client)
    now = datetime.now(timezone.utc)
    with closing(readonly_snapshot(Path(settings.db_path))) as src:
        rows,report = verified_plan(src,evidence,now)
        if not rows:
            if apply_digest:
                raise ValueError("Reviewed orders no longer need repair")
            return dict(changed=0,after=report,exchange_writes=0,live_authorized=False)
        digest = fingerprint(rows)
        path = folder/(digest+".json")
        if not apply_digest:
            with TemporaryDirectory(prefix="partial-cancels-") as tmp:
                with closing(sqlite3.connect(Path(tmp)/"copy.sqlite")) as dest:
                    src.backup(dest,pages=2048,sleep=.05)
                    dest.row_factory = sqlite3.Row
                    result = apply_verified(dest,evidence,digest,now)
            write_json(path,rows)
            return dict(result,scope="private_copy")
        if apply_digest!=digest or json.loads(path.read_text())!=rows:
            raise ValueError("No matching private rehearsal and rollback record")
    # Do not wait for a busy collector or demo writer.
    with closing(sqlite3.connect(Path(settings.db_path).resolve().as_uri()+"?mode=rw",
                                 uri=True,timeout=0)) as dest:
        dest.row_factory = sqlite3.Row
        return dict(apply_verified(dest,evidence,digest,now),scope="local_demo_ledger")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-digest")
    args = parser.parse_args()
    print(json.dumps(run(BotSettings(),Path("data/pilot100/readiness/review"),
                         apply_digest=args.apply_digest),indent=2))
