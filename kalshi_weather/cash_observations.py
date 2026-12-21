"""Local availability of exchange-confirmed settlement and cancellation cash.

Capture only after account validation. A local repair, inferred disappearance
or historic ledger row cannot provide evidence of an earlier observation.
"""

from datetime import datetime, timezone
from hashlib import sha256
import json

from .account_audit import _empty_cancel, keyed, number
from .shadow_orders import encode, instant, require


_CANCEL_FIELDS = ("order_id", "client_order_id", "ticker", "book_side", "status")
_CANCEL_AMOUNTS = (
    "initial_count_fp",
    "fill_count_fp",
    "remaining_count_fp",
    "yes_price_dollars",
    "maker_fees_dollars",
    "taker_fees_dollars",
    "maker_fill_cost_dollars",
    "taker_fill_cost_dollars",
)
_CANCEL_TIMES = ("created_time", "last_update_time", "expiration_time")


def _now():
    return datetime.now(timezone.utc)


def terms(kind, row):
    if kind == "settlement":
        fields = ("ticker", "market_result")
        amounts = (
            "yes_count_fp",
            "no_count_fp",
            "yes_total_cost_dollars",
            "no_total_cost_dollars",
            "revenue_dollars",
            "fee_cost",
        )
        times = ("settled_time",)
    else:
        fields, amounts, times = _CANCEL_FIELDS, _CANCEL_AMOUNTS, _CANCEL_TIMES
    values = [row.get(k) for k in fields]
    values.extend(str(number(row[k]).normalize()) if row.get(k) is not None else None for k in amounts)
    values.extend(instant(row[k]).isoformat() if row.get(k) else None for k in times)
    return encode(values)


def seal(env, kind, key, stamp, body):
    return sha256(encode([env, kind, key, stamp, body]).encode()).hexdigest()


def observe(db, env, orders, settlements):
    """Persist the first observation of the current terms. Never commit an outer transaction."""
    require(env in ("demo", "production"), "Invalid cash observation environment")
    rows = [("settlement", k, terms("settlement", r)) for k, r in keyed(settlements, "ticker").items()]
    rows.extend(
        ("cancellation", k, terms("cancellation", r))
        for k, r in keyed(orders, "order_id").items()
        if r["status"] == "canceled"
    )
    if not rows:
        return 0
    db.execute("SAVEPOINT observe_cash")
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS account_cash_observations(
            trading_env TEXT NOT NULL, kind TEXT NOT NULL, identity TEXT NOT NULL,
            received_at TEXT NOT NULL, terms TEXT NOT NULL, digest TEXT NOT NULL,
            PRIMARY KEY(trading_env,kind,identity))""")
        now = _now()
        stamp = now.isoformat()
        seen = {}
        for kind, key, at, body, digest in db.execute(
            """SELECT kind,identity,received_at,terms,digest
                FROM account_cash_observations WHERE trading_env=?""",
            (env,),
        ):
            require(
                digest == seal(env, kind, key, at, body) and instant(at) <= now,
                "Changed or future local cash observation",
            )
            seen[kind, key] = body
        fresh = [
            (env, kind, key, stamp, body, seal(env, kind, key, stamp, body))
            for kind, key, body in rows
            if seen.get((kind, key)) != body
        ]
        if fresh:
            db.executemany(
                """INSERT INTO account_cash_observations
                    (trading_env,kind,identity,received_at,terms,digest) VALUES(?,?,?,?,?,?)
                    ON CONFLICT(trading_env,kind,identity) DO UPDATE SET
                    received_at=excluded.received_at,terms=excluded.terms,digest=excluded.digest""",
                fresh,
            )
    except BaseException:
        db.execute("ROLLBACK TO observe_cash")
        raise
    finally:
        db.execute("RELEASE observe_cash")
    return len(fresh)


def clocks(db, env, kind, expected, observed):
    if not expected:
        return {}
    require(
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='account_cash_observations'"
        ).fetchone(),
        "Missing local cash observations",
    )
    result = {}
    for key, stamp, body, digest in db.execute(
        """SELECT identity,received_at,terms,digest
            FROM account_cash_observations WHERE trading_env=? AND kind=?""",
        (env, kind),
    ):
        require(
            key in expected
            and key not in result
            and digest == seal(env, kind, key, stamp, body)
            and body == terms(kind, expected[key]),
            "Changed or unrelated local cash observation",
        )
        row = expected[key]
        lower = (
            row["settled_time"]
            if kind == "settlement"
            else row.get("last_update_time") or row["created_time"]
        )
        at = instant(stamp)
        require(instant(lower) <= at <= observed, "Premature or future local cash observation")
        result[key] = at
    require(result.keys() == expected.keys(), "Incomplete local cash observations")
    return result


def available(db, receipts, orders, settled, observed):
    stamps = clocks(db, "production", "settlement", settled, observed)
    canceled = clocks(
        db,
        "production",
        "cancellation",
        {key: o for key, o in orders.items() if o["status"] == "canceled"},
        observed,
    )
    return tuple(sorted((stamps[tk].isoformat(), tk, net, fee) for _, tk, net, fee in receipts)), canceled


def prior_empty_cancellations(db, missing):
    """Read previously reconciled production receipts, never cancellation acknowledgments."""
    if not missing or not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='account_cash_observations'"
    ).fetchone():
        return []
    prior = []
    now = _now()
    names = _CANCEL_FIELDS + _CANCEL_AMOUNTS + _CANCEL_TIMES
    for oid in sorted(missing):
        record = db.execute("""
            SELECT c.received_at,c.terms,c.digest
              FROM account_cash_observations c JOIN demo_orders o
                ON o.trading_env=c.trading_env AND o.order_id=c.identity
             WHERE c.trading_env='production' AND c.kind='cancellation' AND c.identity=?
               AND o.status='canceled' AND o.fill_count=0 AND o.remaining_count=0
               AND o.fee_dollars=0 AND o.avg_fill_price IS NULL
        """, (oid,)).fetchone()
        if record is None:
            continue
        stamp, body, digest = record
        require(digest == seal("production", "cancellation", oid, stamp, body),
                "Changed production cancellation observation")
        values = json.loads(body)
        require(isinstance(values, list) and len(values) == len(names), "Invalid cancellation observation")
        row = dict(zip(names, values, strict=True))
        require(row["order_id"] == oid and terms("cancellation", row) == body
                and _empty_cancel(row, exchange=True), "Inconsistent production cancellation")
        require(instant(row["created_time"]) <= instant(row["last_update_time"]) <= instant(stamp) <= now,
                "Invalid production cancellation chronology")
        prior.append(row)
    return prior
