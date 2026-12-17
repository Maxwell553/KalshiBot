"""Read-only comparison of a dedicated account with a frozen strategy.

No exchange client, credential access or order submission. The caller supplies
the complete private account snapshot. A public tape match is never a private
fill. A private maker fill on a public miss is still part of the sample.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256

from .account_audit import AccountEvidence, compare, keyed, number
from .cash_observations import available
from .config import ALLOWED_PROD_HOSTS
from .lockbox import LockboxGrade, LockboxLedger
from .scaling import MarkoutMonitor
from .realized_capacity import cash_receipts
from .private_reservations import Reservation, reservations
from .shadow_orders import encode, instant, require
from .storage import WeatherStorage


def _now():
    return datetime.now(timezone.utc)


def candidate_order_id(grade: LockboxGrade, key: str) -> str:
    """Expected exchange echo for one specific pre-trade commitment."""
    payload = encode(["production", grade.lockbox_id, grade.config_hash, key])
    return "kwp-" + sha256(payload.encode()).hexdigest()[:32]


def _digest(grade, records, receipts, observed, risk=(), confirmed=()):
    rows = sorted((asdict(r) for r in records), key=lambda r: r["fill_id"])
    return sha256(encode([asdict(grade), rows, receipts, observed, [asdict(r) for r in risk], confirmed]).encode()).hexdigest()


@dataclass(frozen=True, init=False)
class ExecutionProof:
    """An in-process comparison result, not a signed attestation or a trading permit."""
    fingerprint: str
    receipts: tuple[tuple[str, str, str, str], ...]
    confirmed_receipts: tuple[tuple[str, str, str, str], ...]
    observed: str
    orders: tuple[Reservation, ...]

    def __init__(self, ledger: LockboxLedger, storage: WeatherStorage, account: AccountEvidence,
                 grade: LockboxGrade, monitor: MarkoutMonitor):
        require(account.venue in {f"https://{h}/trade-api/v2" for h in ALLOWED_PROD_HOSTS},
                "Production account receipts required")
        for db in (ledger, storage):
            require(db.conn.in_transaction and db.conn.execute("PRAGMA query_only").fetchone()[0],
                    "Open both ledgers as read-only snapshots")
        require(grade.integrity_valid is True and grade.evidence_scope == "production_shadow"
                and grade == ledger.grade(grade.lockbox_id), "Grade differs from frozen ledger")
        state = ledger._order_state(grade.lockbox_id)
        require(state.account is not None and state.sweeps and state.head == grade.order_history_head
                and not grade.manual_fills and len(state.commitments) == grade.committed_orders,
                "Missing model-generated commitments")
        report, _ = compare(storage.conn, "production", account)
        require(report["matched"] and not report["warnings"], "Incomplete production reconciliation")
        records = monitor.records
        marks = keyed(storage.load_live_fill_markouts(trading_env="production", limit=-1), "fill_id")
        orders = keyed(account.orders, "order_id")
        fills = keyed(account.fills, "fill_id")
        settled = keyed(account.settlements, "ticker")
        require(fills and len(fills) == len(records) and set(marks) == set(fills) ==
                {r.fill_id for r in records}, "Execution sample omitted or added fills")
        candidates = {candidate_order_id(grade, k): k for k in state.commitments}
        resting = keyed(account.resting, "order_id")
        keyed(account.orders, "client_order_id")
        now = _now()
        observed = now.isoformat()
        receipts = cash_receipts(settled)
        require(set(settled) <= {f["ticker"] for f in fills.values()}, "Settlement without private fills")
        before = _digest(grade, records, receipts, observed)
        intent_times = {}
        for o in orders.values():
            require(o["client_order_id"] in candidates, "Order belongs to another candidate")
            key = candidates[o["client_order_id"]]
            q, committed = state.commitments[key]
            created, expires = instant(o["created_time"]), instant(q["expires"])
            # Empty cancellations also belong to the strategy sample. A fill
            # inside the planned interval cannot prove the actual order expired on time.
            for page in (o, resting[o["order_id"]]) if o["order_id"] in resting else (o,):
                require(isinstance(page.get("expiration_time"), str)
                        and instant(page["expiration_time"]) == expires
                        and isinstance(page.get("created_time"), str)
                        and instant(page["created_time"]) == created
                        and page.get("cancel_order_on_pause") is True
                        and page.get("post_only", True) is True and page.get("reduce_only", False) is False
                        and (page["status"] != "resting" or now < expires),
                        "Private order lifetime or instructions differ from committed model")
            require(committed <= created < expires and created <= now
                    and (o["ticker"], o["book_side"]) == (q["market_ticker"], q["side"])
                    and number(o["yes_price_dollars"]) == number(q["limit_price"])
                    and 0 < number(o["initial_count_fp"]) <= number(q["contracts"]),
                    "Private order differs from committed model decision")
            intent = storage.conn.execute("""SELECT * FROM order_intents WHERE trading_env='production'
                AND order_id=? AND client_order_id=?""", (o["order_id"], o["client_order_id"])).fetchone()
            require(intent and intent["state"] in ("SUBMITTED", "RECONCILED")
                    and intent["post_only"] == 1 and intent["reduce_only"] == 0
                    and "model_prob" in intent.keys() and intent["model_prob"] is not None
                    and number(intent["model_prob"]) == number(q["model_prob"])
                    and intent["series_ticker"] == q["series_ticker"] and intent["intent_key"] == key
                    and committed <= instant(intent["created_at"]) <= created,
                    "Missing or mistimed maker entry intent for committed model")
            intent_times[o["order_id"]] = intent["created_at"]
        confirmed, cancellations = available(storage.conn, receipts, orders, settled, now)
        risk = reservations(orders, intent_times, state.commitments, candidates, now, fills, cancellations)
        for r in records:
            f = fills[r.fill_id]
            o = orders[f["order_id"]]
            q, _ = state.commitments[candidates[o["client_order_id"]]]
            mark = marks[r.fill_id]
            require(f["is_taker"] is False and r.execution_time() == instant(f["created_time"])
                    and r.execution_time() < instant(q["expires"]) and r.execution_time() <= now
                    and (r.market_ticker, r.segment, r.side, r.station_icao)
                    == (q["market_ticker"], q["segment"], q["side"], q["station_icao"])
                    and number(r.model_prob) == number(q["model_prob"])
                    and number(r.fee_dollars) == number(f["fee_cost"])
                    and number(r.fill_price) == number(f["yes_price_dollars"])
                    and number(r.contracts) == number(f["count_fp"]),
                    "Fill outside the frozen order or recorded economics")
            require(all(mark.get(field) == getattr(r, field) for field in (
                "market_ticker", "segment", "side", "station_icao", "fill_ts", "model_prob",
                "fill_price", "contracts", "fee_dollars", "markout_1m",
                "markout_5m", "markout_5m_started_at", "markout_5m_observed_at",
                "markout_30m", "settlement_pnl_pc")), "Changed persisted execution measurement")
            payout = settled.get(r.market_ticker)
            if r.markout_5m_observed_at is not None:
                require(instant(r.markout_5m_observed_at) < instant(q["close_time"]),
                        "Post-close price is not a trading observation")
            if payout is None:
                require(r.settlement_pnl_pc is None, "Unverified settlement")
                continue
            result = payout["market_result"]
            official = state.settlements.get(r.market_ticker)
            yes, no = number(payout["yes_count_fp"]), number(payout["no_count_fp"])
            expected_cash = max(yes-no if result == "yes" else no-yes, 0)
            sign = 1 if r.side == "bid" else -1
            require(result in ("yes", "no") and (official is None or result == official["result"])
                    and number(payout["revenue_dollars"]) == expected_cash
                    and instant(q["close_time"]) <= instant(payout["settled_time"]) <= now
                    and r.settlement_pnl_pc == round(sign * (int(result == "yes") - r.fill_price), 5),
                    "Settlement result, cash or timing mismatch")
        require(before == _digest(grade, monitor.records, cash_receipts(settled), observed),
                "Execution sample changed during verification")
        object.__setattr__(self, "receipts", receipts)
        object.__setattr__(self, "confirmed_receipts", confirmed)
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "orders", risk)
        object.__setattr__(self, "fingerprint", _digest(grade, records, receipts, observed, risk, confirmed))

    def matches(self, grade, records):
        try:
            return self.fingerprint == _digest(grade, records, self.receipts, self.observed,
                                               self.orders, self.confirmed_receipts)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False
