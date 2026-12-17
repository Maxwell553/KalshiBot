"""Opt-in, GET-only account review for graduation-status. Never submits an order.

Read both Kalshi history tiers twice and retain the complete sample, including
cancellations and commitments that lost queue position in the paper simulation.
"""
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
import time

from .account_audit import AccountEvidence, compare, keyed, number, timestamp
from .config import BotSettings
from .execution_proof import ExecutionProof
from .kalshi_demo import KalshiDemoClient
from .safety import SafetyGuard, SafetyViolationError


class ReviewError(ValueError):
    """Fixed public diagnostic, never an exchange payload or credential."""


class ReviewHTTPError(ReviewError):
    def __init__(self, status):
        self.status = status
        super().__init__(f"Account GET returned HTTP {status}")


class ReviewClient(KalshiDemoClient):
    _paths = frozenset({"/portfolio/orders", "/portfolio/fills", "/portfolio/settlements",
                        "/portfolio/positions", "/historical/orders", "/historical/fills"})

    def __init__(self, settings: BotSettings, expected_env: str):
        if (expected_env not in ("demo", "production") or settings.safety.trading_env != expected_env
                or (expected_env == "demo" and settings.safety.live_production_confirmation.strip())):
            raise ReviewError("Requested account and configured environment disagree")
        guard = SafetyGuard(settings.trading_base_url, settings.safety)
        guard.assert_startup_safe()
        if not settings.api_key_id or not settings.private_key_path:
            raise ReviewError("No credentials configured for account review")
        super().__init__(trading_base_url=settings.trading_base_url,
                         api_key_id=settings.api_key_id.get_secret_value(),
                         private_key_path=settings.private_key_path, safety_guard=guard,
                         timeout_seconds=8, min_request_interval_seconds=.2)
        self._origin = self.base_url
        self._client.event_hooks["request"].append(self._check_dispatch)
        self.pages = 0

    def _auth_headers(self, method, endpoint_path):
        if method != "GET" or endpoint_path not in self._paths:
            raise SafetyViolationError("Only approved read paths may be signed")
        self.safety_guard.assert_venue(self._origin)
        return super()._auth_headers(method, endpoint_path)

    def _check_dispatch(self, request):
        self.safety_guard.assert_startup_safe()
        self.safety_guard.assert_venue(self._origin)
        url = str(request.url.copy_with(query=None))
        if (request.method != "GET" or self.base_url != self._origin or request.content
                or url not in {self._origin+p for p in self._paths}):
            raise SafetyViolationError("Account review accepts only portfolio and history reads")

    def _request_json(self, method, endpoint_path, *, params=None, **kwargs):
        if method != "GET" or endpoint_path not in self._paths or kwargs:
            raise SafetyViolationError("Operation outside the account review")
        self._pace()
        self.safety_guard.assert_startup_safe()
        self.safety_guard.assert_venue(self._origin)
        if self._origin != self.base_url:
            raise SafetyViolationError("Review venue changed")
        headers = self._auth_headers("GET", endpoint_path)
        started = time.monotonic()
        response = self._client.get(self._origin+endpoint_path, params=params, headers=headers,
                                    follow_redirects=False)
        self.pages += 1
        if response.status_code != 200:
            raise ReviewHTTPError(response.status_code)
        server = parsedate_to_datetime(response.headers["date"])
        if (server.tzinfo is None or not 0 <= time.monotonic()-started < 8
                or not -1 <= time.time()-server.timestamp() <= 8 or response.headers.get("age","0") != "0"):
            raise ReviewError("Stale account history page")
        return response.json()

    def snapshot(self):
        return _snapshot(self)


def _snapshot(client):
    account = AccountEvidence.fetch(client)
    counts = {}
    for name, key in (("orders", "order_id"), ("fills", "fill_id")):
        history = client._paginate_cursor("/historical/"+name, result_key=name,
                                        base_params={"limit": 200})
        live = keyed(getattr(account,name), key)
        archived = keyed(history, key)
        overlap = live.keys() & archived.keys()
        if any(live[k] != archived[k] for k in overlap):
            raise ReviewError("Recent and archived account receipts disagree")
        counts[name] = dict(recent=len(live), archived=len(archived), overlapping=len(overlap))
        account = replace(account, **{name:list((archived | live).values())})
    return account, counts


def _inventory(account):
    # Prices can change between scans. The position quantity must not.
    return (keyed(account.orders,"order_id"), keyed(account.fills,"fill_id"),
            keyed(account.settlements,"ticker"), keyed(account.resting,"order_id"),
            {k:number(v["position_fp"], signed=True)
             for k,v in keyed(account.positions,"ticker").items()}, account.venue)


def stable_history(client):
    """Reject incomplete archive handoffs and activity across either scan."""
    start = time.monotonic(), time.time()
    first, counts = _snapshot(client)
    original = _inventory(first)
    second, repeated = _snapshot(client)
    if counts != repeated or original != _inventory(second):
        raise ReviewError("Account changed between history reads")
    if not (0 <= time.monotonic()-start[0] <= 60 and 0 <= time.time()-start[1] <= 60):
        raise ReviewError("Account review exceeded the 60-second snapshot window")
    return second, counts


def read_history(settings, expected_env):
    with ReviewClient(settings, expected_env) as client:
        second, counts = stable_history(client)
        client.safety_guard.assert_startup_safe()
        client.safety_guard.assert_venue(client.base_url)
        return second, dict(environment=expected_env, pages=client.pages, matching_scans=2,
                            tiers=counts, exchange_writes=0, observed_at=datetime.now(timezone.utc).isoformat())


def _utc_now():
    return datetime.now(timezone.utc)


def settled_cash(account):
    """Net credited on completed contracts. Do not count open marks or deposits."""
    fees = net = Decimal(0)
    latest = None
    for s in account.settlements:
        yes, no, yc, nc, cost, payout = (number(s[k]) for k in ("yes_count_fp","no_count_fp",
            "yes_total_cost_dollars","no_total_cost_dollars","fee_cost","revenue_dollars"))
        result = s["market_result"]
        if result not in ("yes","no") or payout != max(0, yes-no if result=="yes" else no-yes):
            raise ReviewError("Non-binary or inconsistent settlement cash")
        t = timestamp(s["settled_time"]).astimezone(timezone.utc)
        if t > _utc_now():
            raise ReviewError("Future settlement timestamp")
        latest = max(latest, t) if latest else t
        fees += cost
        net += payout + min(yes,no) - yc - nc - cost
    return dict(settlements=len(account.settlements), latest_utc=latest.isoformat() if latest else None,
                fees_dollars=str(fees), net_dollars=str(net))


def cancellation_gaps(account, storage, env):
    """Summarize unmatched terminal rows without ever changing their identities."""
    remote = keyed(account.orders, "order_id")
    local = keyed(storage.conn.execute(
        "SELECT * FROM demo_orders WHERE trading_env=?", (env,)), "order_id")
    intents = {r[0] for r in storage.conn.execute(
        "SELECT order_id FROM order_intents WHERE trading_env=?", (env,))}
    def describe(left, right, exchange):
        absent = [left[k] for k in left.keys()-right.keys()]
        clients = {r["client_order_id"] for r in right.values() if r["client_order_id"]}
        days = sorted(timestamp(r["created_time" if exchange else "created_at"]).astimezone(
            timezone.utc).date().isoformat() for r in absent)
        fees = sum((number(r["maker_fees_dollars"]) + number(r["taker_fees_dollars"]) if exchange
                    else number(r["fee_dollars"]) for r in absent), Decimal(0))
        return dict(count=len(absent), fees_dollars=str(fees),
                    matching_client_ids=sum(r["client_order_id"] in clients for r in absent),
                    with_intents=sum(r["order_id"] in intents for r in absent),
                    first_created_utc=days[0] if days else None, last_created_utc=days[-1] if days else None)
    return dict(local_only=describe(local, remote, False), exchange_only=describe(remote, local, True))


def reconcile_history(account, summary, storage, ledger, grade, monitor):
    env = summary["environment"]
    report, _ = compare(storage.conn, env, account)
    summary.update(reconciliation=report, executions_verified=False)
    if not report["matched"]:
        raise ReviewError("Local and exchange account records disagree")
    summary["settled_cash"] = settled_cash(account)
    if report["warnings"]:
        summary["empty_cancellations"] = cancellation_gaps(account, storage, env)
        raise ReviewError("Unmatched order history remains, including empty cancellations")
    if env == "demo":
        return None
    if grade is None:
        raise ReviewError("No frozen candidate selected")
    proof = ExecutionProof(ledger, storage, account, grade, monitor)
    summary["executions_verified"] = True
    return proof


def verify_account(settings, expected_env, storage, ledger, grade, monitor):
    """Consume the authenticated reads here. No file or caller-supplied approval flag."""
    summary = dict(environment=expected_env, exchange_writes=0, executions_verified=False,
                   completed=False, live_authorized=False)
    try:
        if expected_env == "production" and (grade is None or grade.integrity_valid is not True
                or grade.evidence_scope != "production_shadow"):
            raise ReviewError("Production review requires a specific intact frozen candidate")
        account, history = read_history(settings, expected_env)
        summary.update(history)
        proof = reconcile_history(account, summary, storage, ledger, grade, monitor)
        summary["completed"] = True
        return summary, proof
    except ReviewError as exc:
        summary["blocker"] = str(exc)
    except Exception as exc:
        # A failed response may contain raw exchange details or local key paths.
        summary["blocker"] = f"Account verification failed ({type(exc).__name__})"
    return summary, None
