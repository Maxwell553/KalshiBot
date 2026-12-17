"""Authenticated demo preflight plus an isolated $100 order transport using current demo books."""
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import formatdate
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
import threading

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from pydantic import SecretStr

from .checks import config_issues

from kalshi_weather.config import BotSettings
from kalshi_weather.safety import SafetyViolationError
from .demo import PilotTrader, demo_settings, require
from .repair import demo_client


class PaperExchange:
    """In-process only. Public pricing and weather remain on their usual read paths."""
    def __init__(self, *, max_contracts=1):
        self.max_contracts = max_contracts
        self._lock = threading.RLock()
        self.orders = {}
        self.requests = []
        self.cash = "100.00"
        self.positions = []
        self.fills = []
        self.archive = {"orders": [], "fills": []}
        self.settlements = []

    def handle(self, request):
        with self._lock:
            return self._handle(request)

    def _handle(self, request):
        path = request.url.path.removeprefix("/trade-api/v2")
        body = json.loads(request.content) if request.content else {}
        if request.method == "GET":
            for name, rows in self.archive.items():
                if path == "/historical/"+name:
                    return httpx.Response(200, json={name: rows, "cursor": ""})
            if path == "/exchange/status":
                return httpx.Response(200, headers={"Date":formatdate(usegmt=True)}, json={
                    "exchange_active":True, "trading_active":True,
                    "exchange_index_statuses":[dict(exchange_index=0,exchange_active=True,trading_active=True)]})
            if path == "/portfolio/balance":
                return httpx.Response(200, json={"balance_dollars": self.cash, "portfolio_value_dollars": "0"})
            if path == "/portfolio/orders":
                status = request.url.params.get("status")
                return httpx.Response(200, json={"orders": [o for o in self.orders.values()
                                      if not status or o["status"] == status], "cursor": ""})
            for name, key, items in [("positions","market_positions",self.positions),
                                     ("fills","fills",self.fills), ("settlements","settlements",self.settlements)]:
                if path == "/portfolio/"+name:
                    return httpx.Response(200, json={key: items, "cursor": ""})
        if request.method == "POST" and path == "/portfolio/events/orders":
            count = Decimal(body["count"])
            require(count == int(count) and 1 <= count <= self.max_contracts
                    and body["post_only"] is True and body["side"] == "ask"
                    and body["time_in_force"] == "good_till_canceled" and body["cancel_order_on_pause"]
                    and time.time() < body["expiration_time"] <= int(time.time())+900,
                    "Unexpected simulated request")
            self.requests.append(body)
            oid = f"shadow-{len(self.orders)+1}"
            order = dict(order_id=oid, ticker=body["ticker"], client_order_id=body["client_order_id"],
                         status="resting", book_side="ask", side="yes", action="sell",
                         expiration_time=datetime.fromtimestamp(body["expiration_time"],timezone.utc).isoformat(),
                         maker_fees_dollars="0", taker_fees_dollars="0", subaccount_number=0,
                         cancel_order_on_pause=body["cancel_order_on_pause"],
                         created_time=datetime.now(timezone.utc).isoformat(), initial_count_fp=body["count"],
                         remaining_count_fp=body["count"], fill_count_fp="0.00", yes_price_dollars=body["price"])
            self.orders[oid] = order
            return httpx.Response(201, json=dict(
                order_id=oid, client_order_id=body["client_order_id"], ts_ms=int(time.time()*1000),
                fill_count=order["fill_count_fp"], remaining_count=order["remaining_count_fp"],
            ))
        if request.method == "DELETE":
            batch = path.endswith("/batched")
            ids = [o["order_id"] for o in body["orders"]] if batch else [path.rsplit("/",1)[1]]
            results = []
            for oid in ids:
                order = self.orders[oid]
                results.append(dict(order_id=oid, client_order_id=order["client_order_id"],
                                    reduced_by=order["remaining_count_fp"], ts_ms=int(time.time()*1000)))
                order.update(status="canceled", remaining_count_fp="0.00")
            return httpx.Response(200, json={"orders":results} if batch else results[0])
        raise RuntimeError("Unexpected request inside isolated demo")

    def attach(self, trader):
        trader.demo_client._client.close()
        trader.demo_client._client = httpx.Client(transport=httpx.MockTransport(self.handle))
        trader.demo_client._min_interval = 0  # Only the in-memory private transport.


@contextmanager
def isolated(settings):
    """Never give the simulated order client an actual account signing key."""
    with TemporaryDirectory(prefix="pilot-demo-") as tmp:
        path = Path(tmp)/"isolated.sqlite"
        with closing(sqlite3.connect(settings.db_path.resolve().as_uri()+"?mode=ro", uri=True)) as src, \
                closing(sqlite3.connect(path)) as dst:
            src.backup(dst, pages=2048, sleep=.05)
            # Clear only the private, disposable copy. Never reset the shared ledger.
            dst.execute("DROP TABLE IF EXISTS order_price_changes")
            dst.execute("DROP TABLE IF EXISTS demo_mirror_inputs")
            dst.execute("DROP TABLE IF EXISTS demo_cancel_receipts")
            for table in ("demo_orders", "demo_fills", "demo_settlements", "demo_account_snapshots",
                          "trade_decisions", "live_fill_markouts", "shadow_account_snapshots", "order_intents"):
                dst.execute("DELETE FROM "+table)
            dst.commit()
        cfg = demo_settings(settings, path)
        key = Path(tmp)/"simulation.pem"
        key.write_bytes(Ed25519PrivateKey.generate().private_bytes(
            Encoding.PEM,PrivateFormat.PKCS8,NoEncryption()))
        yield cfg.model_copy(update={"api_key_id":SecretStr("local-only"),"private_key_path":key})


def preflight(settings):
    with demo_client(settings) as client:
        balance = client.get_balance()
        positions = client.get_positions()
        working = client.list_orders()
        active = client.is_trading_active(require_fresh=True)
        require(active, "Demo exchange paused")
        report = dict(demo_account=dict(cash=balance.balance_dollars, value=balance.portfolio_value_dollars,
                                       positions=len(positions), resting=len(working), active=active),
                      exchange_writes=0, execution="local simulation on demo quotes")
        report["shared_config_issues"] = config_issues(settings)
        report["live_authorized"] = False
        report["runtime_guard_verified"] = False
        return report, working


def verify_isolation(trader, exchange, working):
    # Feed a copy of actual open orders to the mock before running any cycle.
    # No credentials or live client are necessary to reject foreign activity.
    exchange.attach(trader)
    if working:
        exchange.orders = {o["order_id"]:dict(o) for o in working}
        try:
            trader._reconcile_account()
        except SafetyViolationError as exc:
            require(str(exc).endswith("Foreign account orders"), "Unexpected demo preflight failure")
            return "Foreign account orders"
        else:
            raise RuntimeError("Pilot accepted shared account")
        finally:
            exchange.orders = {}
    return "No resting orders observed"


def run():
    settings = BotSettings()
    report, working = preflight(settings)
    with isolated(settings) as cfg:
        exchange = PaperExchange()
        with PilotTrader(cfg) as trader:
            report["shared_account_block"] = verify_isolation(trader,exchange,working)
            report["isolated_config_issues"] = config_issues(cfg)
            summary = trader.run_cycle()
            require(summary.markets_evaluated > 0, "No demo markets evaluated")
            report["cycle"] = asdict(summary)
            report["simulated_quotes"] = [dict(ticker=r["ticker"], price=r["price"],
                                                expires=r["expiration_time"]) for r in exchange.requests]
            report["simulated_risk"] = float(sum(trader._risk.values()))
        with PilotTrader(cfg) as restarted:
            exchange.attach(restarted)
            restarted._reconcile_account()
            report["after_restart_risk"] = float(sum(restarted._risk.values()))
            require(report["after_restart_risk"] == report["simulated_risk"], "Restart mismatch")
            restarted.settings.safety.kill_switch = True
            try:
                restarted.run_cycle()
            except SafetyViolationError:
                pass
            else:
                raise RuntimeError("Kill switch failed")
            report["resting_after_stop"] = len(restarted.demo_client.list_orders())
            require(not report["resting_after_stop"], "Simulated orders remain after stop")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
