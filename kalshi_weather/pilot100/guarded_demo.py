"""Authenticated demo stream with private orders confined to a local exchange."""
from dataclasses import asdict
import json
import time

from kalshi_weather.config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL
from kalshi_weather.kalshi_ws import LiveExecutionSupervisor
from kalshi_weather.safety import SafetyViolationError
from .checks import config_issues
from . import cost_evidence
from .demo import PilotTrader, require
from .demo_test import PaperExchange, isolated, preflight, verify_isolation


def start_feed(trader, settings, exchange):
    """Only the subscription handshake gets demo credentials. Cancellation stays local."""
    require(settings.trading_base_url == DEFAULT_DEMO_TRADING_BASE_URL
            and settings.safety.trading_env == "demo" and not settings.safety.live_production_confirmation
            and trader._stream_required and not trader._ready
            and trader.demo_client._api_key_id == "local-only", "Unsafe demo stream setup")

    def local_cancel(oid, tk):
        with exchange._lock:
            require(oid.startswith("shadow-") and exchange.orders.get(oid,{}).get("ticker")==tk,
                    "Not a local simulated order")
            return trader.demo_client.cancel_order(order_id=oid,market_ticker=tk)

    sup = LiveExecutionSupervisor(trading_base_url=settings.trading_base_url,
            safety_limits=trader.settings.safety, api_key_id=settings.api_key_id.get_secret_value(),
            private_key_path=settings.private_key_path, cancel_order_fn=local_cancel)
    trader.ws_supervisor = sup
    tickers = []
    for series in trader.storage.get_active_series_tickers():
        if series.startswith(("KXHIGH","KXLOWT")):
            tickers.extend(m["ticker"] for m in trader.demo_public.list_markets(
                series_ticker=series,status="open",limit=200,max_pages=1))
    tickers = list(dict.fromkeys(tickers))
    require(tickers, "No demo temperature market found")
    seen = set()
    def observe(data):
        if data.get("type")=="orderbook_snapshot":
            seen.add(data["msg"]["market_ticker"])
    sup.ws_client.on_raw_event = observe
    sup.start(market_tickers=tickers)
    until = time.monotonic()+15
    while time.monotonic()<until:
        if len(seen)==len(tickers) and sup.get_live_mids():
            break
        time.sleep(.05)
    require(len(seen)==len(tickers) and sup.get_live_mids(),"Incomplete guarded demo subscription")
    return dict(subscribed=len(tickers), snapshots=len(seen), two_sided=len(sup.get_live_mids()))


class Rehearsal(cost_evidence.VerifiedPricing, PilotTrader):
    """Simulated orders with the cost experiment's weather and decision receipts."""


def run():
    settings = BotSettings()
    report, working = preflight(settings)
    with isolated(settings) as cfg:
        exchange = PaperExchange()
        with Rehearsal(cfg,require_stream=True) as trader:
            cost_evidence.initialize(trader.storage.conn)
            report["shared_account_block"] = verify_isolation(trader,exchange,working)
            report["isolated_config_issues"] = config_issues(cfg)
            report["feed"] = start_feed(trader,settings,exchange)
            guard = trader.ws_supervisor
            summary = trader.run_cycle()
            require(summary.markets_evaluated>0,"No eligible demo markets evaluated")
            report["cycle"] = asdict(summary)
            report["verified_decisions"] = len(cost_evidence.verify(trader.storage.conn))
            report["cutoff_replay_checked"] = bool(trader._cost_snapshot)
            report["simulated_requests"] = len(exchange.requests)
            report["reserved_after_cycle"] = float(sum(trader._risk.values()))
            report["guard_before_disconnect"] = guard.stats()
            report["resting_before_disconnect"] = len(trader.demo_client.list_orders())
            guard.stop(join_timeout=6.)
            report["guard_after_disconnect"] = guard.stats()
            report["resting_after_disconnect"] = len(trader.demo_client.list_orders())
            require(not report["resting_after_disconnect"] and not guard.get_live_mids()
                    and not guard.stats()["unresolved_cancels"], "Simulated exposure still resting after stop")
            try:
                guard.protection.require_account()
            except SafetyViolationError:
                report["disconnected_account_blocked"]=True
            else:
                raise RuntimeError("Disconnected account could still dispatch")
            report["cancellation_exercised"] = guard.stats()["confirmed_cancels"]>0
            report["simulated_only"]=True
    return report


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
