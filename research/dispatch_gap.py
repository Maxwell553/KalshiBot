"""Drop depth while the local signing routine runs. All requests use mock transport."""
from pathlib import Path
from pydantic import SecretStr
from tempfile import TemporaryDirectory
import asyncio
import json
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from kalshi_weather.config import BotSettings, DEFAULT_DEMO_TRADING_BASE_URL
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.pilot100.demo_test import PaperExchange
from kalshi_weather.safety import OrderSafetyContext, SafetyViolationError


def ready(sup,ticker):
    async def inject():
        for i,ch in enumerate(("orderbook_delta","trade","ticker","fill","user_orders"),1):
            await sup.ws_client._dispatch_message(dict(type="subscribed",msg=dict(channel=ch,sid=i)))
        await sup.ws_client._dispatch_message(dict(type="orderbook_snapshot",sid=1,seq=1,
            sending_ts_ms=int(time.time()*1000),msg=dict(market_ticker=ticker,yes=[[10,3]],no=[[78,8]])))
    asyncio.run(inject())
    sup.protection.reconcile(sup.protection.account_epoch(),[])
    sup.require_healthy(ticker)


def probe():
    with TemporaryDirectory() as tmp:
        key = Path(tmp)/"local.pem"
        key.write_bytes(Ed25519PrivateKey.generate().private_bytes(Encoding.PEM,PrivateFormat.PKCS8,NoEncryption()))
        cfg = BotSettings()
        if (cfg.trading_base_url!=DEFAULT_DEMO_TRADING_BASE_URL or cfg.safety.trading_env!="demo"
                or cfg.safety.live_production_confirmation):
            raise ValueError("Unarmed demo profile required")
        cfg = cfg.model_copy(update=dict(api_key_id=SecretStr("local-only"),
                 private_key_path=key,db_path=Path(tmp)/"demo.sqlite"))
        cfg.strategy.enable_ws_toxic_guard=True
        ticker="KXHIGHNY-26DEC17-T50"
        with DemoTrader(cfg) as trader:
            exchange=PaperExchange()
            exchange.attach(trader)
            ready(trader.ws_supervisor,ticker)
            sign=trader.demo_client._auth_headers
            def lose(method,path):
                headers=sign(method,path)
                if method=="POST":
                    trader.ws_supervisor.ws_client._lose_protection()
                return headers
            trader.demo_client._auth_headers=lose
            blocked=None
            try:
                trader._submit_order_idempotent(ticker=ticker,series_ticker="KXHIGHNY",side="ask",contracts=1,
                    yes_price=.20,post_only=True,safety_ctx=OrderSafetyContext(1,.8,0,0,0),
                    cycle_bucket="sim",expiration_time=int(time.time())+300)
            except SafetyViolationError as exc:
                blocked=str(exc)
            return dict(local_posts_after_disconnect=len(exchange.requests),block=blocked,
                        states=[r[0] for r in trader.storage.conn.execute("select state from order_intents")],
                        network_writes=0, live_authorized=False)


if __name__=="__main__":
    print(json.dumps(probe(),indent=2))
