"""Signed account reads over an in-memory HTTP transport. No real API access."""
from base64 import b64decode
from datetime import datetime
from email.utils import formatdate
import json

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from pydantic import SecretStr

from kalshi_weather import account_review as review, cli
from kalshi_weather.config import (BotSettings, SafetyLimits, LIVE_PRODUCTION_CONFIRM_PHRASE,
                                   DEFAULT_DEMO_TRADING_BASE_URL, DEFAULT_PUBLIC_MARKET_DATA_BASE_URL)
from kalshi_weather.safety import SafetyViolationError
from kalshi_weather.storage import WeatherStorage
from pilot_sweep_fixture import AFTER
from test_execution_proof import paired


@pytest.fixture
def harness(tmp_path, monkeypatch):
    key = Ed25519PrivateKey.generate()
    pem = tmp_path/"local.pem"
    pem.write_bytes(key.private_bytes(Encoding.PEM,PrivateFormat.PKCS8,NoEncryption()))
    settings = BotSettings(_env_file=None,db_path=tmp_path/"local.db",api_key_id=SecretStr("unit-test-id"),
        private_key_path=pem,trading_base_url=DEFAULT_DEMO_TRADING_BASE_URL,
        safety=SafetyLimits(_env_file=None,kill_switch=False,kill_switch_file=tmp_path/"stop",
                           trading_env="demo",live_production_confirmation=""))
    with WeatherStorage(settings.db_path):
        pass
    calls = []
    def response(request):
        assert request.method == "GET" and not request.content
        assert str(request.url).startswith(settings.trading_base_url+"/")
        path = request.url.path
        calls.append(path)
        assert request.headers["kalshi-access-key"] == "unit-test-id"
        key.public_key().verify(b64decode(request.headers["kalshi-access-signature"]),
            (request.headers["kalshi-access-timestamp"]+"GET"+path).encode())
        return harness_reply[0](path.removeprefix("/trade-api/v2"),request.url.params)
    harness_reply = [lambda path,params: reply(path)]
    transport = httpx.MockTransport(response)
    monkeypatch.setattr(httpx.Client,"_transport_for_url",lambda self,url:transport)
    monkeypatch.setattr(review.ReviewClient,"_pace",lambda self:None)
    monkeypatch.setattr(cli,"BotSettings",lambda:settings)
    return settings,calls,harness_reply


def reply(path, rows=None, cursor="", **headers):
    field = path.rsplit("/",1)[1]
    if field == "positions":
        field = "market_positions"
    return httpx.Response(200,json={field:rows or [],"cursor":cursor},
                          headers={"date":formatdate(usegmt=True)} | headers)


def test_default_command_remains_offline_and_demo_review_never_unlocks(harness, capsys):
    settings,calls,_ = harness
    assert cli.main(["graduation-status"]) == 0 and not calls
    assert json.loads(capsys.readouterr().out)["account_review"] is None
    assert cli.main(["graduation-status","--verify-account","demo"]) == 0
    data=json.loads(capsys.readouterr().out)
    audit=data["account_review"]
    assert audit["completed"] and audit["pages"] == len(calls) == 14
    assert not audit["executions_verified"] and not data["live_authorized"]
    assert audit["matching_scans"] == 2 and data["recommended_max_bankroll_dollars"] == 0
    with WeatherStorage(settings.db_path,read_only=True) as st:
        assert st.conn.execute("SELECT count(*) FROM demo_orders").fetchone()[0] == 0


@pytest.mark.parametrize("method,path", [("POST","/portfolio/orders"),("DELETE","/portfolio/orders"),
    ("PATCH","/portfolio/fills"),("GET","/portfolio/balance"),("GET","/historical/orders?extra=1"),
    ("GET","/portfolio/../portfolio/account"),("GET","https://example.org")])
def test_unapproved_operation_is_never_signed_or_dispatched(harness,method,path):
    settings,calls,_=harness
    with review.ReviewClient(settings,"demo") as client:
        with pytest.raises(SafetyViolationError):
            client._auth_headers(method,path)
        with pytest.raises(SafetyViolationError):
            client._request_json(method,path)
        with pytest.raises(SafetyViolationError):
            client._client.request("DELETE",client.base_url+"/portfolio/orders")
    assert not calls


@pytest.mark.parametrize("fault",["wrong_env","stop","no_confirmation","wrong_host","unselected"])
def test_bad_authority_fails_before_get(harness,fault):
    settings,calls,_=harness
    env="demo"
    if fault=="wrong_env":
        env="production"
    if fault=="stop":
        settings.safety.kill_switch=True
    if fault=="no_confirmation":
        env=settings.safety.trading_env="production"
        settings.trading_base_url=DEFAULT_PUBLIC_MARKET_DATA_BASE_URL
    if fault=="wrong_host":
        settings.trading_base_url=DEFAULT_PUBLIC_MARKET_DATA_BASE_URL
    if fault=="unselected":
        assert cli.main(["graduation-status","--verify-account","production"]) == 2
    else:
        with pytest.raises((SafetyViolationError,review.ReviewError)):
            review.read_history(settings,env)
    assert not calls


def test_paginated_history_is_reconciled_once_even_at_boundary(harness):
    settings,_,stub=harness
    def pages(path,params):
        if path=="/portfolio/orders" and not params.get("status"):
            return reply(path,[dict(order_id="shared")])
        if path=="/historical/orders":
            if not params.get("cursor"):
                return reply(path,[dict(order_id="shared")],"page2")
            assert params["cursor"]=="page2"
            return reply(path,[dict(order_id="old")])
        if path=="/historical/fills":
            return reply(path,[dict(fill_id="old-loss")])
        return reply(path)
    stub[0]=pages
    account,summary=review.read_history(settings,"demo")
    assert sorted(r["order_id"] for r in account.orders) == ["old","shared"]
    assert account.fills == [dict(fill_id="old-loss")]
    assert summary["tiers"]["orders"]==dict(recent=1,archived=2,overlapping=1)


@pytest.mark.parametrize("fault",["cache","old","error","changed","redirect","cursor","conflict","late_stop"])
def test_failed_or_unstable_reads_are_redacted_and_block(harness,capsys,fault):
    settings,calls,stub=harness
    def read(path,params):
        if fault=="conflict" and path=="/portfolio/orders" and not params.get("status"):
            return reply(path,[dict(order_id="x",price=.9)])
        if path=="/historical/orders":
            if fault=="cache": return reply(path,age="30")
            if fault=="old": return reply(path,date=formatdate(1,usegmt=True))
            if fault=="error": return httpx.Response(403,text="secret diagnostic")
            if fault=="redirect": return httpx.Response(302,headers={"location":"https://example.org"})
            if fault=="cursor": return reply(path,cursor="repeat")
            if fault=="conflict": return reply(path,[dict(order_id="x",price=.1)])
            if fault=="changed" and len(calls)>7: return reply(path,[dict(order_id="late")])
            if fault=="late_stop": settings.safety.kill_switch=True
        return reply(path)
    stub[0]=read
    assert cli.main(["graduation-status","--verify-account","demo"]) == 2
    raw=capsys.readouterr().out
    data=json.loads(raw)
    assert "unit-test-id" not in raw and "secret diagnostic" not in raw
    assert data["account_review"]["blocker"] and not data["account_review"]["completed"]
    assert not data["live_authorized"] and not data["gate2"]["metrics"]["executions_verified"]


def test_full_command_matches_signed_history_to_separate_frozen_database(
        harness,paired,capsys,monkeypatch):
    settings,calls,stub=harness
    ledger,st,api,grade,mon=paired
    settings.db_path=st.db_path
    settings.safety.trading_env="production"
    settings.safety.live_production_confirmation=LIVE_PRODUCTION_CONFIRM_PHRASE
    settings.trading_base_url=DEFAULT_PUBLIC_MARKET_DATA_BASE_URL
    monkeypatch.setattr(review,"_utc_now",lambda:datetime.fromisoformat(AFTER))
    def read(path,params):
        if path=="/portfolio/orders" and not params.get("status"):
            return reply(path,api.orders[1:])
        if path=="/historical/orders": return reply(path,api.orders[:1])
        if path=="/portfolio/fills": return reply(path,api.fills[1:])
        if path=="/historical/fills": return reply(path,api.fills[:1])
        if path=="/portfolio/settlements": return reply(path,api.settlements)
        return reply(path)
    stub[0]=read
    args=["graduation-status","--verify-account","production","--lockbox-id",grade.lockbox_id,
          "--lockbox-db",str(ledger.db_path)]
    assert cli.main(args) == 0
    out=json.loads(capsys.readouterr().out)
    assert out["account_review"]["executions_verified"] and len(calls)==14
    assert out["gate2"]["metrics"]["executions_verified"]
    assert out["measured_five_minute_gross_per_contract"]==.02
    assert not out["live_authorized"] and out["current_stage"]=="SHADOW_ONLY"
    assert out["recommended_max_bankroll_dollars"]==0
    api.fills.pop(0)
    assert cli.main(args)==2
    out=json.loads(capsys.readouterr().out)
    assert not out["account_review"]["executions_verified"]
    assert out["account_review"]["reconciliation"]["errors"]["missing_exchange_fill"]==1


@pytest.mark.parametrize("oid", ["", "../orders", "x?token=abc", "ABC", "0"*32, None,
                                  "00000000-0000-0000-0000-000000000000?evil"])
def test_detail_lookup_never_interpolates_noncanonical_id(oid):
    from research.demo_cancel_audit import detail_path
    with pytest.raises(ValueError):
        detail_path(oid)


def test_individual_cancellation_lookup_leaves_404_unresolved(harness):
    from research.demo_cancel_audit import inspect
    settings,calls,stub=harness
    ids=[f"00000000-0000-0000-0000-00000000000{i}" for i in range(3)]
    with WeatherStorage(settings.db_path) as st:
        for oid in ids:
            st.upsert_demo_order(dict(order_id=oid,client_order_id="test",market_ticker="KXHIGH-X",
                side="ask",price=.2,count=1,status="canceled"))
    def read(path,params):
        if path.startswith("/portfolio/orders/"):
            oid = path.rsplit("/",1)[1]
            if oid == ids[0]: return httpx.Response(404)
            order=dict(order_id=oid,ticker="KXHIGH-X",client_order_id="test",status="canceled",
                       book_side="ask",fill_count_fp="0",remaining_count_fp="0",maker_fees_dollars="0",
                       taker_fees_dollars="0",initial_count_fp="1",yes_price_dollars=".2" if oid==ids[1] else ".3")
            return httpx.Response(200,json=dict(order=order),headers={"date":formatdate(usegmt=True)})
        return reply(path)
    stub[0]=read
    report=inspect(settings)
    assert report["individual_gets"] == 3 and report["changed_records"]==0
    assert report["observations"]["local_only"] == dict(unresolved_404=1,
        matching_empty_cancellation=1,different_terms=1)
    assert not any(oid in json.dumps(report) for oid in ids)
    assert len(calls)==17
