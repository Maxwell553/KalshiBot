"""Two independent pilot processes simulated by separate SQLite and HTTP clients."""
from contextlib import contextmanager
from contextlib import closing
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from kalshi_weather.pilot100.demo import PilotTrader
from kalshi_weather.safety import SafetyViolationError
from test_pilot100_demo import pilot, settings, proposal, TK


OTHER = TK.rsplit("-",1)[0]+"-T51"


def submit(trader,ticker=TK,bucket="first"):
    return trader._submit_order_idempotent(**proposal(ticker=ticker,cycle_bucket=bucket))


@contextmanager
def peer(first, ex, *, settings=None):
    with PilotTrader(settings or first.settings) as second:
        ex.attach(second)
        second.demo_public.get_market = first.demo_public.get_market
        second._region = first._region
        second._cycle_terms = first._cycle_terms.copy()
        second._cycle_weather = first._cycle_weather.copy()
        second._reconcile_account()
        yield second


@pytest.mark.parametrize("ticker", [OTHER, TK])
def test_second_worker_cannot_spend_acknowledged_risk_twice(pilot,ticker):
    first,ex=pilot
    first.settings.safety.max_open_exposure_dollars=1
    with peer(first,ex) as second:
        submit(first)
        with pytest.raises(SafetyViolationError):
            submit(second,ticker,"second")
        assert len(ex.requests)==1 and not second._ready
        second._reconcile_account()
        assert second._risk=={TK:Decimal(".8")}
        with pytest.raises(SafetyViolationError):
            submit(second,ticker,"third")
        assert len(ex.requests)==1


def test_order_in_another_worker_during_quote_refresh(pilot,monkeypatch):
    first,ex=pilot
    first.settings.safety.max_daily_loss_dollars=1
    with peer(first,ex) as second:
        read=second.demo_public.get_market
        def delayed(tk):
            submit(first)
            return read(tk)
        monkeypatch.setattr(second.demo_public,"get_market",delayed)
        with pytest.raises(SafetyViolationError):
            submit(second,OTHER,"delayed")
        assert len(ex.requests)==1 and not second._ready
        assert not first.storage.get_pending_order_intents()


def test_reduced_limit_during_signing_blocks_post(pilot,monkeypatch):
    trader,ex=pilot
    submit(trader)
    sign=trader.demo_client._auth_headers
    def tightened(method,path):
        if method=="POST":
            trader.settings.safety.max_daily_loss_dollars=1
        return sign(method,path)
    monkeypatch.setattr(trader.demo_client,"_auth_headers",tightened)
    with pytest.raises(SafetyViolationError):
        submit(trader,OTHER,"tightened")
    assert len(ex.requests)==1 and not trader._ready


def test_malformed_immediate_readback_cannot_permit_more_orders(pilot,monkeypatch):
    trader,ex=pilot
    read=trader.demo_client.list_orders
    def inconsistent(**kw):
        rows=read(**kw)
        if kw.get("status")=="resting" and rows:
            rows[0]["maker_fees_dollars"]=".01"
        return rows
    monkeypatch.setattr(trader.demo_client,"list_orders",inconsistent)
    with pytest.raises(SafetyViolationError):
        submit(trader)
    assert len(ex.requests)==1 and not trader._ready
    assert trader.cancel_all_resting_orders().canceled==1


def test_cancel_during_signing_revokes_pending_claim(pilot, monkeypatch):
    first,ex=pilot
    with peer(first,ex) as second:
        submit(first)
        sign=first.demo_client._auth_headers
        def interleaved(method,path):
            if method=="POST":
                assert second.cancel_all_resting_orders().canceled==1
            return sign(method,path)
        monkeypatch.setattr(first.demo_client,"_auth_headers",interleaved)
        with pytest.raises(SafetyViolationError,match="revoked"):
            submit(first,OTHER,"interleaved")
        assert len(ex.requests)==1 and not first._ready
        assert not first.storage.get_pending_order_intents()
        first._reconcile_account()
        assert not first._risk


def test_busy_peer_leaves_orders_alone_unless_stopped(pilot):
    from kalshi_weather.pilot100 import worker
    first,ex=pilot
    with peer(first,ex) as second:
        submit(first)
        with worker.cycle(first._worker_path):
            with pytest.raises(worker.WorkerConflict):
                second.run_cycle()
            assert ex.orders["shadow-1"]["status"]=="resting"
            second.settings.safety.kill_switch=True
            with pytest.raises(SafetyViolationError,match="Kill switch"):
                second.run_cycle()
            assert ex.orders["shadow-1"]["status"]=="canceled"


def test_local_account_guard_spans_processes_and_releases_on_exit(pilot):
    import subprocess
    import sys
    from pathlib import Path
    from kalshi_weather.pilot100 import worker

    trader,ex=pilot
    child="""
import os, sqlite3, sys
from pathlib import Path
from kalshi_weather.pilot100 import worker
path = Path(sys.argv[1])
db = sqlite3.connect(':memory:')
with worker.exclusive(path,db) as current:
    before = current()
with worker.exclusive(path,db,previous=before) as claim:
    claim()
    print('claimed',flush=True)
    sys.stdin.readline()
    os._exit(0)
"""
    with subprocess.Popen([sys.executable,"-c",child,str(trader._worker_path)],
            cwd=Path(__file__).resolve().parents[1],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            text=True) as proc:
        try:
            assert proc.stdout.readline().strip()=="claimed"
            with pytest.raises(worker.WorkerConflict,match="busy"):
                trader._reconcile_account()
            assert not trader._ready and not ex.requests
        finally:
            proc.communicate(input="done\n",timeout=10)
    assert proc.returncode==0
    trader._reconcile_account()
    submit(trader)
    assert len(ex.requests)==1


def test_ledger_change_during_signing_cannot_authorize_post(pilot, monkeypatch):
    first,ex=pilot
    with peer(first,ex) as second:
        sign=first.demo_client._auth_headers
        def interleaved(method,path):
            if method=="POST":
                with second.storage.conn as db:
                    db.execute("UPDATE pilot100_order_deadlines SET expires=expires+1")
            return sign(method,path)
        monkeypatch.setattr(first.demo_client,"_auth_headers",interleaved)
        with pytest.raises(SafetyViolationError,match="ledger changed"):
            submit(first)
        assert not ex.requests and not first._ready


def test_partially_filled_cancel_still_uses_remaining_daily_budget(pilot):
    trader,ex=pilot
    trader.settings.safety.max_daily_loss_dollars=.99
    submit(trader)
    order=ex.orders["shadow-1"]
    order.update(fill_count_fp=".25",remaining_count_fp=".75")
    ex.positions=[dict(ticker=TK,position_fp="-.25")]
    ex.cash="99.80"
    ex.fills=[dict(order_id="shadow-1",fill_id="piece",book_side="ask",side="no",action="sell",
        ticker=TK,yes_price_dollars=".20",no_price_dollars=".80",count_fp=".25",
        fee_cost="0",is_taker=False,created_time=order["created_time"])]
    assert trader.cancel_all_resting_orders().canceled==1
    trader._reconcile_account()
    assert trader._risk=={TK:Decimal(".20")}
    with pytest.raises(SafetyViolationError,match="daily loss budget"):
        submit(trader,OTHER,"new")
    assert len(ex.requests)==1


def test_restart_after_midnight_keeps_unsettled_risk(pilot):
    trader,ex=pilot
    trader.settings.safety.max_daily_loss_dollars=1
    submit(trader)
    order=ex.orders["shadow-1"]
    now=datetime.now(timezone.utc)
    start=now.replace(hour=0,minute=0,second=0,microsecond=0)-timedelta(minutes=10)
    end=start+timedelta(minutes=5)
    with trader.storage.conn as db:
        db.execute("UPDATE order_intents SET created_at=?",(start.isoformat(),))
        db.execute("UPDATE pilot100_order_deadlines SET expires=?",(int(end.timestamp()),))
    order.update(status="executed",fill_count_fp="1",remaining_count_fp="0",
                 created_time=start.isoformat(),expiration_time=end.isoformat())
    ex.positions=[dict(ticker=TK,position_fp="-1")]
    ex.cash="99.20"
    ex.fills=[dict(order_id="shadow-1",fill_id="overnight",book_side="ask",side="no",action="sell",
        ticker=TK,yes_price_dollars=".20",no_price_dollars=".80",count_fp="1",fee_cost="0",
        is_taker=False,created_time=(start+timedelta(seconds=10)).isoformat())]
    with peer(trader,ex) as second:
        assert second._risk=={TK:Decimal(".80")}
        with pytest.raises(SafetyViolationError,match="daily loss budget"):
            submit(second,OTHER,"today")
        assert len(ex.requests)==1


def test_same_key_separate_ledgers_cannot_both_dispatch(pilot,tmp_path):
    trader,ex=pilot
    copy=tmp_path/"second.sqlite"
    with closing(sqlite3.connect(copy)) as db:
        trader.storage.conn.backup(db)
    settings=trader.settings.model_copy(update={"db_path":copy})
    with peer(trader,ex,settings=settings) as other:
        submit(trader)
        with pytest.raises(SafetyViolationError,match="changed in another worker"):
            submit(other,OTHER,"elsewhere")
        assert len(ex.requests)==1
        with pytest.raises(SafetyViolationError,match="Foreign account"):
            other._reconcile_account()


def test_two_decimal_fills_survive_cancel_and_restart(pilot):
    trader,ex=pilot
    submit(trader)
    order=ex.orders["shadow-1"]
    order.update(fill_count_fp=".30",remaining_count_fp=".70")
    ex.positions=[dict(ticker=TK,position_fp="-.30")]
    ex.cash="99.76"
    ex.fills=[dict(order_id="shadow-1",fill_id="piece"+part,book_side="ask",side="no",action="sell",
        ticker=TK,yes_price_dollars=".20",no_price_dollars=".80",count_fp=part,
        fee_cost="0",is_taker=False,created_time=order["created_time"]) for part in (".10",".20")]
    trader._reconcile_account()
    assert trader.cancel_all_resting_orders().canceled==1
    trader._reconcile_account()
    with peer(trader,ex) as second:
        assert second._risk=={TK:Decimal(".24")}
    with trader.storage.conn as db:
        db.execute("UPDATE demo_orders SET fill_count=.3000001")
    with pytest.raises(SafetyViolationError):
        trader._reconcile_account()


@pytest.mark.parametrize("mutation", ["deleted", "replaced", "permissions"])
def test_lock_lost_while_signing_blocks_post_and_allows_stop(pilot,monkeypatch,mutation):
    trader,ex=pilot
    submit(trader)
    sign=trader.demo_client._auth_headers
    path=trader._worker_path

    def tamper(method,route):
        if method=="POST":
            if mutation=="permissions":
                path.chmod(0o644)
            else:
                path.unlink()
                if mutation=="replaced":
                    path.touch(mode=0o600)
        return sign(method,route)

    monkeypatch.setattr(trader.demo_client,"_auth_headers",tamper)
    try:
        with pytest.raises(SafetyViolationError,match="lock"):
            submit(trader,OTHER,"interrupted")
        assert not trader._ready and len(ex.requests)==1
        assert not trader.storage.get_pending_order_intents()
        stopped=trader.cancel_all_resting_orders()
        assert stopped.canceled==1 and not stopped.failed
        assert bool(stopped.errors)==(mutation=="permissions")
    finally:
        if path.exists():
            path.chmod(0o600)
