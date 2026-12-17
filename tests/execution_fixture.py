"""Offline synthetic receipts. No HTTP, credentials or persistent account."""
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from kalshi_weather.account_audit import AccountEvidence
from kalshi_weather.execution_proof import ExecutionProof, candidate_order_id
from kalshi_weather.storage import WeatherStorage


def account_snapshot(st, grade, mon, commitments, *, include_empty=False):
    api = AccountEvidence([], [], [], [], [], "https://external-api.kalshi.com/trade-api/v2")
    by_ticker = defaultdict(list)
    for r in mon.records:
        by_ticker[r.market_ticker].append(r)
    for key, (q, when) in commitments.items():
        tk = q["market_ticker"]
        if tk not in by_ticker and not include_empty:
            continue
        rows = by_ticker[tk]
        r = rows[0] if rows else None
        cid = candidate_order_id(grade, key)
        oid = "o-" + key
        side = r.side if r else q["side"]
        p = D(str(r.fill_price if r else q["limit_price"]))
        filled = sum(D(str(x.contracts)) for x in rows)
        total = filled if r else q["contracts"]
        status = "executed" if r else "canceled"
        fees = sum(D(str(x.fee_dollars)) for x in rows)
        placed = (when + timedelta(seconds=1)).isoformat()
        st.create_order_intent(client_order_id=cid, trading_env="production", market_ticker=tk,
            series_ticker=q["series_ticker"], side=side, price=float(p), count=float(total),
            post_only=True, reduce_only=False, intent_key=key, model_prob=float(q["model_prob"]))
        # Replay the recorded decision clock, independent of today's wall clock.
        st.conn.execute("UPDATE order_intents SET created_at=? WHERE client_order_id=?", (when.isoformat(), cid))
        st.mark_order_intent_reconciled(cid,oid)
        st.upsert_demo_order(dict(order_id=oid,client_order_id=cid,market_ticker=tk,side=side,
            count=total,fill_count=filled,price=p,avg_fill_price=p if r else None,status=status,
            created_at=placed,fee_dollars=fees),trading_env="production")
        api.orders.append(dict(order_id=oid,client_order_id=cid,ticker=tk,book_side=side,
            status=status,initial_count_fp=str(total),fill_count_fp=str(filled),
            remaining_count_fp="0",yes_price_dollars=str(p),maker_fees_dollars=str(fees),
            taker_fees_dollars="0",created_time=placed,expiration_time=q["expires"],
            cancel_order_on_pause=True))
        if not r:
            api.orders[-1]["last_update_time"] = q["expires"]
            continue
        for x in rows:
            info = dict(fill_id=x.fill_id,order_id=oid,side="yes",action="buy" if side=="bid" else "sell",
                        created_time=x.fill_ts,is_taker=False)
            api.fills.append(dict(info,ticker=tk,book_side=side,count_fp=str(x.contracts),
                yes_price_dollars=str(p),no_price_dollars=str(1-p),fee_cost=str(x.fee_dollars)))
            st.upsert_demo_fills([dict(info,market_ticker=tk,count=x.contracts,yes_price=float(p),
                no_price=float(1-p),fee_dollars=x.fee_dollars)],trading_env="production")
            st.upsert_live_fill_markout(vars(x),trading_env="production")
        yes = total if side == "bid" else D(0)
        no = total-yes
        net = D(str(r.settlement_pnl_pc))*total-fees
        rev = net+fees+yes*p+no*(1-p)
        result = "yes" if (r.settlement_pnl_pc > 0) == (side=="bid") else "no"
        paid = q["close_time"]
        api.settlements.append(dict(ticker=tk,market_result=result,settled_time=paid,
            yes_count_fp=str(yes),no_count_fp=str(no),yes_total_cost_dollars=str(yes*p),
            no_total_cost_dollars=str(no*(1-p)),fee_cost=str(fees),revenue_dollars=str(rev)))
        st.upsert_demo_settlements([dict(market_ticker=tk,market_result=result,settled_time=paid,raw=api.settlements[-1],
            yes_count=yes,no_count=no,yes_total_cost_dollars=yes*p,no_total_cost_dollars=no*(1-p),
            fee_cost_dollars=fees,revenue_dollars=rev,net_pnl_dollars=net)],trading_env="production")
    record_clocks(st, api)
    return api


def record_clocks(st, api, *, payout_time=None):
    """Generate synthetic local observations using each fixture's simulated timeline."""
    from kalshi_weather.cash_observations import observe, seal
    db=st.conn
    with db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='account_cash_observations'").fetchone():
            db.execute("DELETE FROM account_cash_observations")
        observe(db,"production",api.orders,api.settlements)
        times={("settlement",r["ticker"]):payout_time(r) if payout_time else r["settled_time"]
               for r in api.settlements}
        times.update({("cancellation",r["order_id"]):r.get("last_update_time") or r["expiration_time"]
                      for r in api.orders if r["status"]=="canceled"})
        if not times:
            return
        for kind,key,body in db.execute("SELECT kind,identity,terms FROM account_cash_observations").fetchall():
            stamp=times[kind,key]
            db.execute("""UPDATE account_cash_observations SET received_at=?,digest=?
                        WHERE kind=? AND identity=?""",(stamp,seal("production",kind,key,stamp,body),kind,key))


def synthetic_proof(grade, mon, *, authorized_contracts=100, include_empty=False, edit=None):
    """Stub only the large forward run. Reconcile the complete temporary private ledger."""
    commitments = {}
    for r in mon.records:
        tk = r.market_ticker
        when = r.execution_time()-timedelta(seconds=5)
        q = dict(market_ticker=tk,series_ticker=tk.partition("-")[0],station_icao=r.station_icao,
                 side=r.side,limit_price=r.fill_price,segment=r.segment,contracts=authorized_contracts,model_prob=r.model_prob,
                 expires=(when+timedelta(minutes=3)).isoformat(),
                 close_time=(when+timedelta(minutes=6)).isoformat())
        commitments[tk] = q, when
    first = min(t for _, t in commitments.values()).replace(hour=0, minute=0, second=0, microsecond=0)
    for i in range(grade.committed_orders-len(commitments)):
        start = first + timedelta(seconds=i)
        commitments[f"other-{i}"] = dict(q, market_ticker=f"{q['series_ticker']}-unfilled-{i}",
            contracts=1, expires=(start+timedelta(minutes=3)).isoformat(),
            close_time=(start+timedelta(minutes=6)).isoformat()), start
    state = SimpleNamespace(head=grade.order_history_head,account={},sweeps=grade.signal_sweeps,settlements={},
                            commitments=commitments)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"sample.db"
        with WeatherStorage(path) as st:
            account = account_snapshot(st, grade, mon, commitments, include_empty=include_empty)
            if edit is not None:
                edit(st, account)
        with WeatherStorage(path,read_only=True) as st:
            ledger = SimpleNamespace(conn=st.conn,grade=lambda lid:grade,_order_state=lambda lid:state)
            return ExecutionProof(ledger, st, account, grade, mon)
