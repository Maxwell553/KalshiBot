"""Keep verified price-only amendments apart from the original order and forecast."""
from datetime import datetime, timezone
from decimal import Decimal as D

from .order_receipts import UncertainOrder, amended, quantity, require_engine_timestamp


def exists(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='order_price_changes'").fetchone())


def _check(ok):
    if not ok:
        raise UncertainOrder("Unverified ladder price amendment")


def _time(stamp):
    t = datetime.fromisoformat(stamp)
    _check(t.tzinfo is not None)
    return int(t.timestamp()*1000)


def _move(side, old, new):
    return (side == "ask" and 0 < old < new < 1) or (side == "bid" and 0 < new < old < 1)


def effective(db, env):
    if not exists(db):
        return {}
    latest = {}
    rows = db.execute("""SELECT a.*,o.price,o.created_at,o.count,o.client_order_id AS owner,
               o.market_ticker,o.side AS original_side FROM order_price_changes a
               LEFT JOIN demo_orders o ON o.trading_env=a.trading_env AND o.order_id=a.order_id
               WHERE a.trading_env=? ORDER BY a.id""", (env,))
    for r in rows:
        oid = r["order_id"]
        _check(r["owner"] and (r["owner"],r["market_ticker"],r["original_side"],r["count"]) ==
               (r["client_order_id"],r["ticker"],r["side"],r["size"]))
        price, ts = latest.get(oid,(D(str(r["price"])),_time(r["created_at"])))
        new = D(r["new_price"])
        _check(price == D(r["old_price"]) and _move(r["side"],price,new) and ts <= r["ts_ms"])
        latest[oid] = new, r["ts_ms"]
    return latest


def record(db, env, original, rung, ack):
    """A later account scan must still echo the new limit. Ambiguity never updates the price."""
    oid, cid = original["order_id"], original.get("client_order_id")
    prior = db.execute("SELECT * FROM demo_orders WHERE order_id=? AND trading_env=?", (oid,env)).fetchone()
    if not cid and prior is None:
        # Legacy, unowned quotes have no order or forecast to revise. They
        # cannot pass the trading account identity check.
        return
    _check(prior and cid and prior["client_order_id"] == cid and prior["status"] == "resting"
           and not prior["fill_count"] and prior["post_only"] and prior["market_ticker"] == rung.market_ticker
           and prior["side"] == rung.side and prior["remaining_count"] == prior["count"] == rung.contracts)
    require_engine_timestamp(ack)
    amended(ack,ticker=rung.market_ticker,order_id=oid,contracts=rung.contracts,client_id=cid)
    old = D(str(original["yes_price_dollars"]))
    new = D(str(rung.limit_price))
    _check(_move(rung.side,old,new) and not quantity(original,"fill_count")
           and quantity(original,"remaining_count") == rung.contracts
           and all(D(str(ack[k])) == new for k in ("yes_price_dollars","price") if k in ack)
           and ack.get("book_side",rung.side) == rung.side
           and ack["ts_ms"] <= int(datetime.now(timezone.utc).timestamp()*1000)+1000)
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS order_price_changes(
            id INTEGER PRIMARY KEY, trading_env TEXT NOT NULL, order_id TEXT NOT NULL,
            client_order_id TEXT NOT NULL, ticker TEXT NOT NULL, side TEXT NOT NULL,
            size INTEGER NOT NULL, old_price TEXT NOT NULL, new_price TEXT NOT NULL, ts_ms INTEGER NOT NULL,
            UNIQUE(trading_env,order_id,ts_ms))""")
        db.execute("""INSERT INTO order_price_changes(trading_env,order_id,client_order_id,ticker,side,
                    size,old_price,new_price,ts_ms) VALUES(?,?,?,?,?,?,?,?,?)""",
                   (env,oid,cid,rung.market_ticker,rung.side,rung.contracts,str(old),str(new),ack["ts_ms"]))
        _check(effective(db,env)[oid] == (new,ack["ts_ms"]))
