"""Bind a maker decision to the exact model inputs and bid/ask visible before submission."""

import json
from datetime import UTC, datetime
from decimal import Decimal as D
from hashlib import sha256

from kalshi_weather.backtest import _AsOfDataIndex, _PointInTimeAudit
from kalshi_weather.weather_snapshot import WeatherSnapshot

from . import freshness
from .cutoff import before_cutoff
from .demo import require


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(value.encode()).hexdigest()


def capture(trader, price, weather, markets, fees):
    """The second pass uses different SQL visibility in the same read transaction."""
    db = trader.storage.conn
    cutoff = weather.cutoff
    first = price(weather, markets, fees)
    terms, bounds = trader._cycle_terms.copy(), trader._cycle_weather.copy()
    trader._cycle_terms.clear()
    trader._cycle_weather.clear()
    with before_cutoff(db, cutoff):
        restricted = WeatherSnapshot(cutoff, reader=_AsOfDataIndex(db, _PointInTimeAudit()))
        second = price(restricted, markets, fees)
        require(
            first == second
            and terms == trader._cycle_terms
            and bounds == trader._cycle_weather
            and encode(weather.records) == encode(restricted.records),
            "Weather or quote decision changed when later receipts were hidden",
        )
        meta = {r["market"]["ticker"]: r for r in second[3]}
        quotes = [{"ticker": tk, "day": r["target_date_lst"]} for tk, r in meta.items()]
        receipts, deadlines = freshness.capture_sweep_freshness(
            db, meta, quotes, trader.settings.safety, cutoff
        )
        freshness.verify_sweep_freshness(
            receipts,
            deadlines,
            meta=meta,
            candidates=quotes,
            limits=trader.settings.safety,
            cutoff=cutoff,
            weather_records=restricted.records,
        )
    # Serialize now. Later model changes or mutations cannot alter what will be recorded.
    trader._cost_snapshot = encode(
        {"cutoff": cutoff.isoformat(), "weather": weather.records, "receipts": receipts, "model": first[0]}
    )
    return first


def initialize(db):
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS cost_receipts(
            fill_id TEXT PRIMARY KEY, body TEXT NOT NULL, digest TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS cost_inputs(
            digest TEXT PRIMARY KEY, body TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS cost_decisions(
            client_id TEXT PRIMARY KEY, inputs TEXT NOT NULL REFERENCES cost_inputs(digest),
            body TEXT NOT NULL, digest TEXT NOT NULL)""")


def record(trader, cid, tk, px, expires, contracts):
    db = trader.storage.conn
    raw = trader._cost_snapshot
    snapshot = json.loads(raw)
    station, _, day, end = trader._cycle_weather[tk]
    now = datetime.now(UTC)
    cutoff = datetime.fromisoformat(snapshot["cutoff"])
    require(
        0 <= (now - cutoff).total_seconds() < 60 and tk in snapshot["model"],
        "Missing or expired decision snapshot",
    )
    verified = freshness.verify_station_freshness(
        snapshot["receipts"][tk],
        station_icao=station,
        target_date_lst=day,
        limits=trader.settings.safety,
        cutoff=cutoff,
    )
    require(
        verified.valid_until == end and now.timestamp() < expires <= end.timestamp(),
        "Weather lifetime does not cover order",
    )
    bid, ask = trader._cycle_terms[tk][4:6]
    key = digest(raw)
    body = encode(
        {
            "client_id": cid,
            "ticker": tk,
            "station": station,
            "day": day,
            "price": str(px),
            "contracts": contracts,
            "bid": str(bid),
            "ask": str(ask),
            "expires": expires,
            "inputs": key,
            "at": now.isoformat(),
        }
    )
    with db:
        db.execute("INSERT OR IGNORE INTO cost_inputs VALUES(?,?)", (key, raw))
        require(
            db.execute("SELECT body FROM cost_inputs WHERE digest=?", (key,)).fetchone()[0] == raw,
            "Changed pilot inputs",
        )
        db.execute("INSERT INTO cost_decisions VALUES(?,?,?,?)", (cid, key, body, digest(body)))


def verify(db):
    decisions = {}
    seen = set()
    for cid, key, body, expected in db.execute("SELECT * FROM cost_decisions"):
        doc = json.loads(body)
        require(
            digest(body) == expected and doc["client_id"] == cid and doc["inputs"] == key,
            "Corrupt pilot decision",
        )
        if key not in seen:
            row = db.execute("SELECT body FROM cost_inputs WHERE digest=?", (key,)).fetchone()
            require(row and digest(row[0]) == key, "Missing or corrupt pilot inputs")
            seen.add(key)
        decisions[cid] = doc
    for cid, tk, px, size in db.execute("""SELECT client_order_id,market_ticker,price,count FROM order_intents
                                  WHERE trading_env='production'"""):
        doc = decisions.get(cid)
        require(
            doc and doc["ticker"] == tk and doc["contracts"] == size and D(doc["price"]) == D(str(px)),
            "Order lacks its original pricing evidence",
        )
    return decisions


def observe_charges(db, fills):
    """Keep actual fees for review even when an unexpected charge stops trading."""
    owned = {
        r[0]: r[1]
        for r in db.execute("""SELECT order_id,market_ticker FROM order_intents
        WHERE trading_env='production' AND order_id IS NOT NULL""")
    }
    with db:
        for fill in fills:
            if fill.get("order_id") not in owned:
                continue
            require(owned[fill["order_id"]] == fill["ticker"], "Pilot fill identity mismatch")
            raw = encode(
                {
                    k: fill[k]
                    for k in (
                        "fill_id",
                        "order_id",
                        "ticker",
                        "created_time",
                        "count_fp",
                        "yes_price_dollars",
                        "fee_cost",
                        "is_taker",
                    )
                }
            )
            key = fill["fill_id"]
            db.execute("INSERT OR IGNORE INTO cost_receipts VALUES(?,?,?)", (key, raw, digest(raw)))
            stored = db.execute("SELECT body,digest FROM cost_receipts WHERE fill_id=?", (key,)).fetchone()
            require(stored and tuple(stored) == (raw, digest(raw)), "Changed cost receipt")


def observed(db):
    count = 0
    fees = D(0)
    for fid, body, expected in db.execute("SELECT * FROM cost_receipts"):
        r = json.loads(body)
        require(digest(body) == expected and fid == r["fill_id"], "Corrupt cost receipt")
        fee = D(str(r["fee_cost"]))
        require(fee.is_finite() and fee >= 0, "Invalid fee")
        fees += fee
        count += 1
    return {"observed_fills": count, "observed_fee_dollars": str(fees)}


def report(db):
    """Aggregate actual USD charges and signed YES seller shortfall against decision midpoint."""
    decisions = verify(db)
    total = fees = shortfall = marked = net = D(0)
    for row in db.execute("""SELECT f.*,o.client_order_id AS cid FROM demo_fills f
            LEFT JOIN demo_orders o ON o.order_id=f.order_id AND o.trading_env=f.trading_env
            WHERE f.trading_env='production'"""):
        doc = decisions.get(row["cid"])
        require(doc and doc["ticker"] == row["market_ticker"], "Unattributed pilot fill")
        count, px, fee = (D(str(row[k])) for k in ("count", "yes_price", "fee_dollars"))
        require(count > 0 and 0 < px < 1 and fee >= 0, "Invalid receipt")
        total += count
        fees += fee
        shortfall += ((D(doc["bid"]) + D(doc["ask"])) / 2 - px) * count
        mark = db.execute(
            """SELECT markout_5m,markout_5m_started_at,markout_5m_observed_at FROM live_fill_markouts
                  WHERE trading_env='production' AND fill_id=?""",
            (row["fill_id"],),
        ).fetchone()
        if mark and mark[0] is not None:
            executed = datetime.fromisoformat(row["created_time"])
            start, end = (datetime.fromisoformat(ts) for ts in mark[1:])
            require(
                300 <= (start - executed).total_seconds() <= (end - executed).total_seconds() <= 600,
                "Unverified five-minute mark",
            )
            marked += count
            net += D(str(mark[0])) * count - fee
    return dict(
        **observed(db),
        contracts=str(total),
        fee_dollars=str(fees),
        midpoint_shortfall_dollars=str(shortfall),
        cost_including_fees_dollars=str(shortfall + fees),
        marked_contracts=str(marked),
        five_minute_net_dollars=str(net) if marked else None,
        live_authorized=False,
    )


class VerifiedPricing:
    """Use the same cutoff tests in production and in the isolated demo rehearsal."""

    def _price_weather_events(self, weather, demo_markets_by_series, series_fee_map):
        self._cost_snapshot = None
        return capture(self, super()._price_weather_events, weather, demo_markets_by_series, series_fee_map)

    def _before_pilot_intent(self, cid, ticker, price, expires, contracts):
        record(self, cid, ticker, price, expires, contracts)
