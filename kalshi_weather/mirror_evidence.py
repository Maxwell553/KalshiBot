"""Replayable decision inputs for demo quotes on matched public temperature books."""

from datetime import datetime, timezone
from hashlib import sha256
import json

from . import public_makers as mirror
from .model import shrink_event_probs_with_traded_books
from .pilot100.partitions import complete_temperature
from .safety import SafetyViolationError

FIELDS = mirror._IDENTITY + (
    "status",
    "yes_bid_dollars",
    "yes_ask_dollars",
    "yes_bid_size_fp",
    "yes_ask_size_fp",
)
VERSION = 1


def require(ok):
    if not ok:
        raise SafetyViolationError("Invalid or expired public maker evidence")


def encode(doc):
    return json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(doc):
    return sha256(encode(doc).encode()).hexdigest()


def stamp(value):
    t = datetime.fromisoformat(value)
    require(t.tzinfo is not None)
    return t


def compact(row):
    return {k: row.get(k) for k in FIELDS}


def build(event, proposal, weather_at, valid_until, check, expiry, contracts, minimum):
    """Keep only inputs. Book response bodies can contain later, irrelevant data."""
    p = proposal
    require(p.side == "ask" and p.is_maker is True and p.action == "PLACE_MAKER")
    rows = []
    for r in event:
        m = r["market"]
        require(
            (r["public_started"], r["public_received"])
            == (event[0]["public_started"], event[0]["public_received"])
        )
        rows.append(
            dict(
                initial=compact(m),
                refresh=compact(check["books"][m["ticker"]]),
                station_icao=r["station_icao"],
                series_ticker=r["series_ticker"],
                timezone=r["tz_name"],
                target_date_lst=r["target_date_lst"],
                p_weather=r["p_weather"],
                highres=r["has_highres"],
                locked=r["is_phys_locked"],
            )
        )
    doc = dict(
        version=VERSION,
        market=p.market_ticker,
        event=p.event_ticker,
        station=p.station_icao,
        series=p.series_ticker,
        day=p.target_date_lst,
        probability=p.model_prob,
        limit=p.limit_price,
        contracts=contracts,
        expires=expiry,
        min_close_minutes=minimum,
        weather_at=weather_at.isoformat(),
        weather_until=valid_until.isoformat(),
        initial_start=event[0]["public_started"].isoformat(),
        initial_end=event[0]["public_received"].isoformat(),
        refresh_start=check["started"].isoformat(),
        demo_end=check["demo_received"].isoformat(),
        refresh_end=check["received"].isoformat(),
        decision=datetime.now(timezone.utc).isoformat(),
        demo=compact(check["demo"]),
        brackets=rows,
    )
    validate(doc)
    return doc


def validate(doc):
    """Recompute the quoted probability using only the six original, matched brackets."""
    clocks = [
        stamp(doc[k])
        for k in (
            "weather_at",
            "initial_start",
            "initial_end",
            "refresh_start",
            "demo_end",
            "refresh_end",
            "decision",
        )
    ]
    at = clocks[-1]
    require(
        doc["version"] == VERSION
        and clocks == sorted(clocks)
        and at < stamp(doc["weather_until"])
        and (at - clocks[0]).total_seconds() < 60
        and (at - clocks[3]).total_seconds() < 5
        and (clocks[2] - clocks[1]).total_seconds() <= 4
    )
    entries, terms = [], {}
    for row in doc["brackets"]:
        m, new = row["initial"], row["refresh"]
        tk = m["ticker"]
        require(
            tk not in terms
            and mirror.matches(m, new)
            and m["event_ticker"] == doc["event"]
            and m["close_time"] == doc["demo"]["close_time"]
            and float(m["notional_value_dollars"]) == 1
            and row["station_icao"] == doc["station"]
            and row["series_ticker"] == doc["series"]
            and row["target_date_lst"] == doc["day"]
        )
        b, a, *_ = mirror._quote(m)
        require(
            (b, a) == mirror._quote(new)[:2]
            and type(row["p_weather"]) in (float, int)
            and 0 <= row["p_weather"] <= 1
            and type(row["highres"]) is bool
            and type(row["locked"]) is bool
        )
        entries.append((tk, row["p_weather"], b, a, row["highres"], row["locked"]))
        terms[tk] = dict(
            m, **{k: row[k] for k in ("series_ticker", "station_icao", "target_date_lst", "timezone")}
        )
    tk = doc["market"]
    require(len(entries) == 6 and tk in terms and complete_temperature(terms, terms))
    probs, _ = shrink_event_probs_with_traded_books(entries, is_partition=True)
    target = next(r["refresh"] for r in doc["brackets"] if r["refresh"]["ticker"] == tk)
    require(mirror.matches(doc["demo"], target) and round(probs[tk], 5) == doc["probability"])
    b, a, bs, az = mirror._quote(target)
    db, da, *_ = mirror._quote(doc["demo"])
    px = doc["limit"]
    require(
        type(doc["contracts"]) is int
        and doc["contracts"] > 0
        and 0 < px < 1
        and b < px <= a
        and db < px <= da
        and min(bs, az) >= 1
        and (bs - az) / (bs + az) <= 0.30
    )
    close = stamp(target["close_time"]).timestamp()
    require(
        type(doc["expires"]) is int
        and doc["min_close_minutes"] >= 0
        and doc["expires"] <= stamp(doc["weather_until"]).timestamp()
        and at.timestamp() + 4
        < doc["expires"]
        <= min(at.timestamp() + 900, close - 60 * doc["min_close_minutes"])
    )
    return az if px == a else 0.0


def bind(doc, intent):
    require(
        intent["trading_env"] == "demo"
        and intent["side"] == "ask"
        and intent["post_only"] == 1
        and intent["reduce_only"] == 0
        and (
            intent["market_ticker"],
            intent["series_ticker"],
            intent["count"],
            intent["price"],
            intent["model_prob"],
        )
        == (doc["market"], doc["series"], doc["contracts"], doc["limit"], doc["probability"])
        and stamp(doc["decision"]) <= stamp(intent["created_at"])
    )


def store(db, doc, intent):
    """Use the same SQLite transaction as the reservation, before network dispatch."""
    require(db.in_transaction and intent["state"] == "PENDING")
    validate(doc)
    bind(doc, intent)
    db.execute("""CREATE TABLE IF NOT EXISTS demo_mirror_inputs(
        client_order_id TEXT PRIMARY KEY REFERENCES order_intents(client_order_id),
        body TEXT NOT NULL, digest TEXT NOT NULL)""")
    db.execute(
        "INSERT INTO demo_mirror_inputs VALUES(?,?,?)",
        (intent["client_order_id"], encode(doc), digest(doc)),
    )


def dispatch(db, pair, ticker, now):
    """Check again after pacing and signing, before any demo network write."""
    cid, checksum = pair
    row = db.execute(
        """SELECT i.*,m.body,m.digest FROM demo_mirror_inputs m
                      JOIN order_intents i USING(client_order_id) WHERE m.client_order_id=?""",
        (cid,),
    ).fetchone()
    require(row and row["state"] == "PENDING" and row["market_ticker"] == ticker)
    doc = json.loads(row["body"])
    require(checksum == row["digest"] == digest(doc))
    bind(doc, row)
    require(
        stamp(row["created_at"]) <= now < stamp(doc["weather_until"])
        and 0 <= (now - stamp(doc["refresh_start"])).total_seconds() < 5
        and 0 <= (now - stamp(doc["weather_at"])).total_seconds() < 60
        and now.timestamp() < doc["expires"]
    )
