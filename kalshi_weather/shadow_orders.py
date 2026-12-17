"""Pre-trade commitments for forward maker simulations. Anonymous public GETs only.

A closed window, including a miss, is replayed from its complete trade tape.
Local hash chains detect edits and missing events, not a rewrite of the entire DB.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D, InvalidOperation
from hashlib import sha256
import json
import re
from math import isfinite

from kalshi_weather.pilot100 import tape
from kalshi_weather.collector import parse_event_target_date
from kalshi_weather.stations import is_celsius_contract, parse_station_from_rules
from kalshi_weather.settlement_auditor import _payout, parse_expiration_numeric

SCHEMA = """
CREATE TABLE IF NOT EXISTS lockbox_order_heads(
    lockbox_id TEXT PRIMARY KEY, head TEXT NOT NULL, n INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS lockbox_order_events(
    lockbox_id TEXT NOT NULL, seq INTEGER NOT NULL, digest TEXT UNIQUE NOT NULL,
    body TEXT NOT NULL, PRIMARY KEY(lockbox_id, seq)
);
"""

PROTOCOL = "public_trade_through_v1"
ARRIVAL_DELAY = timedelta(seconds=3)
TERMS = ("event_ticker", "strike_type", "floor_strike", "cap_strike")
REQUEST = {"market_ticker", "series_ticker", "station_icao", "segment", "side",
           "limit_price", "contracts", "fee_dollars", "model_prob", "target_date_lst", "expires"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def instant(s):
    dt = datetime.fromisoformat(s)
    require(dt.tzinfo is not None, "Missing UTC offset")
    return dt.astimezone(timezone.utc)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(prev, text):
    return sha256((prev+"|"+text).encode()).hexdigest()


def number(x, places):
    return type(x) in (int, float) and isfinite(x) and x == round(x, places)


def quote(order):
    """Refresh the exchange quote. Never accept caller-supplied books or clocks."""
    require(set(order)==REQUEST and re.fullmatch(r"KX(?:HIGH|LOWT|RAIN)[A-Z]*-[A-Z0-9]+-[A-Z0-9.-]+",
                                                order["market_ticker"]), "Invalid shadow request")
    series = order["market_ticker"].split("-")[0]
    with tape.RateLimitedHttpClient(user_agent="weather-shadow-evidence/1",
                                    min_interval_seconds=.75) as client:
        fees = client.get_json(tape.PUBLIC+"/series/"+series)["series"]
        market = client.get_json(tape.PUBLIC+"/markets/"+order["market_ticker"])["market"]
    snapshot = {k:market[k] for k in ("event_ticker","strike_type","ticker","rules_primary",
                "status","close_time","yes_bid_dollars","yes_ask_dollars","result","price_level_structure")}
    # Active markets omit settlement_ts and unused strike bounds.
    snapshot.update({k:market.get(k) for k in ("settlement_ts","cap_strike","floor_strike")})
    snapshot["maker_series"] = {k:fees[k] for k in ("ticker","fee_type","fee_multiplier")}
    return snapshot


def valid_settlement(tr, row):
    """Require the original contract, close, binary result and actual dollar payout."""
    try:
        if (row["result"] not in ("yes","no") or any(row[k]!=tr["market"][k] for k in TERMS) or row["series_ticker"]!=tr["series_ticker"]
                or instant(row["close_time"])!=instant(tr["close_time"])
                or row["settlement_value_dollars"]!=int(row["result"]=="yes")
                or not instant(row["close_time"])<=instant(row["settlement_ts"])<=instant(row["fetched_at"])):
            return False
        raw = row["expiration_value"]
        value = parse_expiration_numeric(raw)
        if value is None:
            return (tr["series_ticker"]=="KXRAIN" and row["strike_type"]=="greater"
                    and row["floor_strike"]==0 and row["cap_strike"] is None
                    and str(raw).lower()==row["result"])
        if tr["series_ticker"]=="KXRAIN" and value<0:
            return False
        return _payout(value,row["strike_type"],row["floor_strike"],row["cap_strike"]) == (row["result"]=="yes")
    except (ValueError, TypeError, IndexError, KeyError):
        return False


def validate(order, when, freeze):
    m = order["market"]
    fees = m["maker_series"]
    require(fees["ticker"]==order["series_ticker"] and fees["fee_type"]=="quadratic"
            and number(fees["fee_multiplier"],0) and fees["fee_multiplier"]==1
            and m["price_level_structure"]=="linear_cent", "Unsupported fee schedule or tick size")
    station = parse_station_from_rules(rules_primary=m["rules_primary"])
    require(m["status"]=="active" and m["ticker"]==order["market_ticker"] and not is_celsius_contract(m["ticker"],m)
            and m["ticker"].startswith(m["event_ticker"]+"-")
            and m["event_ticker"].split("-")[0]==order["series_ticker"]
            and parse_event_target_date(m["event_ticker"])==order["target_date_lst"]
            and station and station.icao_station==order["station_icao"]
            and not m["result"] and not m["settlement_ts"]
            and _payout(0,m["strike_type"],m["floor_strike"],m["cap_strike"]) is not None
            and m["close_time"]==order["close_time"]
            and float(m["yes_bid_dollars"])==order["yes_bid"] and float(m["yes_ask_dollars"])==order["yes_ask"],
            "Unexpected public contract or book")
    for k in ("market_ticker","series_ticker","station_icao","segment"):
        require(type(order[k]) is str and order[k] and order[k].strip()==order[k], "Invalid identity")
    require(order["station_icao"]==order["station_icao"].upper(), "Invalid station")
    day = date.fromisoformat(order["target_date_lst"])
    require(day.isoformat()==order["target_date_lst"] and min(day,when.date())>freeze,
            "Forward decisions must follow the freeze day")
    b, a, px = order["yes_bid"],order["yes_ask"],order["limit_price"]
    require(order["side"] in ("ask","bid") and all(number(x,2) for x in (b,a,px))
            and 0 <= b < a <= 1 and 0 < px < 1
            and (b < px <= a if order["side"]=="ask" else b <= px < a),
            "Invalid or marketable maker limit")
    require(number(order["contracts"],4) and order["contracts"]>0
            and number(order["fee_dollars"],5) and order["fee_dollars"]>=0
            and number(order["model_prob"],5) and 0<=order["model_prob"]<=1, "Invalid economics")
    start = instant(order["book_requested"])
    seen = instant(order["book_received"])
    expires = instant(order["expires"])
    # Local receipts have one-second resolution. Allow the whole recorded
    # second to elapse before starting the two-second arrival delay.
    require(when-timedelta(seconds=5)<=start<=seen<=when
            and when+ARRIVAL_DELAY<expires<=when+timedelta(seconds=901)
            and expires+timedelta(seconds=31)<instant(order["close_time"]),
            "Stale book or invalid execution window")


def query(order):
    """One independent read of the full window, bypassing local tape caches."""
    start = int(instant(order["book_requested"]).timestamp())
    stop = int(instant(order["expires"]).timestamp())+1
    with tape.RateLimitedHttpClient(user_agent="weather-shadow-evidence/1",
                                    min_interval_seconds=.75) as client:
        cutoff = tape.epoch(client.get_json(tape.PUBLIC+"/historical/cutoff")["trades_created_ts"])
        return tape.fetch(client,order["market_ticker"],start,stop,cutoff)


def match(order, committed, rows, used):
    """Credit strict trade-through only. A prior compatible touch vetoes the order."""
    start = instant(order["book_requested"]).timestamp()
    end = instant(order["expires"]).timestamp()
    arrival = (committed + ARRIVAL_DELAY).timestamp()
    ask = order["side"]=="ask"
    limit = D(str(order["limit_price"]))
    require(type(rows) is list and rows==sorted(rows), "Unordered trade history")
    seen, fills, stale = set(), [], False
    remaining = D(str(order["contracts"]))
    for t,side,price,n,uid in rows:
        require(number(t,6) and int(start)<=t<=int(end)+1 and type(uid) is str and uid.strip()
                and uid not in seen and side in ("yes","no") and number(price,4) and 0<=price<=1
                and number(n,4) and n>0, "Invalid public print")
        seen.add(uid)
        if not start<=t<end or side!=("yes" if ask else "no"):
            continue
        diff = (D(str(price))-limit)*(1 if ask else -1)
        if t<=arrival:
            stale |= diff>=0
        elif not stale and diff>0 and remaining:
            require(uid not in used, "Public trade reused")
            used.add(uid)
            amount = min(remaining,D(str(n)))
            remaining -= amount
            fills.append((t,uid,amount))
    return fills


@dataclass
class State:
    head: str
    last: datetime
    freeze: date
    count: int = 0
    orders: int = 0
    pending: dict = field(default_factory=dict)
    used: set = field(default_factory=set)
    trades: list = field(default_factory=list)
    reservations: list = field(default_factory=list)

    account: dict | None = None
    sweeps: int = 0
    settlements: dict = field(default_factory=dict)
    last_snapshot: datetime | None = None
    slots: set = field(default_factory=set)
    # Retain every commitment, including public misses. A private execution
    # can differ from the queue simulation and must still be accounted for.
    commitments: dict = field(default_factory=dict)

    def _commit(self, q, key, when):
        validate(q,when,self.freeze)
        require(q["market_ticker"] not in self.settlements
                and all(p[0]["market_ticker"]!=q["market_ticker"] for p in self.pending.values()),
                "Overlapping order for this market")
        unit = D(str(q["limit_price"]))
        if q["side"]=="ask":
            unit = 1-unit
        debit = unit*D(str(q["contracts"]))+D(str(q["fee_dollars"]))
        require(key not in self.commitments, "Repeated order commitment")
        self.commitments[key] = (q, when)
        self.pending[key] = (q,when,unit,debit)
        self.reservations.append((when,0,debit))
        self.orders += 1
        if self.account is not None:
            from .pilot100 import forward
            forward.account_after_commit(self.account,q,when,debit)

    def apply(self, event, key, now):
        when = instant(event["time"])
        require(self.last<=when<=now, "Invalid shadow event time")
        if event["kind"]=="commit":
            require(self.account is None,"Pilot requires the complete strategy sweep")
            self._commit(event["order"],key,when)
        elif event["kind"]=="sweep":
            from .pilot100 import forward
            doc = event["capture"]
            prior = instant(doc["prior_snapshot"])
            slot = forward.slot(instant(doc["input_cutoff"]))
            require(slot is not None and slot not in self.slots and self.account is not None
                    and not self.pending and prior.date()>self.freeze
                    and (self.last_snapshot is None or prior>self.last_snapshot),
                    "Unconfirmed, pre-freeze or repeated pilot sweep")
            orders = forward.derive(doc,self.account,self.head,self.last,when)
            self.account["recent"] = [t for t in self.account["recent"] if t>when.timestamp()-3600]
            for q in orders:
                self._commit(q,digest(key,q["market_ticker"]),when)
            self.slots.add(slot)
            self.last_snapshot = prior
            self.sweeps += 1
        elif event["kind"]=="settle":
            from .pilot100 import forward
            tk = event["receipt"]["market"]["ticker"]
            trades = [q for q in self.trades if q["market_ticker"]==tk]
            require(self.account is not None and len(trades)==1 and tk not in self.settlements,
                    "Unknown or repeated pilot settlement")
            try:
                row = forward.apply_settlement(self.account,trades[0],event["receipt"],self.last,when)
            except InvalidOperation as exc:
                raise ValueError("Malformed settlement numbers") from exc
            self.settlements[tk] = row
        else:
            require(event["kind"]=="confirm" and event["key"] in self.pending, "Unknown shadow order")
            q,start,unit,debit = self.pending.pop(event["key"])
            require(self.last<=instant(event["requested"])<=when<instant(q["close_time"])
                    and instant(event["requested"])>=instant(q["expires"])+timedelta(seconds=30),
                    "Premature confirmation or post-close backfill")
            require(event["repeat"]==sha256(encode(event["rows"]).encode()).hexdigest(),
                    "Unconfirmed public history")
            fills = match(q,start,event["rows"],self.used)
            filled = sum((f[2] for f in fills), D(0))
            # Charge the full precommitted fee even for a fractional match.
            keep = filled*unit+D(str(q["fee_dollars"])) if filled else D(0)
            self.reservations.append((when+timedelta(seconds=1),1,keep-debit))
            if self.account is not None:
                from .pilot100 import forward
                forward.account_after_confirm(self.account,q,filled,keep)
            if filled:
                self.trades.append(dict(q,contracts=float(filled),recorded_at=event["time"],
                    trade_ts_utc=datetime.fromtimestamp(fills[-1][0],timezone.utc).isoformat(),
                    fill_quality="UNCLASSIFIED",order_key=event["key"]))
        self.head, self.last, self.count = key,when,self.count+1


def replay(conn, run, manifest, now):
    lid = run["lockbox_id"]
    state = State("ORDERS:"+manifest,instant(run["created_at_utc"]),date.fromisoformat(run["freeze_date_utc"]))
    config = json.loads(run["config_json"])
    if config.get("selector") is not None:
        from .pilot100 import forward
        from .pilot100.signals import empty_state
        expected = forward.config()
        require(encode({k:config.get(k) for k in expected})==encode(expected),
                "Unrecognized pilot configuration")
        state.account = empty_state()
    head = conn.execute("SELECT head,n FROM lockbox_order_heads WHERE lockbox_id=?", (lid,)).fetchone()
    for seq,key,body in conn.execute(
            "SELECT seq,digest,body FROM lockbox_order_events WHERE lockbox_id=? ORDER BY seq",(lid,)):
        require(seq==state.count+1 and key==digest(state.head,body),"Broken order history")
        state.apply(json.loads(body),key,now)
    require(head and tuple(head)==(state.head,state.count),"Missing order head or events")
    return state


def append(conn, lid, state, event, *, clock):
    body = encode(event)
    old = state.head
    key = digest(old,body)
    when = instant(event["time"])
    close = (instant(state.pending[event["key"]][0]["close_time"])
             if event["kind"]=="confirm" else None)
    state.apply(event,key,when)
    with conn:
        n = conn.execute("""UPDATE lockbox_order_heads SET head=?, n=n+1
                            WHERE lockbox_id=? AND head=? AND n=?""",
                         (key,lid,old,state.count-1)).rowcount
        require(n==1,"Concurrent order update, reload and retry")
        conn.execute("INSERT INTO lockbox_order_events VALUES (?,?,?,?)",(lid,state.count,key,body))
        # A contended writer must not backdate a decision or confirmation.
        written = instant(clock())
        deadline = close if close is not None else when+timedelta(
            seconds=1 if event["kind"]=="sweep" else 2)
        require(when<=written<deadline, "Delayed shadow write or clock regression")
    return key
