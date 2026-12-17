"""Local public-feed fixture. No account interface or network calls."""
from kalshi_weather import shadow_orders as so

T0 = "2026-12-11T12:00:00Z"
CONFIRM = "2026-12-11T12:16:00Z"
GRADE = "2026-12-13T12:00:00Z"
CLOSE = "2026-12-12T04:00:00Z"


def order(city="NYC", **updates):
    series = "KXHIGHNY" if city=="NYC" else "KXHIGHT"+city
    return dict(series_ticker=series, market_ticker=series+"-26DEC11-T50",
                station_icao="K"+city, segment="TEMP_LONGSHOT_SELL",side="ask",
                model_prob=.05, target_date_lst="2026-12-11",limit_price=.2,
                contracts=1,fee_dollars=.01,expires="2026-12-11T12:15:00Z") | updates


def market(q):
    return dict(ticker=q["market_ticker"],event_ticker=q["series_ticker"]+"-26DEC11",
                strike_type="greater",floor_strike=50.,cap_strike=None,status="active",
                yes_bid_dollars="0.1800",yes_ask_dollars="0.2100",close_time=CLOSE,
                rules_primary="High at CLI"+q["station_icao"][1:]+" above 50 degrees Fahrenheit.",
                result="",settlement_ts=None,price_level_structure="linear_cent")


def public_trade(q, **updates):
    return dict(ticker=q["market_ticker"],trade_id="print-"+q["market_ticker"],
                taker_side="yes",yes_price_dollars="0.22",count_fp="1.00",
                is_block_trade=False,created_time="2026-12-11T12:01:00Z") | updates


class Feed:
    def __init__(self, ledger, monkeypatch):
        self.markets, self.prints, self.reads = {},{},[]
        ledger.conn.execute("DROP TABLE IF EXISTS settlements")
        ledger.conn.execute("""CREATE TABLE settlements(market_ticker, event_ticker, series_ticker,
            result, target_date, station_icao, close_time, settlement_ts, fetched_at, strike_type,
            floor_strike, cap_strike, settlement_value_dollars, expiration_value)""")
        self.fees = dict(fee_type="quadratic",fee_multiplier=1)
        self.db = ledger.conn
        monkeypatch.setattr(so.tape,"RateLimitedHttpClient",lambda **kwargs:self)

    def add(self,q,prints=None):
        m=market(q)
        self.markets[m["ticker"]]=m
        self.prints[m["ticker"]]=[public_trade(q)] if prints is None else prints
        self.db.execute("""INSERT INTO settlements VALUES (?,?,?,'no','2026-12-11',?,?,
            '2026-12-12T09:00:00Z','2026-12-12T09:05:00Z','greater',50,NULL,0,'49')""",
            (q["market_ticker"],m["event_ticker"],q["series_ticker"],q["station_icao"],CLOSE))
        self.db.commit()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        pass

    def get_json(self,url,params=None):
        assert url.startswith(so.tape.PUBLIC+"/")
        self.reads.append(url)
        if "/series/" in url:
            return dict(series={"ticker":url.rsplit("/",1)[1]} | self.fees)
        if url.endswith("/historical/cutoff"):
            return dict(trades_created_ts="2026-10-01T00:00:00Z")
        if url.endswith("/markets/trades"):
            return dict(trades=self.prints[params["ticker"]],cursor="")
        return dict(market=self.markets[url.rsplit("/",1)[1]])


def confirmed_pair(ledger,lid,clock,monkeypatch):
    feed = Feed(ledger,monkeypatch)
    keys=[]
    for q in (order(),order("BOS")):
        feed.add(q)
        keys.append(ledger.commit_shadow_order(lid,**q))
    clock[0]=CONFIRM
    for key in keys:
        ledger.confirm_shadow_order(lid,key)
    clock[0]=GRADE
    return ledger.grade(lid)
