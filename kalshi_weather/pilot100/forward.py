"""Bind $100 paper orders to complete, replayable weather and market sweeps.

Only public quote, series, trade and result GETs are used. No caller-supplied
forecast, limit, side, decision clock or selection list enters the ledger.
"""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
import re
from time import sleep
from types import SimpleNamespace

import httpx

from kalshi_weather import backtest, public_shadow, shadow_orders
from kalshi_weather.book_comparison import now, stamp
from kalshi_weather.collector import parse_event_target_date
from kalshi_weather.stations import parse_station_from_rules
from kalshi_weather.storage import readonly_snapshot
from kalshi_weather.weather_snapshot import WeatherSnapshot
from . import freshness
from .inputs import fingerprint
from .policy import LIMITS, profile
from .signals import allocate, final_quotes, require, score

PROTOCOL = "temperature_sweep_v2"
FRESHNESS = SimpleNamespace(max_obs_age_minutes=120, max_forecast_age_hours=24)


def slot(at):
    """Allow one complete screen in each predeclared five-minute UTC interval."""
    minute = at.minute-at.minute%30+15
    if not minute <= at.minute < minute+5:
        return None
    return at.replace(minute=minute,second=0,microsecond=0)


def coverage(state, at):
    first = datetime.combine(state.freeze+timedelta(days=1),datetime.min.time(),tzinfo=timezone.utc)
    first += timedelta(minutes=15)
    period = timedelta(minutes=30)
    duration = timedelta(minutes=5)
    slots = max(0,(at-first-duration)//period+1)
    missed = slots-sum(first<=t<first+period*slots for t in state.slots)
    upcoming = first+period*slots
    if upcoming in state.slots:
        upcoming += period
    return dict(first_utc=first.isoformat(),next_utc=upcoming.isoformat(),
                completed_slots_due=slots,missed_slots=missed)


def config():
    return dict(evidence_scope="production_shadow", capital_dollars=LIMITS.bankroll,
                selector=PROTOCOL, profile=profile(),
                freshness=dict(vars(FRESHNESS), schema=freshness.SCHEMA,
                               ensemble_models=list(freshness.ENSEMBLE_MODELS),
                               min_hours_count=freshness.MIN_HOURS_COUNT,
                               require_full_member_coverage=True),
                execution="public_get_only", venue=public_shadow.PUBLIC,
                capture_minutes_utc=[15,45], slot_minutes=5)


def _get(client, path):
    sent = now()
    response = client.get(public_shadow.PUBLIC + path)
    response.raise_for_status()
    received = now()
    server = parsedate_to_datetime(response.headers["date"])
    require(server.tzinfo and sent <= received <= sent + timedelta(seconds=5)
            and abs((received-server).total_seconds()) <= 5, "Stale public API response")
    return response.json(), dict(requested=sent.isoformat(), received=received.isoformat(),
                                 server=server.isoformat())


def _verify_times(clock, start, end):
    sent, received, server = (stamp(clock[k]) for k in ("requested","received","server"))
    require(start <= sent <= received <= end and (received-sent).total_seconds() <= 5
            and abs((received-server).total_seconds()) <= 5, "Invalid exchange receipt")
    return received


def _universe(db, cutoff):
    latest, meta, prior = public_shadow.universe(db, cutoff)
    anchor = stamp(latest)
    require(0 <= (cutoff-anchor).total_seconds() <= LIMITS.max_snapshot_age, "Stale inventory")
    runs = [(a,b) for a,b in db.execute("""SELECT started_at,finished_at FROM collector_runs
            WHERE status='succeeded' AND markets_logged>0 AND finished_at IS NOT NULL""")
            if stamp(a)<anchor+timedelta(minutes=1) and stamp(b)>=max(anchor,stamp(a))]
    require(len(runs)==1 and stamp(runs[0][1])+timedelta(seconds=1)<=cutoff,
            "Unverified collector completion")
    index = backtest._AsOfDataIndex(db, backtest._PointInTimeAudit())
    meta = {tk:dict(m,timezone=index.get_timezone(m["station_icao"])) for tk,m in meta.items()
            if m["series_ticker"].startswith(("KXHIGH","KXLOWT"))}
    # An incomplete join on mutable metadata must never silently remove a market.
    names = [tk for tk, series in db.execute("""SELECT market_ticker,series_ticker FROM market_snapshots
             WHERE snapshot_ts=? AND status='active'""",(latest,))
             if series.startswith(("KXHIGH","KXLOWT")) and not public_shadow.is_celsius_contract(series)]
    require(len(names)==len(meta) and set(names)==set(meta), "Incomplete pilot inventory")
    return latest, list(runs[0]), meta, {tk:v for tk,v in prior.items() if tk in meta}, index


def _fees(client, selected):
    fees = {}
    for series in sorted({m["series_ticker"] for m in selected.values()}):
        require(re.fullmatch(r"KX(?:HIGH|LOWT)[A-Z]*",series), "Unexpected pilot series")
        sleep(.65)
        data, clock = _get(client, "/series/"+series)
        terms = {k:data["series"][k] for k in ("ticker","fee_type","fee_multiplier")}
        fees[series] = dict(terms=terms, clock=clock)
    return fees


def _expiry(db, meta, candidates, cutoff):
    return freshness.capture_sweep_freshness(db, meta, candidates, FRESHNESS, cutoff)


def _decisions(quotes, account, ready, deadlines):
    eligible = [q for q in quotes if deadlines[q["ticker"]] and
                stamp(deadlines[q["ticker"]]).timestamp() >= q["expires"]]
    funded = {r["ticker"]:r for r in allocate(eligible,account,ready.timestamp())}
    return [funded.get(q["ticker"],dict(ticker=q["ticker"],accepted=False,
                   reason="stale_before_expiry",reserved="0")) for q in quotes]


def _verify_contract_stations(meta, refreshed_books):
    for tk, book in refreshed_books.items():
        station = parse_station_from_rules(rules_primary=book.get("rules_primary", ""))
        require(station is not None and station.icao_station == meta[tk]["station_icao"],
                "Contract station disagrees with metadata")


def capture(path, account, head):
    """Take one SQLite snapshot, then obtain public books and refresh shortlisted events."""
    cutoff = now()
    with closing(readonly_snapshot(path)) as db, httpx.Client(timeout=5,follow_redirects=False) as client:
        latest, run, meta, prior, index = _universe(db,cutoff)
        weather = WeatherSnapshot(cutoff,reader=index)
        books, batches = public_shadow._fetch_books(client,meta,cutoff,cutoff)
        public_shadow._verify_contracts(meta,books)
        screen = now()
        first, count = score(weather,meta,books,prior,screen)
        require(count>0,"Empty public screen")
        selected = public_shadow._selected_events(meta,first)
        freshness_receipts, deadlines = _expiry(db,meta,first,cutoff)
        series = _fees(client,selected)
        if selected:
            sleep(.65)
        refresh, receipts = public_shadow._fetch_books(client,selected,cutoff,screen,include_terms=True)
        public_shadow._verify_contracts(selected,refresh,books)
        _verify_contract_stations(meta,refresh)
        ready = now()
        second, _ = score(weather,meta,refresh,prior,ready)
        quotes = final_quotes(first,second)
        return dict(protocol=PROTOCOL, previous=head, account=fingerprint(account),
                    prior_snapshot=latest, collector=run, input_cutoff=cutoff.isoformat(),
                    screen_at=screen.isoformat(), ready=ready.isoformat(), metadata=meta,
                    prior_midpoints=prior, books=books, quote_batches=batches, maker_series=series,
                    refreshed_books=refresh, refresh_batches=receipts, weather=weather.records,
                    observed_books=count, screened=first, quotes=quotes,
                    freshness=freshness_receipts, valid_until=deadlines,
                    decisions=_decisions(quotes,account,ready,deadlines),
                    live_authorized=False, actual_fills=False)


def derive(doc, account, head, last, when):
    """Recalculate all candidates and all funding decisions before deriving any order."""
    require(doc["protocol"]==PROTOCOL and doc["previous"]==head and doc["account"]==fingerprint(account)
            and doc["live_authorized"] is False and doc["actual_fills"] is False, "Wrong pilot binding")
    cutoff, screen, ready = (stamp(doc[k]) for k in ("input_cutoff","screen_at","ready"))
    start, end = map(stamp,doc["collector"])
    prior = stamp(doc["prior_snapshot"])
    require(slot(cutoff) is not None and last<=cutoff<=screen<=ready<=when<=cutoff+timedelta(seconds=40)
            and when<=ready+timedelta(seconds=2)
            and 0<=(cutoff-prior).total_seconds()<=LIMITS.max_snapshot_age
            and start<prior+timedelta(minutes=1) and max(prior,start)<=end<=cutoff-timedelta(seconds=1),
            "Invalid pilot decision timing")
    meta, mids = doc["metadata"], doc["prior_midpoints"]
    require(set(mids)<=set(meta) and all(m["fee_type"]=="quadratic" and m["fee_multiplier"]==1
            and m["series_ticker"].startswith(("KXHIGH","KXLOWT"))
            and m["event_ticker"].split("-")[0]==m["series_ticker"]
            and parse_event_target_date(m["event_ticker"])==m["target_date_lst"]
            for m in meta.values()),
            "Unexpected pilot universe")
    public_shadow._check_batches(meta,doc["books"],doc["quote_batches"],cutoff,screen,refresh=False)
    public_shadow._verify_contracts(meta,doc["books"])
    weather = WeatherSnapshot(cutoff,records=doc["weather"])
    first, count = score(weather,meta,doc["books"],mids,screen)
    require(count>0 and count==doc["observed_books"] and fingerprint(first)==fingerprint(doc["screened"])
            and set(doc["valid_until"])=={q["ticker"] for q in first}, "First screen disagrees")
    deadlines = freshness.verify_sweep_freshness(
        doc.get("freshness"),
        doc["valid_until"],
        meta=meta,
        candidates=first,
        limits=FRESHNESS,
        cutoff=cutoff,
        weather_records=doc["weather"],
    )
    selected = public_shadow._selected_events(meta,first)
    fees = doc["maker_series"]
    require(set(fees)=={m["series_ticker"] for m in selected.values()}, "Missing fee terms")
    received = screen
    for name in sorted(fees):
        receipt = fees[name]
        received = _verify_times(receipt["clock"],received,ready)
        terms = receipt["terms"]
        require(terms["ticker"]==name and terms["fee_type"]=="quadratic"
                and shadow_orders.number(terms["fee_multiplier"],0) and terms["fee_multiplier"]==1,
                "Unsupported maker fees")
    refresh = doc["refreshed_books"]
    public_shadow._check_batches(selected,refresh,doc["refresh_batches"],received,when,refresh=True)
    public_shadow._verify_contracts(selected,refresh,doc["books"])
    _verify_contract_stations(meta,refresh)
    clocks = {}
    for batch in doc["refresh_batches"]:
        require(stamp(batch["received_at"])<=ready,"Late public price")
        for tk in batch["tickers"]:
            clocks[tk] = (batch["request_at"],batch["received_at"])
    second, _ = score(weather,meta,refresh,mids,ready)
    quotes = final_quotes(first,second)
    decisions = _decisions(quotes,account,ready,deadlines)
    require(weather.used==set(weather.records) and fingerprint(quotes)==fingerprint(doc["quotes"])
            and fingerprint(decisions)==fingerprint(doc["decisions"]), "Pilot repricing or allocation mismatch")
    orders = []
    for q, choice in zip(quotes,decisions,strict=True):
        if not choice["accepted"]:
            continue
        tk = q["ticker"]
        info = meta[tk]
        series = info["series_ticker"]
        book = dict(refresh[tk],maker_series=fees[series]["terms"])
        orders.append(dict(market_ticker=tk,series_ticker=series,station_icao=info["station_icao"],
            segment="TEMP_LONGSHOT_SELL",side="ask",limit_price=q["limit"],contracts=1,fee_dollars=0,
            model_prob=round(q["fair"],5),target_date_lst=q["day"],region=q["region"],
            expires=datetime.fromtimestamp(q["expires"],timezone.utc).isoformat(),
            market=book,close_time=book["close_time"],book_requested=clocks[tk][0],
            book_received=clocks[tk][1],yes_bid=float(book["yes_bid_dollars"]),
            yes_ask=float(book["yes_ask_dollars"])))
    return orders


def account_after_commit(account, order, when, debit):
    tk = order["market_ticker"]
    require(tk not in account["pending"],"Duplicate pilot exposure")
    account["pending"][tk] = dict(region=order["region"], risk=str(debit), qty=None)
    # Count the actual commitment time even if scoring crossed an hour boundary.
    account["recent"].append(when.timestamp())


def account_after_confirm(account, order, filled, keep):
    tk = order["market_ticker"]
    if filled:
        account["pending"][tk].update(qty=str(filled),risk=str(keep))
    else:
        del account["pending"][tk]


def fetch_settlement(trade):
    tk = trade["market_ticker"]
    require(re.fullmatch(r"KX(?:HIGH|LOWT)[A-Z]*-[A-Z0-9]+-[A-Z0-9.-]+",tk),
            "Unexpected pilot ticker")
    with httpx.Client(timeout=5,follow_redirects=False) as client:
        data, clock = _get(client,"/markets/"+tk)
    market = data["market"]
    require(market["ticker"]==tk, "Wrong settlement ticker")
    if market["status"] in ("active","closed","determined","disputed","amended"):
        return None
    result = {k:market[k] for k in ("ticker","event_ticker","strike_type","status","result",
              "settlement_value_dollars","expiration_value","close_time","settlement_ts","rules_primary")}
    result.update({k:market.get(k) for k in ("floor_strike","cap_strike")})
    return dict(market=result,clock=clock)


def apply_settlement(account, trade, receipt, last, when):
    m = receipt["market"]
    tk = trade["market_ticker"]
    position = account["pending"][tk]
    received = _verify_times(receipt["clock"], max(last,stamp(trade["close_time"])),when)
    require(received<=when<=received+timedelta(seconds=5) and m["status"]=="finalized"
            and m["ticker"]==tk and m["rules_primary"]==trade["market"]["rules_primary"]
            and position["qty"] is not None, "Unverified pilot settlement")
    value = Decimal(str(m["expiration_value"]))
    payout = Decimal(str(m["settlement_value_dollars"]))
    require(value.is_finite() and value==value.to_integral_value()
            and payout.is_finite() and payout in (0,1), "Invalid pilot payout")
    row = dict(m, market_ticker=tk, station_icao=trade["station_icao"],
               series_ticker=trade["series_ticker"], target_date=trade["target_date_lst"],
               fetched_at=received.isoformat(), settlement_value_dollars=int(payout))
    require(shadow_orders.valid_settlement(trade,row), "Exchange result disagrees with original market")
    net = Decimal(position["qty"])*(Decimal(str(trade["limit_price"]))-payout)
    account["equity"] = str(Decimal(account["equity"])+net)
    for day in {str(int(t.timestamp()//86400)) for t in (received,stamp(m["settlement_ts"]))}:
        account["losses"][day] = str(Decimal(account["losses"].get(day,"0"))+max(0,-net))
    del account["pending"][tk]
    return row
