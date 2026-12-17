"""Recover older closed markets that may have fallen off the first settled page."""
from collections import defaultdict
from datetime import datetime
import logging
import re

from .storage import utc_now_iso
from .settlement_auditor import _payout, parse_expiration_numeric

logger = logging.getLogger(__name__)


def overdue(conn, now=None):
    """Report separately from finalized contracts. Expected expiry is not a payout."""
    return [dict(row) for row in conn.execute("""
        SELECT m.ticker, m.series_ticker, m.event_ticker, m.status AS local_status,
               m.close_time, m.expected_expiration_time, m.strike_type, m.floor_strike, m.cap_strike,
               EXISTS (SELECT 1 FROM demo_fills f WHERE f.market_ticker=m.ticker) AS has_fill
        FROM markets m LEFT JOIN settlements s ON m.ticker=s.market_ticker
        WHERE (m.series_ticker GLOB 'KXHIGH*' OR m.series_ticker GLOB 'KXLOWT*'
               OR m.series_ticker='KXRAIN')
          AND (s.result IS NULL OR s.result NOT IN ('yes','no') OR s.settlement_ts IS NULL
               OR s.settlement_value_dollars IS NULL OR NULLIF(s.expiration_value,'') IS NULL)
          AND julianday(m.close_time) <= julianday(?1)
          AND (COALESCE(julianday(m.expected_expiration_time),julianday(m.close_time)+1) <= julianday(?1)
               OR m.status IN ('finalized','settled'))
        ORDER BY has_fill DESC, m.updated_at, m.ticker
        """, (now or utc_now_iso(),))]


def backlog(conn):
    rows = overdue(conn)
    return dict(overdue_contracts=len(rows), with_recorded_fills=sum(r["has_fill"] for r in rows),
                locally_final_without_receipt=sum(r["local_status"] in ("finalized","settled") for r in rows),
                blocking_contracts=sum(bool(r["has_fill"] or r["local_status"] in ("finalized","settled")) for r in rows),
                markets=[{k:r[k] for k in ("ticker","local_status","expected_expiration_time","has_fill")}
                         for r in rows])


def by_series(conn):
    groups = defaultdict(list)
    for row in overdue(conn):
        groups[row["series_ticker"]].append(row)
    return groups


def _same_market(row, market):
    tk = row["ticker"]
    return (market.get("ticker")==tk and market.get("event_ticker")==row["event_ticker"]
            and isinstance(row["event_ticker"], str) and tk.startswith(row["event_ticker"]+"-")
            and row["event_ticker"].startswith(row["series_ticker"]+"-")
            and all(row[k]==market.get(k) for k in ("strike_type","floor_strike","cap_strike","close_time")))


def _final(market):
    if (market.get("status")!="finalized" or market.get("result") not in ("yes","no")
            or market.get("is_provisional",False) is not False):
        return False
    raw = market.get("expiration_value")
    value = parse_expiration_numeric(raw)
    rain = market["ticker"].startswith("KXRAIN-")
    kind, floor, cap = (market.get(k) for k in ("strike_type","floor_strike","cap_strike"))
    if rain and str(raw).lower() in ("yes","no") and kind=="greater" and floor==0 and cap is None:
        expected = raw.lower()=="yes"
    elif value is not None and (not rain or value>=0):
        expected = _payout(value,kind,floor,cap)
    else:
        return False
    if expected is None or expected != (market["result"]=="yes"):
        return False
    try:
        closed, paid = (datetime.fromisoformat(market[k]) for k in ("close_time","settlement_ts"))
        return (closed.tzinfo is not None and paid.tzinfo is not None and
                closed <= paid <= datetime.now(paid.tzinfo)
                and type(market["settlement_value_dollars"]) is not bool
                and float(market["settlement_value_dollars"]) == int(market["result"]=="yes"))
    except (KeyError,ValueError,TypeError,OverflowError):
        return False


def recover(client, storage, series, pending, recent):
    """Verify previously tracked contracts even if recent pagination is empty.

    An ungraded response may refresh the market status, never the settlement
    ledger. Poll only locally observed, overdue tickers on the public endpoint.
    """
    found = {m["ticker"]:m for m in recent}
    waiting = []
    for row in pending:
        tk = row["ticker"]
        m = found.pop(tk,None)
        if not re.fullmatch(r"[A-Z0-9.-]+",tk):
            logger.warning("Invalid settlement ticker %r",tk)
            continue
        if m is None:
            try:
                m = client.get_market(tk)
            except Exception as exc:
                logger.warning("Delayed settlement unavailable for %s: %s",tk,exc)
                continue
        if not isinstance(m,dict) or not _same_market(row,m):
            logger.warning("Delayed settlement terms disagree for %s",tk)
            continue
        if _final(m):
            found[tk]=m
        elif (m.get("status")=="closed" and not m.get("result") and not m.get("settlement_ts")
              and m.get("settlement_value_dollars") is None and not m.get("expiration_value")
              and row["local_status"] not in ("finalized","settled")):
            waiting.append(m)
        else:
            logger.warning("Delayed settlement unverified for %s",tk)
    if waiting:
        storage.upsert_markets(series,waiting)
    return list(found.values())
