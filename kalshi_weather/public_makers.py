"""Optional demo maker entries priced from the public market's own book.

Public requests here are anonymous GETs. The demo venue may reject or never
fill the same quote. Even an accepted demo fill cannot establish public P&L.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import logging
import math
import time

import httpx

from .observation_index import _parse_utc_dt, _receipt_bound, latest_usable_temperature
from .config import DEFAULT_DEMO_TRADING_BASE_URL, DEFAULT_PUBLIC_MARKET_DATA_BASE_URL

log = logging.getLogger(__name__)
_IDENTITY = ("ticker", "event_ticker", "strike_type", "floor_strike", "cap_strike",
             "close_time", "rules_primary", "rules_secondary", "notional_value_dollars")


def require_demo_profile(settings):
    cfg = settings.strategy
    if (settings.safety.trading_env != "demo"
            or settings.trading_base_url != DEFAULT_DEMO_TRADING_BASE_URL
            or settings.market_data_base_url != DEFAULT_PUBLIC_MARKET_DATA_BASE_URL
            or cfg.use_prod_reference_oracle or cfg.enable_scaled_channels
            or cfg.trade_rain_markets or cfg.ladder_levels != 1 or cfg.allow_taker
            or not cfg.aggressive_longshot_maker or cfg.enable_dsm_bond_channel
            or cfg.enable_favorite_buy_maker):
        raise ValueError("Public maker mirror requires a demo-only, temperature-only, "
                         "single-level passive profile without the reference oracle")


def station_valid_until(db, station, day, limits, cutoff):
    """Earliest expiry of actual station data and a usable ensemble for this weather date."""
    if not station or not day or cutoff.tzinfo is None:
        return None
    obs = latest_usable_temperature(db, cutoff, station)
    if obs is None:
        return None
    obs_until = obs + timedelta(minutes=limits.max_obs_age_minutes)
    if cutoff >= obs_until:
        return None
    latest = None
    for init, receipt, published in db.execute("""
        SELECT DISTINCT r.init_time_utc, r.fetched_at, r.availability_time_utc
        FROM open_meteo_runs r
        JOIN open_meteo_daily_members d USING(station_icao,model_id,init_time_utc)
        WHERE r.station_icao=? AND d.target_date_lst=? AND r.member_count>1
        AND r.model_id IN ('ecmwf_aifs025_ensemble','ecmwf_ifs025_ensemble',
                           'ncep_gefs025','cmc_gem_geps')
        AND COALESCE(d.hours_count,24)>=22
        AND d.min_temp_f BETWEEN -55 AND 135 AND d.max_temp_f BETWEEN d.min_temp_f AND 135
    """, (station, day)):
        run, seen, issued = _parse_utc_dt(init), _receipt_bound(receipt), _parse_utc_dt(published)
        if (run is None or seen is None or issued is None or max(run, seen, issued) > cutoff
                or not run <= issued or run > seen):
            continue
        if latest is None or run > latest:
            latest = run
    if latest is None:
        return None
    expires = min(obs_until, latest + timedelta(hours=limits.max_forecast_age_hours))
    return expires if cutoff < expires else None


def fresh_station(db, proposal, limits):
    """Require recent observations and a received ensemble for this station and day."""
    return station_valid_until(db, proposal.station_icao, proposal.target_date_lst,
                               limits, datetime.now(timezone.utc)) is not None


def _get(client, tickers, base=DEFAULT_PUBLIC_MARKET_DATA_BASE_URL):
    start = time.monotonic()
    response = client.get(base + "/markets",
                          params={"tickers": ",".join(tickers), "limit": len(tickers)})
    response.raise_for_status()
    server = parsedate_to_datetime(response.headers["Date"])
    now = datetime.now(timezone.utc)
    if time.monotonic() - start > 4 or abs((now - server).total_seconds()) > 5:
        raise ValueError("Stale public book")
    data = response.json()
    rows = {m["ticker"]: m for m in data["markets"]}
    if data.get("cursor") or len(rows) != len(data["markets"]) or rows.keys() - set(tickers):
        raise ValueError("Ambiguous public market batch")
    return rows


def _quote(market):
    b, a, bs, az = (float(market[k]) for k in
                    ("yes_bid_dollars", "yes_ask_dollars", "yes_bid_size_fp", "yes_ask_size_fp"))
    if not (0 <= b < a <= 1 and 0 <= bs < math.inf and 0 <= az < math.inf):
        raise ValueError("Invalid quote")
    return b, a, bs, az


def matches(demo, public):
    if not (demo and public and demo.get("status") == public.get("status") == "active"
            and demo.get("rules_primary") and demo.get("close_time")
            and demo.get("strike_type") in ("greater", "between", "less")
            and all(demo.get(k) == public.get(k) for k in _IDENTITY)):
        return False
    try:
        _quote(public)
        return True
    except (KeyError, ValueError, TypeError):
        return False


def entry_records(records):
    """Use all six simultaneous public brackets or omit the entire event."""
    groups = defaultdict(list)
    for r in records:
        if r["series_ticker"].startswith(("KXHIGH", "KXLOWT")):
            groups[r["event_ticker"]].append(r)
    events = [g for g in groups.values() if len(g) == 6
              and len({r["market"]["ticker"] for r in g}) == 6]
    selected = []
    with httpx.Client(timeout=4, follow_redirects=False) as client:
        for start in range(0, len(events), 15):
            if start:
                time.sleep(1.1)
            batch = events[start:start+15]
            try:
                started = datetime.now(timezone.utc)
                books = _get(client, [r["market"]["ticker"] for g in batch for r in g])
                received = datetime.now(timezone.utc)
                for group in batch:
                    if all(matches(r["market"], books.get(r["market"]["ticker"])) for r in group):
                        selected.extend(dict(r, market=books[r["market"]["ticker"]],
                                             public_started=started, public_received=received) for r in group)
            except httpx.HTTPStatusError as exc:
                log.warning("Omitting public market batch (HTTP %d)", exc.response.status_code)
                if exc.response.status_code == 429:
                    break
            except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError) as exc:
                log.warning("Omitting public market batch (%s)", type(exc).__name__)
    log.info("Public maker mirror matched %d/%d contracts", len(selected), len(records))
    return selected


def confirm_ask(proposal, demo, min_minutes, ttl_minutes, *, event=None, capture=None):
    """Recheck the actual public price and size before a single passive demo ask."""
    tk, px = proposal.market_ticker, proposal.limit_price
    if not (proposal.is_maker and proposal.side == "ask" and px and demo.get("ticker") == tk):
        return None
    try:
        names = [tk] if event is None else [r["market"]["ticker"] for r in event]
        if event is not None and (len(names) != 6 or len(set(names)) != 6 or tk not in names):
            return None
        with httpx.Client(timeout=4, follow_redirects=False) as client:
            anchor = time.monotonic()
            started = datetime.now(timezone.utc)
            fresh_demo = _get(client, [tk], DEFAULT_DEMO_TRADING_BASE_URL).get(tk)
            demo_received = datetime.now(timezone.utc)
            books = _get(client, names)
            received = datetime.now(timezone.utc)
            live = books.get(tk)
        if event is not None:
            for r in event:
                original = r["market"]
                new = books.get(original["ticker"])
                if not matches(original, new) or _quote(original)[:2] != _quote(new)[:2]:
                    return None
        if not matches(demo, live) or not matches(fresh_demo, live):
            return None
        b, a, bs, az = _quote(live)
        db, da, _, _ = _quote(fresh_demo)
        if not (b == proposal.yes_bid and a == proposal.yes_ask and b < px <= a
                and db < px <= da and min(bs, az) >= 1 and (bs-az)/(bs+az) <= .30):
            return None
        close = datetime.fromisoformat(live["close_time"].replace("Z", "+00:00"))
        if close.tzinfo is None:
            return None
        now = time.time()
        expiry = int(min(close.timestamp() - 60*min_minutes, now + 60*min(15, ttl_minutes)))
        if expiry <= now + 5:
            return None
        if capture is not None:
            capture.update(anchor=anchor, started=started, demo_received=demo_received, received=received,
                           books=books, demo=fresh_demo)
        return expiry
    except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError):
        return None
