"""One prospective public weather observation. No orders, credentials, or simulated outcomes.

Capture an immutable-by-name candidate set before the fill window. Later, check
recorded public trades for one-contract queue eligibility, never exchange fills.
"""
from collections import defaultdict
from contextlib import closing
from datetime import timedelta
from hashlib import sha256
import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import httpx

from . import backtest
from .book_comparison import _books, now, stamp
from .collector import parse_event_target_date
from .config import DEFAULT_PUBLIC_MARKET_DATA_BASE_URL as PUBLIC
from .pilot100.inputs import fingerprint, propose_sweep, signal_profile, source_hashes
from .pilot100.policy import matches_profile
from .pilot100.partitions import complete_temperature
from .pilot100.replay import Scenario
from .pilot100.tape import backfill
from .stations import build_target_key, is_celsius_contract
from .weather_snapshot import WeatherSnapshot


def universe(db, cutoff):
    """Discover active contracts without consulting future results or including settled-only markets."""
    latest = db.execute("SELECT MAX(snapshot_ts) FROM market_snapshots").fetchone()[0]
    if not latest or not 0 <= (cutoff-stamp(latest)).total_seconds() <= 1800:
        raise ValueError("Missing or stale market inventory")
    mappings = dict(db.execute("SELECT target_key, icao_station FROM station_mappings"))
    meta, previous = {}, {}
    for r in db.execute("""
        SELECT m.ticker, m.event_ticker, m.series_ticker, m.strike_type, m.floor_strike,
               m.cap_strike, m.updated_at, ms.yes_bid_dollars, ms.yes_ask_dollars,
               s.fee_type, s.fee_multiplier
        FROM market_snapshots ms JOIN markets m ON m.ticker=ms.market_ticker
        JOIN series s ON s.ticker=m.series_ticker
        WHERE ms.snapshot_ts=? AND ms.status='active' AND m.status='active'
          AND m.event_ticker=ms.event_ticker AND m.series_ticker=ms.series_ticker
          AND s.fee_type='quadratic' AND s.fee_multiplier=1
        ORDER BY m.event_ticker, m.ticker""", (latest,)):
        tk, series = r["ticker"], r["series_ticker"]
        if is_celsius_contract(series):
            continue
        if series != "KXRAIN" and not series.startswith(("KXHIGH", "KXLOWT")):
            continue
        station = mappings.get(build_target_key(series, {"ticker": tk}))
        day = parse_event_target_date(r["event_ticker"])
        if not station or not day or not r["strike_type"] or stamp(r["updated_at"]) > cutoff:
            continue
        meta[tk] = dict(series_ticker=series, event_ticker=r["event_ticker"], station_icao=station,
                        target_date_lst=day, fee_type=r["fee_type"], fee_multiplier=r["fee_multiplier"],
                        strike_type=r["strike_type"], floor_strike=r["floor_strike"], cap_strike=r["cap_strike"])
        bid, ask = r["yes_bid_dollars"], r["yes_ask_dollars"]
        if bid is not None and ask is not None and 0 <= bid < ask <= 1:
            previous[tk] = (bid + ask) / 2
    if not meta:
        raise ValueError("No active weather inventory")
    return latest, meta, previous


def batches(meta):
    groups = defaultdict(list)
    for tk, m in meta.items():
        groups[m["event_ticker"]].append(tk)
    batch = []
    for tickers in groups.values():
        if len(tickers) > 50:
            raise ValueError("Cannot capture the event in one batch")
        if len(batch) + len(tickers) > 50:
            yield batch
            batch = []
        batch.extend(tickers)
    if batch:
        yield batch


def evidence_sources():
    files = [Path(__file__), Path(__file__).with_name("weather_snapshot.py"), Path(__file__).with_name("book_comparison.py"),
             Path(__file__).with_name("config.py"), Path(__file__).with_name("stations.py")]
    return source_hashes() | {p.name: sha256(p.read_bytes()).hexdigest() for p in files}


def _verify_contracts(meta, books, initial=None):
    for tk, book in books.items():
        if (tk not in meta or book.get("ticker") != tk or is_celsius_contract(tk, book)
                or any(k not in book or book[k] != meta[tk][k] or isinstance(book[k], bool)
                       for k in ("event_ticker","strike_type","floor_strike","cap_strike"))
                or (initial is not None and (tk not in initial or
                    stamp(initial[tk]["close_time"]) != stamp(book["close_time"])))):
            raise ValueError("Public contract identity or close time changed")


def _score(weather, meta, books, previous, ready):
    cutoff = weather.cutoff
    key = cutoff.isoformat()
    rows, closes = [], {}
    for tk in sorted(books):
        m = books[tk]
        if m["ticker"] != tk or tk not in meta or m["status"] != "active":
            raise ValueError("Invalid active market identity")
        try:
            bid, ask, bs, az = [float(m[k]) for k in ("yes_bid_dollars", "yes_ask_dollars",
                                                        "yes_bid_size_fp", "yes_ask_size_fp")]
            if not (0 <= bid < ask <= 1 and all(math.isfinite(s) and s >= 0 for s in (bs, az))
                    and stamp(m["close_time"]) > cutoff):
                continue
        except (TypeError, ValueError, AttributeError):
            continue
        rows.append((tk, bid, ask, bs, az, None))
        closes[(tk, key)] = m["close_time"]
    # Do not renormalize a temperature event over a partial set of books.
    # Rain city contracts are independent, even when grouped by one event ticker.
    present = {r[0] for r in rows}
    incomplete = {m["event_ticker"] for tk, m in meta.items()
                  if tk not in present and m["series_ticker"] != "KXRAIN"}
    events = defaultdict(list)
    for tk, m in meta.items():
        if m["series_ticker"] != "KXRAIN":
            events[m["event_ticker"]].append(tk)
    incomplete.update(event for event, names in events.items()
                      if not complete_temperature(names, meta))
    rows = [r for r in rows if meta[r[0]]["event_ticker"] not in incomplete]
    raw, dsm = backtest._price_snapshot_events(weather, meta, {key: rows}, {key: cutoff})
    data = dict(mkt_meta=meta, raw_cache=raw, dsm_cache=dsm, snap_close_time_map=closes)
    cfg, families, _ = signal_profile(True)
    quotes = propose_sweep(data, key, rows, ready.timestamp(), cfg, families,
                           {m["series_ticker"] for m in meta.values()}, previous.copy(),
                           defaultdict(list), research_channels=True, historical=False)
    for q in quotes:
        q["expires"] = min(q["expires"], q["ready"]+900)
    return quotes, len(rows)


def _fetch_books(client, meta, cutoff, started, *, include_terms=False):
    books, receipts = {}, []
    for i, tickers in enumerate(batches(meta)):
        if i:
            sleep(.65)
        opts = {"include_terms": True} if include_terms else {}
        markets, timing = _books(client, PUBLIC, tickers, started, cutoff, **opts)
        receipts.append(dict(tickers=tickers, **timing))
        books.update({tk: m for tk, m in markets.items() if m["status"] == "active"})
    return books, receipts


def _selected_events(meta, candidates):
    events = {meta[q["ticker"]]["event_ticker"] for q in candidates}
    return {tk: m for tk, m in meta.items() if m["event_ticker"] in events}


def _confirmed(weather, meta, previous, first, refresh, ready):
    # Reprice every bracket in the selected events. Never carry over the
    # original price or queue, or open a new side that did not pass screening.
    eligible = {(q["ticker"], q["side"]) for q in first}
    quotes, _ = _score(weather, meta, refresh, previous, ready)
    return [q for q in quotes if (q["ticker"], q["side"]) in eligible]


def capture(path, client):
    sources = evidence_sources()
    cutoff = now()
    with closing(backtest._open_readonly_sqlite(path)) as db:
        db.execute("BEGIN")
        latest, meta, previous = universe(db, cutoff)
        audit = backtest._PointInTimeAudit()
        index = backtest._AsOfDataIndex(db, audit)
        for m in meta.values():
            m["timezone"] = index.get_timezone(m["station_icao"])
        meta = {tk: m for tk, m in meta.items() if m["timezone"]}
        started = now()
        books, times = _fetch_books(client, meta, cutoff, started)
        _verify_contracts(meta, books)
        screen_at = now()
        weather = WeatherSnapshot(cutoff, reader=index)
        first, count = _score(weather, meta, books, previous, screen_at)
        if not count:
            raise ValueError("Missing public quotes")
        selected = _selected_events(meta, first)
        if selected:
            sleep(.65)
        refreshed, receipts = _fetch_books(client, selected, cutoff, screen_at)
        _verify_contracts(selected, refreshed, books)
        ready = now() + timedelta(seconds=2)
        quotes = _confirmed(weather, meta, previous, first, refreshed, ready)
    if not cutoff <= started <= screen_at < ready <= started + timedelta(seconds=35):
        raise ValueError("Slow or inconsistent public sweep")
    if sources != evidence_sources():
        raise ValueError("Research source changed during capture")
    result = dict(version=3, profile=signal_profile(True)[2], sources=sources,
                  input_cutoff=cutoff.isoformat(), prior_snapshot=latest, screen_at=screen_at.isoformat(),
                  quote_batches=times, books=books, metadata=meta, prior_midpoints=previous,
                  observed_books=count, excluded=dict(missing_or_inactive=len(meta)-len(books),
                  invalid_book=len(books)-count), timing=audit.to_dict(), weather=weather.records,
                  screened=first, refreshed_books=refreshed, refresh_batches=receipts,
                  ready=ready.isoformat(), quotes=quotes, live_authorized=False, validated=False,
                  measure="Individual candidate queue eligibility only. No orders or returns.")
    reproduce(result)
    return result


def _check_batches(meta, books, batches_read, start, end, *, refresh):
    seen = set()
    event_batch = {}
    for i, batch in enumerate(batches_read):
        sent, server, received = map(stamp, (batch["request_at"], batch["server_at"], batch["received_at"]))
        if (not start <= sent <= received <= end or (received-sent).total_seconds() > 5
                or abs((received-server).total_seconds()) > 5
                or (refresh and max((end-received).total_seconds(), (end-server).total_seconds()) > 5)):
            raise ValueError("Stale or invalid quote receipt")
        for tk in batch["tickers"]:
            if tk in seen or tk not in meta or event_batch.setdefault(meta[tk]["event_ticker"], i) != i:
                raise ValueError("Duplicate or split market event")
            seen.add(tk)
        start = received
    if seen != set(meta) or not set(books) <= seen:
        raise ValueError("Incomplete market request inventory")


def reproduce(data):
    """Recompute the screening and final quotes without reading mutable weather tables."""
    if data.get("version") not in (2, 3) or data.get("live_authorized") is not False:
        raise ValueError("Expected a research snapshot with frozen weather inputs")
    if not matches_profile(data["profile"], signal_profile(True)[2]):
        raise ValueError("Forecast profile changed")
    cutoff, screen, ready = map(stamp, (data["input_cutoff"], data["screen_at"], data["ready"]))
    meta, previous = data["metadata"], data["prior_midpoints"]
    if data["version"] == 3:
        _verify_contracts(meta, data["books"])
        _verify_contracts(meta, data["refreshed_books"], data["books"])
    if not (0 <= (cutoff-stamp(data["prior_snapshot"])).total_seconds() <= 1800
            and cutoff <= screen < ready <= cutoff + timedelta(seconds=40)):
        raise ValueError("Inconsistent research clock")
    _check_batches(meta, data["books"], data["quote_batches"], cutoff, screen, refresh=False)
    weather = WeatherSnapshot(cutoff, records=data["weather"])
    first, count = _score(weather, meta, data["books"], previous, screen)
    if first != data["screened"] or count != data["observed_books"] or count == 0:
        raise ValueError("Screening mismatch")
    _check_batches(_selected_events(meta, first), data["refreshed_books"], data["refresh_batches"],
                   screen, ready, refresh=True)
    quotes = _confirmed(weather, meta, previous, first, data["refreshed_books"], ready)
    if quotes != data["quotes"] or weather.used != set(weather.records):
        raise ValueError("Repriced quotes or weather inputs disagree")
    current = evidence_sources()
    return dict(books=count, weather_requests=len(weather.used), screened=len(first), confirmed=len(quotes),
                public_strikes_checked=data["version"] == 3,
                source_changes=sorted(k for k, v in data["sources"].items() if current.get(k) != v),
                live_authorized=False)


def seal(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (fingerprint(data) + ".json")
    with dest.open("x") as out:
        json.dump(data, out, sort_keys=True, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    if now() >= stamp(data["ready"]):
        raise ValueError("Late capture. Exclude this observation.")
    return dest


def read_seal(path, observed):
    data = json.loads(path.read_text())
    ready = stamp(data["ready"])
    if (path.stem != fingerprint(data) or data.get("live_authorized") is not False
            or not stamp(data["input_cutoff"]).timestamp() <= path.stat().st_mtime < ready.timestamp()
            or any(not stamp(data["input_cutoff"]) <= stamp(b["request_at"]) <= stamp(b["received_at"]) < ready
                   for b in data["quote_batches"])):
        raise ValueError("Invalid capture or receipt times")
    if "version" in data:
        reproduce(data)
    if observed < ready + timedelta(seconds=930):
        raise ValueError("Observation window not finished")
    seen = set()
    for q in data["quotes"]:
        if (q["ticker"] in seen or q["ready"] != ready.timestamp()
                or not q["ready"] < q["expires"] <= q["ready"]+900
                or q["side"] not in ("bid", "ask") or "result" in q or "settle" in q):
            raise ValueError("Invalid prospective observation")
        seen.add(q["ticker"])
    return data


def grade_eligibility(path):
    from decimal import Decimal
    from .capacity_study import match_resting_ask
    data = read_seal(path, now())
    # Never reuse a partial tape cached while this window was still open.
    with TemporaryDirectory(prefix="shadow-grading-") as fresh:
        tape = backfill(data, Path(fresh)) if data["quotes"] else {}
    if set(tape) != {q["ticker"] for q in data["quotes"]}:
        raise ValueError("Missing or unexpected public trade window")
    remaining = {}
    for trades in tape.values():
        for _, _, _, qty, uid in trades:
            if uid in remaining:
                raise ValueError("Duplicate public trade")
            remaining[uid] = Decimal(str(qty))
    rows = []
    for q in data["quotes"]:
        fills = match_resting_ask(q, tape[q["ticker"]], Scenario("displayed_queue"),
                                  requested_contracts=1, remaining_print_qty=remaining)
        rows.append(dict(ticker=q["ticker"], side=q["side"], limit=q["limit"],
                         eligible_quantity=sum(f["qty"] for f in fills),
                         public_ids=[f["trade_id"] for f in fills]))
    digest = fingerprint(tape)
    archive = path.parent / "tapes" / (digest + ".json")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        if fingerprint(json.loads(archive.read_text())) != digest:
            raise ValueError("Corrupt archived tape")
    else:
        with archive.open("x") as out:
            json.dump(tape, out, sort_keys=True, allow_nan=False)
    return dict(capture=path.stem, eligible=rows, tape_sha256=digest, live_authorized=False,
                graded_at=now().isoformat(), public_records=len(remaining),
                grading_sources={p.name: sha256(p.read_bytes()).hexdigest() for p in
                                 (Path(__file__), Path(__file__).with_name("capacity_study.py"),
                                  Path(__file__).parent / "pilot100" / "tape.py",
                                  Path(__file__).parent / "pilot100" / "replay.py")},
                measurement="One-contract public trade matches. No confirmed fills or portfolio profit.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=Path("data/kalshi_weather.sqlite"))
    p.add_argument("--folder", type=Path, default=Path("data/pilot100/public-shadow"))
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--grade", type=Path)
    actions.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.verify:
        doc = json.loads(args.verify.read_text())
        if fingerprint(doc) != args.verify.stem:
            raise ValueError("Invalid capture hash")
        print(json.dumps(reproduce(doc), indent=2))
    elif args.grade:
        print(json.dumps(grade_eligibility(args.grade), indent=2))
    else:
        with httpx.Client(timeout=5) as client:
            obs = capture(args.db, client)
        saved = seal(args.folder, obs)
        print(json.dumps(dict(path=str(saved), ready=obs["ready"], public_books=obs["observed_books"],
                              candidates=len(obs["quotes"]), live_authorized=False), indent=2))
