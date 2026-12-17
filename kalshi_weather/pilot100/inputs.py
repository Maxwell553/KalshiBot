"""Build a small, replayable set of signals from an isolated snapshot of the research DB."""
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from kalshi_weather import backtest, fees, model, strategy as trading
from kalshi_weather import market_receipts, observation_index, stations, weather_mos, weather_nws
from .policy import LIMITS, profile, strategy
from .settlement_clock import RECEIPT_CLOCK
from .partitions import complete_temperature


def epoch(iso: str) -> float:
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timezone required")
    return dt.timestamp()


def fingerprint(obj) -> str:
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hashes() -> dict:
    modules = (backtest, model, trading, fees, market_receipts, observation_index,
               stations, weather_mos, weather_nws)
    paths = [Path(m.__file__) for m in modules]
    paths.append(Path(__file__).parents[1] / "shadow_orders.py")
    paths.extend(Path(__file__).parent.glob("*.py"))
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}


def build(db: Path, *, research_channels: bool = False) -> dict:
    with TemporaryDirectory(prefix="pilot100-") as directory:
        tmp = Path(directory) / "snapshot.sqlite"
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as src, \
                closing(sqlite3.connect(tmp)) as dst:
            src.backup(dst, pages=2048, sleep=0.05)
            data = backtest._precompute_portfolio_replay(tmp, pricing_max_age=LIMITS.max_snapshot_age)
            return signals(data, dst, research_channels=research_channels)


def signals(data: dict, db: sqlite3.Connection, *, research_channels: bool = False) -> dict:
    valid_fees = {t for (t,) in db.execute(
        "SELECT ticker FROM series WHERE fee_type='quadratic' AND fee_multiplier=1")}
    cfg, families, run_profile = signal_profile(research_channels)
    quotes, previous, books = [], {}, defaultdict(list)
    meta = data["mkt_meta"]
    accepted, ready_at, timing_at = market_receipts.timed_sweeps(
        db, meta, data["sweeps_by_ts"], data.get("snap_close_time_map", {}), max_age=LIMITS.max_snapshot_age)
    skipped = len(data["sweeps_by_ts"]) - len(accepted)
    exact, legacy = len(timing_at), len(accepted) - len(timing_at)
    # Fix the calendar before any strategy or freshness filter. Otherwise the
    # first/last no-signal day disappears from per-day returns.
    dates = [date.fromisoformat(meta[row[0]]["target_date_lst"])
             for rows in data["sweeps_by_ts"].values() for row in rows
             if meta[row[0]]["series_ticker"].startswith(families)]
    calendar = []
    if dates:
        start, end = min(dates), max(dates)
        calendar = [(start + timedelta(days=i)).isoformat() for i in range((end-start).days+1)]
    for stamp, rows in accepted.items():
        ready, timing = ready_at[stamp], timing_at.get(stamp)
        proposed = propose_sweep(data, stamp, rows, ready, cfg, families, valid_fees,
                                 previous, books, research_channels=research_channels, historical=True)
        if timing is not None:
            for q in proposed:
                q["book_requested"], q["book_received"] = timing[q["ticker"]]
        quotes.extend(proposed)
    names = sorted({q["ticker"] for q in quotes})
    return dict(profile=run_profile, sources=source_hashes(), quotes=quotes, max_ttl=3600,
                settlement_clock=RECEIPT_CLOCK,
                target_calendar=calendar, timed_sweeps=exact, legacy_sweeps=legacy,
                point_in_time_audit=data.get("point_in_time_audit"),
                books={t: sorted(books[t]) for t in names}, excluded_sweeps=skipped,
                sweeps=len(data["sweeps_by_ts"]))


def signal_profile(research_channels: bool):
    cfg = strategy()
    families = ("KXHIGH", "KXLOWT")
    run_profile = profile()
    if research_channels:
        # This separate research universe cannot be loaded as a pilot strategy.
        families += ("KXRAIN",)
        cfg = cfg.model_copy(update=dict(enable_scaled_channels=True, trade_rain_markets=True,
                                         enable_favorite_buy_maker=True, enable_dsm_bond_channel=True))
        run_profile = dict(research_only=True, strategy=cfg.model_dump(), live_authorized=False)
    return cfg, families, run_profile


def propose_sweep(data, stamp, rows, ready, cfg, families, valid_fees, previous, books,
                  *, research_channels: bool, historical: bool):
    """Score a single observed book. Only a historical run may attach later outcomes."""
    quotes = []
    ts = epoch(stamp)
    meta = data["mkt_meta"]
    now = datetime.fromtimestamp(ready, timezone.utc)
    bucket = backtest._bucket_key_utc(datetime.fromtimestamp(ts, timezone.utc))
    groups = defaultdict(list)
    for row in rows:
        tk, bid, ask, *_ = row
        m = meta[tk]
        if not m["series_ticker"].startswith(families):
            continue
        if not 0 <= bid < ask <= 1:
            continue
        books[tk].append([ts, ready, bid, ask])
        groups[(m["event_ticker"], m["station_icao"])].append(row)
    for key, group in groups.items():
        raw, hr, locked, n = data["raw_cache"].get((key, bucket), ({}, False, False, 0))
        entries = [(t, raw[t], b, a, hr, locked) for t, b, a, *_ in group if t in raw]
        rain = meta[group[0][0]]["series_ticker"] == "KXRAIN"
        # A partial first sweep can pollute the entire forecast bucket even
        # after all books return. Require both sets to agree before shrinking.
        if not rain and (set(raw) != {r[0] for r in group}
                         or not complete_temperature((r[0] for r in group), meta)):
            for tk, bid, ask, *_ in group:
                previous[tk] = (bid+ask)/2
            continue
        dsm = research_channels and not rain and data["dsm_cache"].get((key, bucket), False)
        fair, mid_sum = model.shrink_event_probs_with_traded_books(
            entries, is_partition=not rain) if entries else ({}, None)
        for tk, bid, ask, bs, az, _ in group:
            prev = previous.get(tk)
            previous[tk] = (bid+ask)/2
            m = meta[tk]
            close_iso = data["snap_close_time_map"].get((tk, stamp))
            if (tk not in fair or tk not in raw or m["series_ticker"] not in valid_fees
                    or not close_iso):
                continue
            close = epoch(close_iso)
            if close <= ready + cfg.min_minutes_to_close*60:
                continue
            proposal = trading.evaluate_market_opportunity(
                market_ticker=tk, series_ticker=m["series_ticker"], event_ticker=key[0],
                station_icao=key[1], target_date_lst=m["target_date_lst"],
                model_prob_yes=fair[tk], yes_bid=bid, yes_ask=ask, yes_bid_size=bs,
                yes_ask_size=az, close_time_iso=close_iso, fee_type=m["fee_type"],
                fee_multiplier=m["fee_multiplier"], bankroll_dollars=LIMITS.bankroll,
                current_region_exposure=0, current_total_exposure=0,
                max_open_exposure_dollars=LIMITS.open_risk, max_contracts_per_order=1,
                cfg=cfg, has_existing_position_or_order=False, now=now, tz_name=m["timezone"],
                model_sample_count=n, obs_physically_locked=locked, event_mid_sum=mid_sum,
                raw_model_prob_yes=raw[tk], prev_mid_price=prev, obs_is_dsm_confirmed=dsm)
            px = proposal.limit_price
            if (proposal.action != "PLACE_MAKER" or not proposal.is_maker or px is None
                    or proposal.contracts != 1 or proposal.fee_estimate != 0):
                continue
            if proposal.side == "ask" and bid < px <= ask:
                ahead = az if px == ask else 0
            elif research_channels and proposal.side == "bid" and bid <= px < ask:
                ahead = bs if px == bid else 0
            else:
                continue
            if ahead is None or ahead < 0:
                continue
            quotes.append(dict(ticker=tk, ready=ready, snapshot=ts, limit=px,
                               ahead=ahead, region=proposal.region,
                               edge=proposal.net_ev_per_contract, fair=fair[tk],
                               expires=min(ready+3600, close-cfg.min_minutes_to_close*60),
                               day=m["target_date_lst"]))
            if historical:
                if not m.get("settlement_ts") or epoch(m["settlement_ts"]) < close:
                    quotes.pop()
                    continue
                quotes[-1].update(settle=epoch(m["settlement_ts"]), result=m["result"],
                                  available_at=m["settlement_available_dt"].timestamp())
            if research_channels:
                quotes[-1].update(side=proposal.side, station=key[1], series=m["series_ticker"],
                                  dsm=dsm, locked=locked, raw=raw[tk], bid=bid, ask=ask)
    return quotes
