import pytest

from kalshi_weather import market_receipts as receipts
from kalshi_weather.pilot100 import inputs
from kalshi_weather.storage import WeatherStorage


STAMP = "2026-12-17T02:07:00Z"
SERIES = "KXHIGHNY"
EV = SERIES+"-26DEC17"
TK = EV+"-T48"
END = "2026-12-18T05:00:00Z"


def at(sec):
    return f"2026-12-17T02:07:{sec}Z"


@pytest.fixture
def db(monkeypatch):
    with WeatherStorage(":memory:") as storage:
        conn = storage.conn
        conn.execute("INSERT INTO series(ticker,fee_type,fee_multiplier,updated_at) VALUES(?, 'quadratic',1,?)",
                     (SERIES, STAMP))
        conn.execute("""INSERT INTO station_mappings
            (target_key,series_ticker,city_name,icao_station,timezone,settlement_source,rules_excerpt,
             is_non_obvious_station,dst_lst_note,verified_at) VALUES(?,?,'NY','KNYC','America/New_York','NWS','',0,'',?)""",
                     (SERIES, SERIES, STAMP))
        times = iter([at("08.010"), at("11.246"), at("35.000")])
        monkeypatch.setattr(receipts, "_now", lambda: next(times))
        yield conn


def record(db, complete=True):
    run = receipts.MarketPass(db, STAMP)
    market = dict(ticker=TK, event_ticker=EV, strike_type="greater", floor_strike=48, close_time=END)
    run.received(SERIES, [market], at("08.112"), at("09.378"))
    run.finish(1 if complete else 2, 1)
    return receipts.load_receipts(db)[STAMP]


def research():
    return dict(mkt_meta={TK: dict(series_ticker=SERIES, event_ticker=EV, station_icao="KNYC",
                                    timezone="America/New_York", strike_type="greater", floor_strike=48,
                                    cap_strike=None, target_date_lst="2026-12-17",
                                    fee_type="quadratic", fee_multiplier=1)},
                snap_close_time_map={(TK, STAMP): END}, sweeps_by_ts={STAMP: [(TK, .19, .20, 3, 2, 0)]})


def test_market_pass_replay_after_last_batch_and_never_retime(db, monkeypatch):
    original = record(db)
    assert not receipts.MarketPass(db, STAMP).owned
    assert receipts.load_receipts(db)[STAMP] == original
    data = research()
    monkeypatch.setattr(inputs, "propose_sweep", lambda data, stamp, rows, ready, *a, **kw:
                        [dict(ticker=TK, ready=ready)])
    run = inputs.signals(data, db)
    assert run["quotes"] == [dict(ticker=TK, book_requested=inputs.epoch(at("08.112")),
                                   book_received=inputs.epoch(at("09.378")), ready=inputs.epoch(at("11.246")))]
    assert run["timed_sweeps"] == 1 and run["legacy_sweeps"] == 0


def test_incomplete_receipt_never_falls_back_to_legacy_clock(db):
    record(db, complete=False)
    db.execute("""INSERT INTO collector_runs(started_at,finished_at,status,markets_logged,mode)
                  VALUES(?,?,'succeeded',1,'collect')""", (STAMP, at("59")))
    assert inputs.signals(research(), db)["excluded_sweeps"] == 1


@pytest.mark.parametrize("field,bad", [("station_icao", "KJFK"), ("floor_strike", 50),
                                       ("event_ticker", "other"), ("timezone", "UTC"), ("fee_multiplier", 2)])
def test_changed_contract_metadata_excluded(db, field, bad):
    record(db)
    data = research()
    data["mkt_meta"][TK][field] = bad
    assert inputs.signals(data, db)["excluded_sweeps"] == 1


def test_legacy_quote_cannot_be_retimestamped(db):
    db.execute("INSERT INTO market_snapshots(snapshot_ts,market_ticker,series_ticker,event_ticker) VALUES(?,?,?,?)",
               (STAMP, TK, SERIES, EV))
    assert not receipts.MarketPass(db, STAMP).owned
    assert receipts.load_receipts(db) == {}


def test_single_collector_completion_cannot_certify_two_snapshot_minutes(db):
    from research.inventory_audit import timed_sweeps
    following = "2026-12-17T02:08:00Z"
    db.execute("""INSERT INTO collector_runs(started_at,finished_at,status,markets_logged,mode)
                  VALUES(?,?,'succeeded',1,'collect')""", (at("38"), "2026-12-17T02:10:14Z"))
    data = research()
    # The other minute can disappear under a date, market or settlement filter.
    for label in (STAMP, following):
        db.execute("INSERT INTO market_snapshots(snapshot_ts,market_ticker,series_ticker,event_ticker) VALUES(?,?,?,?)",
                   (label, TK, SERIES, EV))
    assert inputs.signals(data, db)["excluded_sweeps"] == 1
    assert timed_sweeps(db, data["mkt_meta"], data["sweeps_by_ts"], data["snap_close_time_map"]) == ({}, {}, {})


def test_unrelated_later_minute_does_not_invalidate_earlier_pass(db):
    db.execute("""INSERT INTO collector_runs(started_at,finished_at,status,markets_logged,mode)
                  VALUES(?,?,'succeeded',1,'collect')""", (at("38"), at("59")))
    for label in (STAMP, "2026-12-17T02:08:00Z"):
        db.execute("INSERT INTO market_snapshots(snapshot_ts,market_ticker,series_ticker,event_ticker) VALUES(?,?,?,?)",
                   (label, TK, SERIES, EV))
    assert receipts.legacy_completions(db, [STAMP]) == {STAMP: inputs.epoch(at("59"))+1}
