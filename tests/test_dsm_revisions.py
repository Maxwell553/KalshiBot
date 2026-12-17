"""Correction clocks, transactional history, and locked-temperature entry protection."""
from datetime import datetime, timezone
import sqlite3

import pytest

from kalshi_weather import storage
from kalshi_weather.observation_index import ObservationIndex
from kalshi_weather.pilot100.policy import strategy
from kalshi_weather.strategy import evaluate_market_opportunity

DAY = "2026-12-04"
REPORT = dict(station_icao="KHOU", target_date_lst=DAY, as_of_lst_hhmm="1500",
              max_temp_f=88, min_temp_f=71, max_time_lst="1152", min_time_lst="0723",
              raw_text="KHOU DS 1500 04/12 881152/ 710723//")


def read(index, clock):
    return index.load_intraday_observed_extremes_detailed(
        station_icao="KHOU", target_date_lst=DAY,tz_name="America/Chicago",
        as_of_dt=datetime.fromisoformat(DAY+"T"+clock+"Z"))[:2]


def test_revised_history_replays_across_restart(tmp_path, monkeypatch):
    path = tmp_path/"reports.sqlite"
    now = "21:02:00"
    monkeypatch.setattr(storage, "utc_now_iso", lambda: DAY+"T"+now+"Z")
    with storage.WeatherStorage(path) as db:
        db.upsert_nws_dsm_reports([REPORT])
        prior = ObservationIndex(db.conn)
        now = "21:07:00"
        assert db.upsert_nws_dsm_reports([REPORT]) == 0
        now = "21:10:00"
        db.upsert_nws_dsm_reports([dict(REPORT,max_temp_f=86,min_temp_f=None,raw_text="COR")])
        now = "21:15:00"
        db.upsert_nws_dsm_reports([dict(REPORT,max_temp_f=85,raw_text="CLI:CLIHOU")])
        db.upsert_nws_dsm_reports([dict(REPORT,max_temp_f=84,raw_text="CLI:CLIHOU")])
        assert read(prior,"21:16:00") == (88,71)
    with storage.WeatherStorage(path) as db:
        assert db.conn.execute("SELECT COUNT(*) FROM nws_dsm_revisions").fetchone()[0] == 3
        index = ObservationIndex(db.conn)
        for clock,expected in [("21:02:00",(None,None)),("21:02:01",(88,71)),("21:10:00",(88,71)),
                                ("21:10:01",(86,71)),("21:15:00",(86,71)),("21:15:01",(84,71))]:
            assert read(index,clock) == expected


def test_archival_failure_rolls_back_new_report(tmp_path):
    with storage.WeatherStorage(tmp_path/"abort.sqlite") as db:
        db.upsert_nws_dsm_reports([REPORT])
        db.conn.execute("""CREATE TRIGGER abort_history BEFORE INSERT ON nws_dsm_revisions
            BEGIN SELECT RAISE(ABORT,'full'); END""")
        with pytest.raises(sqlite3.IntegrityError,match="full"):
            db.upsert_nws_dsm_reports([dict(REPORT,max_temp_f=70)])
        assert db.conn.execute("SELECT max_temp_f FROM nws_dsm_reports").fetchone()[0] == 88
        assert db.conn.execute("SELECT count(*) FROM nws_dsm_revisions").fetchone()[0] == 0


def test_migration_preserves_existing_receipt_without_backfill(tmp_path, monkeypatch):
    path = tmp_path/"upgrade.sqlite"
    now = "21:02:00"
    monkeypatch.setattr(storage,"utc_now_iso",lambda: DAY+"T"+now+"Z")
    with storage.WeatherStorage(path) as db:
        db.conn.executescript("DROP TRIGGER preserve_dsm_revision; DROP TABLE nws_dsm_revisions;")
        db.upsert_nws_dsm_reports([REPORT])
        assert read(ObservationIndex(db.conn),"21:03:00") == (88,71)
    with storage.WeatherStorage(path) as db:
        assert not db.conn.execute("SELECT 1 FROM nws_dsm_revisions").fetchone()
        now = "22:00:00"
        db.upsert_nws_dsm_reports([dict(REPORT,min_temp_f=69)])
        idx = ObservationIndex(db.conn)
        assert read(idx,"21:45:00") == (88,71)
        assert read(idx,"22:00:01") == (88,69)


def propose(bid, ask, p, **kw):
    cfg = strategy().model_copy(update=dict(enable_scaled_channels=True,enable_dsm_bond_channel=True))
    args = dict(market_ticker="KXHIGHTHOU-26DEC04-T86", series_ticker="KXHIGHTHOU",
        event_ticker="KXHIGHTHOU-26DEC04", station_icao="KHOU", target_date_lst=DAY,
        model_prob_yes=p,yes_bid=bid,yes_ask=ask,close_time_iso="2026-12-05T07:00:00Z",
        fee_type="quadratic",fee_multiplier=1.,bankroll_dollars=100,current_region_exposure=0.,
        current_total_exposure=0.,max_open_exposure_dollars=5.,max_contracts_per_order=1,cfg=cfg,
        now=datetime(2026,12,4,21,12,tzinfo=timezone.utc),tz_name="America/Chicago",
        obs_physically_locked=True,obs_is_dsm_confirmed=True,raw_model_prob_yes=p)
    return evaluate_market_opportunity(**(args|kw))


@pytest.mark.parametrize("bid,ask,p",[(.04,.09,.99),(.89,.93,.01),(.2,.37,.99),(.98,1.,.01)])
def test_locked_temperature_conflict_is_not_an_entry(bid,ask,p):
    proposal = propose(bid,ask,p)
    assert proposal.action == "SKIP" and proposal.reason.startswith("DSM conflict")


def test_check_raw_and_reference_even_when_blend_agrees():
    assert propose(.04,.09,.08,raw_model_prob_yes=.99).reason.startswith("DSM conflict")
    assert propose(.92,.96,.99,prod_bid=.03,prod_ask=.06).reason.startswith("DSM conflict")
    assert propose(.93,.96,.99).action == "PLACE_MAKER"
