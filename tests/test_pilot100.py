import sqlite3

import pytest

from kalshi_weather.config import BotSettings, SafetyLimits
from kalshi_weather.pilot100.checks import activity, config_issues
from kalshi_weather.pilot100.inputs import epoch, signals
from kalshi_weather.pilot100.policy import profile, strategy
from kalshi_weather.pilot100.replay import Scenario, match, replay
from kalshi_weather.pilot100.tape import fetch


BASE = Scenario("test")


def quote(tk="A", now=0, **overrides):
    q = dict(ticker=tk, ready=now, expires=now+900, settle=now+3600,
             limit=.2, ahead=0, region="east", edge=.1, day="2026-12-01", result="no")
    return {**q, **overrides}


def sample(quotes, trades=None, case=BASE):
    books = {q["ticker"]: [] for q in quotes}
    return replay(dict(profile=profile(), quotes=quotes, books=books),
                  trades if trades is not None else books, case)


def test_no_inferred_fills_from_volume_or_wrong_side_or_time():
    rows = [[2, "yes", .4, 100, "early"], [3, "no", .4, 100, "wrong"],
            [4, "yes", .19, 100, "below"], [900, "yes", .5, 100, "expired"]]
    assert match(quote(), rows, BASE) == []


def test_queue_fractional_priority_through_and_latency():
    rows = [[3, "yes", .2, 1.75, "a"], [4, "yes", .2, .5, "b"],
            [5, "yes", .22, 40, "c"]]
    assert [f["qty"] for f in match(quote(ahead=2), rows, BASE)] == [.25, .75]
    fills = match(quote(ahead=20), rows, Scenario("strict", through_only=True))
    assert len(fills) == 1 and fills[0]["trade_id"] == "c"
    assert match(quote(), rows, Scenario("slow", latency=6)) == []
    assert match(quote(), rows[:2], Scenario("stress", extra_ahead=10)) == []


def test_pending_quotes_reserve_region_and_release_at_expiry():
    quotes = [quote("A"), quote("B"), quote("C"), quote("A", 1), quote("C", 900)]
    r = sample(quotes)
    assert r["orders"] == 3 and r["fills"] == 0 and r["max_reserved_dollars"] == 1.6
    assert r["skipped"] == {"market_or_region": 1, "existing_order_or_position": 1}


def test_partial_fill_locks_until_settlement_and_cannot_reuse_a_print():
    q = [quote(), quote(now=1), quote(now=901), quote(now=3601)]
    result = sample(q, {"A": [[5, "yes", .21, .4, "t"]]})
    assert result["orders"] == 2 and result["contracts"] == .4
    assert result["net_dollars"] == .08
    assert [r["ready"] for r in result["ledger"]] == [0, 3601]


def test_limits_across_days_and_no_borrowing_against_future_wins():
    qs, trades = [], {}
    for d in range(6):
        for i in range(7):
            tk, now = f"{d}-{i}", 86400*d+i*1000
            qs.append(quote(tk, now, result="yes", settle=now+950, day=str(d)))
            trades[tk] = [[now+5, "yes", .2, 1, tk]]
    r = sample(qs, trades)
    assert r["net_dollars"] == -20
    assert r["skipped"]["experiment_floor"] > 0 and r["skipped"]["daily_loss_budget"] > 0
    assert r["by_target_day"]["0"] == -4.8
    assert r["by_target_day"]["5"] == 0


def test_hourly_cap_rolling_not_calendar():
    qs = [quote(str(i), 3500+i*100, expires=3550+i*100) for i in range(11)]
    assert sample(qs)["skipped"] == {"hourly_limit": 1}


def test_open_cap_and_unsettled_winner_are_reserved():
    qs = [quote(str(i), region=str(i)) for i in range(7)]
    r = sample(qs, {str(i): [[5, "yes", .21, 2, str(i)]] for i in range(7)})
    assert r["orders"] == 6 and r["max_reserved_dollars"] == 4.8
    assert r["skipped"] == {"open_risk": 1}


def test_markouts_use_only_later_book_and_cost_stress():
    books = {"A": [[500, 950, .1, .2], [910, 920, .25, .35]]}
    r = replay(dict(profile=profile(), quotes=[quote()], books=books),
               {"A": [[5, "yes", .21, 1, "x"]]}, Scenario("stress", cost_cents=2))
    assert r["net_dollars"] == .18 and r["mean_mid_markout"] == -.1


def test_missing_tape_duplicate_and_changed_profile_are_rejected():
    row = [5, "yes", .22, 4, "x"]
    with pytest.raises(ValueError, match="coverage"):
        sample([quote()], {})
    with pytest.raises(ValueError, match="duplicate"):
        sample([quote()], {"A": [row, row]})
    with pytest.raises(ValueError, match="Profile"):
        replay(dict(profile={}), {}, BASE)


class Client:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.urls = []

    def get_json(self, url, params):
        self.urls.append(url)
        return next(self.pages)


def test_public_tape_paging_cutoff_deduplication_and_block_exclusion():
    row = dict(ticker="A", trade_id="t", taker_outcome_side="yes", is_block_trade=False,
               yes_price_dollars="0.30", count_fp="2.5", created_time="1970-01-01T00:00:03Z")
    first = {"trades": [row, dict(row, trade_id="b", is_block_trade=True)], "cursor": "next"}
    last = {"trades": [row], "cursor": ""}
    c = Client([first, last, last])
    assert fetch(c, "A", 1, 11, 6) == [[3, "yes", .3, 2.5, "t"]]
    assert c.urls[0].endswith("/historical/trades") and c.urls[-1].endswith("/markets/trades")
    with pytest.raises(ValueError, match="pagination"):
        fetch(Client([first, first]), "A", 1, 11, 0)
    with pytest.raises(ValueError, match="Incomplete"):
        fetch(Client([{}]), "A", 1, 11, 0)


def test_replay_profile_ignores_environment_and_demo_check_flags_unsafe_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("KALSHI_TRADE_RAIN_MARKETS", "true")
    monkeypatch.setenv("KALSHI_MAX_DOLLARS_PER_TRADE", "1234")
    monkeypatch.chdir(tmp_path)
    cfg = strategy()
    assert cfg.max_dollars_per_trade == 1 and not cfg.trade_rain_markets
    safety = SafetyLimits(_env_file=None, max_open_exposure_dollars=5,
                          max_single_market_exposure_dollars=1, max_contracts_per_order=1,
                          max_orders_per_hour=10, max_daily_loss_dollars=5,
                          min_cash_reserve_dollars=80)
    settings = BotSettings(_env_file=None, safety=safety, strategy=cfg)
    assert not config_issues(settings)
    safety.max_single_market_exposure_dollars = 0
    safety.trading_env = "production"
    cfg.allow_taker = True
    assert len(config_issues(settings)) == 3


def test_audit_does_not_create_or_mutate_database(tmp_path):
    p = tmp_path/"test.db"
    with pytest.raises(sqlite3.OperationalError):
        activity(p, "demo")
    assert not p.exists()
    conn = sqlite3.connect(p)
    conn.executescript("""
        CREATE TABLE demo_orders(order_id, trading_env);
        CREATE TABLE demo_fills(order_id, trading_env, is_taker, fee_dollars);
        INSERT INTO demo_orders VALUES('a','production');
        INSERT INTO demo_fills VALUES('a','demo',1,0.01), ('a','production',0,0);
    """)
    conn.close()
    assert activity(p, "demo")["unmatched_fills"] == 1
    assert activity(p, "production")["unmatched_fills"] == 0


def test_no_unknown_or_stale_collection_intervals():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE collector_runs(started_at, finished_at, status, markets_logged);
        INSERT INTO collector_runs VALUES('2026-12-01T00:00:15Z','2026-12-01T00:12:00Z','succeeded',1);
        CREATE TABLE series(ticker,fee_type,fee_multiplier);
    """)
    data = dict(mkt_meta={}, sweeps_by_ts={"2026-12-01T00:00:00Z": [], "2026-12-02T00:00:00Z": []})
    assert signals(data, conn)["excluded_sweeps"] == 2
    assert signals(data, conn)["point_in_time_audit"] is None
    audit = {"counts": {"late_forecasts": 7}}
    assert signals(dict(data, point_in_time_audit=audit), conn)["point_in_time_audit"] == audit
    for day, stamp in zip(("2026-12-01", "2026-12-03"), data["sweeps_by_ts"]):
        data["mkt_meta"][day] = dict(series_ticker="KXHIGHNY", target_date_lst=day)
        data["sweeps_by_ts"][stamp].append((day,))
    assert signals(data, conn)["target_calendar"] == ["2026-12-01", "2026-12-02", "2026-12-03"]
    calendar = ["2026-11-30", "2026-12-01"]
    frozen = dict(profile=profile(), quotes=[quote()], books={"A": []}, target_calendar=calendar)
    assert replay(frozen, {"A": []}, BASE)["by_target_day"] == dict.fromkeys(calendar, 0)
    conn.close()
    with pytest.raises(ValueError):
        epoch("2026-12-01T00:00:00")


def test_simulated_guard_rehearsal_and_kill_switch(monkeypatch, tmp_path):
    from kalshi_weather.pilot100.checks import rehearse
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KALSHI_KILL_SWITCH", "false")
    monkeypatch.setenv("KALSHI_KILL_SWITCH_FILE", str(tmp_path/"kill"))
    result = rehearse()
    assert result["passed"] and not result["live_authorized"]
    (tmp_path/"kill").touch()
    assert not rehearse()["passed"]


def test_experiment_floor_handles_uncertain_and_invalid_states():
    from decimal import Decimal as D
    from kalshi_weather.pilot100.policy import entry_block
    state = dict(cost=D(".9"), settled_equity=D("81.9"), open_risk=D("1"),
                 region_risk=D("1"), gross_daily_losses=D("0"), hourly_orders=0, existing=False)
    assert entry_block(**state) is None
    assert entry_block(**{**state, "settled_equity": D("81.89")}) == "experiment_floor"
    for key, value in [("cost", D("NaN")), ("open_risk", D("Infinity")),
                       ("region_risk", D("-1")), ("existing", None), ("hourly_orders", -1)]:
        assert entry_block(**{**state, key: value}) == "invalid_account_state"


def test_ttl_stress_and_latency_downside():
    q = quote(expires=3600)
    rows = [[901, "yes", .23, 40, "late"]]
    assert not match(q, rows, BASE)
    assert match(q, rows, Scenario("hour", ttl=3600))
    with pytest.raises(ValueError):
        Scenario("bad", latency=-1)
    with pytest.raises(ValueError):
        sample([q], {"A": [[12, "yes", .4, float("nan"), "invalid"]]})
