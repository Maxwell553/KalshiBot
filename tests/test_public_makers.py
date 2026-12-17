from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace

import httpx
import pytest

from kalshi_weather import public_makers as mirror
from kalshi_weather.config import BotSettings, StrategyConfig
from kalshi_weather.storage import WeatherStorage


def market(ticker="KXHIGHNY-X-T50"):
    return dict(ticker=ticker, event_ticker="KXHIGHNY-X", status="active", strike_type="less",
                cap_strike=50, rules_primary="Station and day", notional_value_dollars="1.0000",
                close_time=(datetime.now(timezone.utc) + timedelta(hours=4)).isoformat(),
                yes_bid_dollars=".08", yes_ask_dollars=".18",
                yes_bid_size_fp="3.00", yes_ask_size_fp="4.00")


def test_demo_only_single_level():
    cfg = StrategyConfig(_env_file=None, allow_taker=False)
    settings = BotSettings(_env_file=None, strategy=cfg, mirror_public_makers=True)
    mirror.require_demo_profile(settings)
    for field, value in (("ladder_levels", 2), ("allow_taker", True),
                         ("use_prod_reference_oracle", True), ("trade_rain_markets", True)):
        with pytest.raises(ValueError):
            mirror.require_demo_profile(settings.model_copy(
                update={"strategy": cfg.model_copy(update={field: value})}))
    settings.safety.trading_env = "production"
    with pytest.raises(ValueError):
        mirror.require_demo_profile(settings)


def test_complete_matched_event_only(monkeypatch):
    records = [dict(market=market(str(i)), series_ticker="KXHIGHNY", event_ticker="KXHIGHNY-X")
               for i in range(6)]
    live = {r["market"]["ticker"]: dict(r["market"], yes_ask_dollars=".16") for r in records}
    monkeypatch.setattr(mirror, "_get", lambda c, tickers: live)
    assert len(mirror.entry_records(records)) == 6
    assert mirror.entry_records(records)[0]["market"]["yes_ask_dollars"] == ".16"
    assert records[0]["market"]["yes_ask_dollars"] == ".18"
    assert not mirror.entry_records(records[:-1])
    live["4"]["rules_primary"] = "Different station"
    assert not mirror.entry_records(records)
    del live["4"]
    assert not mirror.entry_records(records)


def test_mirror_expiry_and_passive_price(monkeypatch):
    demo = market()
    live = demo.copy()
    p = SimpleNamespace(is_maker=True, side="ask", market_ticker=demo["ticker"],
                        yes_bid=.08, yes_ask=.18, limit_price=.17)
    monkeypatch.setattr(mirror, "_get", lambda c, tickers, *args: {p.market_ticker: demo if args else live})
    now = mirror.time.time()
    assert now + 898 < mirror.confirm_ask(p, demo, 90, 60) <= now + 901
    for field, value in (("yes_ask_dollars", ".17"), ("yes_bid_dollars", ".09"),
                         ("yes_bid_size_fp", ".01"), ("yes_ask_size_fp", "NaN"),
                         ("yes_bid_size_fp", "100"), ("status", "closed")):
        live.update(demo)
        live[field] = value
        assert mirror.confirm_ask(p, demo, 90, 15) is None
    live.update(demo)
    demo["yes_bid_dollars"] = ".17"
    assert mirror.confirm_ask(p, demo, 90, 15) is None
    demo.update(live)
    demo["yes_ask_dollars"] = ".16"
    assert mirror.confirm_ask(p, demo, 90, 15) is None
    demo.update(live)
    demo["close_time"] = live["close_time"] = (
        datetime.now(timezone.utc) + timedelta(minutes=92)).isoformat()
    assert mirror.confirm_ask(p, demo, 90, 15) <= mirror.time.time() + 120
    assert mirror.confirm_ask(p, demo, 95, 15) is None
    p.is_maker = False
    assert mirror.confirm_ask(p, demo, 90, 15) is None


def test_public_reads_fail_closed_on_stale_and_duplicate():
    row = market()
    now = datetime.now(timezone.utc)
    def handle(request):
        assert request.method == "GET" and request.url.host == "external-api.kalshi.com"
        assert "KALSHI-ACCESS-KEY" not in request.headers
        return httpx.Response(200, headers={"Date": format_datetime(ts)}, json={"markets": rows})
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        for ts, rows in ((now-timedelta(minutes=1), [row]), (now, [row, row])):
            with pytest.raises(ValueError):
                mirror._get(client, [row["ticker"]])


def test_freshness_is_specific_to_station_and_target(tmp_path):
    now = datetime.now(timezone.utc)
    ts = (now-timedelta(minutes=3)).isoformat()
    old = (now-timedelta(hours=3)).isoformat()
    p = SimpleNamespace(station_icao="KBOS", target_date_lst="2026-12-17")
    caps = SimpleNamespace(max_obs_age_minutes=120, max_forecast_age_hours=24)
    with WeatherStorage(tmp_path / "station.sqlite") as storage:
        db = storage.conn
        db.executemany("INSERT INTO nws_observations "
                       "(station_icao,obs_time_utc,fetched_at,temp_f) VALUES (?,?,?,42)",
                       [("KNYC", ts, ts), ("KBOS", old, ts)])
        db.execute("INSERT INTO open_meteo_runs (station_icao,model_id,init_time_utc,"
                   "fetched_at,availability_time_utc,member_count,hourly_json) "
                   "VALUES ('KBOS','ncep_gefs025',?,?,?,31,'{}')", (old, ts, ts))
        db.execute("INSERT INTO open_meteo_daily_members (station_icao,model_id,init_time_utc,"
                   "target_date_lst,member_index,min_temp_f,max_temp_f) "
                   "VALUES ('KBOS','ncep_gefs025',?,'2026-12-17',0,21,42)", (old,))
        assert not mirror.fresh_station(db, p, caps)
        db.execute("UPDATE nws_observations SET obs_time_utc=? WHERE station_icao='KBOS'", (ts,))
        assert mirror.fresh_station(db, p, caps)
        p.target_date_lst = "2026-12-18"
        assert not mirror.fresh_station(db, p, caps)
