"""Entry evidence, negative-only signals and restart safety."""
from datetime import datetime, timedelta, timezone

import pytest

from kalshi_weather.maker_feedback import (
    adverse_bound, horizon, load_bounds, observe_bounds, opening_fills,
)
from kalshi_weather.scaling import MarkoutMonitor, ScalingProfile
from kalshi_weather.storage import WeatherStorage


AT = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)


def insert_order(db, n, *, role='', reduce=False, taker=False):
    oid, cid = f'order{n}', f'opaque{n}'
    key = 'TEMP:bid:0.7000:3:L0:O:20261201T1200' + role
    ts = AT.isoformat()
    db.execute("""INSERT INTO demo_orders
        (order_id,client_order_id,market_ticker,side,price,count,status,created_at,updated_at)
        VALUES (?,?,'TEMP','bid',0.7,3,'executed',?,?)""", (oid, cid, ts, ts))
    db.execute("""INSERT INTO order_intents
        (order_id,client_order_id,market_ticker,side,price,count,state,intent_key,
         reduce_only,created_at,updated_at)
        VALUES (?,?,'TEMP','bid',0.7,3,'SUBMITTED',?,?,?,?)""", (oid, cid, key, reduce, ts, ts))
    db.execute("""INSERT INTO demo_fills
        (fill_id,order_id,market_ticker,yes_price,count,created_time,is_taker,side,action)
        VALUES (?,?,'TEMP',0.7,2,?,?,'yes','buy')""", (str(n), oid, ts, taker))


def test_role_is_from_verified_intent_and_not_hashed_id():
    db = WeatherStorage(':memory:').conn
    insert_order(db, 1)
    insert_order(db, 2, role='-passivetp')
    insert_order(db, 3, reduce=True)
    insert_order(db, 4, taker=True)
    insert_order(db, 5, role='-unknown')
    insert_order(db, 6)
    db.execute("DELETE FROM order_intents WHERE order_id='order6'")
    assert opening_fills(db, 'demo') == {'1'}
    assert not opening_fills(db, 'production')
    db.execute("UPDATE order_intents SET created_at='2026-12-01T12:01:00Z'")
    assert not opening_fills(db, 'demo')


@pytest.mark.parametrize('side,px,bid,ask,expected', [
    ('bid', .70, 0, .01, -.69), ('ask', .3, .99, 1, -.69),
    ('bid', .7, None, .01, None), ('bid', .7, 0, .8, None),
    ('bid', .7, 0, 0, None), ('bid', .7, .5, .49, None),
    ('ask', .3, .99, None, None), ('ask', .3, .2, 1, None),
    ('ask', .3, float('nan'), 1, None), ('bid', .7, False, .2, None),
])
def test_loss_bound_is_explicit_directional_and_negative(side, px, bid, ask, expected):
    assert adverse_bound(side, px, bid, ask) == expected


@pytest.mark.parametrize('start,end,minutes', [
    (59, 61, None), (60, 180, 1), (300, 600, 5), (300, 601, None),
    (305, 302, None), (1800, 2700, 30), (1799, 1801, None), (1800, 2701, None),
])
def test_both_clocks_inside_window(start, end, minutes):
    assert horizon(AT+timedelta(seconds=start), AT+timedelta(seconds=end), AT) == minutes
    assert horizon(AT.replace(tzinfo=None), AT, AT) is None


def test_persisted_bound_is_never_a_midpoint_or_an_outcome(tmp_path):
    path = tmp_path/'isolated.sqlite'
    db = WeatherStorage(path).conn
    mon = MarkoutMonitor(ScalingProfile(markout_min_samples=1))
    rec = mon.record_fill(market_ticker='TEMP', segment='high', side='bid', fill_price=.7,
                          contracts=2, model_prob=.75, fill_ts=AT.isoformat(),
                          fill_id='f', fee_dollars=.02)
    t = AT + timedelta(minutes=5)
    u = t + timedelta(seconds=15)
    observe_bounds(db, 'demo', [rec], [(u, u, {'TEMP': (0, .02)}), (t, t, {'TEMP': (0, .01)})])
    db.close()
    db = WeatherStorage(path).conn
    observe_bounds(db, 'demo', [rec], [(u, u, {'TEMP': (0, .03)})])
    assert not load_bounds(db, 'production', [rec], now=u)
    with pytest.raises(ValueError):
        load_bounds(db, 'demo', [rec], now=AT)
    bounds = load_bounds(db, 'demo', [rec], now=u)
    assert bounds == {('f', 5): -.69}
    assert mon.summary_by_segment()['high']['marks_5m'] == 0
    assert mon.get_segment_throttle('high', include_fill_ids=set(), loss_bounds=bounds).sample_count == 0
    assert mon.get_segment_throttle('high', loss_bounds=bounds).mean_markout_dollars == -.70
    rec.markout_5m = .05
    assert mon.get_segment_throttle('high', loss_bounds=bounds).mean_markout_dollars == .04
    db.execute("UPDATE maker_loss_bounds SET market_ticker='OTHER'")
    with pytest.raises(ValueError):
        load_bounds(db, 'demo', [rec], now=u)
    mon.record_settlement(market_ticker='TEMP', outcome_yes=1)
    assert mon.get_segment_throttle('high', loss_bounds=bounds).mean_markout_dollars == .29
    assert not load_bounds(db, 'demo', [rec], now=u)
    db.close()


def test_disabled_segment_cannot_target_a_passive_exit_or_an_unproven_order():
    from kalshi_weather.maker_feedback import opening_evidence
    db = WeatherStorage(':memory:').conn
    insert_order(db, 1)
    insert_order(db, 2, role='-passivetp')
    insert_order(db, 3, role='-other')
    db.execute("DELETE FROM demo_fills")
    db.execute("UPDATE demo_orders SET status='resting'")
    assert opening_evidence(db, 'demo') == (set(), {'order1': ('TEMP', 'bid', .7)})


def test_alpha_favorite_guard_covers_both_price_bands_without_relabeling():
    monitor = MarkoutMonitor(ScalingProfile(markout_min_samples=2))
    for i, (px, seg, val) in enumerate([
        (.69, 'TEMP_FAVORITE_BUY', -.20), (.76, 'TEMP_FAVORITE_BUY', -.20),
        (.62, 'TEMP_MID_BUY', .2), (.60, 'TEMP_MID_BUY', .2),
        (.50, 'TEMP_MID_BUY', .2), (.60, 'KXRAIN_BUY', -.15),
    ]):
        r = monitor.record_fill(market_ticker='T', segment=seg, side='bid', fill_price=px,
                                contracts=1, model_prob=.7, fill_ts=AT.isoformat(), fill_id=str(i))
        r.markout_5m = val
    assert monitor.get_segment_throttle('ALPHA_FAVORITE_BUY').sample_count == 4
    assert monitor.entry_throttle('TEMP_MID_BUY', price=.55, alpha=True).size_multiplier == 0
    assert monitor.entry_throttle('TEMP_MID_BUY', price=.64, alpha=True).size_multiplier == 0
    assert monitor.entry_throttle('TEMP_MID_BUY', price=.54, alpha=True).size_multiplier == 1
    assert monitor.entry_throttle('TEMP_MID_BUY', price=.60, alpha=False).size_multiplier == 1
    assert monitor.entry_throttle('KXRAIN_BUY', price=.60, alpha=True).size_multiplier == 1
    assert monitor.summary_by_segment()['TEMP_MID_BUY']['fills'] == 3


@pytest.mark.parametrize("group,price", [
    ("TEMP_FAVORITE_BUY", .70), ("TEMP_MID_BUY", .60), ("KXRAIN_SELL", .20),
])
def test_alpha_sizing_only_preserves_feedback_and_recovery(group, price):
    monitor = MarkoutMonitor(ScalingProfile(markout_min_samples=2))
    source = "TEMP_FAVORITE_BUY" if group.startswith("TEMP") else group
    for i in range(4):
        rec = monitor.record_fill(market_ticker="T", segment=source,
                                  side="ask" if group.endswith("SELL") else "bid",
                                  fill_price=.70 if group.startswith("TEMP") else price,
                                  contracts=2, model_prob=.7, fill_ts=AT.isoformat(), fill_id=str(i))
        rec.markout_5m = -.09
    kwargs = dict(price=price, alpha=True, now=AT, cooldown_probe_hours=2.0)
    original = monitor.entry_throttle(group, **kwargs)
    assert original.status == "DISABLED"
    sized = monitor.entry_throttle(group, sizing_only=True, **kwargs)
    assert sized.status == "DEFENSIVE" and sized.size_multiplier == .25
    assert sized.sample_count == original.sample_count == 4
    assert sized.mean_markout_dollars == original.mean_markout_dollars == -.09
    kwargs["now"] = AT + timedelta(hours=2)
    recovered = monitor.entry_throttle(group, sizing_only=True, **kwargs)
    assert recovered == monitor.entry_throttle(group, **kwargs)
    assert recovered.size_multiplier == .4
    kwargs.update(alpha=False, now=AT)
    assert monitor.entry_throttle(source, sizing_only=True, **kwargs).status == "DISABLED"


def test_alpha_sizing_only_does_not_accept_invalid_feedback():
    monitor = MarkoutMonitor(ScalingProfile(markout_min_samples=1))
    rec = monitor.record_fill(market_ticker="T", segment="TEMP_FAVORITE_BUY", side="bid",
                              fill_price=.7, contracts=1, model_prob=.7, fill_ts=AT.isoformat(), fill_id="f")
    rec.markout_5m = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        monitor.entry_throttle("TEMP_FAVORITE_BUY", price=.7, alpha=True, sizing_only=True)
