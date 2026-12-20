"""Live execution boundaries tested without exchange access."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.live_trader import LiveTrader

AT = datetime(2026, 12, 9, 11, tzinfo=timezone.utc)


def test_fresh_listing_cannot_extend_deadline_or_enable_cost_pilot():
    trader = SimpleNamespace(_full_strategy=False, _live_close_by_ticker={})
    def observe(close):
        LiveTrader._observe_market_close(trader, 'T', close)
    observe(AT.isoformat())
    assert not trader._live_close_by_ticker
    trader._full_strategy = True
    observe(AT.isoformat())
    observe((AT + timedelta(hours=2)).isoformat())
    assert trader._live_close_by_ticker['T'] == AT.isoformat()
    observe((AT - timedelta(hours=1)).isoformat())
    assert trader._live_close_by_ticker['T'] == (AT - timedelta(hours=1)).isoformat()
    observe('2026-12-01')
    assert trader._live_close_by_ticker['T'] is None


def test_queue_preservation_on_clipped_exit():
    args = dict(qty=-12, covered=8, unit_cost=.30, max_contracts=12)
    assert not DemoTrader._can_expand_close(**args, room=2.69)
    assert DemoTrader._can_expand_close(**args, room=2.70)
    assert not DemoTrader._can_expand_close(**dict(args, max_contracts=8), room=10)
