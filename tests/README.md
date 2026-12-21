# Test map

[Development](../docs/development.md) · [Project home](../README.md)

From the repository root, run `python -m pytest -v`. For a focused run, append one or more paths from this table. Use `-rs` to display skip reasons.

| Behavior | Start with |
| --- | --- |
| Round trips, exit timing and read-only reports | [Trade review](test_trade_review.py) |
| Venue locks, kill switch and risk checks | [Safety](test_safety.py), [trial](test_trial100.py) |
| Weather timing and revisions | [Observation cutoffs](test_observation_cutoffs.py), [MOS revisions](test_mos_revision_history.py), [forecast receipts](test_forecast_receipts.py) |
| Shared read timing and weather refresh | [API contention](test_coordinated_reads.py), [bulk reports and rotation](test_observation_worker.py), [MADIS](test_weather_madis.py), [hourly station fallback](test_weather_gateway.py) |
| Restart and adverse price movement | [Midpoint history](test_mid_restart.py), [final book checks](test_entry_book.py) |
| Historical decisions | [Model and backtest](test_model_and_backtest.py), [as-of replay](test_asof_replay.py), [parametric model](test_parametric_model_and_replay.py), [real-tape benchmark](test_tape_backtest.py) |
| Order states, duplicate submissions and expiry | [Transitions and verified shutdown](test_order_transition.py), [receipts](test_order_receipts.py), [dispatch races](test_dispatch_boundary.py), [live expiry](test_live_weather_guard.py), [order history](test_pilot_order_history.py) |
| Demo cancellations and history | [Integrity](test_cancel_integrity.py), [gap activity](test_gap_activity.py), [recovery](test_cancel_recovery.py) |
| Live scan recovery, fill wakeups and chart health | [Fault injection](test_live_recovery.py), [live chart](test_live_chart.py) |
| Streams, disconnects and workers | [WebSocket protection](test_ws_protection.py), [workers](test_pilot_workers.py) |
| Isolated $100 execution and settlement | [Cost pilot](test_cost_pilot.py), [demo](test_pilot100_demo.py), [fault injection](test_pilot_faults.py) |

The [cost tests](test_cost_pilot.py) exercise production code paths using an in-memory HTTP transport, temporary key and disposable database. They do not establish how a real venue will fill an order. The [evidence audit](test_pilot_cancel_evidence.py) includes a separate read-only check that skips when its private SQLite snapshot is absent. Never commit that snapshot to make the skip disappear.
