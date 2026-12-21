# From observation to settlement

[Documentation](README.md) · [Reconciliation](reconciliation.md)

Start at [the CLI](../kalshi_weather/cli.py). The command selects a workflow, loads [settings](../kalshi_weather/config.py) and opens its data sources. Application code lives under `kalshi_weather/`. The [research scripts](../research/README.md) consume local evidence separately.

## 1. Identify the contract

[Discovery and collection](../kalshi_weather/collector.py) connect a series to its settlement station using [station mappings](../kalshi_weather/stations.py). A city name alone is ambiguous. For example, the Chicago temperature and rain mappings can use different airports. Validate each market against its own terms.

Keep timestamps in UTC and derive the target day with the station’s local standard time. Daylight-saving wall time can shift a boundary by an hour. Check units, strict versus inclusive bounds and whether the event measures a daily high, low or rain.

## 2. Rebuild what was knowable

[SQLite storage](../kalshi_weather/storage.py) retains public markets, forecasts, weather observations, revisions and private trading records. [Weather snapshots](../kalshi_weather/weather_snapshot.py) bind model inputs to a decision time.

Suppose an observation describes 10:00, first arrives at 10:07 and is corrected at 10:20. A 10:05 replay must exclude it. A 10:15 replay may use the initial value only. The cost pilot [hides later receipts](../kalshi_weather/pilot100/cutoff.py) and [repeats pricing](../kalshi_weather/pilot100/cost_evidence.py) in the same database snapshot. A changed input or result blocks the decision.

## 3. Price and size

The [model](../kalshi_weather/model.py) estimates probabilities and, for complete temperature partitions, can fit a 2-parameter Student-t market distribution (`fit_parametric_market_temp_probs`) pooled with physical meteorology and a DSM-pinned-tail guard. [Strategy](../kalshi_weather/strategy.py) compares them with the book and [fee schedule](../kalshi_weather/fees.py), then sizes a candidate while [Trader](../kalshi_weather/demo_trader.py) (and its production subclass [LiveTrader](../kalshi_weather/live_trader.py)) ranks proposals by causal activity-weighted return on capital. [Backtests](../kalshi_weather/backtest.py) and the [real public trade-tape benchmark](../kalshi_weather/tape_backtest.py) replay historical inputs. Keep diagnostics, forward evidence and real fills distinct.

For a maker ask selling YES at $0.20, each whole contract has $0.80 of downside before fees. A 100-contract order reserves $80. If 30 fill and the remaining 70 are confirmed canceled, $24 stays exposed and $56 becomes available. The [pilot tests](../tests/test_cost_pilot.py) exercise this sequence across a restart.

## 4. Submit and verify

| Responsibility | Code |
| --- | --- |
| Endpoint, kill switch, data age and risk limits | [Safety guard](../kalshi_weather/safety.py) |
| Decision loop and account reconciliation | [Trader](../kalshi_weather/demo_trader.py) |
| Signing, order submission and private reads | [Authenticated client](../kalshi_weather/kalshi_demo.py) |
| Subscription health and resting orders | [Stream protection](../kalshi_weather/ws_protection.py) |
| Quantity, cancellation and fill transitions | [Receipts](../kalshi_weather/order_receipts.py) and [transitions](../kalshi_weather/order_transitions.py) |
| Dedicated account, funded policy and shutdown | [Cost runner](../kalshi_weather/pilot100/cost_pilot.py) |
| Historical coverage and consistency | [Account review](../kalshi_weather/account_review.py) and [audit](../kalshi_weather/account_audit.py) |

An order intent precedes the network request. If an acknowledgment is lost, reconcile the original client order ID before considering another submission. A cancellation can race with a fill. Agreement across orders, fills, positions, balances and settlements determines what may be released.

### Live entry price checks

At startup, the rolling price guard combines collector snapshots with earlier
non-dry trader scans in the configured window, including skipped markets.
Only the production trader restores scan prices, and only when the account
snapshots identify a production-only window. Each sample expires at its original
age. A database read error stops new entries for the scan and triggers a retry
on the next scan.

The overnight spread and depth profile reuses the final post-only book read
to check the spread, depth, imbalance and adverse midpoint move again.
The scored price and its earlier window remain part of the comparison.
A failed check records a skip before creating an order intent. The trader
does not chase the book or resize the order. Passive exits keep their own rules.

### Live temperature order deadlines

With observation freshness enabled, [LiveTrader](../kalshi_weather/live_trader.py) limits opening maker orders in the live alpha strategy from 04:00 local standard time for daily lows and 10:00 for highs. Quotes that would cross that boundary expire there for repricing. Afterward, the trader checks the exact station report and its receipt before creating an intent and again before sending the order. A newer reading requires repricing.

The exchange expiry uses observation time plus the station age limit. For example, a five-minute station reading taken at 05:05 and received at 05:25 with a 30-minute limit expires at 05:35. A 05:38 entry is blocked even if the last poll just succeeded. Hourly stations retain their longer allowance. Earlier market and order deadlines still apply. Closing orders retain separate deadlines.

The [weather regression tests](../tests/test_live_weather_guard.py) cover receipt timing, incomplete reports, dispatch delays and expiry. A warning about old NWS temperatures describes that feed alone. Check the latest eligible reading across both NWS and aviation reports for the settlement station.

When both IEM daily bulletin batches fail twice, a trader using coordinated reads can query
the [NWS products API](https://api.weather.gov/openapi.json) directly. The backup checks
the past hour and requests at most five new products per scan. It waits at least 90 seconds
between polls and skips the backup while a fill is pending. Large releases can take several
scans to verify. The backup only fills missing station, local day and cutoff combinations.
For matching DSM and CLI reports it keeps the CLI only when both temperatures and
both local times agree after clock conversion. A conflict blocks the entire batch.
The regular archive remains responsible for revisions. A backup outage leaves station
observation polling and trading freshness checks in place.

A collector loop with coordinated reads and background observations checks for missing
MOS cycles after each successful sweep. It allows a 15-minute grace period after the
normal publication delay. If an entire cycle is missing, it can read NOAA's
[NOMADS station files](https://nomads.ncep.noaa.gov/pub/data/nccf/com/). File requests
are spaced by at least ten seconds. All previously covered stations must have complete
forecast periods. LAMP requires both the short and extended half-hour files. The
collector rechecks for a competing archive update under the write lock and skips
any cycle already present. The usual receipt and publication checks still apply.

## 5. Interpret the outcome

A fill price, a later market midpoint and a settlement payout answer different questions. The [cost report](cost-pilot.md) records fees and execution shortfall, then measures price movement when a valid later quote exists. Settlement closes economic exposure. A profitable historical replay alone cannot establish future returns.
