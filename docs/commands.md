# Command reference

[Documentation](README.md) · [First collection](getting-started.md)

The general form is `python -m kalshi_weather [--env-file PATH] COMMAND [OPTIONS]`. Put the environment file before the command. Use `--help` for current flags. A terminal’s exported settings can override the selected file.

## Local checks and research

| Command | Purpose |
| --- | --- |
| `python -m research.trade_review` | [Review completed trades, carried positions and exit timing](../research/README.md#trade-review) from a local ledger |
| `check-safety` | Validate venue configuration and startup guards |
| `report`, `demo-report`, `live-report` | Inspect the corresponding data or account ledger |
| `backtest`, `scale-backtest` | Evaluate historical decisions and capacity assumptions |
| `python -m kalshi_weather.tape_backtest` | Replay strategy against recorded Kalshi public trade prints with Dev/Holdout split, stress scenarios and future-invariance audit |
| `lockbox`, `graduation-status` | Review or manage forward evidence and promotion criteria |
| `cost-pilot`, `cost-pilot --report` | Check local configuration or read stored measurement receipts |

## Data, account reads and maintenance

| Command | Side effects |
| --- | --- |
| `discover`, `collect` | Read public feeds and persist market and weather data |
| `ws-stream`, `record-tape` | Subscribe to authenticated feeds or record events locally |
| `check-clock`, `ops-status` | Check the clock or produce an operational status report |
| `live-chart` | Serve a localhost read-only animated balance & trade marker graph from SQLite |
| `audit-settlements` | Compare settlement sources and potentially quarantine stations |
| `archive-research`, `backup-db` | Move historical data or create an encrypted backup |
| `prod-readiness`, `live-smoke-test` | Inspect the configured environment and exchange connectivity |
| `cost-pilot --verify-account` | Read the dedicated production account using authenticated GET requests |

### Ensemble forecast recovery

The collector skips ensemble downloads without model run metadata and rejects
batches with a mismatched station count. After a rate limit with a server delay
over 30 and up to 65 seconds, it may wait once per pass and recheck the
model run. Longer or repeated delays defer work. Subsequent collector cycles
recheck unfinished models after cooldown, fetching only missing stations for
the current run. This does not trigger extra high-resolution or MOS passes.

### Optional observation and request coordination

These settings default to false. None changes the strategy, order sizes, risk caps or venue selection. Existing processes read settings at launch. These switches do not authorize restarting, trading or scaling.

* `KALSHI_COORDINATED_READS=true` shares read timing across the collector, trader and chart using the same resolved database path on one host. Use the same database path for all three processes. The adjacent `*.reads.sqlite` file holds request timing only. Allow its creation in the ledger directory. Never remove it while clients are using it. No account data or market responses are cached there. Balance requests reserve 1.1 seconds at dispatch. A slower successful reply can extend this reservation to one second after receipt. Signed GET retries use exponential backoff on HTTP 429 and account for Kalshi’s reset hint when present. The trader still requests a fresh balance and rechecks deadlines before submission. The chart can defer a tick and display the existing timestamped ledger snapshot. Independent tools, other machines and other ledger paths do not participate. The full production trader uses its host-locked, authenticated GET client for open market pages, paced at least 300 ms apart. The collector stays unauthenticated with a 650 ms minimum interval. During a signed market sweep the collector waits for three seconds of quiet after the latest reserved slot. It stops extending that courtesy wait after one minute. On low public token balances it waits for refill, and after throttling it temporarily increases spacing and backs off on repeated errors. These extra delays apply only to the background Kalshi market client. Weather refresh and trading keep their separate schedules. The [Kalshi limits](https://docs.kalshi.com/getting_started/rate_limits) distinguish public reads, authenticated reads, balances and writes.
* `KALSHI_BACKGROUND_OBSERVATIONS=true` runs a worker inside the existing `collect --loop` process lock. Use with coordinated reads. Once per minute it checks the [AviationWeather bulk METAR cache](https://aviationweather.gov/data/api/) and schedules up to eight additional NWS stations with four concurrent workers. When earlier feeds took less than 20 seconds, the worker allows ten seconds per request during UTC minutes 00–01 and 30–31 and for three minutes after at least half a batch times out. If a batch in minutes 00–01 takes at least five seconds on the longer timeout, the next poll can also use ten seconds per request when the earlier feeds leave room. The usual timeout is five seconds. This adds no requests. HTTP 429 still defers the batch. Half the slots rotate by oldest attempt. Remaining slots prioritize working quotes, unsettled markets and stations nearing the age limit. Unsettled activity may include closed positions. Reports under eight minutes old need no supplemental station poll. Existing direct feeds, including corrections, continue. Bulk reports can add timestamps and replace a supplemental temperature with a full aviation remark. Stopping the collector stops its worker.

* `KALSHI_GATEWAY_OBSERVATIONS=true` enables a temperature fallback in the background worker. Each minute, up to two mapped US stations with temperatures at least 55 minutes old rotate through the [NWS station files](https://tgftp.nws.noaa.gov/data/observations/metar/stations/). Only a matching station and UTC report within 30 minutes can add a new observation. These coarse temperatures supply no rain evidence. Full reports supersede them at the time of receipt. This does not change the station freshness limits.
* `KALSHI_MADIS_OBSERVATIONS=true` supplements the background worker with [NOAA high-frequency ASOS](https://madis.ncep.noaa.gov/madis_OMO.shtml). Install the collector extra with `python -m pip install -e ".[madis]"` and enable background observations and coordinated reads. The worker conditionally requests at most two [hourly files](https://madis-data.ncep.noaa.gov/madisPublic1/data/LDAD/hfmetar/netCDF/) per minute around UTC rollover, regardless of station count. The reader allows padding up to 80,000 total records and 128 MB on temporary disk. It accepts at most 30,000 populated records and 4 MB compressed. Only mapped station IDs with a matching raw record, full quality pass and temperature within the past 30 minutes qualify. Whole-degree Celsius temperatures are coarse, carry no rain evidence and cannot override existing reports. Availability starts at local receipt. The worker logs coverage on changed files and retains direct feeds during outages.

For a trial, start with an isolated demo ledger. Compare station coverage and receipt age at pricing, missing reports, cooldowns, API retries, sweep duration, and skips due to aging account or weather data. Check that the per-station polling budget is adequate as the universe changes. Keep direct order checks and the clock limits intact. Disable the flags at the next authorized launch to revert. Do not change the ledger or historical evidence.

## Order-capable commands

| Command | Effect |
| --- | --- |
| `demo-trade` | Sends demo orders unless run with the dry-run option |
| `cost-pilot --execute` | Starts the isolated real-money pilot after its checks pass |
| `live-trade` | Separate general production runner with real-money execution (pass `--full-strategy` to opt into the full maker strategy while retaining hard safety guards and risk caps; real-world taker entries stay disabled unless `--allow-real-world-taker` is also passed) |
| `cancel-all` | Cancels resting orders on the configured account, including while the kill switch is engaged |

For an isolated rehearsal, use [simulation](simulation.md). A dry run can still access private account data and persist local records. Never use the account-wide cancellation command as a connectivity test.

### December 19 overnight strategy

`KALSHI_ENABLE_OVERNIGHT_ALPHA=true` selects the original unscaled trading rules.
It defaults to false. It requires live-informed alpha, diversified makers, favorite buys
and rain enabled, one ladder level and a 90-minute close window. Disable scaled capacity,
mirroring and the reference oracle. The production runner logs `overnight profile 2026-12-19`
when the full strategy loads. This setting does not select a venue or authorize trading.

The profile uses the 40¢ spread ceiling, six new makers per scan, twelve resting
openers and independent feedback thresholds by price segment. It restores the original
take-profit hurdles without moving the target to the current best quote. Small positions
can remain unquoted. It keeps the current weather and pricing corrections, opening-fill
identification, reconciliation, exposure checks and hard limits. Restart only with
explicit authorization. Switching profiles changes future orders and leaves the fill
history in place.

`KALSHI_OVERNIGHT_ENTRY_FILTER` defaults to `original`. The optional `spread` setting
limits new maker proposals to a 15¢ spread at evaluation. The `spread_depth` setting
adds a per-order cap of twice the displayed size on the quoted side for temperature
and four times for rain, rounded down. Both sides must have positive, finite size.
The depth cap has a floor of three contracts. Smaller orders and all tighter
risk limits still apply.
These filters require overnight alpha. They leave existing inventory, exit rules,
resting order checks and feedback unchanged.

### Live execution health

Before improving a passive salvage quote, the trader checks whether one replacement
contract could fit after cancellation and any eligible single opener preemption.
If capacity is insufficient, it keeps an otherwise valid sole closing quote and
checks again next scan. Expiry and mandatory cancellations take priority. Actual
replacement still requires confirmed cancellation, inventory refresh and all
normal dispatch checks.

When the overnight profile is **off**, full production live-informed alpha reduces
maker entry size to 25% before rounding after severe losses. Existing recovery
sizing still applies. It has no fixed 40¢ spread ceiling or extra order count
limits per cycle or across resting makers. The overnight profile restores those
limits and can disable a losing segment. Both profiles enforce two-sided prices,
post-only entries, signal thresholds, data freshness, reconciliation, the hourly
order budget and funded exposure limits. Demo, pilot and non-alpha profiles
retain their previous limits.

The full production loop listens for private fills independently of the optional depth guard. A fill or a gap in that stream blocks new submissions until a complete account read verifies the evidence. The trading thread handles reconciliation between scans and checks for missed notifications every 55 seconds, or every 15 seconds while disconnected. A transport failure while connected can bring one check forward to 15 seconds per idle period. The shared rate limit and scan deadline still apply. These checks cannot submit orders. The full trader can discard a snapshot and repeat all reads once after half a second when each disputed order has a pending fill notification. This covers inconsistent resting membership, balanced partial fills, a short receipt total, or an unsettled position difference explained exactly by new receipts. A persistent disagreement keeps submissions blocked. An interrupted connection can be warmed before a new account snapshot. Opening orders still require fresh exchange status within two seconds.

A scan interrupted by a network failure or fill update can retry after 15 seconds without waiting for the normal three-minute interval. Repeated interruptions back off to 30, 60 and 120 seconds, bounded by the configured interval. An account failure with pending fills also qualifies for that schedule when there were no submissions or safety blocks. A retry starts from current inputs. It never repeats an order request. Normal scans that find no trade keep their regular cadence.

The local chart shows balance freshness separately from execution. In production, the chart's `/api/health` response includes `execution` with the trader phase, most recent nonempty market evaluation, consecutive degraded cycles, next scan, account and fill stream status. The top-level `ok` reports the chart request only. A missing status file means unknown. A missing trader process means stopped. A stale heartbeat means the trader has gone more than 20 seconds without an idle update or 90 seconds without progress during a scan or reconciliation. The main thread reports progress when the observation and forecast stages return. Neither checkpoint advances the completed scan time or verifies the account. The private `*.execution.json` file contains operational state only.
