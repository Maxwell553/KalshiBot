# Command reference

[Documentation](README.md) · [First collection](getting-started.md)

The general form is `python -m kalshi_weather [--env-file PATH] COMMAND [OPTIONS]`. Put the environment file before the command. Use `--help` for current flags. A terminal’s exported settings can override the selected file.

## Local checks and research

| Command | Purpose |
| --- | --- |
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

## Order-capable commands

| Command | Effect |
| --- | --- |
| `demo-trade` | Sends demo orders unless run with the dry-run option |
| `cost-pilot --execute` | Starts the isolated real-money pilot after its checks pass |
| `live-trade` | Separate general production runner with real-money execution (pass `--full-strategy` to opt into the full maker strategy while retaining hard safety guards and risk caps; real-world taker entries stay disabled unless `--allow-real-world-taker` is also passed) |
| `cancel-all` | Cancels resting orders on the configured account, including while the kill switch is engaged |

For an isolated rehearsal, use [simulation](simulation.md). A dry run can still access private account data and persist local records. Never use the account-wide cancellation command as a connectivity test.
