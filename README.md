# Kalshi Weather Bot

Research daily temperature and rain contracts, replay decisions using the weather data available at the time, and follow each order through settlement.

**Python 3.11+** · **SQLite** · **Demo by default** · [Documentation](docs/README.md) · [Agent guide](AGENTS.md)

> [!WARNING]
> This repository contains real-money execution code. The setup below sends no orders. The separate [$100 cost pilot](docs/cost-pilot.md) can lose its full balance and requires no proof of profitability.

## Start here

Use a fresh checkout and a shell without exported trading credentials. From the project root on macOS or Linux, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m kalshi_weather --env-file .env.example check-safety
python -m kalshi_weather.trial100
```

Look for `DEMO` in the safety check, then `exchange_writes: 0` and `live_authorized: false` in the simulation output. Both checks work without an API key. On Windows, use `.venv\Scripts\Activate.ps1` to activate the environment.

## Choose a workflow

| Goal | Where to start | What changes |
| --- | --- | --- |
| Collect weather and market data | [First collection](docs/getting-started.md) | Public reads and local SQLite writes |
| Understand a historical signal | [Model and replay](docs/architecture.md) | Local analysis of collected data |
| Test the order lifecycle | [Simulation](docs/simulation.md) | Simulated orders with optional demo reads |
| Investigate missing orders or fills | [Reconciliation](docs/reconciliation.md) | Read-only account checks and private evidence |
| Measure trading costs with $100 | [Pilot runbook](docs/cost-pilot.md) | Separate ledger, explicit production activation |
| Change the code | [Development guide](docs/development.md) | Local tests and review |

## How a decision travels

```mermaid
flowchart LR
    W[Weather reports] --> S[(Timestamped data)]
    B[Market books] --> S
    S --> P[Probability model]
    P --> Q[Quote and size]
    Q --> G{Safety checks}
    G -->|Blocked| R[Record reason]
    G -->|Allowed| E[Selected venue]
    E --> L[Reconcile orders and fills]
    L --> C[Costs and settlement]
```

A weather report may describe an earlier observation while arriving after a decision. The pilot repeats pricing with later receipts hidden and stops if the inputs or result change. Similarly, an order can fill during cancellation. Reconciliation checks the exchange record before treating collateral as available again.

## Find your way around

| Directory | Contents |
| --- | --- |
| [kalshi_weather](kalshi_weather/) | CLI, data sources, models, risk checks and execution |
| [kalshi_weather/pilot100](kalshi_weather/pilot100/) | Isolated pilot, cutoffs, order evidence and recovery |
| [research](research/README.md) | Audits and reproducibility studies |
| [tests](tests/README.md) | Regression suites, simulated exchange and fixtures |
| [docs](docs/README.md) | Setup, architecture, incident notes and operating guides |

Run `python -m kalshi_weather --help` to see the command catalog or `python -m pytest -v` to run the suite. Keep credentials, databases and account reports out of Git.
