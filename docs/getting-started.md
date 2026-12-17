# First collection

[Documentation](README.md) · [Command reference](commands.md)

## 1. Verify the installation

Use Python 3.11 or newer. Follow the [README setup](../README.md) from a fresh checkout. The tests and local safety check work without trading credentials. Run commands from the repository root and activate the virtual environment in each new shell.

## 2. Set up public reads

Create a local file from the [demo example](../.env.example) only if you have no existing configuration. On macOS or Linux, the following command preserves an existing file.

```bash
test -e .env || cp .env.example .env
```

Set `NWS_USER_AGENT` to identify the project with a working contact address. Leave the key fields and live confirmation blank. Check for inherited environment variables, which can override file values. Keep the trading venue on demo even when the market-data URL points to public production quotes.

| Setting | Purpose |
| --- | --- |
| `KALSHI_DB_PATH` | Local SQLite file, normally `data/kalshi_weather.sqlite` |
| `KALSHI_TRADING_ENV` | Trading venue, initially `demo` |
| `KALSHI_TRADING_BASE_URL` | Venue used for authenticated orders and account reads |
| `KALSHI_MARKET_DATA_BASE_URL` | Public market-data endpoint |
| `KALSHI_KILL_SWITCH_FILE` | Local stop signal, normally `./KILL_SWITCH` |

## 3. Collect one snapshot

```bash
python -m kalshi_weather check-safety
python -m kalshi_weather discover
python -m kalshi_weather collect --no-orderbooks
python -m kalshi_weather report
```

These commands use public data and write locally. Inspect the report for discovered series, station mappings and recent observations. The quick pass omits full order book depth. For depth analysis, enable order book collection and omit `--no-orderbooks`.

A newly created database has little history. Run a single collector per database and allow markets to settle before interpreting a backtest. To collect continuously in a dedicated terminal, use `python -m kalshi_weather collect --loop --interval-minutes 5`. Check for an existing collector first.

## 4. Evaluate decisions

```bash
python -m kalshi_weather backtest
python -m kalshi_weather backtest --format json --output data/backtest.json
```

Check the number of settled markets, dates, fees and fill assumptions alongside any return. Missing weather history or a recent first collection can leave no eligible sample. A quoted price alone does not establish that an order would have filled. See the [decision walkthrough](architecture.md).

## Common surprises

- **Unexpected venue** — Check the active shell, selected environment file and base URLs. Stop if the configuration differs from the intended account.
- **Stale or unavailable forecasts** — Check the collector timestamps and provider errors. Honor retry delays and preserve freshness limits.
- **No trading credentials** — Public collection needs none. Authenticated demo reads require a separate demo API key and a private key file accessible only to the owner.
- **Blocked pilot preflight** — The [cost template](../.env.cost.example) intentionally ships unarmed. A failed production check is expected with that example.
