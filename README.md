# Kalshi Weather-Market Trading Bot (Stages 1–3)

A Python research, probability modeling, and demo trading framework for Kalshi daily weather markets (daily high temperature, daily low temperature, and daily rain).

**[Isolated $100 execution-cost pilot](COST_PILOT.md)** can place real orders only with an explicit production configuration and execution flag. The example remains unarmed. The pilot accepts the risk of losing the entire $100 and has no profitability prerequisite.

**Current Status:**
- **Stage 1 (Read-Only Data Collector):** Implemented & verified live.
- **Stage 2 (Probability Model, Exact Fees & Out-of-Sample Backtest):** Implemented & verified (`kalshi_weather/fees.py`, `kalshi_weather/model.py`, `kalshi_weather/backtest.py`).
- **Stage 3 (Demo Execution, Reconciliation & Daily Reporting):** Implemented & verified in `--dry-run` against live Kalshi Demo books (`kalshi_weather/kalshi_demo.py`, `kalshi_weather/strategy.py`, `kalshi_weather/demo_trader.py`). Live authenticated demo order placement requires adding your Kalshi Demo API credentials to `.env`.

---

## Hard Safety Rules

All safety invariants are implemented in `kalshi_weather/config.py` and `kalshi_weather/safety.py` and verified by `tests/test_safety.py`:

1. **Demo-Only Order Placement Guard (`assert_demo_trading_url`)**
   - `KALSHI_TRADING_BASE_URL` defaults to Kalshi's official recommended demo host:
     `https://external-api.demo.kalshi.co/trade-api/v2`
     (also accepted: legacy demo host `https://demo-api.kalshi.co/trade-api/v2`).
   - `demo-trade` and `DemoTrader` require a demo profile and the demo V2 endpoint even when the production settings are present. The guard binds each client to the endpoint chosen at startup. Switching environments requires a separate client and guard.
   - `check-safety` only validates configuration. `prod-readiness` only checks engineering health. Neither command authorizes spending or establishes profitability. The lower-level authenticated client still supports the two-key production configuration. Treat those credentials as sensitive. The separate `cancel-all` command targets the configured environment and can cancel orders with the kill switch engaged.
2. **Production Public Market Data Only (Read-Only, No Login)**
   - Stage 1 uses `KALSHI_MARKET_DATA_BASE_URL=https://external-api.kalshi.com/trade-api/v2` exclusively via `GET` requests with **no authentication headers**.
   - Demo-environment prices and liquidity do not reflect real production books, so research/collection uses public production market data while Stage 3 execution will target demo only.
3. **Kill Switch (File + Env Flag)**
   - Set `KALSHI_KILL_SWITCH=true` in `.env`/environment, **or** create the kill-switch file (`touch KILL_SWITCH`) to halt all order placement immediately.
4. **Configurable Hard Risk Caps**
   - `KALSHI_MAX_CONTRACTS_PER_ORDER` (default: `10`)
   - `KALSHI_MAX_OPEN_EXPOSURE_DOLLARS` (default: `50.0`)
   - `KALSHI_MAX_ORDERS_PER_HOUR` (default: `20`)
   - `KALSHI_MAX_DAILY_LOSS_DOLLARS` (default: `25.0`)
5. **Credential Hygiene**
   - `.env`, `*.pem`, and `*.key` are gitignored.
   - Secrets use `pydantic.SecretStr` and are never printed or logged (`BotSettings.redacted_summary()` redacts all secret values).

---

## Demo Account Credentials (Needed Later for Stage 3, NOT Stage 1)

Stage 1 is completely read-only and requires **no Kalshi login or API keys**. When you are ready for Stage 3 (demo execution):

1. Log in to Kalshi's **Demo** environment at [https://demo.kalshi.co/](https://demo.kalshi.co/) (demo accounts and credentials are completely separate from production).
2. Go to **Account & security → API Keys** and click **Create Key**.
3. Choose **Ed25519** (Kalshi's current default and recommended key type) or **RSA (2048-bit)**.
4. Save both immediately (the private key cannot be viewed again):
   - **API Key ID** (UUID string, e.g. `a952bcbe-ec3b-4b5b-b8f9-11dae589608c`)
   - **Private Key PEM file** — save outside this repo with restricted permissions:
     ```bash
     mkdir -p ~/.secrets && chmod 700 ~/.secrets
     mv ~/Downloads/kalshi_demo.key ~/.secrets/kalshi_demo.key
     chmod 600 ~/.secrets/kalshi_demo.key
     ```
5. Copy `.env.example` to `.env` and set:
   ```bash
   KALSHI_TRADING_BASE_URL=https://external-api.demo.kalshi.co/trade-api/v2
   KALSHI_API_KEY_ID=your-demo-key-uuid
   KALSHI_PRIVATE_KEY_PATH=/Users/youruser/.secrets/kalshi_demo.key
   ```

**Verified Kalshi Auth Scheme** (`docs.kalshi.com/getting_started/api_keys`):
- Headers: `KALSHI-ACCESS-KEY`, `KALSHI-ACCESS-TIMESTAMP` (Unix ms, must be within ±30s of Kalshi's clock), `KALSHI-ACCESS-SIGNATURE` (base64).
- Pre-sign string: `f"{timestamp_ms}{HTTP_METHOD}{path_without_query}"` (starting from `/trade-api/v2/...`, never including query parameters).
- Signature algorithm: Ed25519 directly over UTF-8 bytes, or RSA-PSS with SHA-256 (`MGF1(SHA256)`, `salt_length=DIGEST_LENGTH`).

---

## Setup & Usage (Stage 1)

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Update `NWS_USER_AGENT` in `.env` with your contact email (required by `api.weather.gov`; **do not include the word `bot`** in the User-Agent string, as NWS rejects it with HTTP `403 Forbidden`).

### 2. Verify Safety Configuration

```bash
python -m kalshi_weather check-safety
```

### 3. Discover Open Weather Series & Verify Station Mappings

```bash
python -m kalshi_weather discover
```

### 4. Collect Data (One-Shot or Continuous N-Minute Loop)

```bash
# Single complete pass (discovery + market/orderbook snapshots + NWS + Open-Meteo + obs + settlements)
python -m kalshi_weather collect

# Continuous loop every 5 minutes (handles SIGINT/SIGTERM cleanly; restarts are idempotent)
python -m kalshi_weather collect --loop --interval-minutes 5

# Fast polling mode without per-market deep orderbook fetches (still logs top-of-book bid/ask & sizes)
python -m kalshi_weather collect --loop --interval-minutes 5 --no-orderbooks
```

### 5. Generate Stage 1 Liquidity & Station Summary Report

```bash
python -m kalshi_weather report
python -m kalshi_weather report --format json --output data/stage1_report.json
```

### 6. Stage 2: Out-of-Sample Model Evaluation & Backtest

```bash
python -m kalshi_weather backtest
python -m kalshi_weather backtest --format json --output data/stage2_backtest.json
```

### 7. Stage 3: Demo Execution & Daily Reporting (Demo Host Only)

```bash
# Dry-run against live Kalshi Demo books (no orders placed; logs all decisions to SQLite)
python -m kalshi_weather demo-trade --dry-run

# Live authenticated Demo trading (requires KALSHI_API_KEY_ID & KALSHI_PRIVATE_KEY_PATH in .env)
python -m kalshi_weather demo-trade
python -m kalshi_weather demo-trade --loop --interval-minutes 10

# Demo daily performance, fills, PnL, and decision audit report
python -m kalshi_weather demo-report
```

### 8. Run Unit Tests

```bash
pytest -v
```

---

## Important Findings From Live Discovery (Docs vs. Assumptions)

1. **Settlement Source Hierarchy Updated to The Weather Company (`weather.com/kalshi`)**
   - Following Kalshi's Aug 2026 partnership with The Weather Company and Oct 2026 `GLOBALTEMPERATURE` rulebook update, all 48 daily high/low temperature series and `KXRAIN` list **The Weather Company** (`https://weather.com/kalshi`) as primary Source Agency, with **National Weather Service** second.
   - However, every market's `rules_primary` **still explicitly names the exact NWS Daily Climate Report station ID** (`CLINYC`, `CLIMDW`, `CLIHOU`, `CLIDCA`, `CLIDJT`, etc.). Spot-checking settled Dec 7, 2026 markets (`KXHIGHNY-26DEC07` = `67.00`, `KXLOWTNYC-26DEC07` = `41.00`) matched NWS `CLINYC` exactly.
   - The collector stores **both** Kalshi's official `expiration_value`/`result` (from `GET /markets?status=settled`) **and** the NWS `CLI` report so Stage 2 can audit any discrepancy.
2. **Non-Obvious Settlement Stations (Do Not Assume Major Airports!)**
   - **NYC (`KXHIGHNY`, `KXLOWTNYC`, `KXRAIN:NYC`)**: `CLINYC` / **`KNYC` (Central Park)** — NOT JFK, LGA, or EWR.
   - **Chicago Temperature vs. Chicago Rain Split**:
     - `KXHIGHCHI` / `KXLOWTCHI` settle on **`CLIMDW` / `KMDW` (Chicago Midway Airport)**!
     - `KXRAIN:CHI` settles on **`CLIORD` / `KORD` (Chicago O'Hare International Airport)**!
   - **Houston (`KXHIGHTHOU`, `KXLOWTHOU`, `KXRAIN:HOU`)**: `CLIHOU` / **`KHOU` (Houston Hobby)** — NOT George Bush Intercontinental (`KIAH`).
   - **Washington DC (`KXHIGHTDC`, `KXLOWTDC`, `KXRAIN:DC`)**: `CLIDCA` / **`KDCA` (Reagan National)** — NOT Dulles (`KIAD`) or BWI (`KBWI`).
   - **Dallas (`KXHIGHTDAL`, `KXLOWTDAL`, `KXRAIN:DAL`)**: `CLIDFW` / **`KDFW` (DFW)** — NOT Dallas Love Field (`KDAL`).
   - **West Palm Beach (`KXRAIN:WPB`)**: `CLIDJT` / **`KDJT`** (re-coded from `KPBI` in 2026).
   - **Coastal / Suburban Microclimates**: `KLAX` (coastal marine layer vs. downtown LA), `KSFO` (bayfront south of SF), `KDEN` (plains ~25 mi NE of downtown Denver), `KSGF` (Springfield, **MO**, not IL/MA).
3. **Daylight Saving Time / Local Standard Time (LST) Quirk**
   - NWS CLI daily climate windows run `00:00–23:59` **Local Standard Time** year-round (`01:00–01:00` local daylight time during DST).
   - `kalshi_weather/stations.py` (`lst_day_utc_bounds`) and `kalshi_weather/weather_open_meteo.py` (`aggregate_hourly_members_to_lst_days`) aggregate ensemble members strictly on LST calendar days while preserving raw UTC hourly arrays in SQLite.

---

## SQLite Schema & Idempotency

All data is written to `data/kalshi_weather.sqlite` (WAL mode) with natural primary keys so restarts and duplicate runs never create duplicate rows:

- `series` — discovered Kalshi series metadata (`ticker`, `fee_type`, `settlement_sources_json`, `volume_fp`)
- `station_mappings` — explicit rules-parsed `target_key -> (cli_code, icao_station)` mapping, NWS coordinates/gridpoints, and non-obvious discrepancy flags
- `markets` — market definitions, strike bounds (`floor_strike`, `cap_strike`, `strike_type`), `rules_primary`/`rules_secondary`, and settlement fields
- `market_snapshots` — `PRIMARY KEY (snapshot_ts, market_ticker)` storing top-of-book `yes_bid/ask_dollars`, sizes, spread, volume, open interest, close time, and top-5 orderbook depth
- `nws_forecasts` — `PRIMARY KEY (station_icao, forecast_type, issued_at, valid_start)` storing NWS daily & hourly forecasts with exact issue timestamps
- `open_meteo_runs` + `open_meteo_daily_members` — `PRIMARY KEY (station_icao, model_id, init_time_utc)` using `static/meta.json`'s `last_run_initialisation_time` so each model run is fetched once per initialization
- `nws_observations` — `PRIMARY KEY (station_icao, obs_time_utc)` for intraday station observations
- `nws_cli_reports` — `PRIMARY KEY (cli_code, product_id)` for official NWS Daily Climate Report text & parsed max/min/precip
- `settlements` — `PRIMARY KEY (market_ticker)` for Kalshi's settled outcomes and `expiration_value`
- `collector_runs` — audit trail of every collection cycle

---

## Project Layout

```text
kalshi_weather/
  config.py             # Pydantic settings, demo/public base URLs, redacted summary
  safety.py             # Demo-host startup guard, kill switch (env+file), hard risk caps
  http_client.py        # Per-host rate-limited GET client with backoff & 429 handling
  kalshi_public.py      # Read-only public Kalshi API client & orderbook_fp parser
  stations.py           # Rules-text -> CLI/ICAO parser, discrepancy flags, LST day bounds
  weather_nws.py        # NWS api.weather.gov client (metadata, forecasts, obs, CLI parser)
  weather_open_meteo.py # Open-Meteo Ensemble + meta.json run tracker + LST aggregation
  storage.py            # Idempotent SQLite WAL storage layer
  collector.py          # Stage 1 orchestrator (--once and --loop)
  report.py             # Series catalog, station audit, and book depth summary report
  cli.py                # CLI entrypoint (`python -m kalshi_weather`)
tests/
  test_safety.py
  test_stations.py
  test_storage_and_parsers.py
```
