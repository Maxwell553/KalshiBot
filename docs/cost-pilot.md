# $100 execution-cost pilot

This experiment measures fees, execution prices and subsequent market moves. It requires no evidence of profitability. It can lose the entire $100. It provides no authority to scale or change the historical demo and graduation rules.

[Documentation](README.md) · [Rehearsal](simulation.md) · [Cancellation history](reconciliation.md)

## Scope and controls

The separate `cost-pilot` command applies its strategy in memory and reports effective safety limits. The dedicated template allows up to $100 in simultaneous worst-case exposure, including resting orders, subject to available settled cash. The cash reserve is zero. The historical rehearsal’s smaller limits apply only in simulation. The shared daily safety ceiling is set to $100. The strategy still sizes by fractional Kelly and may choose to skip markets.

Only post-only temperature YES asks at 5–25 cents qualify. At $0.75–$0.95 of collateral per contract, no more than 133 whole contracts fit. One order or position per market, ten submissions per hour, expiry within 15 minutes and the kill switch remain in force. No ladders, takers, rain trades, leverage or automated top-ups. Use one host and a dedicated signing identity, database and account. Do not use a shared account, run another trading client or change funding during the experiment.

## Checks before activation

Run from the repository root in an installed Python 3.11+ environment. Keep all credentials and databases outside version control.

1. With a populated public weather database, run `python -m kalshi_weather.pilot100.prepare_cost` once. This copies only approved public tables into a new private ledger and refuses replacement. Skip this step if the ledger already exists. Never copy demo orders or use the shared history to initialize positions.
2. Run `python -m kalshi_weather --env-file .env.cost.example cost-pilot`. The example uses demo settings. A blocked production check with zero exchange writes is expected. The independent weather feed for this ledger can be maintained with `python -m kalshi_weather --env-file .env.cost.example collect --loop --no-orderbooks`. Keep only one collector on this ledger.
3. For a simulation with authenticated demo reads, run `python -m kalshi_weather.pilot100.guarded_demo` using unarmed demo settings. It uses an in-memory order transport and the conservative rehearsal size. Confirm the cutoff check and inspect simulated order and confirmed cancellation counts. A run with zero orders cannot demonstrate cancellation.
4. Before any funded launch, prepare a separate ignored `.env.cost` with the dedicated ledger, official production endpoints, both production locks and a private signing key accessible only by its owner. Check the environment for inherited overrides. Run `python -m kalshi_weather --env-file .env.cost cost-pilot --verify-account`. This performs authenticated GETs only. A first run requires an unused account with exactly $100 cash, no portfolio value and no activity in recent or archived records. Later sessions must match the ledger. A successful inventory check alone does not verify live execution.

Only the separate explicit `--execute` option on this command can start a funded session. The generic live runner has a separate operating policy. Keep execution disabled until activation is authorized.

## During and after a session

The bot reprices against a snapshot that hides later weather receipts and checks that inputs and model outputs agree. It records the decision, quote and weather evidence before submission. It blocks new orders on stale data, missing receipts, unexplained balances or fees, stream faults and unresolved order state. Never treat a missing order as a confirmed cancellation. Historical demo discrepancies stay in the demo ledger.

On a stop, the runner attempts to cancel only its own resting orders and verifies terminal status. Use SIGINT or SIGTERM for a controlled stop. A file named `KILL_SWITCH` in the working directory is an emergency stop and may affect other bots in that directory. Filled positions remain exposed through settlement. After a crash, disconnect or uncertain cancellation, check the exchange directly for resting orders and fills. Preserve the ledger, resolve discrepancies and review any persistent halt before restarting. Do not delete the database to bypass a halt.

Use `python -m kalshi_weather --env-file .env.cost cost-pilot --report` to read saved receipts offline. Positive midpoint shortfall is a cost. The report separates observed charges from reconciled fees and counts contracts with a valid 5–10 minute mark. A missing mark remains unknown. These measurements exclude unfilled opportunities and do not establish profitability.
