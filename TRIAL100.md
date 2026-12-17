# $100 weather trial

The trial runs in simulation. No command here enables live trading or modifies the running account. User approval, a supported live order path, complete reconciliation, and successful forward testing remain separate requirements.

## Limits

| Control | Maximum |
|---|---:|
| Starting simulated cash | $100 |
| Loss per market | $1 |
| Total open exposure | $10 |
| Loss in a trailing 24 hours | $3 |
| Cumulative gross loss before mandatory review | $15 |
| Contracts per maker order | 1 |

Cash must stay at or above $85 after reserving orders. Existing stricter limits continue to apply. The local pilot caps open exposure at $5 and regional exposure at $2. Reserving potential losses against the daily budget leaves at most $3 available on a fresh day. Wins do not replenish the gross loss budget. Settlements count when first received, so late losses cannot escape the current window. An uncertain submission blocks further entries until reconciled.

## Checks

Run `.venv/bin/python -m kalshi_weather.trial100` for offline risk checks and `.venv/bin/pytest -v` for regression tests. Retain the demo host lock and blank production confirmation.

The optional `.venv/bin/python -m kalshi_weather.trial100 --demo-books` also needs the separate local `pilot100` engine, a collected weather database and demo read credentials. It uses public demo quotes, an authenticated demo feed and an isolated database with a throwaway signing key. Private order operations run in memory. It verifies disconnect handling, deliberately breaks simulated cash reconciliation and checks that the stop survives a restart. A fresh rehearsal creates a new disposable account. Its results do not establish profitability or live execution quality.

## Historical cancellations

Run `.venv/bin/python -m kalshi_weather.cancel_recovery` for a demo-only comparison of recent and archived histories plus individual order lookups. After verifying the report, running it with `--apply REVIEW_DIGEST` repeats the comparison and adds local evidence only if the reviewed discrepancy set still matches.

The `demo_reconciled_history` view includes independently verified terminal exchange receipts with unknown maker flags and separately labels missing exchange records. Neither category proves bot ownership. The original orders, intents, fills and balances stay untouched. HTTP 404 responses remain unresolved and all readiness checks stay in effect. Never publish account IDs, support drafts, credentials or the database.
