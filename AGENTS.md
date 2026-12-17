# Working on Kalshi Weather Bot

Read [the project overview](README.md) and [architecture](docs/architecture.md). Use [the test map](tests/README.md) to find the relevant regression suite. The [historical handoff](docs/history/2026-12-16-scaling.md) records earlier experiments. Confirm current ownership and process state before relying on old notes.

## Coordinate first

- Inspect `git status --short --branch` and `git worktree list`. Preserve other contributors’ staged, unstaged and untracked work. Prefer an isolated worktree for overlapping changes.
- Re-read shared files immediately before editing, especially `model.py`, `strategy.py`, `backtest.py`, `demo_trader.py` and `config.py`. Keep new experiments modular and disabled by default.
- Coordinate changes to reconciliation, credentials, runtime logging and `safety.py` with anyone doing production-readiness work. Coordinate sizing, ladder, WebSocket and model changes with anyone doing scaling work.
- Do not kill, restart or duplicate running `collect` or `demo-trade` daemons without explicit user instruction. Code on disk and code loaded into a running process can differ.

## Preserve the safety boundary

- Keep demo as the default. Preserve `assert_trading_url_allowed`, the production confirmation and host locks, kill switch, stale-data checks, rate limits and funded risk caps. Never enable real trading as a test.
- Use isolated databases, synthetic orders and temporary keys for tests. Keep private credentials, account data, local logs and evidence out of Git and messages.
- The [cost pilot](docs/cost-pilot.md) allows up to $100 of exposure without a profitability prerequisite. The [simulation](docs/simulation.md) has separate historical limits. Neither authorizes activation or scaling.
- Preserve the distinction between observation time, first receipt and revision. Block missing or inconsistent evidence. A cancellation acknowledgment or 404 alone cannot prove the final fill count.
- Keep the [demo cancellation history](docs/reconciliation.md) separate from the production ledger. Never alter historical rows to clear readiness.

## Verify and hand off

1. Run focused tests and the full `python -m pytest -v` after edits. Check `git diff --check` and the staged diff.
2. Review any changed commands against [the reference](docs/commands.md). Keep operational instructions in `docs/` and regression fixtures in `tests/`.
3. Report the revision, checks, skipped tests, remaining risks and whether any account or daemon state changed. Put dated experimental notes in `docs/history/` rather than this file.
