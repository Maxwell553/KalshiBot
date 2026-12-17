# Development and review

[Documentation](README.md) · [Agent guide](../AGENTS.md) · [Test map](../tests/README.md)

## Working alongside another contributor

Check `git status --short --branch` and `git worktree list`. Start from the appropriate base revision. A worktree contains committed files only. Active databases, ignored credentials and unpublished source changes stay in the original checkout.

```bash
git fetch origin
git worktree add -b codex/my-change ../kalshi-change origin/main
```

Install and test inside the new worktree using the [setup instructions](../README.md). Do not copy a running ledger or private environment into it. For database tests, use disposable SQLite files and a mocked exchange. If you need a consistent copy for an authorized review, use SQLite backup facilities or an existing read-only snapshot.

## Where to put a change

| Change | Start in | Verify |
| --- | --- | --- |
| New provider or weather revision | [Collector](../kalshi_weather/collector.py), [storage](../kalshi_weather/storage.py) | Delayed receipt, correction, missing and stale inputs |
| Pricing or sizing | [Model](../kalshi_weather/model.py), [strategy](../kalshi_weather/strategy.py) | Forecast cutoff, units, fees and remaining collateral |
| Private orders | [Trader](../kalshi_weather/demo_trader.py), [receipts](../kalshi_weather/order_receipts.py) | Lost acknowledgments, partial fills, cancellation races, restarts |
| Cost measurement | [Pilot](../kalshi_weather/pilot100/cost_pilot.py), [evidence](../kalshi_weather/pilot100/cost_evidence.py) | Decision hashes, fee records, mark timestamps and account isolation |
| Historical studies | [Research](../research/README.md) | Freeze inputs, record the commit and explain exclusions |

## Before publishing

```bash
python -m pytest -v
python -m kalshi_weather --env-file .env.example check-safety
git diff --check
git diff --cached --check
git diff --cached --stat
```

Review staged paths explicitly. Avoid committing data, provider responses containing account identifiers, private keys, environment files or generated build outputs. Include the failure case in the tests and describe skips. Changes to public commands should update the [command reference](commands.md) and their help text. Use a clean checkout to verify the committed files can run without local research artifacts.
