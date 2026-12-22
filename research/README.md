# Research and audits

[Project home](../README.md) · [Architecture](../docs/architecture.md) · [Tests](../tests/README.md)

Run research modules from the repository root. They are source-checkout tools and may depend on private local datasets. The installable package contains the runtime. Inspect a script’s inputs and output location before running it.

| Question | Entry points |
| --- | --- |
| Which historical cancellations are still unmatched? | [Account snapshots](cancellation_history.py), [individual order reads](demo_cancel_audit.py), [evidence classification](pilot_cancel_evidence.py) |
| Could later weather information have affected a forecast? | [Forward input audit](forward_inputs_audit.py), [receipt ordering](receipt_causality.py), [observation replay](observation_replay.py) |
| Was the quote available when an order could arrive? | [Arrival study](arrival_study.py), [arrival timing](arrival_causality.py), [dispatch delay](dispatch_gap.py) |
| How much size was actually available? | [Quote capacity](quote_capacity.py), [liquid quotes](liquid_quotes.py), [inventory replay](inventory_replay.py) |
| Can the same decisions be reproduced? | [Frozen observer](frozen_observer.py), [forward signals](forward_signal.py), [receipt replay](receipt_replay.py) |
| Which live-informed maker rules improve the $100 tape replay? | [Live alpha search](live_alpha_search.py), [round-2 live search](live_alpha_search_round2.py) |
| Which tape candidate keeps edge as bankroll grows toward $10k? | [Scaled-capacity candidate](scale_alpha_candidate.py) |
| How is the long full-universe public tape built? | [Long tape fetch](scale_alpha_long_tape.py), [long replay cache](scale_alpha_long_cache.py) |
| Does guarded top-up stay significant across bankrolls? | [Guard curve](scale_alpha_guard_curve.py), [transition](scale_alpha_guard_transition.py), [neighborhood](scale_alpha_guard_neighborhood.py) |

## Long tape replay

Run `python -m research.scale_alpha_long_cache` from the repository root with a standalone research snapshot and the local public tape. The scaled-capacity studies read `data/research/live_alpha_long_cache.json`. They check the source files, snapshot and tape against the fingerprints saved at build time. Rebuild after any input changes. Older pickle caches lack pricing fingerprints and are left untouched.

The cache keeps both the exchange settlement time (`settle_ts`) and the time the settlement first became available in the archive (`avail_ts`). The simulator uses the former for capital release when `use_settle_ts=True` and the latter when false. State the choice in each study. Archive ingestion delays can materially change how much capital is available for later entries.

## Recording a study

Record the commit, configuration, observation window, receipt cutoff, sample exclusions and data fingerprint. Distinguish simulated fills from exchange fills. Include fees, timing and volume assumptions with any performance numbers. Keep raw results private under `data/` and publish only reviewed summaries.

For the demo-only GET workflows, follow [the reconciliation guide](../docs/reconciliation.md). Neither a stable snapshot nor a successful replay authorizes an order.

## Trade review

Run from the checkout with an existing ledger and an explicit UTC cutoff. The command defaults to demo and requires an existing output directory.

```sh
mkdir -p data/research
python -m research.trade_review --db data/kalshi_weather.sqlite \
  --since 2026-12-01T00:00:00Z --output data/research/trade-review.md
```

Use `--env production` with the corresponding local ledger to examine production fills. Add `--watch 60` to refresh once a minute while the command runs. Stop with Ctrl+C. Check the report timestamp for freshness. The tool opens SQLite read-only and writes only the private Markdown report. It requires no credentials, network or trader restart.

A trade starts at zero inventory and ends when flat or settled. The review reconstructs earlier inventory before applying the cutoff. Carried trades include their full lifetime result. A missing or contradictory order, ambiguous reversal or mismatched settlement excludes the entire market. The report omits open trades from closed totals. These totals cannot be used as the account equity change.

Lifetime cash attribution uses all trades, including those opened before the cutoff. Each entry adds its price and fee to the remaining cost. Each partial exit realizes its proceeds less the proportional weighted cost and exit fee. A later purchase affects the cost of the remaining contracts only. Once a trade closes or settles, its entire net result moves to the closed total. If any market is excluded, the report withholds cash attribution. The trading cash change excludes transfers and only becomes a marked result when combined with a portfolio value from the same instant.

The timing comparison groups passive exits by trade, including partial sales. Each horizon requires a linked mark for every relevant fill. The short window uses recorded request and receipt times. The long window relies on the stored 30–45 minute measurement, which has no separate receipt timestamp. The largest move is removed by absolute value in the sensitivity column. Later midpoints show how the market moved and cannot prove available depth, achievable prices or profitability. Test hypotheses offline before considering a live change.

The one-sided book section shows individual maker entries whose later quote had no bid for a long position or no ask for a short position. It checks the market, fill identity and both quote timestamps against each observation window. The move uses the opposite quote and the original fill quantity. There may be no liquidity to exit. The same fill can appear in several windows, so do not sum these rows or include them in profit or midpoint calculations. Ledgers without the evidence table omit this section.
