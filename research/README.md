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

## Recording a study

Record the commit, configuration, observation window, receipt cutoff, sample exclusions and data fingerprint. Distinguish simulated fills from exchange fills. Include fees, timing and volume assumptions with any performance numbers. Keep raw results private under `data/` and publish only reviewed summaries.

For the demo-only GET workflows, follow [the reconciliation guide](../docs/reconciliation.md). Neither a stable snapshot nor a successful replay authorizes an order.
