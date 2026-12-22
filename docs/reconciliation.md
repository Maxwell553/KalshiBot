# Reconciling orders and fills

[Documentation](README.md) · [Cost pilot](cost-pilot.md) · [Audit code](../research/cancellation_history.py)

## Settlements during an account read

The full trader fetches cash and positions before settlements. If a new settlement
is timestamped during that read, cash may predate the payout even if inventory
already shows zero. With fill synchronization active the trader validates the
payout, costs, fees, orders and fills. Only zero or the exact pre-settlement
quantity can qualify for a fresh read.

The trader discards the snapshot before writing to the ledger. It shares one
retry with fill reconciliation and repeats all account reads. The settlement
must still be present and unchanged, and the second snapshot must reconcile
normally. A persistent discrepancy pauses order actions.

## Production cancellations missing from both history tiers

Reconciliation reads live orders and requests archived orders if an expected receipt
is missing. Both reads must succeed. An order already recorded as canceled with
zero fills, remaining quantity and fees can be verified against its previously
observed exchange terms in the production ledger. Those terms were captured after
an earlier account check. Reconciliation checks the stored digest, chronology,
original intent, order terms, fill costs and fees. The digest checks local integrity
and is not an exchange signature.

The retained record cannot resolve a pending submission, close a working order,
supply a missing fill or override a conflicting exchange receipt. It is used only
for verification and is never returned as a new exchange response. Unexplained
gaps still pause new orders. Preserve the original ledger and review discrepancies
against both history tiers.

## Historical demo record · December 17, 2026

**The original 58 gaps were unchanged across six same-account snapshots from 12:13 to 15:41 UTC.** No new gap, changed receipt or missing previously observed exchange receipt appeared in the final comparison. This records the observation window. It cannot establish a single root cause or rule out recurrence.

| Record found | Dates in UTC | Evidence |
| --- | --- | --- |
| 55 local cancellations only | Dec 13–14 | The local records showed zero fills. Individual exchange lookups returned HTTP 404. The dated order history recovered none of them. |
| 3 exchange cancellations only | Dec 15–16 | Individual lookups confirmed empty cancellations. The local ledger lacked matching orders. |

The final scan matched all 267 fills and 90 settlements. No fill or charge was linked to the 58 gaps. Two additional resting orders changed to canceled on the exchange around expiry and reconciled on the next normal demo cycle. Those were temporary status differences, separate from the historical set.

**Disposition.** The shared demo history retains its warnings. Its strict readiness check still requires complete history. The isolated cost experiment uses a separate ledger and account, so the historical set does not block that experiment. Production has no exception for these records. No historical row was synthesized, removed or marked as verified.

## Check for recurrence

With demo read credentials and the corresponding local database, run these from the repository root.

```bash
python -m research.cancellation_history
python -m research.demo_cancel_audit
```

The first command compares recent and archived exchange pages against a read-only ledger snapshot. It stores private evidence under `data/pilot100/cancel-history/evidence/`. The second performs individual GET requests for disputed orders. Keep the output private.

Look at `comparison.gap_activity`. It compares order identities, the direction of each gap, order terms and available exchange receipts across prior snapshots of the same account.

| Result | Interpretation |
| --- | --- |
| `no_baseline` | No earlier comparable snapshot exists. No recurrence conclusion is available. |
| `unchanged` | The exact discrepancy set matched every compared snapshot. Missing evidence remains missing. |
| `changed` | Inspect new, absent and changed records. Unchanged totals alone can hide replacements. |

An absent gap can indicate that evidence arrived or disappeared. Check both sides before closing it. If an audit fails during an active demo cycle, preserve its output and compare again after the next scheduled reconciliation. Do not restart the daemon to force a match.

## When to stop

For any unexplained fill, fee, open order, cash difference, position or settlement, block new exposure and retain the original ledger. Compare account, client order ID, exchange order ID, timestamps, side, size and fee fields. Verify cancellation against terminal order history and check for fills in flight. A 404 or an empty resting-order list alone cannot release collateral.

The [recovery tool](../kalshi_weather/cancel_recovery.py) can append reviewed evidence to a demo ledger. Its apply mode writes locally and requires a separate review. Never use it to invent missing exchange receipts.
