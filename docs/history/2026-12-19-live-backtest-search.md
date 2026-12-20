# 2026-12-19 · Live-informed backtest search

Read-only research. The production `live-trade` process and collector were left running. Evidence came from a WAL-safe snapshot of `data/live_prod/ledger.sqlite` plus the local public trade tape. Historical replay cannot prove future returns and does not authorize a live strategy change.

## Live $100 book

The production ledger opened at `$100.00` equity on `2026-12-18T19:02:15Z`. By `2026-12-19T19:30:29Z` equity was `$95.52` (`$24.16` cash + `$71.36` portfolio). The low was `$86.65`. Nine markets had settled for **`-$0.79`** net after `$0.57` fees. The book still held 15 open positions.

| Live observation | Evidence |
| --- | --- |
| Order fill rate | `83/435` orders (`19.1%`), `602` contracts filled |
| Taker activity | `45/122` fills, `$2.56` fees |
| Best 30m markout | `KXRAIN_SELL` `+3.68¢` |
| Weak 30m markout | `TEMP_LONGSHOT_SELL` `-6.18¢`; two `T69` asks settled YES (`AUS -$6.40`, `SATX -$2.36`) |
| Favorite sample | `TEMP_FAVORITE_BUY` 5 fills, 30m markout `-2.67¢` |
| Mid-price temp bids | `TEMP_MID_BUY` 30m markout `+4.02¢` on 24 fills |

The live sample is one day of weather. Tape replay remains the comparison standard.

## Replay setup

- Snapshot: `data/research/live_snapshot_2026-12-19.sqlite`
- Search script: `research/live_alpha_search.py`
- Bankroll: `$100`, no compounding
- Tape: `582` tickers, `202,235` prints
- Calendar days in the priced replay: `2026-12-08` .. `2026-12-18`
- Tape coverage stops at `2026-12-16`; `Dec 17–18` contribute `$0` because those prints are absent
- Dev: `<= 2026-12-12`; holdout: `>= 2026-12-13`
- Stresses: `displayed_queue`, `trade_through`, `slow_and_costly`, `severe_adverse`
- Current live strategy baseline: Live-Informed Alpha (`kalshi_weather/alpha_strategy.py`)

## What the live lessons did in tape replay

Favorite buys, which looked mixed in the short live sample, produced most of current alpha PnL (`KXHIGH_FAV_BUY +$97.25` of `+$152.03` on `displayed_queue`). Tightening or dropping favorites collapsed replay profit. Rain-only books also lost the holdout. Mid-price temperature bids, despite positive live markouts, reduced tape PnL.

The live longshot-ask losses did transfer: dropping **blind** temperature asks and recycling that collateral into larger favorite clips raised both holdout and severe-stress profit. Keeping DSM-locked asks added a small extra fill.

## Candidate: 24% favorites, DSM-only temp asks

Rules versus current Live-Informed Alpha:

1. Raise favorite / per-market clip from `15%` to `24%` of the `$100` bankroll.
2. Allow temperature YES asks only when the observation is DSM-confirmed and physically locked.
3. Keep calibrated `KXRAIN` sells, post-only execution, and the existing rain FLB settings.

Future-observation invariance passed (`239` sweeps, `488` pre-cutoff orders).

| Scenario | Current alpha net | Candidate net | Lift | Current holdout | Candidate holdout | Current DD | Candidate DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `displayed_queue` | `+$152.03` | **`+$215.60`** | `1.42×` | `+$70.29` | **`+$127.67`** | `17.3%` | `16.1%` |
| `trade_through` | `+$154.14` | **`+$212.08`** | `1.38×` | `+$69.43` | **`+$124.50`** | `19.7%` | `16.6%` |
| `slow_and_costly` | `+$136.92` | **`+$179.60`** | `1.31×` | `+$63.88` | **`+$101.21`** | `21.3%` | `18.5%` |
| `severe_adverse` | `+$115.87` | **`+$169.38`** | `1.46×` | `+$49.25` | **`+$99.14`** | `23.9%` | `15.8%` |

On `displayed_queue`, candidate segment PnL was `KXHIGH_FAV_BUY +$161.13`, `KXRAIN_ASK_EXP +$29.85`, `KXRAIN_ASK_BASE +$19.87`, DSM `KXHIGH_ASK_BASE +$1.08`.

A nearby `22%` favorite clip printed `+$216.70` on `displayed_queue` and `+$161.20` on `severe_adverse`. The `24%` clip was selected because it led the three harder execution stresses.

## Limits

- Nine tape days, winter regime only.
- Public tape misses `Dec 17–18`, so the live trading days themselves are not in the fill replay.
- Larger favorite clips increase single-market concentration versus the live `$11` cap.
- This note does not change `.env.live`, restart the trader, or enable a new live flag.

## 2026-12-19 21:25Z · Round 2 against the running $11 book

The production trader was still the isolated worktree process (`PID 87329`, collector `PID 31459`). It loaded Live-Informed Alpha with a binding `$11` clip, `15%` event / `20%` city-day caps, and the late-D0 ask guard. On-disk `24%` / DSM-only defaults were not loaded by that process. Equity at `21:24:42Z` was `$99.19` (`$44.41` cash + `$54.78` portfolio). Settled PnL remained `-$0.79` after `$0.57` fees. The book still held 14 open positions.

Updated live lessons used as search constraints:

| Live observation | Evidence at 21:25Z |
| --- | --- |
| Order fill rate | `100/499` orders (`20.0%`), `141` fills |
| Taker activity | `50/141` fills, `$2.59` fees |
| Best 30m markout | `TEMP_FAVORITE_BUY` `+5.90¢` on 10 marked fills; `KXRAIN_SELL` `+3.68¢` |
| Weak 30m markout | `TEMP_LONGSHOT_SELL` `-6.18¢`; `TAKER_KXRAIN_BUY` `-5.81¢` |
| Mid-price temp bids | `TEMP_MID_BUY` 30m markout `+3.64¢` on 25 fills |

Round-2 search: `research/live_alpha_search_round2.py`, same `$100` tape harness. The live baseline is the `$11` clip (`fav/max/rain = 11%`, region `40%`, DSM lock not required).

| Scenario | Live `$11` net | Candidate net | Lift | Live holdout | Candidate holdout | Live DD | Candidate DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `displayed_queue` | `+$121.68` | **`+$217.71`** | `1.79×` | `+$49.42` | **`+$127.86`** | `31.8%` | `16.0%` |
| `trade_through` | `+$119.91` | **`+$214.70`** | `1.79×` | `+$48.81` | **`+$124.84`** | `28.6%` | `16.0%` |
| `slow_and_costly` | `+$107.64` | **`+$193.96`** | `1.80×` | `+$45.53` | **`+$114.52`** | `26.0%` | `14.6%` |
| `severe_adverse` | `+$89.14` | **`+$172.79`** | `1.94×` | `+$33.75` | **`+$101.28`** | `28.2%` | `14.4%` |

Candidate rules versus the running live book:

1. Raise favorite / per-market clip from the live `$11` cap to `24%` of the `$100` bankroll.
2. Allow temperature YES asks only when the observation is DSM-confirmed and physically locked.
3. Quote a single maker rung instead of the two-rung ladder.
4. Keep calibrated `KXRAIN` sells, post-only execution, and rain `gamma=1.18`.

On `displayed_queue`, candidate segment PnL was `KXHIGH_FAV_BUY +$156.17`, `KXRAIN_ASK_EXP +$34.31`, `KXRAIN_ASK_BASE +$24.23`. Future-observation invariance passed (`239` sweeps, `264` pre-cutoff orders). Maker fees in this replay are `$0`; live taker fees are outside the candidate because the candidate stays post-only.

Rejected live-looking ideas on tape: rain-only books, D1-only favorites, 70¢+ favorites, adding 35–54¢ mid bids, locked-only favorites, and a rain `gamma=1.24` tweak that lifted displayed-queue PnL but lost the slow-and-costly stress. Further size/ladder/rain grids plateaued around this candidate.

This round still does not restart `live-trade`, change `.env.live`, or authorize a larger live clip.

## 2026-12-19 21:40Z · Candidate wired into on-disk live strategy

The tape candidate is now the on-disk Live-Informed Alpha default: `24%` favorite clip, DSM-locked temperature asks only, and a single maker rung. Local `.env.live` keeps the `$24` per-trade cap and `24%` event/city-day caps, and `KALSHI_LADDER_LEVELS` is `1`. Hard `$25` single-market and `$95` open-exposure caps are unchanged.

The running trader (`PID 87329`) and collector (`PID 31459`) were not restarted. The live process still has the previous `$11` / `15%` / two-rung code until a later graceful restart.

## 2026-12-19 21:43Z · Candidate loaded on live-trade

The user asked to load the candidate and gracefully restart without flattening positions. `PID 87329` received SIGTERM; shutdown canceled resting quotes only. Live-trade now runs from the main repo as detached `PID 92051`, with `$24` / `24%` caps and the `24%` / DSM-ask / one-rung defaults. Cycle `1` quoted a `$23.52` PHX favorite clip. Collector `31459` was left running.
