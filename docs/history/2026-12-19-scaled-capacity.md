# 2026-12-19 · Scaled-capacity tape candidate

Read-only research. The production `live-trade` process (`PID 94075`) and collector (`PID 31459`) were left running. Evidence is the full-universe public trade tape for settled `KXHIGH` / `KXLOWT` / `KXRAIN` markets from `2026-12-08` through `2026-12-18` (`3,738` tickers / `976,644` prints). Causal replay cannot start earlier: local `market_snapshots` begin on Dec 8. Dec 19 settlements were still incomplete (`18` of about `397` weather markets). Historical replay cannot prove future returns and does not authorize a live strategy change, a larger clip, or a restart.

The earlier 582-ticker cache omitted most markets and all of Dec 17–18. Date-level significance on that subset did not survive the full universe.

## Why the $100 candidate does not scale, and is not significant on the long tape

The on-disk Live-Informed Alpha default uses a `24%` favorite clip. On the long full-universe tape, `$100` displayed-queue net is `+$103.5` with max DD `47.5%` and date-level `p=0.264`. The same default is positive at `$10,000` (`+$2,644`) but not significant (`p=0.379`). The first opt-in scaled book (`2%` favorites / `8%` rain) is also not significant on this sample (`$10,000` displayed `p=0.144`).

Public rain prints are the scaling channel. Displayed temperature depth is thin, so large favorite clips fill poorly and raise drawdown. Unrestricted partial top-up restacks one rain market: on Dec 15, repeated `KXRAIN-26DEC15-IND` asks dominated the large-book loss and destroyed date-level significance.

## Long-sample significance gate

Viability is judged on calendar-date daily returns, the project standard because city-days are spatially correlated. A replay is treated as significant only when the two-sided Student-t `p-value` is below `0.05` and the date-block bootstrap 95% CI lower bound is above `0`. The same gate is required on all four stresses: `displayed_queue`, `trade_through`, `slow_and_costly`, and `severe_adverse`. Holdout is Dec 13–18 and is reported separately; six holdout days are under-powered for the same t-test.

The longest causal sample is 11 calendar days, including Dec 8 with no settled fills. That is the full local book-and-tape window.

## Candidate: opt-in `scaled_capacity(bankroll)`

Live defaults stay at the `$100` `24%` / DSM-ask / one-rung candidate. `demo_trader` still constructs `AlphaStrategyConfig(...)` and does not call `scaled_capacity`.

| Bankroll | Rule |
| --- | --- |
| `$100` | Favorite `24%`, region `40%`, liquidity clip `2x` displayed / rain `4x`, min `3` contracts |
| `$250` | Same channels, region `23%`, liquidity clip `2.5x` / rain `5x`, restack only if the quote is not worse than the last fill |
| `$251–$900` | Same clips as `$250` but `3x` / rain `6x`, guarded restack |
| `$1,000–$10,000` | Favorites `2%` KXHIGH only, rain `25%`, stricter rain ask (`<=45¢`, `6¢` raw, `2.5¢` fair), `gamma=1.19`, region `22%`, guarded restack |
| `$12,500` | Same large book, region `17%` |
| `$15,000+` | Rain-only, region `16%` |

DSM-locked temperature asks, post-only execution, and one maker rung stay the same. Extra mid-price bids and rain-buy expansion remain off. The price guard is off in the live `$100` default.

## Bankroll curve on the long tape

Displayed-queue / severe-adverse net, date-level p-value, and max DD. Every listed candidate row was significant on all four stresses in the factory replay.

| Bankroll | Scaled displayed | Scaled p | Scaled severe | Default displayed | Default p | Default severe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `$100` | `+$165.5` | `0.032` | `+$127.6` | `+$103.5` | `0.264` | `+$51.7` |
| `$250` | `+$436.8` | `0.003` | `+$384.3` | `+$305.2` | `0.152` | `+$219.6` |
| `$500` | `+$859.4` | `0.003` | `+$658.2` | `+$390.0` | `0.322` | `+$192.9` |
| `$1,000` | `+$1,141.7` | `0.016` | `+$889.9` | `+$712.3` | `0.303` | `+$293.8` |
| `$2,500` | `+$2,538.0` | `0.003` | `+$1,852.9` | `+$1,321.4` | `0.323` | `+$515.1` |
| `$5,000` | `+$4,468.2` | `0.002` | `+$3,249.4` | `+$1,953.6` | `0.304` | `+$688.4` |
| `$10,000` | `+$6,874.1` | `0.004` | `+$5,490.6` | `+$2,644.0` | `0.379` | `+$852.7` |
| `$12,500` | `+$7,032.5` | `0.005` | `+$5,555.7` | `+$2,815.1` | `0.393` | `+$848.2` |
| `$15,000` | `+$6,659.4` | `0.007` | `+$5,631.5` | `+$3,543.8` | `0.298` | `+$1,390.5` |
| `$20,000` | `+$6,464.3` | `0.007` | `+$5,260.1` | `+$5,003.4` | `0.193` | `+$2,502.8` |
| `$25,000` | `+$6,463.9` | `0.007` | `+$5,260.1` | `+$5,745.2` | `0.159` | `+$3,245.5` |

At every checked bankroll from `$100` through `$25,000`, the candidate makes more dollars than the default on all four stresses, with higher ROI, lower drawdown, and a better worst day. The default is not date-level significant on this sample. Dollar PnL rises through `$12,500`. Above `$15,000` the replay `500`-contract cap binds, so candidate dollars plateau near `+$6,460` displayed. `$25,000` slow-and-costly candidate net is `+$5,802` versus default `+$4,379`.

`$100` candidate max DD is `23.0–27.3%` across stresses, versus `34.0–47.5%` for the long-tape default. `$10,000` candidate max DD is `6.5–6.7%`. Future-observation invariance passed at `$100`, `$10,000`, and `$25,000` (`239` sweeps).

Neighborhood checks kept the guarded restack significant: `$750` small-book region `0.21–0.25` and liquidity `2.5–3.5`; `$1,000–$10,000` region `0.20–0.24`; `$20,000/$25,000` rain-only region `0.15–0.18`.

## Limits

- Eleven tape days, winter regime only. Public books start Dec 8.
- Replay cannot prove live queue rank, post-only acceptance, or market impact.
- Date-level significance on 11 days is still a small sample. A different rain week can change the t-stat.
- Utilization at large bankrolls stays well below the `$100` book because displayed depth and the 500-contract replay cap bind.
- This note does not change `.env.live`, live hard caps, or the running trader.

Reproduce with `PYTHONPATH=. .venv/bin/python research/scale_alpha_candidate.py` after `research/scale_alpha_long_tape.py` and `research/scale_alpha_long_cache.py`.
