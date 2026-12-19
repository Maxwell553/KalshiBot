# 2026-12-19 · Live-Informed Alpha Deployment & Monitoring Handoff

## Coordination Note (for active monitoring session)

At user request, the verified **Live-Informed Alpha Strategy** (`kalshi_weather/alpha_strategy.py`) has been wired into `DemoTrader` / `LiveTrader` behind `KALSHI_ENABLE_LIVE_INFORMED_ALPHA=true` (disabled by default in `StrategyConfig`) and deployed cleanly onto `data/live_prod/` ahead of the 10:00 AM EST (`15:00Z`) `26DEC20` market open.

- **All existing open positions were preserved untouched.** No positions were dumped or liquidated during rollout.
- **All hard safety invariants remain active:** `SafetyGuard`, `max_open_exposure_dollars=95.0`, `max_single_market_exposure_dollars=25.0`, `enable_diversified_maker=True` (`15%` event / `20%` city-day caps), `d0_max_obs_age_minutes=20`, `MarkoutMonitor`, `PASSIVE-SALVAGE`, `PASSIVE-TP-RW`, WebSocket protection, and `allow_live_real_world_taker=False`.
- **Conservative live risk cap:** `KALSHI_MAX_DOLLARS_PER_TRADE=11.0` (~11.7% of `$93.68` equity) for high-Sharpe favorite buys & `KXRAIN`, while 9:1 negative-skew `TEMP_LONGSHOT_SELL` is capped tighter at `8%` (~`$7.50`/market).

## What Changed vs. `1b3810e`

1. **Strictly post-only maker entries** (no real-world taker entries).
2. **Parametric-FLB Favorite BUY YES (`KXHIGH`/`KXLOWT`, `55c–96c`)**: uses Kolmogorov-normalized Student-t `fair` (`fair - q_bid >= 1.2c`) + anti-toxic guards (`mid_delta >= -1c`, `book_imb >= -0.30`) + mild physical sanity floor (`raw >= 0.15` or locked), unlocking the `+26–33%` ROI favorite channel that legacy `raw >= 0.80` deadlocked.
3. **Late-D0 Blind Temperature Sell Guard (`>= 14.0h` LST without DSM lock-in)**: blocks afternoon peak-heating adverse selection against 1-minute ASOS/DSM traders.
4. **Calibrated `KXRAIN` Engine (`rain_flb_gamma=1.18`, `4c` raw-edge hurdle, `<= 55c`, `raw <= 45%`)**: expands the highest-fill-rate (`42.6%` live), positive-markout (`+3.44c` live 30m) rain channel consistently across `_compute_rw_shrunk`, stale/toxic checks, exits, and entries.
5. **Fill-Velocity Priority Ranking & Risk-Tier Sizing**: ranks `FAV_BUY` and `KXRAIN` at `2.0×` ahead of 4%-fill-rate `KXLOWT` asks (`0.5×`), and caps negative-skew temp asks at `8%` of equity.

## Real Public Trade-Tape Benchmark (`$100` Fixed Bankroll, Zero Compounding, `settle_ts`)

| Scenario | Live Baseline (`include_rain=True`) | Live-Informed Alpha | Improvement |
| --- | --- | --- | --- |
| `displayed_queue` | `+$61.10` (DD `20.2%`, HO `+$16.62`) | **`+$154.48`** (DD `17.4%`, HO **`+$72.60`**, `p=0.00597`) | **2.53×** (**4.37× HO**) |
| `trade_through` | `+$53.84` (HO `+$11.35`) | **`+$150.76`** (HO **`+$66.22`**, `p=0.00433`) | **2.80×** (**5.83× HO**) |
| `slow_and_costly` | `+$37.60` (HO `-$0.22`) | **`+$125.06`** (HO **`+$51.69`**, `p=0.01031`) | **3.33×** |
| `severe_adverse` | `+$24.69` (DD `32.0%`, HO `-$8.19`) | **`+$115.38`** (DD `25.9%`, HO **`+$48.79`**, `p=0.00850`) | **4.67×** |

Bit-for-bit future invariance verified (`208` sweeps, `683` pre-cutoff orders).

## What to Monitor Live

- Watch `live_trader.log` for `ALPHA KXHIGH_FAV_BUY`, `ALPHA KXLOWT_FAV_BUY`, and `ALPHA KXRAIN_ASK_EXP` proposals (logged cleanly in `trade_decisions`).
- Track 5m/30m markouts on `TEMP_FAVORITE_BUY` and `KXRAIN_SELL` in `live_fill_markouts` (`MarkoutMonitor` auto-throttles any segment whose rolling markout turns adverse).
- To revert to legacy `evaluate_market_opportunity` at any time without code changes: set `KALSHI_ENABLE_LIVE_INFORMED_ALPHA=false` in `.env.live` and gracefully restart.

## 2026-12-19 18:51Z · High-res freshness-skip throttle

Live HRRR/NBM last receipt was `17:55:40Z`. After the `18:39Z` restart the trader treated SQLite as still fresh (`44m < 45m`) and stamped `_last_highres_refresh_monotonic`, which then blocked the next HTTP refresh for 30 minutes even after the rows aged past 45m. SATX D0 pricing therefore stayed on the `17Z` run (`HRRR` peak `67.1F`) through cycle 4.

Fix: a freshness skip no longer starts the 30m HTTP throttle. After graceful live-trade restart (`PID 65827`, collector `31459` untouched), cycle 1 stored the `18Z` high-res batch at `18:50:46Z` (`400` station-days). `1025` pytest tests passed. Collector cadence and FAV raw-sanity floor were left unchanged.

## 2026-12-19 18:55Z · Live NWS daily/hourly forecast refresh

The collector fetches NWS point forecasts every ~90m. At `18:51Z` the trader priced `KXHIGHTDAL-26DEC19-B61.5` from the `16:41Z` hourly issuance even though NWS had already issued `17:41Z`. Live-trade now refreshes daily+hourly forecasts for `K*` stations when SQLite hourly receipts are older than 20m, without stamping the HTTP throttle on a freshness skip.

Deployed on detached `PID 66801` (`PPID 1`); collector `31459` untouched. Cycle 1 stored `3758` new period rows at `18:55:14Z`. Hourly receipts updated for `40/40` `K*` stations. `1027` pytest tests passed. FAV raw-sanity floor left unchanged.

## 2026-12-19 18:58Z · DAL salvage preempt aborted the cycle

After `KDFW` printed `59.0F` at `18:53Z`, cycle 2 marked `KXHIGHTDAL-26DEC19-B61.5` for `PASSIVE-SALVAGE`, preempted the unfilled `KXHIGHTOKC-26DEC20-B63.5` opening bid, then returned immediately so the cancel could reconcile. Salvage was not placed that cycle. Cycle 3 repriced DAL fair to `0.828` (book `0.79/0.85`) and held the `10` YES; SATX `PASSIVE-TP-RW` bid `11 @ 0.08` was restored.

## 2026-12-19 19:17Z · Salvage preempt now continues the same cycle

Cycles `6`–`7` repeated the abort: TTN then the remaining HOU `2.17 @ 0.86` were canceled for DAL salvage, and each cycle finished with `markets_evaluated=0`. After the opening quotes were gone, cycle `8` finally rested DAL salvage `10 @ 0.74` and a partial HOU salvage `4 @ 0.85`. DAL filled `3.63 @ 0.74` at `19:17:21Z`.

Confirmed salvage-preemption cancels now drop the victim from working sets, release reserved principal, and continue so the salvage can rest in the same cycle. Unconfirmed cancels still abort. Deployed on detached `PID 70122` (`PPID 1`); collector `31459` untouched. Cycle `2` of that process preempted the restored TTN opening bid and immediately placed HOU salvage `9 @ 0.84` plus remaining DAL salvage `6 @ 0.75` (`markets_evaluated=675`). `1028` pytest tests passed before that restart.

The same restart also showed a second salvage delay: cycle `1` restored three take-profit makers and hit the per-cycle passive slot cap before DAL/HOU salvage. `PASSIVE-SALVAGE` is now exempt from that 3-slot cap; take-profit restorations still share it. Deployed on detached `PID 70889` (`PPID 1`); collector `31459` untouched. Cycle `1` restored NYC/MKE/SATX take-profits and, in the same cycle, placed HOU salvage `9 @ 0.80` plus DAL salvage `6 @ 0.75`. Full suite: `1029` passed.

## 2026-12-19 19:27Z · Salvage joins a retreating touch

DAL salvage finished: `3.63 @ 0.74` then `6.00 @ 0.75`, leaving `0.37` dust. HOU salvage then sat at `0.80` while the offer fell to `0.78`. The 6c/8c keep band treated that 2c gap as still valid, so the exit would not fill unless the book recovered.

PASSIVE-SALVAGE now joins the live touch when the model-plus-5c quote would rest behind it, and a resting salvage quote more than 1c behind the touch is canceled as stale. Deployed on detached `PID 72057` (`PPID 1`); collector `31459` untouched. Cycle `1` placed HOU salvage `9 @ 0.78` against book `0.74/0.78`. Full suite: `1030` passed.

## 2026-12-19 19:46Z · Salvage improves 1c inside and keeps quoting remainders

HOU salvage joining the `0.78` offer filled only `0.01` in five minutes because that quote was the entire displayed ask. PASSIVE-SALVAGE now improves 1c inside a `>=2c` spread, and a resting salvage quote sitting on the touch is treated as stale so it can reprice. Deployed on detached `PID 75948` (`PPID 1`); collector `31459` untouched. Cycle `1` placed HOU salvage `9 @ 0.77`; `7.66` filled at `19:36:04Z`.

The leftover `2` YES (`~$1.50`) then failed the take-profit dust floor (`qty>=4` or notional `>=$3`), so cycle `3` left the remainder unquoted after the stale `0.77` ask was canceled. Salvage now quotes any remaining clip of at least 1 contract. Deployed on detached `PID 76930` (`PPID 1`); collector `31459` untouched. Cycle `1` restored HOU salvage `2 @ 0.77` (`model_hold=$0.41`). Full suite: `1031` passed.

## 2026-12-19 20:00Z · Coordination: tape-search candidate going into alpha path

A separate research session is implementing the verified tape candidate into `kalshi_weather/alpha_strategy.py` only:

- Favorite / market clip `15% → 24%`
- Temperature YES asks only when DSM-confirmed **and** physically locked
- Rain engine, post-only, salvage/TP, and hard safety caps unchanged

This session will **not** edit `demo_trader.py` salvage/exit logic, **not** restart `live-trade` (`PID 76930`), and **not** touch the collector (`PID 31459`). Running process still has the previous alpha code until a later graceful restart. Please re-read `alpha_strategy.py` before any overlapping edit, and keep salvage work in `demo_trader.py`.

On-disk implementation is in place: `AlphaStrategyConfig` defaults are now `fav_target_pct=0.24`, `max_market_pct=0.24`, `require_dsm_lock_for_temp_asks=True`. Live env caps were raised to `$24` per trade and `24%` event/city-day so the clip is not silently truncated by the old `$11` / `15%` / `20%` limits. Hard `$25` single-market and `$95` open-exposure caps are unchanged. Full suite: `1033` passed. `PID 76930` is still the pre-change process.

## 2026-12-19 20:06Z · Auto-exit no longer skips remaining salvage, and confirmed cancels reprice same cycle

Cycle `6` of `PID 76930` filled the DTW rain take-profit and then ended with `markets_evaluated=0`. The HOU remainder ask stayed at `0.57` while the book fell through `0.38/0.42`. After an IOC auto-exit, later positions now still cancel stale passive exits; new quotes and entries still wait one cycle for cash and fees. A confirmed `cancel_observed` also refreshes inventory and, if quantity did not shrink, replaces the close in the same cycle.

Deployed from isolated worktree `/tmp/kalshi-exit-hygiene` so the running process kept HEAD alpha (`15%` clips, late-D0 ask guard) and the live `$11` / `15%` / `20%` caps. On-disk `alpha_strategy.py` and `.env.live` `$24` / `24%` candidate changes were left untouched and unloaded. Detached `PID 79679` (`PPID 1`); collector `31459` untouched. Cycle `1` restored NYC/MKE/SDF exits and placed HOU salvage `2 @ 0.36` against book `0.29/0.35`. Full suite: `1034` passed.

## 2026-12-19 20:24Z · Post-only salvage rejects no longer abort the cycle, and NYC take-profit uses shrunk hold

`KXHIGHLAX-26DEC19-B76.5` filled `15 @ 0.69` at `20:18:21Z` after the book jumped from `0.52/0.53` to `0.68/0.72` while raw fair stayed `0.47`. Snapshot favorite quotes after an upward mid jump still settled positive on Dev and Holdout, so the chase itself was left unchanged. Cycle `5` then canceled the NYC `19 @ 0.78` take-profit because raw hold slipped under the `+5c` gate even though shrunk fair stayed `~0.73`. Cycle `6` preempted the PHIL opening bid for LAX salvage and aborted on a confirmed `400 post only cross`, leaving LAX and NYC unquoted.

Confirmed post-only crosses on passive exits now continue the cycle. Real-world take-profit eligibility uses `max(raw, shrunk)`, matching the existing salvage hold. A still-valid resting close is kept if neither take-profit nor salvage recomputes. Deployed from `/tmp/kalshi-exit-hygiene` with the `$11` / `15%` / `20%` pins. Detached `PID 82340` (`PPID 1`); collector `31459` untouched. Cycle `1` restored NYC take-profit `19 @ 0.80` (`model_hold=$0.40`) and placed LAX salvage `15 @ 0.66`. Full suite: `1037` passed.

## 2026-12-19 21:22Z · Empty METAR/DSM/CLI refreshes retry once and warn

Cycle `17` of `PID 82340` skipped the METAR success log and recorded `0` DSM bulletins, then cycles `15`–`17` repeatedly stored no new DSM. Empty AviationWeather/IEM pulls previously returned silently and kept cached rows, which is unsafe around NYC overnight settlement. The live refresh now retries an empty METAR, DSM, or CLI fetch once, warns on the miss, and falls back to cache only if the retry is also empty.

Deployed from `/tmp/kalshi-exit-hygiene` with the `$11` / `15%` / `20%` pins. On-disk `.env.live` `$24` / `24%` caps stayed unloaded. Detached `PID 87329` (`PPID 1`); collector `31459` untouched. Cycle `1` restored NYC take-profit `19 @ 0.80` and placed SEA/PHIL/ORL D0 favorite bids under the `$11` clip. Cycle `3` live-verified the DSM retry (`0` then `135` bulletins) and stored NYC `16:00` DSM min `35`. Full suite: `1038` passed.

## 2026-12-19 21:40Z · On-disk alpha now uses the tape candidate

Live-Informed Alpha defaults are `24%` favorites, DSM-locked temperature asks only, and one maker rung. Local `.env.live` keeps `$24` / `24%` caps and sets `KALSHI_LADDER_LEVELS=1`. The running `live-trade` process was not restarted, so `PID 87329` still quotes the previous `$11` book.
