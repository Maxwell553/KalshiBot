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

## 2026-12-19 21:43Z · Tape candidate loaded onto live-trade

At user request, `PID 87329` was stopped with SIGTERM. Graceful shutdown canceled `6/6` resting quotes and left filled positions unchanged. The replacement process was started from the main repo at `81ad3ef`, not the old `/tmp/kalshi-exit-hygiene` worktree, so the `24%` / DSM-ask / one-rung defaults loaded. Inherited `$11` / `15%` / `20%` process pins were dropped so `.env.live` `$24` / `24%` caps applied. Hard `$25` single-market and `$95` open-exposure caps stayed in place.

A first relaunch died with the parent shell. The live banner also failed to format because `24%` was parsed as a logging conversion; that string is now `24%%`. Detached `PID 92051` (`PPID 1`); collector `31459` untouched. Cycle `1` restored NYC take-profit `19 @ 0.78` and placed PHX D1 favorite `42 @ 0.56` (`$23.52` collateral) plus LV `5 @ 0.59`. Open positions matched the pre-restart book. Full suite: `1038` passed.

## 2026-12-19 21:52Z · Hourly METAR D0 blackout and skipped 5-min refresh

Live monitoring found two observation leaks. `KNYC` / `KMCO` / `KMSP` publish hourly METARs only, so the `45m` D0 freshness cap blocked those cities for ~15 minutes before each `:51`/`:53` report (`KNYC` age `55.5m` at `21:46Z`). Separately, the 5-min ASOS refresh used a `180s` throttle while live cycles start about every `180s`, so cycle `2` of `PID 92051` skipped the pull and left `KSFO` on the `21:05Z` row even though NWS already had `21:20Z`.

Hourly-cadence stations now get a `75m` D0 cap; 5-min stations keep `45m`. The 5-min refresh floor is `90s`. After a graceful restart, detached `PID 94075` refreshed 5-min obs on both cycle `1` and cycle `2`, stored `KSFO 21:20Z`, and stopped stale-skipping NYC/ORL/MIN. Positions were unchanged. Collector `31459` untouched. Equity at `21:51:49Z` was `$99.92`. Full suite: `1040` passed.

## 2026-12-19 22:03Z · Top-of-hour 5-min NWS timeouts

Cycle `3` of `PID 94075` stored the `:51`/`:52` METARs and refreshed HRRR/NBM. Cycle `4` then stored the delayed `:53` METARs for `KDEN` / `KMSP` and other 5-min stations whose NWS feed was still on `21:05Z`/`21:20Z`. Cycle `5` stored the `:56` METARs for `KLAS` / `KSFO` / `KSDF`, so D0 stale-skips cleared. The same cycle's 5-min pull timed out on `14/40` stations (`65%` coverage) and correctly left the throttle unstamped for a retry. That top-of-hour `ReadTimeout` pattern has repeated through the live log (`13`–`19` stations at `01:02Z`, `13:02Z`, `14:02Z`, `19:01Z`).

The live 5-min fetch timeout is now `10s` instead of `4s`. `PID 94075` still has the `4s` call loaded until a later graceful restart. Collector `31459` untouched. Equity at `22:01:17Z` was `$100.38`. Full suite: `1043` passed.

## 2026-12-19 22:11Z · Cap-clipped SFO take-profit left inventory unquoted

Cycle `6` of `PID 94075` could rest only `5` of `10` SFO `T60` YES at `$0.88` because the `$95` open-exposure cap was binding. `3.45` filled at `22:04:26Z`, leaving `6.55` YES and a `1.55` remainder ask. Cycle `8` kept that undersized close (`Already hold a resting order`) even after SAN cancel freed headroom to `$71.14`. Cycle `7` had canceled the SAN `0.55` bid after it drifted `3c` behind the `$0.58` touch, then returned with `markets_evaluated=0` so the fill/cancel could reconcile.

A resting close that covers at least `1` fewer contract than the live position is now treated as stale and replaced. `PID 94075` still has the previous exit logic loaded until a later graceful restart. Cycle `9` kept the `1.55` SFO remainder and left `5` YES unquoted. Collector `31459` untouched. Equity at `22:12:46Z` was `$101.07`. Full suite: `1044` passed.

## 2026-12-19 22:25Z · NWS `limit=` CDN cache hid current 5-min obs

Cycle `10` filled the remaining SFO `1.55 @ 0.88` and cycle `11` restored the leftover `5 @ 0.89`. Cycle `12` then filled DEN D1 `8 @ 0.74` and auto-exited the AUS `T67` short `3 @ 0.03`, ending with `markets_evaluated=0` until cash and fees could reconcile. Cycle `13` resumed evaluation and rested MIA D0 low `4 @ 0.57`.

The live 5-min pull uses `GET /stations/{id}/observations?limit=6`. That URL is CDN-cached: at `22:20Z` KHOU `limit=6` still ended at `21:20Z` while the same endpoint with a rolling `start=` window already had `22:05Z`. Collector `limit=24` was similarly stuck (`KNYC` `20:51Z` vs `21:51Z`). Cycle `12` stored only KSTL `22:00Z`/`22:05Z`; cycle `13` stored `45` rows after some cache entries expired, including KHOU/KSFO `22:05Z`.

Observation requests now send a rolling `start` window so the cache key tracks current time. Confirmed stale/toxic opening cancels also release reserved principal and continue the cycle instead of returning with `markets_evaluated=0`. `PID 94075` still has the previous fetch and cancel-abort logic loaded until a later graceful restart. Collector `31459` untouched. Equity at `22:24:46Z` was `$100.23`. Full suite: `1045` passed.

## 2026-12-19 22:58Z · Dead-zone SFO close cancel left 5 YES unquoted

Cycle `18` refreshed HRRR/NBM at `22:39:47Z`. Cycle `19` canceled the ORL D0 `0.76` bid after it drifted `11c` behind the `$0.87` touch, then returned with `markets_evaluated=0`. Cycle `20` recovered, canceled the SFO `T60` take-profit `5 @ 0.89` as stale, and did not replace it. Hold was `0.744` versus cost `0.75`, inside the TP/salvage dead zone, so cycles `21`–`24` left the remaining `5` YES unquoted. Cycle `23` stored the `22:51Z`/`22:53Z` METARs, including `KMSP 39.92F`.

Dead-zone inventory with no keepable close now joins the live touch when that quote still beats cost. `PID 94075` still has the previous exit logic loaded until a later graceful restart. Collector `31459` untouched. Equity at `22:57:51Z` was `$98.46`. Full suite: `1046` passed.

## 2026-12-19 23:07Z · Cycle 26 restored SFO take-profit; 5-min cache still stale

Cycle `25` of `PID 94075` hit the top-of-hour 5-min `ReadTimeout` pattern again (`24/40`, `60%` coverage) and retried on cycle `26`, which stored `34` rows and restored SFO `T60` take-profit `5 @ 0.93`. The same cycle canceled the SEA D0 `0.69` bid after it drifted `3c` behind the `$0.72` touch, then returned with `markets_evaluated=0`. Cycle `27` recovered, evaluated `675` markets, and placed residual favorite bids DEN D1 `2 @ 0.77` plus NY D1 `6 @ 0.70`. Equity at `23:06:49Z` was `$100.13`. Open exposure fell from `$94.23` to `$89.06` after the SEA cancel.

Held-inventory scan: SFO `5` YES is quoted again. DEN D1 `22`, DC D1 `2`, CHI `14`, and OKC `5` are correctly unquoted because the live ask is at or below cost, or the book is pinned. MKE rain short `11` has raw hold `0.847` versus cost `0.796`, so the model still wants a `9c` cover that sits `23c` behind the `$0.32` bid; joining that bid would lock a loss versus cost. LAX D1 leftover `3` YES at cost `0.59` can join a `0.61/0.62` book, but the take-profit dust floor (`qty>=4` or notional `>=$3`) blocks the clip. Dead-zone closes that still beat cost now quote remainders of `1`. An opening maker on the same ticker also no longer blocks a needed close. `PID 94075` still has the previous exit, `4s` timeout, cached `limit=6` fetch, and cancel-abort logic loaded until a later graceful restart.

At `23:07Z`, NWS `limit=6` still ended at `22:50Z` for `KSFO`/`KLAX`/`KHOU`, while the rolling `start=` window already had `22:55Z`. Collector `31459` untouched. Full suite: `1046` passed.

## 2026-12-19 23:19Z · SFO remainder fill, DEN add, SEA anti-buy skip

Cycle `29` of `PID 94075` reconciled the SFO `T60` take-profit fill `2 @ 0.93` at `23:10:34Z`, leaving a resting `3 @ 0.93` close. The same cycle stale-canceled the DTW rain opening ask `8 @ 0.29` at `62.8m` and still evaluated `675` markets, then rested residual LV D1 low `3 @ 0.59` and PHIL D1 `T26` `7 @ 0.78`. Cycle `30` filled DEN D1 `T63` `2 @ 0.77`, bringing that long to `24` YES. Cycle `31` marked equity to `$101.15` at `23:18:47Z`. Open exposure stayed `$94.71`.

Held-inventory scan after the DEN fill: SFO `3` YES remains covered by `3 @ 0.93`. LAX D1 `3` YES at cost `0.59` is still unquoted on the running process; the live book is `0.59/0.60`, inside the dead zone. Disk now quotes leftover take-profit remainders of `1` so a later SFO `3`-lot replacement cannot be dropped by the old `qty>=4` / `$3` floor. DEN D1, DC D1, CHI, and OKC stay correctly unquoted. MKE rain short `11` still wants a cover behind the live bid.

SEA D0 low `B38.5` skipped cycles `29`–`30` with the generic no-setup reason after the mid fell `2c` (`0.70/0.76` to `0.68/0.73`). Favorite anti-buy blocks a mid drop larger than `1.01c`. Cycle `31` recovered the book to `0.68/0.76` and then skipped for residual budget (`rem_total=$0.29`). Empty-candidate skips now name `anti_buy` / `anti_sell` when those guards fire. `PID 94075` still has the previous exit, `4s` timeout, cached `limit=6` fetch, cancel-abort, and generic skip text loaded until a later graceful restart.

Collector cycle `46` inserted `865` snapshots, matching the overnight European-series drop from `12` to `6` markets already seen on `2026-12-18`. US weather series stayed at `12`. At `23:19Z`, NWS itself still ended at `22:55Z` for the 5-min stations; sqlite matched. Hourly NWS `/latest` for `KNYC`/`KMCO`/`KMSP` remained on `21:51Z`/`21:53Z`, while sqlite still held the METAR-backed `22:51Z`/`22:53Z` rows. Collector `31459` untouched. Full suite: `1046` passed.

Cycle `32` stale-canceled the HOU D1 `2 @ 0.78` bid at `62.6m`, continued with `markets_evaluated=675`, and rested BOS D0 low `T32` `3 @ 0.59`. A DC D1 add `3 @ 0.57` was rejected as a post-only cross after the book moved; the cycle continued. At `23:23Z`, NWS `limit=6` still ended at `22:55Z` for `KLAX`/`KHOU`, while the rolling `start=` window already had `23:05Z`. `PID 94075` still uses the cached `limit=6` fetch, so sqlite stayed on `22:55Z` for those stations.

Cycle `33` stored `18` newer 5-min rows after some CDN entries expired. Cycle `34` stored `KHOU 23:05Z` and `KSFO 23:00Z`, stale-canceled the MIA D0 `4 @ 0.57` bid, and rested the DC D1 add `4 @ 0.57`. Collector cycle `47` then stored `10` intraday rows, including `KLAX 23:05Z`. Cycle `35` filled the remaining SFO `T60` `3 @ 0.93` (`0.26` then `2.74`), flattening that market, and rested a residual MKE rain add `3 @ 0.33` against the existing short `11`. The same cycle's 5-min pull timed out on `KCLL`/`KPVD`/`KTPA` with the still-loaded `4s` timeout (`37/40`). Cycle `36` recovered `40/40`. Equity at `23:34:03Z` was `$100.35`. LAX D1 `3` YES remains unquoted on the running process with book `0.59/0.61`. At `23:34Z`, `KDEN`/`KPHX`/`KPVD` were still on NWS `22:55Z` from source lag, age `39m`, inside the `45m` D0 cap.

Cycle `37` stale-skipped `KATL` at `45.3m` while NWS already had `23:20Z`. Cycle `38` stored that `KATL` row, then stale-skipped `21` D0 markets across `KMIA`/`KEWR`/`KPHL`/`KTTN`/`KBOS`/`KDCA`/`KDEN`/`KSAN`. At `23:40:40Z`, NWS `limit=6` still ended at `22:55Z` for `KDCA`/`KSAN`/`KPHX`, while the rolling `start=` window already had `23:25Z`. `KBOS`/`KDEN` caches had just expired to `23:20Z`/`23:25Z`. Equity at `23:39:46Z` was `$99.30`. `PID 94075` still uses the cached `limit=6` fetch until a later graceful restart.

Cycles `39`–`41` stored the delayed `23:25Z` rows as CDN entries expired: `41`, then `39`, then `45` upserts. Cycle `40` still stale-skipped `KEWR`/`KMIA`. Cycle `41` cleared those D0 skips, stale-canceled the DEN D1 low `8 @ 0.66` bid, then toxic-canceled the MKE rain add `3 @ 0.33` after it drifted `6c` behind the `$0.27` touch and returned with `markets_evaluated=0`. Equity at `23:48:46Z` recovered to `$100.82`. `KPHX` remained on sqlite `22:55Z`; PHX D0 books were already one-sided.

Cycle `42` recovered with `markets_evaluated=675`, reconciled the NY D1 `B43.5` fill `6 @ 0.70`, and rested SEA D0 low `8 @ 0.69` plus a repriced MKE rain add `3 @ 0.25`. Cycle `43` stored `KNYC 23:51Z`, stale-canceled the DC D0 `T32` `5 @ 0.62` bid, and rested a residual NY D1 add `4 @ 0.70`. `KMSP`/`KMCO` were still on `22:53Z` at age `~63m`, inside the `75m` hourly cap. Equity at `23:55:04Z` was `$101.63`. High-water remains `$102.10`. LAX D1 `3` YES is still unquoted on the running process.

Cycle `44` stored `KMSP`/`KMCO 23:53Z` and reconciled MKE rain add fill `1 @ 0.25`. Cycle `45` hit the top-of-hour 5-min `ReadTimeout` pattern (`26/40`, `65%`) and toxic-canceled the SEA D0 `0.69` bid, returning with `markets_evaluated=0`. Cycle `46` recovered `40/40`, rested CHI D0 high `B40.5` `6 @ 0.72`, and marked equity to `$102.14`. Cycle `47` reconciled CHI `6 @ 0.72`, NY D1 add `4 @ 0.70`, and the NYC D0 low take-profit `19 @ 0.78`, flattening that market. Cash rose to `$45.53`. Equity at `00:06:46Z` was `$102.81`. Cycle `47` then rested EWR D1 high `B44.5` `27 @ 0.59`.

Cycle `48` blocked opening orders after a fresh exchange-status probe failed; public `/exchange/status` was active again by `00:13Z`, and cycle `49` resumed. Cycle `49` reconciled the last MKE rain add `1 @ 0.25` (short now `14`) and toxic-canceled the BOS D0 `0.59` bid after fair fell to `0.585`, then returned with `markets_evaluated=0`. Cycle `50` recovered, stale-canceled LV/PHIL D1 bids, and rested SEA D0 `8 @ 0.75` plus DEN D1 low `5 @ 0.66`. Equity at `00:15:47Z` was `$102.47`. LAX D1 book is `0.58/0.59` versus cost `0.59`, so a dead-zone close still cannot join above cost. `PID 94075` still has the previous exit, `4s` timeout, cached `limit=6` fetch, and cancel-abort logic loaded until a later graceful restart. Collector `31459` untouched.

## 2026-12-20 00:36Z · CHI salvage flatten, SEA dust, favorite markout drop

Cycle `51` of `PID 94075` filled SEA D0 low `B38.5` `0.91 @ 0.75`, leaving a resting `7.09` bid and an unquoted `0.91` YES remainder. Integer safety cannot quote a sub-1 close. Cycle `52` marked equity to the session high-water `$103.4364`, preempted EWR D1 `27 @ 0.59` to free headroom, and rested CHI D0 `B40.5` salvage `6 @ 0.72` plus TTN D1 low `T22` `25 @ 0.56`. Cycle `53` reconciled the CHI salvage fills `6 @ 0.72`, flattening that market at cost, then toxic-canceled the remaining SEA bid after it drifted `3c` behind the `$0.78` touch and returned with `markets_evaluated=0`. Cash rose to `$48.41`. Equity at `00:24:47Z` was `$102.90`.

Cycle `54` recovered with `markets_evaluated=675` and re-rested EWR D1 `19 @ 0.61`. Cycle `55` stale-canceled the DC D1 `4 @ 0.57` bid at `62.7m`, continued, and re-quoted DC `4 @ 0.58`. The same cycle evaluated `675` markets but stored only `673` decisions: `KXLOWTHOU-26DEC20-T49` and `KXLOWTSEA-26DEC19-B38.5` vanished with no SKIP row. Cycle `56` stored `674` decisions and dropped `KXHIGHTOKC-26DEC20-B63.5` the same way. Collector cycle `51` stored `36` intraday obs and `3` CLI reports. Equity at `00:33:49Z` was `$102.78`. Open exposure was `$94.78`, so residual clips stayed cap-bound.

Held inventory after the CHI flatten: SEA `0.91`, DEN D1 `24`, NY D1 `10`, LAX D1 `3`, DC D1 `2`, CHI low `14`, OKC low `5`, HOU `T44` short `1`, MIN/DTW/MKE rain shorts `10`/`12`/`14`, plus dust lots. DEN/NY/LAX asks remain at or below cost. Rain shorts still cannot cover without locking a loss versus cost. Pinned CHI/OKC/HOU books cannot salvage.

The missing decisions lined up with `TEMP_FAVORITE_BUY` sitting `DEFENSIVE` (`-4.165c` size-weighted, driven by the settled CHI `T23` `16 @ 0.74` loss). Extra markout margin of `2c` then dropped favorite bids whose candidate EV was still above the `1.2c` alpha hurdle, and the drop wrote no decision row. Cycle `57` again stored `674` decisions and dropped HOU D1 low `T49`. Disk now records those dropped proposals as SKIP rows. Live-informed alpha setups that already cleared the candidate hurdle keep quoting at the markout size multiplier instead of being discarded by the extra `2c` margin. `PID 94075` still has the previous exit, `4s` timeout, cached `limit=6` fetch, cancel-abort, silent markout drop, and extra-margin favorite block loaded until a later graceful restart. Collector `31459` untouched. Full suite: `1048` passed.

## 2026-12-20 00:45Z · MIN rain take-profit sat 8c behind the live bid

Cycles `58`–`59` of `PID 94075` evaluated `675` markets, proposed nothing new, and stayed cap-bound at `$94.78` open exposure. Equity at `00:43:09Z` was `$102.76`. Resting quotes remained DC D1 `4 @ 0.58`, EWR D1 `19 @ 0.61`, DEN D1 low `5 @ 0.66`, TTN D1 `25 @ 0.56`, and MIN rain take-profit `10 @ 0.28`. Cycle `59` again stored `674` decisions and dropped HOU D1 low `T49`. Hourly METARs for `KNYC`/`KMSP`/`KMCO` were still on `23:51Z`/`23:53Z` at age `~53m`, inside the `75m` cap. Collector cycle `52` was snapshot-only.

The MIN rain short `10` at cost `0.536` has rested a cover bid `10 @ 0.28` since `22:07Z` while the live book walked to `0.36/0.38`. Covering at `0.36` still beats cost, but the `15c` keep band left the `8c`-behind quote in place. Disk now joins the live touch when a take-profit quote is at least `3c` behind the book and that touch still beats cost. Cycle `60` marked equity to `$102.66` and again dropped HOU D1 low `T49`. `PID 94075` still has the previous exit, markout, timeout, cache, and cancel-abort logic loaded until a later graceful restart. Full suite: `1049` passed.

## 2026-12-20 00:58Z · Cached 5-min obs lagged 15m; :51/:53 METARs landed

At `00:47Z`, NWS `limit=6` still ended at `00:20Z` for `KSEA`/`KLAX`/`KHOU`, while the rolling `start=` window already had `00:35Z`. Sqlite matched the cached `limit=6` feed. Cycle `61` stored `22` newer 5-min rows after some CDN entries expired, including `KSEA 00:46Z`, but `KLAX`/`KHOU`/`KDEN`/`KEWR` stayed on `00:20Z`. Cycle `61` stored only `671` decisions and dropped HOU D1 low `T49`, SEA D1 `B39.5`, OKC D1 `B63.5`, and SFO D0 `B60.5`.

Cycle `62` fetched `237` METARs and still had `KNYC`/`KMSP`/`KMCO` on `23:51Z`/`23:53Z`. SFO D0 `B60.5` then flipped to `0.92/0.97` with fair `0.962` and a `0.93` favorite bid, which the `$95` cap skipped at `$0.22` residual headroom. Cycle `63` stored `KNYC 00:51Z` and `KOKC 00:52Z`. Cycle `64` stored `KMSP 00:53Z` and `22` METAR upserts, refreshed MOS, and marked equity to `$103.14`. `KMCO` remained on `23:53Z` at age `66m`, inside the `75m` hourly cap. Open exposure stayed `$94.78`. `PID 94075` still uses the cached `limit=6` fetch until a later graceful restart. Collector `31459` untouched.

## 2026-12-20 01:07Z · Top-of-hour 5-min timeouts and DEN cancel abort

Cycle `65` hit the still-loaded `4s` 5-min timeout: `8/40` stations failed, including `KSFO`/`KMKE`/`KPIT`/`KDJT` ReadTimeouts and `KCLE` HTTP 502. The same cycle canceled DEN D1 low `5 @ 0.66` after it drifted `6c` behind the `$0.72` touch, then aborted with `markets_evaluated=0`. Disk already uses a `10s` timeout and continues after a confirmed opening cancel.

Cycle `66` recovered to `40/40` 5-min coverage, posted LAX D1 salvage `3 @ 0.56` against cost `$0.59` with model hold `$0.28`, and placed BOS D0 low `T32` `3 @ 0.66` from a `24x` alpha clip. DEN D1 low then wanted `0.72` with EV `$0.031`, but BOS consumed the residual `$0.22` headroom. Equity marked a new high-water `$103.833` at `01:04:04Z`. Cycle `67` stored all `675` decisions, left BOS `3 @ 0.66` resting `2c` behind the `$0.68` touch, and marked equity to `$103.77`. `KMCO` finally stored `00:53Z` at age `15m`. Open exposure returned to `$94.78`. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, and exit logic loaded until a later graceful restart. Collector `31459` untouched.

## 2026-12-20 01:14Z · Quotes held; NWS 5-min source lagged behind METAR

Cycles `68`–`69` of `PID 94075` evaluated `675` markets and proposed nothing new. Resting quotes stayed DC D1 `4 @ 0.58`, EWR D1 `19 @ 0.61`, TTN D1 `25 @ 0.56`, BOS D0 `3 @ 0.66`, LAX salvage `3 @ 0.56`, and MIN rain take-profit `10 @ 0.28`. BOS remained `2c` behind the `$0.68` touch, inside the FIFO keep band. MIN rain bid walked to `0.34`, leaving the `0.28` cover `6c` behind. Cycle `69` stored `674` decisions and dropped OKC D1 `B63.5`. Equity at `01:12:48Z` was `$103.43`. High-water remained `$103.833`.

At `01:10Z`, NWS 5-min `limit=6` and the rolling `start=` window both ended at `00:35Z` for `KSEA`/`KLAX`/`KHOU`/`KORD`. Sqlite still had `00:53Z` from the METAR backup, age `~22m` at `01:14Z`, inside the `45m` cap. Collector cycle `54` was snapshot-only. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, and exit logic loaded until a later graceful restart. Collector `31459` untouched.

## 2026-12-20 01:22Z · BOS cancel abort; NY salvage preempted TTN

Cycle `70` canceled BOS D0 low `T32` `3 @ 0.66` after it drifted `4c` behind the `$0.70` touch, then aborted with `markets_evaluated=0`. Cycle `71` recovered, preempted TTN D1 low `25 @ 0.56` to free headroom, and posted NY D1 salvage `10 @ 0.64` against cost `$0.70` with model hold `$0.44`. It also placed DC D0 low `T32` `8 @ 0.70` and LV D1 `B43.5` `11 @ 0.59`. BOS then wanted `0.71` with EV `$0.021`, but residual headroom was only `$0.51`. Cycle `72` stored `674` decisions and dropped OKC D1 `B63.5`. Equity marked down to `$101.77` at `01:21:49Z`. High-water remained `$103.833`.

NWS 5-min `limit=6`, `start=`, and `/observations/latest` still ended at `00:35Z` for `KSEA`/`KBOS`/`KLAX` at `01:20Z`. Sqlite for those stations remained on the `00:53Z`/`00:54Z` METAR backup, age `~30m` at `01:22Z`, inside the `45m` cap. A few other stations had already stored `01:05Z`. DC D0 `8 @ 0.70` was `6c` behind the `$0.76` touch on cycle `72`. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, and exit logic loaded until a later graceful restart. Collector `31459` untouched.

## 2026-12-20 01:43Z · NY fill-race abort; D0 obs aged past 45m

Cycle `73` canceled DC D0 low `T32` `8 @ 0.70` after it drifted `6c` behind the `$0.76` touch, then aborted with `markets_evaluated=0`. Cycle `74` recovered and placed CHI D0 `B40.5` `6 @ 0.77`. Cycle `75` hit another still-loaded `4s` 5-min timeout on `KMCO`/`KMKE`/`KPIT`, canceled stale EWR D1 `19 @ 0.61`, and re-quoted EWR `18 @ 0.62` plus BOS D0 `2 @ 0.71`. NY D1 salvage `10 @ 0.64` filled at `01:30:59Z`. CHI D0 `6 @ 0.77` filled at `01:32:26Z`. Cycle `76` canceled stale DC D1 `4 @ 0.58` and re-bid NY D1 `20 @ 0.64`.

Cycle `77` tried to preempt that NY bid for salvage, but the cancel raced a fill of `11.75 @ 0.64` and aborted with `markets_evaluated=0` and `fills_reconciled=0`. Cycle `78` reconciled the fill, replaced LAX salvage with `3 @ 0.52`, then canceled BOS D0 `2 @ 0.71` after it drifted `4c` behind `$0.75` and aborted again. Cycle `79` recovered, stored `674` decisions, and re-bid NY D1 `11 @ 0.64`. Equity at `01:42:48Z` was `$101.75`. Cash fell to `$42.67` after the NY re-entry. High-water remained `$103.833`.

By `01:43Z`, `KBOS`/`KDCA`/`KEWR`/`KHOU`/`KMIA`/`KPHL` and other 5-min stations aged past the `45m` D0 cap, and cycle `79` wrote stale-observation skips. CLI refresh also returned `0` twice and kept cached bulletins. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, and exit logic loaded until a later graceful restart. Collector `31459` untouched.

## 2026-12-20 02:02Z · CHI salvage fill; D0 METARs recovered; favorite bids still vanish

Cycle `80` of `PID 94075` reconciled the LAX D1 salvage fill `3 @ 0.52` at `01:44:02Z`, flattening that market, and rested MKE rain add `4 @ 0.28` against the existing short `14`. Cash rose to `$44.23`. Equity at `01:45:49Z` was `$102.13`. Cycle `81` reconciled a further NY D1 fill `2.75 @ 0.64`, leaving `14.50` YES and a resting `8.25 @ 0.64` bid. Cycle `82` marked equity to `$102.13`. Through `01:53Z`, NWS `limit=6`, the rolling `start=` window, and `/observations/latest` all still ended at `00:51Z`–`00:54Z` for the lagged East/South stations, so the D0 blackout was source lag rather than the CDN cache. Aviation METARs for `01:51Z` had not landed at the `01:51:46Z` pull.

Cycle `83` stored `21` `:51`/`:52`/`:53` METAR rows, preempted EWR D1 `18 @ 0.62` to free headroom, posted DEN D1 `T63` salvage `24 @ 0.73` against cost `$0.76` with model hold `$0.62`, and IOC-sold CHI D0 `B40.5` `6 @ 0.96` versus cost `$0.77`. The filled auto-exit then ended the cycle with `markets_evaluated=0`. Cycle `84` recovered, marked cash to `$48.22`, re-priced DEN salvage to `24 @ 0.72`, and placed PHIL D1 `B47.5` `16 @ 0.58` after residual headroom returned. Equity at `01:58:07Z` was `$103.40`. Open exposure fell to `$85.21` after the CHI flatten, then rose to `$94.73` with the PHIL bid. Collector cycle `57` stored `29` intraday obs and `2` CLI reports.

Cycle `85` hit the still-loaded `4s` top-of-hour 5-min timeout (`31/40`, including `KCLE`/`KDJT`/`KMCO`/`KMKE`/`KPIT`) and still evaluated `675` markets from the METAR backup. Equity at `02:01:12Z` was `$103.60`. High-water remains `$103.833`. Settlements remain `9`. Cycle `85` stored `673` decisions and dropped OKC D1 `B63.5` plus BOS D0 low `T32`. Disk now continues after an unconfirmed salvage-preemption cancel without treating the raced fill as a confirmed principal release. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, IOC-abort, and exit logic loaded until a later graceful restart. Collector `31459` untouched. Full suite: `1050` passed.

## 2026-12-20 02:08Z · DEN salvage canceled after hold recovered; PHX D1 bid

Cycle `86` of `PID 94075` recovered 5-min coverage to `40/40`, stored `14` newer rows, and canceled DEN D1 `T63` salvage `24 @ 0.72` as an invalid passive exit after model hold recovered to `$0.739` versus cost `$0.76`. The live ask was `$0.72`, so a replacement close would still lock a loss versus cost. The same cycle placed PHX D1 low `B47.5` `11 @ 0.60` with EV `$0.092`. Cycle `87` evaluated `675` markets, left DEN unquoted at fair `$0.734` and book `0.71/0.74`, and stored `674` decisions while OKC D1 `B63.5` vanished again. Equity at `02:06:48Z` was `$103.60`. Open exposure stayed `$94.61`. Settlements remain `9`.

Disk now reconciles cash, fills, and reserved exposure after a confirmed auto-exit, then continues the cycle instead of ending with `markets_evaluated=0`. Unconfirmed passive-exit and opening cancels also continue without releasing principal. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, IOC-abort, and exit logic loaded until a later graceful restart. Collector `31459` untouched. Full suite: `1053` passed.

## 2026-12-20 02:15Z · MIN take-profit expired at 4h, then re-quoted 8c behind

Cycle `87` of `PID 94075` reconciled at `02:06:48Z` while MIN rain take-profit `10 @ 0.28` was still resting. The exchange canceled that close at `02:07:11Z` with fill count `0`, exactly four hours after `22:07:11Z`. Cycle `87` still skipped MIN as already resting. Cycle `88` reconciled the expiry, marked cash unchanged at `$48.22`, and re-quoted MIN `10 @ 0.25` against cost `$0.54` with model hold `$0.69`. The live book was `0.33/0.34`, so the new cover sat `8c` behind a touch that still beat cost. Cycle `88` stored `674` decisions and dropped OKC D1 `B63.5` again.

Cycle `89` evaluated `675` markets, proposed nothing new, and marked a new high-water `$103.895` at `02:13:12Z`. MIN book walked to `0.29/0.31`, leaving the `0.25` cover `4c` behind. PHIL D1 `16 @ 0.58` and PHX D1 `11 @ 0.60` sat `2c` behind `0.60`/`0.62`. LV D1 `11 @ 0.59` remained `1c` behind `$0.60` and will hit the `60m` opening stale cutoff near `02:19Z`. DEN D1 `T63` stayed unquoted at fair `$0.737` and book `0.71/0.72` versus cost `$0.76`. Settlements remain `9`. Sqlite obs ages stayed inside `40m` from the `01:51Z`–`01:56Z` METAR backup. NWS 5-min `limit=6` and the rolling `start=` window both still ended at `01:40Z`–`01:45Z`, so the lag was source delay rather than the CDN cache. Collector cycle `58` was snapshot-only.

Disk now refreshes a resting close when its exchange expiry is within `10m`, or when age reaches `230m` if expiry is missing, so a live 4h dead-man cannot silently unquote inventory. Join-touch still covers the MIN `0.25` vs `$0.33` case. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, IOC-abort, join-touch, and 4h close-refresh logic loaded until a later graceful restart. Collector `31459` untouched. Full suite: `1054` passed.

## 2026-12-20 02:26Z · DEN salvage blocked by the $25 cap after PHIL preemption

Cycles `90`–`91` of `PID 94075` evaluated `675` markets and proposed nothing new. Equity marked a new high-water `$104.065` at `02:18:51Z`. Cycle `90` stored `674` decisions and dropped OKC D1 `B63.5`. DSM refresh returned `0` once and kept the cached bulletins.

Cycle `92` stale-canceled LV D1 `11 @ 0.59` at `62.6m` and continued with `markets_evaluated=675`. DEN D1 `T63` then wanted salvage after the book fell to `0.64/0.68` and fair to `$0.698` versus cost `$0.76`. The cycle preempted PHIL D1 `16 @ 0.58` to free total headroom, then safety blocked the 24-lot salvage because projected single-market exposure `$26.16` exceeded the `$25` cap. DEN already reserved `$18.24`, so canceling PHIL could not make that close fit. The same cycle re-bid LV `24 @ 0.61` from a `39x` alpha clip. Equity marked down to `$100.805` at `02:21:50Z`. Disk now clips a passive close to remaining single-market room before any salvage preemption, and it skips that preemption when even one contract would still breach `$25`.

Cycle `93` reconciled MKE rain add fill `4 @ 0.28` at `02:22:06Z`, leaving the short at `18`. Cash fell to `$45.34`. MIN take-profit `10 @ 0.25` was canceled as stale and replaced with `10 @ 0.18` while the book was `0.26/0.28`, so the cover sat `8c` behind a touch that still beat cost `$0.54`. The cycle also rested NYC D0 low `B33.5` `3 @ 0.64` from a residual clip. DEN stayed unquoted at fair `$0.715`. Equity at `02:24:48Z` was `$101.59`. Settlements remain `9`. Sqlite obs ages were `30`–`35m` from the `01:51Z`–`01:56Z` METAR backup. At `02:26Z`, NWS `limit=6` still ended at `01:40Z` for `KDEN`, while the rolling `start=` window already had `01:53Z`. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, IOC-abort, join-touch, 4h close-refresh, and uncapped salvage-preemption logic loaded until a later graceful restart. Collector `31459` untouched. Full suite: `1055` passed.

## 2026-12-20 02:57Z · NY and NYC fills; D0 obs aged out, then :51 METARs recovered

Cycles `94`–`95` of `PID 94075` evaluated `675` markets and proposed nothing new. Cycle `95` hit the still-loaded `4s` 5-min timeout on `KATL` only (`39/40`). Equity recovered to `$103.25` at `02:31:01Z`. Cycle `96` reconciled NY D1 `B43.5` fill `8.25 @ 0.64` and NYC D0 low `B33.5` fill `3 @ 0.64`. Cash fell to `$38.14`. NY inventory is now `22.75` YES at cost `$0.64`. Cycle `97` left that NY lot unquoted in the take-profit/salvage dead zone and skipped a further add for residual headroom `$0.60`.

From cycle `97` onward, 5-min D0 stations aged past the `45m` cap. Cycle `98` wrote `21` stale-observation skips and stored `673` decisions, dropping OKC D1 `B63.5` and the held NYC D0 `B33.5` market. Cycle `102` still had `19` stale D0 skips because the `02:51Z` METAR pull landed before those reports. Cycle `103` stored `21` METAR rows and `39` newer 5-min rows, cutting stale D0 skips to `3` NOLA markets on `KMSY`. Eight stations, including `KHOU`/`KLAX`/`KDTW`, were still on `01:53Z`–`01:56Z` at age `62`–`65m`. MIN take-profit remained `10 @ 0.18` while the book walked to `0.20/0.22`. DEN D1 `T63` stayed unquoted at fair `$0.736` and book `0.68/0.73` versus cost `$0.76`. Live equity at `02:57Z` was `$102.67`. High-water remains `$104.065`. Settlements remain `9`. Resting quotes are PHX D1 `11 @ 0.60`, LV D1 `24 @ 0.61`, and MIN cover `10 @ 0.18`. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, IOC-abort, join-touch, 4h close-refresh, and uncapped salvage-preemption logic loaded until a later graceful restart. Collector `31459` untouched.

## 2026-12-20 11:13Z · Overnight recovery to `$117.68`; rain covers still unquoted

`PID 94075` kept trading through the morning without a restart. Snapshot equity was `$103.38` at `03:00:57Z`, troughed at `$102.28` at `04:12:48Z`, then recovered through `$105.15` at `05:01Z`, `$107.49` at `07:00:57Z`, `$111.59` at `09:00:57Z`, and a high-water `$117.89` at `11:03:48Z`. Live GET at `11:13Z` marked cash `$58.36` plus portfolio `$59.31` = `$117.68`. Settlements remain `9`. Dec 19 leftovers are closed at `0.00/1.00` with empty Kalshi `result` fields, so those lots stay held until the venue posts settlement.

The overnight path was mostly realized exits plus later D1 marks. DEN D1 `T63` salvaged `1+7+6+10` at `0.69/0.70` between `04:13Z` and `04:58Z`. NY D1 sold `21 @ 0.77` at `05:39Z`, then re-bought `6.09+0.91 @ 0.74`. NYC D1 `B29.5` bought `28 @ 0.60` at `08:32Z` and sold `28 @ 0.79` at `10:53Z`, lifting cash from `$32.52` to `$54.64`. MKE rain cover `4 @ 0.07` filled at `11:01:03Z`, leaving the short at `16`. Cycles `196`/`197`/`199` fail-closed on Kalshi timeouts during the `07:30Z` maintenance window and recovered at cycle `201`. From `03:00Z` through `11:13Z`, `23` cycles finished with `markets_evaluated=0`, mostly after confirmed toxic/behind-touch opening cancels. Cycle `265` canceled DC D1 `9 @ 0.66` and NYC D1 `8 @ 0.72`. Cycle `266` reconciled the MKE fill, then canceled AUS D1 `9 @ 0.66`. Cycle `269` canceled DAL D1 `5 @ 0.74` `3c` behind `$0.77` and DC D1 `28 @ 0.64` `12c` behind `$0.76`. The still-loaded process ends the cycle after those confirmed cancels.

Held inventory at `11:13Z` still has several unquoted or stale closes. MKE rain short `16` at cost `$0.77` has model hold about `$0.945` and book `0.08/0.10`; the live `0.96` take-profit cap sits below hold+`5.5c`, and locked TP still requires hold `>=0.95`, so the winner stays naked. AUS rain short `3` cannot rest a 3-lot cover under the live `qty>=4` / `$3` take-profit floor. DTW short `16` and LAX D1 `3` sit in the take-profit/salvage dead zone after earlier closes were canceled. PHIL D1 still holds `12` YES with only `7 @ 0.70` quoted, `7c` above the `$0.63` ask. MIN rain cover `10 @ 0.09` is `12c` behind the `$0.21` bid. CLL leftover short `-0.16` cannot be newly quoted because safety still requires integer contracts. Open exposure marked `$94.51` against the `$95` cap. Resting quotes after cycle `269` are SATX D1 `12 @ 0.61`, NY D1 `6 @ 0.72`, PHIL close `7 @ 0.70`, and MIN cover `10 @ 0.09`.

Disk now keeps a real-world take-profit at the `0.96` cap when hold is already above `0.905` and `0.96` still beats cost by `8c`. That joins the earlier on-disk continue-after-cancel, remainder quoting, join-touch, dead-zone reprice, and `$25` salvage-clip fixes. `PID 94075` still has the previous timeout, cache, cancel-abort, markout, IOC-abort, join-touch, 4h close-refresh, uncapped salvage-preemption, dust-floor, and `0.96` take-profit-cap logic loaded until a later graceful restart. Collector `31459` finished snapshot-only cycle `94` at `11:14:09Z` after one `429` retry and remains untouched. Full suite: `1057` passed.

Cycle `270` recovered at `11:16:15Z`, evaluated `376` markets, and rested DAL D1 `7 @ 0.78` plus ORL D1 rain ask `24 @ 0.33`. MKE/AUS/DTW covers stayed unquoted. Snapshot equity at `11:15:48Z` was `$117.71`. Cycle `270` stored `375` decisions and dropped LV D1 `B62.5`.

## 2026-12-20 Weather freshness and passive exits

Same-day lows use the observation age check from 04:00 local standard time. Five-minute stations have a 30-minute ceiling. The trader rechecks resting entries and requests exchange expiry at the observation deadline. Hourly stations retain their separate allowance.

Temperature fitting limits the weight of penny spreads and falls back to normalized midpoints when the fit deviates substantially from a two-sided quote. The exit path checks for uncovered whole contracts, retries invalid targets at a profitable passive price, and can reclaim total headroom from an unfilled entry. Existing market, region and cash limits still apply.

See the [order deadline overview](../architecture.md) and [regression tests](../../tests/test_live_weather_guard.py). Keep cycle records and individual execution details in private local storage.
