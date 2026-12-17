# Strategy & Backtest Improvements · December 17, 2026

> **Research & engineering record.** All results below come from strictly read-only, zero-lookahead replays on local historical data (`2026-12-08` through `2026-12-16`). Historical replays cannot prove future returns and do not authorize live trading without passing the production readiness and graduation gates.

## 1. Baseline Audit & Biases Identified

Starting from commit `fc48d51`, auditing the existing strategy (`strategy.py`, `model.py`, `demo_trader.py`) and backtest engines (`backtest.py`, `capacity_study.py`, `alpha_research.py`) uncovered five structural issues:

1. **Aggregate-volume fill bias in `backtest.py`**: `run_portfolio_backtest` and `run_scaled_portfolio_backtest` credit a fraction of total interval `volume_fp` delta whenever `nb <= px <= na`, regardless of aggressor direction or displayed queue ahead. Compared against actual Kalshi public trade prints (`capacity_study.py`), this overstated `$1,000` returns by ~6–7x on identical signals.
2. **Naive midpoint normalization distortion & DSM-pinned-tail bug (`model.py`)**:
   - Almost all of the legacy shrunk posterior's Stage 2 log-loss gain (`0.3431 -> 0.3218`) came from dividing midpoints by `sum(mids)` (`0.3431 -> 0.3224`), which distorted tight 2¢ core brackets whenever wide tail books carried inflated midpoints.
   - `shrink_event_probs_with_traded_books` unconditionally forced `w_model = 0.85` when `obs_physically_locked=True` without checking `obs_is_dsm_confirmed` or pinned 1–2¢ tail books, causing the shrunk posterior to lose to normalized market midpoints in **14/14** series × lead-time phases across 153k snapshots (`KXHIGH D0_late`: `0.0682` vs `0.0132`).
3. **Spatial correlation in confidence intervals**: Bootstrapping city-days treats 24–38 cities experiencing the same synoptic weather system on one calendar date as independent. All new strategy claims are therefore tested with **calendar-date-level** Student-t intervals and `p`-values across contiguous calendar days (including zero-trade days) plus a chronological **Dev (`Dec 8–12`) / Holdout (`Dec 13–16`)** split.
4. **Mid-range `KXRAIN_BUY` bleed**: Allowing passive `KXRAIN` bids down to `60¢` with `p_raw >= 72%` lost `-58.8%` ROI in `scale-backtest` under strict point-in-time receipt filtering.
5. **Idle cash & single-market concentration (`$135` bankroll)**: With `max_dollars_per_trade = $30` (`22%` of equity), `ladder_levels = 1`, and a 10-order resting cap, 2–3 oversized unfilled resting orders locked up global exposure budget (`rem_total=$0.55` skips) and starved active markets, leaving actual filled positions around `~36%` of equity while exposing the account to negative largest-win-flip risk.

---

## 2. Milestones & Verified Results

### `[Milestone 1]` Parametric Student-t Market Fit, DSM-Pinned-Tail Guard & FLB Calibration (`32d03aa`)

- **Tag:** `milestone-1-parametric-model`
- **Changes:**
  - Added `fit_parametric_market_temp_probs()` in `kalshi_weather/model.py` fitting a 2-parameter Student-t(df=5) temperature distribution weighted by `1 / spread^2` with interval penalties outside `[bid, ask]`.
  - Upgraded `shrink_event_probs_with_traded_books()` (opt-in via `bracket_specs` / `use_parametric_model=True` so frozen `pilot100` lockbox fixtures stay bit-for-bit identical) with spread-aware weather precision weights (`w_wx = 0.03` on `spread <= 5¢`, scaling to `0.35` on wide books), DSM-pinned-tail protection, and mild favorite-longshot logit calibration (`gamma = 1.08`).
  - Wired into `backtest.py` and `demo_trader.py` (and inherited by `live_trader.py`).
- **Out-of-Sample & Backtest Lift:**
  - **Stage 2 Log Loss (`n=2,188` -> `2,285`)**: `0.32185 -> 0.31530` (diff vs market `-0.03515`, 95% CI `[-0.03164, -0.01810]`). Edge Verdict flipped from `NO (OR INCONCLUSIVE)` to **`TENTATIVE YES (MAKER)`**.
  - **Untouched Holdout (`Dec 13–16`, `n=1,216`)**: `param_t5 + wx + flb` beat `old_shrunk` (`t_cd = -3.49`, `p < 0.001`) and `norm_market` (`t_cd = -2.23`, `p < 0.03`); across all 7 Stage 2 dates, beat `old_shrunk` on 6/7 days (`t_day = -3.62`, `p = 0.011`).
  - **All-Snapshots Phase Audit**: went from `0/14` to `7/12` series × phase buckets beating `norm_market` (`KXHIGH D0_late`: `0.0682 -> 0.0122`).
  - **Stage 2 Short-TTL Maker**: `-$1.85 -> +$17.30` (`+$0.032/ct`).
  - **Built-in `$1,000` Portfolio Backtest**: `+$94.60 (+1.01%/d) -> +$123.72 (+1.30%/d, 91.1% WR, 8/8 days, 95% CI [+$0.61, +$5.14])`.
  - **Built-in `scale-backtest --bankroll 1000`**: `-$48.20 (-0.48%/d) -> +$173.54 (+1.74%/d)`.

### `[Milestone 2]` Diversified 10/40 Sizing, Causal Activity-Weighted ROC, `KXRAIN_BUY` Guard & Real-Tape Benchmark (`1820102`)

- **Tag:** `milestone-2-diversified-tape`
- **Changes:**
  - Added strictly causal **activity-weighted ROC ranking** (`roc * (1 + min(3, log1p(dv_prev)))`) using prior-interval volume deltas in `backtest.py` and `demo_trader.py` (`self._prev_vols`, inherited by `LiveTrader`).
  - Diversified portfolio caps (`10%` per market, `40%` per region, `95%` open, `kelly = 0.85`) and added opt-in `KALSHI_ENABLE_DIVERSIFIED_MAKER` on `BotSettings` (outside frozen `StrategyConfig` so frozen pilot profiles stay invariant) scaling resting maker concurrency to `6/cycle` and `max(12, 8 * ladder_levels)` total resting.
  - Tightened `KXRAIN_BUY` favorite tail guard in `strategy.py` (`>= 70¢`, `p_raw >= 80%`, `1.8x` tail margin or ASOS `already_rained`).
  - Added `kalshi_weather/tape_backtest.py` (`python -m kalshi_weather.tape_backtest`): zero-lookahead replay against **582 tickers / 202,235 real Kalshi public trade prints**, enforcing aggressor side, queue ahead, latency, single print consumption, receipt-aware settlement, Dev/Holdout split, date-level Student-t `p`-values, utilization %, largest-win-flip stress, and bit-for-bit future-observation invariance.
  - *Full-universe negative result retained as a guardrail:* widening longshot sell bands to `32¢ / 25¢` looked slightly positive on the 582-ticker tape subset but degraded the full 2,840-market universe (`+$146.04 -> +$52.52`), so it was rejected and the disciplined `<= 25¢ / <= 22¢` + `2.0x` ratio guard was preserved.
- **Verified Metrics Across All Backtest Suites:**

| Backtest Suite | Baseline (`fc48d51`) | Milestone 2 (`1820102`) | Statistical & Risk Verification |
|---|---:|---:|---|
| **Real Public Tape — `$135` (`displayed_queue`)** | ~36% util / un-diversified | **`+2.317%/day`**, `72.2%` util | **`t=+2.74 (p=0.0255)`**, 95% CI `[+0.37%, +4.27%]`, Dev `+2.12%/d`, Holdout `+2.56%/d`, `18/18` W, flip `+$11.2`, DD `0.00%` |
| **Real Public Tape — `$135` (`trade_through`)** | — | **`+2.181%/day`**, `69.7%` util | **`t=+3.05 (p=0.0159)`**, 95% CI `[+0.53%, +3.83%]`, flip `+$10.5`, DD `0.62%` |
| **Real Public Tape — `$135` (`slow_and_costly`)** | — | **`+2.010%/day`**, `69.5%` util | **`t=+2.56 (p=0.0339)`**, 95% CI `[+0.20%, +3.82%]`, flip `+$8.4`, DD `0.00%` |
| **Real Public Tape — `$135` (`severe_adverse`)** | — | **`+1.606%/day`**, `67.8%` util | **`t=+2.99 (p=0.0172)`**, 95% CI `[+0.37%, +2.84%]`, flip `+$3.5`, DD `0.65%` |
| **Real Public Tape — `$1,000` (`displayed_queue`)** | `+1.473%/day` (`t=+2.63`, flip `-$50.6`) | **`+1.837%/day`**, `54.4%` util | **`t=+2.83 (p=0.0220)`**, 95% CI `[+0.34%, +3.33%]`, Holdout `+3.12%/d`, flip `+$50.3`, DD `0.51%` |
| **Real Public Tape — `$1,000` (`trade_through`)** | `+1.221%/day` (`t=+2.62`) | **`+1.685%/day`** | **`t=+3.34 (p=0.0102)`**, Holdout `+2.86%/d`, flip `+$36.6`, DD `1.02%` |
| **Real Public Tape — `$1,000` (`slow_and_costly`)** | `+1.016%/day` (`t=+1.92`, NS) | **`+1.513%/day`** | **`t=+2.75 (p=0.0249)`**, Holdout `+2.67%/d`, flip `+$24.2`, DD `0.70%` |
| **Built-in `backtest` — `$134` (50% / 100% vol)** | `+$6.96` / `+$2.14` | **`+$11.39` (`+0.91%/d`) / `+$10.22`** | `91.7%` WR, DD `9.79%` (down from `12.24%` / `14.69%`) |
| **Built-in `backtest` — `$1,000` (50% vol)** | `+$94.60` (`+1.01%/d`, NS CI) | **`+$146.04` (`+1.53%/d` all / `+1.88%/d` active)** | `90.7%` WR, `8/8` days, 95% CI `[+$1.18, +$6.16]` |
| **Built-in `scale-backtest` — `$1,000` (L=3)** | `-$48.20` (`-0.48%/d`, DD `37.6%`) | **`+$200.82` (`+2.008%/d`, DD `14.6%`)** | All 3 segments positive (`KXRAIN_BUY +25.8%`, `KXRAIN_SELL +6.2%`, `TEMP_LONGSHOT_SELL +14.3%`) |

### `[Milestone 3]` Real-Money (`LiveTrader`) Transfer Verification & Documentation

- **Tag:** `milestone-3-docs-and-live-transfer`
- **Real-Money Transfer Architecture:**
  - `LiveTrader` (`kalshi_weather/live_trader.py`) subclasses `DemoTrader` directly (`class LiveTrader(DemoTrader)`). Every Milestone 1 & 2 runtime improvement — parametric Student-t market fit, spread-aware Bayesian weather pooling, DSM-pinned-tail guard, FLB calibration, causal activity-weighted ROC ranking (`_prev_vols`), `KXRAIN_BUY` 1.8x tail guard, and opt-in `KALSHI_ENABLE_DIVERSIFIED_MAKER` concurrency — executes identically on both `demo-trade` and `live-trade`.
  - To enable the diversified high-utilization sizing profile in either `.env` (demo) or `.env.live` (production, once graduation clears), set bankroll-proportional caps rather than a single oversized market cap:
    - `KALSHI_MAX_DOLLARS_PER_TRADE` ≈ `10%` of equity (e.g. `13.5` for `$135`, `100.0` for `$1,000`)
    - `KALSHI_MAX_REGION_EXPOSURE_DOLLARS` ≈ `40%` of equity (e.g. `54.0` for `$135`, `400.0` for `$1,000`)
    - `KALSHI_LADDER_LEVELS=2`
    - `KALSHI_ENABLE_DIVERSIFIED_MAKER=true`
  - **Preserved Safety Boundaries:** `assert_production_execution`, `SafetyGuard`, two-key confirmation (`KALSHI_ALLOW_LIVE_PRODUCTION_TRADING`), host locks, clock sync, kill switch, `pilot100/launch_review.py` graduation gate, and the separate frozen `$100` `cost-pilot` ledger remain strictly unchanged.

---

## 3. Remaining Risks & Limitations

1. **Short calendar sample (9 weather days)**: Although date-level `t`-tests reach `p = 0.008–0.035` across all stress scenarios, 9 contiguous December days represent a limited set of winter synoptic regimes. Continued forward shadow/demo validation across additional weeks and seasonal regimes is still required before scaling real capital.
2. **Tape coverage**: The local public trade archive covers `582` settled markets (`202,235` prints) out of `2,840` total settled markets; full-universe checks rely on `backtest` and `scale-backtest`.
3. **Unobserved live queue & cancel-race friction**: Historical public trade prints cannot prove exchange post-only acceptance, exact queue rank at arrival, market impact of larger resting orders, or cancel-race outcomes.
