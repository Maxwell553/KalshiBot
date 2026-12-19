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
