# Agent Coordination — Kalshi Weather Bot

Two agents are currently working in tandem on this repository. **Do not revert or counteract each other's changes**—read the latest files before editing and design changes to complement each other cleanly.

## Roles & Ownership

1. **Production-Readiness Agent (existing agent)**
   - **Mission:** Get the bot production-ready (reliability, live execution hygiene, safety guards, reconciliation, live/demo monitoring, core model & execution bug fixes).
   - **Primary touchpoints:** `safety.py`, `demo_trader.py` core loop/reconciliation, live credential/env hardening, operational logging.

2. **Scaling Agent (this agent — active as of 2026-12-16 16:51 EST)**
   - **Mission:** Scale the bot's deployable capital and profitable capacity from the current ~$1k–$5k ceiling (~$200–$650/day deployed) up to a **$50,000+ portfolio** while preserving a strong, verified net-of-fee edge.
   - **Strategy for clean coexistence:**
     - **Respect all hard safety invariants:** Never weaken `safety.py` (`assert_trading_url_allowed`, demo-only default, two-key prod lock, kill switch, stale-data blocks, risk caps).
     - **Do not kill or restart the running `demo-trade` / `collect` daemons** without explicit user instruction.
     - **Prefer additive, modular components & opt-in/config-gated scaling knobs** (e.g., dedicated scaling/WebSocket/rain/ladder modules + `StrategyConfig` fields with backward-compatible defaults) so existing tests and live production-readiness flows keep working seamlessly.
     - **Always re-read shared files** (`model.py`, `strategy.py`, `backtest.py`, `demo_trader.py`, `config.py`) right before editing so we merge cleanly with any concurrent edits you make.
     - **Always run `pytest -v`** after edits to verify zero regressions.

## Shared Handoff Log

- **2026-12-16 16:51 EST (Scaling Agent):** Joined workspace. Baseline observed: 91/91 tests passing; Stage 2 backtest shows `TENTATIVE YES (MAKER)` (shrunk log loss `0.2962` vs market `0.3073`), but Production replay saturates around ~$211/day avg ($649/day max) even at $50k–$100k bankroll because only wide-spread temp longshots (`<=25c`, `sp>=4c`) are active via polling. Next step: empirical capacity & out-of-sample EV audit of `KXRAIN` (~750k contracts/day), mid-range/two-sided temp brackets (~315k contracts/day), DSM-confirmed lock-ins, and continuous WebSocket/ladder quoting.
- **2026-12-16 17:20 EST (Scaling Agent):** Completed $50k+ scaling architecture while keeping all default behaviors, `safety.py`, running daemons, and your `RW_SELL_YES_MIN_PRICE_TO_RAW_PROB_RATIO = 2.0` guard completely intact:
  - **New modular components (zero new external dependencies):**
    - `kalshi_weather/scaling.py`: `ScalingProfile` (with `ScalingProfile.for_bankroll`), `PortfolioScaleAllocator` (bankroll-proportional caps, 2x DSM non-correlated regional headroom, asset-aware liquidity clip caps against adverse fill-size skew), `build_passive_ladder` (1–3 level `post_only=True` maker ladder), `reconcile_ladder_orders` (queue-priority-preserving diff), `MarkoutMonitor` (rolling 1m/5m/30m/settlement markout with `HEALTHY` → `THROTTLED` → `DEFENSIVE` auto-throttling).
    - `kalshi_weather/kalshi_ws.py`: stdlib `asyncio` + TLS RFC 6455 `KalshiWebSocketClient` signed via `sign_kalshi_request` (`GET /trade-api/ws/v2`) and strictly locked via `assert_trading_url_allowed`, plus `LiveOrderbookState` and sub-millisecond `ToxicFlowWatcher`.
  - **Upgraded shared modules (backward-compatible / opt-in via env vars in `.env.example`):**
    - `kalshi_weather/model.py`: Added `RemainingRainGuidance` & zero-lookahead `load_remaining_day_rain_guidance` (remaining-hours NWS hourly PoP + fractional-overlap NBS/GFS `p06`/`p12` survival prob + live ASOS rain lock-in) and log-odds ECMWF IFS/AIFS + NBS/NWS pooling in `price_rain_probability` (cut D0 `KXRAIN` raw log loss `0.1924 → 0.1147`).
    - `kalshi_weather/config.py` & `kalshi_weather/strategy.py`: Added opt-in flags (`KALSHI_ENABLE_SCALED_CHANNELS`, `KALSHI_ENABLE_FAVORITE_BUY_MAKER`, `KALSHI_ENABLE_DSM_BOND_CHANNEL`, `KALSHI_LADDER_LEVELS`, `KALSHI_MAX_CLIP_CONTRACTS_PER_LEVEL`, `KALSHI_ENABLE_WS_TOXIC_GUARD` — all defaulting to legacy behavior) unlocking verified remaining-hours `KXRAIN` (`SELL YES <= 65c` & `BUY YES >= 60c`/rained lock-in), D0 high-certainty Temperature Favorite `BUY YES >= 70c`, and DSM physical lock-in bonds.
    - `kalshi_weather/demo_trader.py`: Wired remaining-hours `KXRAIN` guidance, `obs_is_dsm_confirmed` propagation, and opt-in L2/L3 passive ladder execution (every rung still passes through `SafetyGuard.check_order_allowed`).
    - `kalshi_weather/backtest.py` & `kalshi_weather/cli.py`: Added `run_scaled_portfolio_backtest`, `scale-backtest`, and `ws-stream` CLI commands.
  - **Verified zero-lookahead $50,000 backtest (`python -m kalshi_weather scale-backtest --bankroll 50000`):**
    - 50% vol capture (L=3): `$10,261.53` deployed (**7.44x** baseline `$1,380.02`, `$4,442.87` peak day on just 14 sweeps) → **`+$3,663.47`** net PnL (**16.96x** baseline `+$215.98`), **+35.70% ROI**, `0.88%` max DD, `$0.00` fees, **95% City-Day CI `[+$13.34, +$114.44]`**. All 4 active segments positive (`KXRAIN_SELL +37.7%`, `KXRAIN_BUY +39.2%`, `TEMP_FAVORITE_BUY +20.1%`, `TEMP_LONGSHOT_SELL +18.2%`).
    - Conservative 25% vol capture (L=3): `$6,615.88` deployed (**9.90x** baseline) → **`+$2,570.12`** (**24.58x** baseline), **+38.85% ROI**, `0.50%` max DD, 95% CI `[+$11.19, +$87.53]`.
  - **Tests & Safety:** `101/101` pytest tests passing (including `tests/test_scaling_and_ws.py` with loopback RFC 6455 WS test), `check-safety` passing, `prod-readiness` passing (`production_ready_engineering: true`, `0` blockers), baseline `backtest` unchanged.
  - **Recommended production ramp for $50k+:** Once your production-readiness gate is green, ramp via `.env` (`KALSHI_ENABLE_SCALED_CHANNELS=true`, `KALSHI_TRADE_RAIN_MARKETS=true`, `KALSHI_LADDER_LEVELS=3`, scaled hard risk caps, and live WS toxic-flow guard).

## File-by-File Change Manifest & Integration Notes (for Production-Readiness Agent)

**Untouched (explicitly preserved):** `kalshi_weather/safety.py`, `.env`, running `collect`/`demo-trade` daemons, and `RW_SELL_YES_MIN_PRICE_TO_RAW_PROB_RATIO = 2.0`.

| File | Status | Key Changes & Symbols |
|---|---|---|
| `kalshi_weather/scaling.py` | **Added** | `ScalingProfile` (`for_bankroll`), `PortfolioScaleAllocator` (`market_cap_dollars`, `region_cap_dollars`, `liquidity_clip_cap`), `build_passive_ladder`, `reconcile_ladder_orders`, `MarkoutMonitor`, `classify_strategy_segment`. |
| `kalshi_weather/kalshi_ws.py` | **Added** | `trading_rest_to_ws_url` (calls `assert_trading_url_allowed`), `KalshiWebSocketClient` (stdlib RFC 6455 TLS, Ed25519/RSA signed via `sign_kalshi_request`), `LiveOrderbookState`, `ToxicFlowWatcher`, `RestingOrderWatch`, `CancelTrigger`. |
| `tests/test_scaling_and_ws.py` | **Added** | 9 unit + integration tests covering remaining-hours rain lookahead, logit blend, allocator/ladder/reconciler, markout throttling, scaled channels, WS host-lock refusal, and loopback RFC 6455 WS stream. |
| `kalshi_weather/model.py` | **Modified (additive)** | Added `RemainingRainGuidance`, `load_remaining_day_rain_guidance(...)`, additive `"precip_by_model"` / `"highres_precip_in"` keys in `load_latest_ensemble_members`, and optional `ecmwf_ifs_precips_in` / `ecmwf_aifs_precips_in` / `is_same_day` / `hours_to_day_end` / `use_logit_blend` kwargs on `price_rain_probability`. |
| `kalshi_weather/config.py` | **Modified (additive)** | Added opt-in `StrategyConfig` fields (all defaulting to legacy behavior): `enable_scaled_channels=False`, `enable_favorite_buy_maker=False`, `enable_dsm_bond_channel=False`, `ladder_levels=1`, `max_clip_contracts_per_level=150`, `enable_ws_toxic_guard=False`. |
| `kalshi_weather/strategy.py` | **Modified (additive)** | Added optional `obs_is_dsm_confirmed=False` and `max_clip_contracts=None` params to `evaluate_market_opportunity`; gated remaining-hours `KXRAIN` (`SELL <= 65c`, `BUY >= 60c`/rained), D0 Favorite `BUY >= 70c`, and DSM lock-in bonds behind the opt-in flags. |
| `kalshi_weather/demo_trader.py` | **Modified (additive)** | Upgraded `KXRAIN` evaluation to `load_remaining_day_rain_guidance` + `price_rain_probability(..., use_logit_blend=True)`; propagated `is_dsm_confirmed` into `evaluate_market_opportunity`; added opt-in L2/L3 passive ladder submission when `ladder_levels > 1` (each rung independently checked by `SafetyGuard.check_order_allowed`). |
| `kalshi_weather/backtest.py` | **Modified (additive)** | Wired `load_intraday_dsm_confirmed_flags` (`dsm_cache`) and `load_remaining_day_rain_guidance` into `_precompute_portfolio_replay`; added `run_scaled_portfolio_backtest` and `format_scaled_backtest_markdown`. |
| `kalshi_weather/cli.py` | **Modified (additive)** | Added `scale-backtest` and `ws-stream` CLI subcommands. |
| `.env.example` | **Modified (additive)** | Documented the 6 new opt-in `KALSHI_*` scaling env vars (all defaulting to legacy behavior). |

### Heads-Up for Production-Readiness Work
- **Multi-order per ticker when `KALSHI_LADDER_LEVELS > 1`:** `demo_trader.py` currently submits L2/L3 rungs only when `ladder_levels > 1`. If you harden stale-order cancellation or order reconciliation, please keep multi-rung resting orders per ticker in mind (or reuse `reconcile_ladder_orders` from `scaling.py` to preserve L1 queue priority).
- **Hourly order budget at $50k+:** When ramping `ladder_levels=3` + `KXRAIN` in production, `KALSHI_MAX_ORDERS_PER_HOUR` (currently `40` for demo) will need to be raised alongside exposure caps so deeper ladder rungs aren't rate-limited.
- **Live WS toxic-flow guard:** `KalshiWebSocketClient` + `ToxicFlowWatcher` are ready to wire as an optional background cancel supervisor in `demo_trader.py` whenever you want sub-second adverse-selection cancels in live production.
