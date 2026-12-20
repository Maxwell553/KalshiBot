# 2026-12-20 · Scaled-capacity live cutover

Opt-in live wiring for `AlphaStrategyConfig.scaled_capacity(bankroll)`. Demo remains the default. The flag `KALSHI_ENABLE_SCALED_CAPACITY` is off unless set. Live hard caps stay `$24` per trade, `$25` single-market, `$95` open, `$40` region, and `60` contracts. No capital was added.

The monitoring review earlier this morning recommended keeping about `$100` at risk and waiting about 30 settled days of one frozen policy before more capital. This cutover keeps the current live equity near `$117` and does not raise those hard caps. At that bankroll the scaled profile selects the `$250` tier: `24%` favorites, region `23%`, liquidity clip `2.5x` displayed / rain `5x`, and restack only when the new quote is not worse than the last fill.

## Reload

At `11:22:24Z`, `PID 94075` received SIGTERM. Graceful shutdown canceled `6/6` resting quotes. The pre-restart book had `17` filled positions. Collector `31459` stayed untouched.

Detached `PID 65973` (`PPID 1`) loaded the scaled-capacity banner and the already-on-disk observation and exit hygiene. Cycle `1` finished at `11:22:58Z` with `markets_evaluated=376` and restored quotes, including DTW/MKE/PHIL covers that the previous process had left unquoted. Immediately after cycle `1`, all `17` pre-restart positions were unchanged.

Cycle `2` finished at `11:25:58Z`. Two ordinary fills landed: LV D1 favorite `1 @ 0.65` and DTW rain cover `15 @ 0.29`. The original `17` tickers remained open; DTW inventory moved from short `16` to short `1`. Equity marked `$117.61`. Full suite: `1059` passed.

Research evidence remains the Dec 8–18 full-universe tape in [2026-12-19 scaled-capacity](2026-12-19-scaled-capacity.md). Tape replay is not live PnL. This strategy change restarts a frozen-policy live sample.
