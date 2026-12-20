"""Tests for bounded, idempotent post-submit reconciliation.

Uses isolated temporary SQLite ledgers (`tmp_path`) and fake in-memory exchange
pages. Zero network calls, zero live/demo requests, zero shared DB writes.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal as D
from types import SimpleNamespace
from typing import Any

import pytest

from kalshi_weather import account_audit, order_receipts, order_transitions
from kalshi_weather.config import (
    BotSettings,
    DEFAULT_DEMO_TRADING_BASE_URL,
    SafetyLimits,
)
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.kalshi_demo import DemoBalance
from kalshi_weather.post_submit_check import (
    PostSubmitBounds,
    reconcile_post_submit,
    should_reconcile_post_submit,
)
from kalshi_weather.safety import (
    OrderSafetyContext,
    SafetyGuard,
    SafetyViolationError,
)
from kalshi_weather.storage import WeatherStorage

AUSTIN_TICKER = "KXHIGHAUS-26DEC17-B61.5"
AUSTIN_SERIES = "KXHIGHAUS"
OTHER_TICKER = "KXHIGHNY-26DEC17-B50.5"

T0 = "2026-12-16T12:00:00Z"
T1 = "2026-12-16T12:05:00Z"
T2 = "2026-12-16T12:10:00Z"
T3 = "2026-12-16T12:15:00Z"


class FakeExchange:
    """In-memory fake Kalshi V2 exchange implementing authenticated read & order pages."""

    def __init__(
        self,
        *,
        balance: str = "100.00",
        base_url: str = DEFAULT_DEMO_TRADING_BASE_URL,
        safety_guard: SafetyGuard | None = None,
    ) -> None:
        self.base_url = base_url
        self.safety_guard = safety_guard
        self.trading_session = object()
        self.balance = D(balance)
        self.portfolio_value = D("0")
        self.orders: list[dict[str, Any]] = []
        self.fills: list[dict[str, Any]] = []
        self.settlements: list[dict[str, Any]] = []
        self.archive_orders: list[dict[str, Any]] = []
        self.archive_fills: list[dict[str, Any]] = []
        self.create_calls: list[dict[str, Any]] = []
        self.cancel_calls: list[dict[str, Any]] = []
        self.amend_calls: list[dict[str, Any]] = []
        self._seq = 0
        self._clock_idx = 0
        self._times = [T1, T2, T3, "2026-12-16T12:20:00Z", "2026-12-16T12:25:00Z"]
        # Optional queued behaviors for scripted lag/fault injection
        self.next_create_plan: list[dict[str, Any]] = []
        self.read_hooks: dict[str, list[Any]] = defaultdict(list)

    def _next_time(self) -> str:
        ts = self._times[min(self._clock_idx, len(self._times) - 1)]
        self._clock_idx += 1
        return ts

    def _pop_hook(self, name: str) -> Any:
        q = self.read_hooks.get(name)
        if not q:
            return None
        item = q.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(self)
        return deepcopy(item)

    def seed_short_entry(
        self,
        storage: WeatherStorage,
        *,
        ticker: str = AUSTIN_TICKER,
        series_ticker: str = AUSTIN_SERIES,
        contracts: int = 2,
        yes_price: str = "0.20",
        order_id: str = "ord-aus-entry",
        client_order_id: str = "coid-aus-entry",
        fill_id: str = "fill-aus-entry",
        fee: str = "0.00",
    ) -> None:
        """Seed a reconciled opening short YES position in both fake exchange and local ledger."""
        cnt = D(str(contracts))
        ypx = D(yes_price)
        npx = D("1") - ypx
        fee_d = D(fee)
        cost = cnt * npx
        self.balance -= cost + fee_d

        order_row = {
            "order_id": order_id,
            "client_order_id": client_order_id,
            "ticker": ticker,
            "book_side": "ask",
            "side": "yes",
            "action": "sell",
            "yes_price_dollars": str(ypx),
            "initial_count_fp": str(cnt),
            "fill_count_fp": str(cnt),
            "remaining_count_fp": "0",
            "status": "executed",
            "post_only": True,
            "reduce_only": False,
            "maker_fees_dollars": str(fee_d),
            "taker_fees_dollars": "0",
            "maker_fill_cost_dollars": str(cost),
            "taker_fill_cost_dollars": "0",
            "created_time": T0,
            "last_update_time": T0,
            "subaccount_number": 0,
        }
        fill_row = {
            "fill_id": fill_id,
            "order_id": order_id,
            "ticker": ticker,
            "book_side": "ask",
            "side": "yes",
            "action": "sell",
            "count_fp": str(cnt),
            "yes_price_dollars": str(ypx),
            "no_price_dollars": str(npx),
            "fee_cost": str(fee_d),
            "is_taker": False,
            "created_time": T0,
            "subaccount_number": 0,
        }
        self.orders.append(order_row)
        self.fills.append(fill_row)

        storage.upsert_demo_order(
            {
                "order_id": order_id,
                "client_order_id": client_order_id,
                "market_ticker": ticker,
                "series_ticker": series_ticker,
                "side": "ask",
                "price": float(ypx),
                "count": float(cnt),
                "fill_count": float(cnt),
                "remaining_count": 0.0,
                "status": "executed",
                "post_only": True,
                "created_at": T0,
                "avg_fill_price": float(ypx),
                "fee_dollars": float(fee_d),
            },
            trading_env="demo",
        )
        storage.upsert_demo_fills(
            [
                {
                    "fill_id": fill_id,
                    "order_id": order_id,
                    "market_ticker": ticker,
                    "side": "yes",
                    "action": "sell",
                    "count": float(cnt),
                    "yes_price": float(ypx),
                    "no_price": float(npx),
                    "fee_dollars": float(fee_d),
                    "is_taker": False,
                    "created_time": T0,
                    "raw": fill_row,
                }
            ],
            trading_env="demo",
        )

    def _compute_positions(self) -> list[dict[str, Any]]:
        net: dict[str, D] = defaultdict(D)
        cost: dict[str, D] = defaultdict(D)
        settled_tks = {s["ticker"] for s in self.settlements}
        for f in [*self.archive_fills, *self.fills]:
            tk = f["ticker"]
            if tk in settled_tks:
                continue
            n = D(f["count_fp"])
            if f["book_side"] == "bid":
                net[tk] += n
                cost[tk] += n * D(f["yes_price_dollars"])
            else:
                net[tk] -= n
                cost[tk] += n * D(f["no_price_dollars"])
        out = []
        for tk, qty in sorted(net.items()):
            if qty != 0:
                exp = max(D("0.01"), min(abs(qty), cost[tk]))
                out.append(
                    {
                        "ticker": tk,
                        "position_fp": str(qty),
                        "market_exposure_dollars": f"{exp:.2f}",
                        "subaccount_number": 0,
                    }
                )
        return out

    def is_trading_active(self, *, require_fresh: bool = False) -> bool:
        return True

    def close(self) -> None:
        return None

    def get_balance(self, *, subaccount: int = 0) -> DemoBalance:
        hooked = self._pop_hook("get_balance")
        if hooked is not None:
            return hooked
        return DemoBalance(float(self.balance), float(self.portfolio_value), 1797480000)

    def get_positions(self, *, count_filter: str = "position", **_: Any) -> list[dict[str, Any]]:
        hooked = self._pop_hook("get_positions")
        if hooked is not None:
            return hooked
        return self._compute_positions()

    def list_orders(self, *, status: str | None = "resting", **_: Any) -> list[dict[str, Any]]:
        key = "list_orders_resting" if status == "resting" else "list_orders_all"
        hooked = self._pop_hook(key)
        if hooked is not None:
            return hooked
        if status == "resting":
            return [deepcopy(o) for o in self.orders if o["status"] == "resting"]
        return [deepcopy(o) for o in self.orders]

    def get_fills(self, *, limit: int = 100, **_: Any) -> list[dict[str, Any]]:
        hooked = self._pop_hook("get_fills")
        if hooked is not None:
            return hooked
        return [deepcopy(f) for f in self.fills]

    def get_settlements(self, *, limit: int = 100, **_: Any) -> list[dict[str, Any]]:
        hooked = self._pop_hook("get_settlements")
        if hooked is not None:
            return hooked
        return [deepcopy(s) for s in self.settlements]

    def _paginate_cursor(
        self,
        endpoint_path: str,
        *,
        result_key: str,
        base_params: dict[str, Any],
        **_: Any,
    ) -> list[dict[str, Any]]:
        hooked = self._pop_hook(f"archive_{result_key}")
        if hooked is not None:
            return hooked
        if endpoint_path == "/historical/orders":
            return [deepcopy(o) for o in self.archive_orders]
        if endpoint_path == "/historical/fills":
            return [deepcopy(f) for f in self.archive_fills]
        return []

    def create_order(
        self,
        *,
        ticker: str,
        side: str,
        contracts: int,
        yes_price: float,
        post_only: bool,
        safety_ctx: OrderSafetyContext,
        reduce_only: bool = False,
        time_in_force: str | None = None,
        client_order_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.safety_guard is not None:
            self.safety_guard.check_order_allowed(safety_ctx)
        self.create_calls.append(
            {
                "ticker": ticker,
                "side": side,
                "contracts": contracts,
                "yes_price": yes_price,
                "post_only": post_only,
                "reduce_only": reduce_only,
                "time_in_force": time_in_force,
                "client_order_id": client_order_id,
            }
        )
        plan = self.next_create_plan.pop(0) if self.next_create_plan else {}
        if "raise_before_apply" in plan:
            raise plan["raise_before_apply"]

        self._seq += 1
        oid = plan.get("order_id") or f"ord-ex-{self._seq}"
        coid = client_order_id or f"coid-ex-{self._seq}"
        ts = plan.get("created_time") or self._next_time()
        tif = time_in_force or ("good_till_canceled" if post_only else "immediate_or_cancel")
        initial = D(str(contracts))
        ypx = D(f"{yes_price:.4f}").normalize()

        # Default behavior: post_only rests; IOC fills completely; plan can override with splits/partial/zero
        if "fill_splits" in plan:
            splits = plan["fill_splits"]
        elif post_only:
            splits = []
        else:
            default_fee = D(str(plan.get("fee", "0.02")))
            splits = [(initial, ypx, default_fee, True)]

        filled = sum((D(str(q)) for q, _, _, _ in splits), D("0"))
        if "remaining" in plan:
            remaining = D(str(plan["remaining"]))
        elif tif == "immediate_or_cancel":
            remaining = D("0")
        else:
            remaining = initial - filled

        if remaining > 0:
            status = "resting"
        elif filled == initial:
            status = "executed"
        else:
            status = "canceled"

        maker_fees = D("0")
        taker_fees = D("0")
        maker_cost = D("0")
        taker_cost = D("0")
        new_fills = []
        for idx, (fq, fpx, ffee, is_taker) in enumerate(splits, start=1):
            fq_d = D(str(fq))
            fpx_d = D(str(fpx))
            fnpx_d = D("1") - fpx_d
            ffee_d = D(str(ffee))
            leg_cost = fq_d * (fpx_d if side == "bid" else fnpx_d)
            if is_taker:
                taker_fees += ffee_d
                taker_cost += leg_cost
            else:
                maker_fees += ffee_d
                maker_cost += leg_cost
            self.balance -= leg_cost + ffee_d
            new_fills.append(
                {
                    "fill_id": f"fill-{oid}-{idx}",
                    "order_id": oid,
                    "ticker": ticker,
                    "book_side": side,
                    "side": "yes",
                    "action": "buy" if side == "bid" else "sell",
                    "count_fp": str(fq_d),
                    "yes_price_dollars": str(fpx_d),
                    "no_price_dollars": str(fnpx_d),
                    "fee_cost": str(ffee_d),
                    "is_taker": bool(is_taker),
                    "created_time": ts,
                    "subaccount_number": 0,
                }
            )

        order_row = {
            "order_id": oid,
            "client_order_id": coid,
            "ticker": ticker,
            "book_side": side,
            "side": "yes",
            "action": "buy" if side == "bid" else "sell",
            "yes_price_dollars": str(ypx),
            "initial_count_fp": str(initial),
            "fill_count_fp": str(filled),
            "remaining_count_fp": str(remaining),
            "status": status,
            "post_only": bool(post_only),
            "reduce_only": bool(reduce_only),
            "maker_fees_dollars": str(maker_fees),
            "taker_fees_dollars": str(taker_fees),
            "maker_fill_cost_dollars": str(maker_cost),
            "taker_fill_cost_dollars": str(taker_cost),
            "created_time": ts,
            "last_update_time": ts,
            "subaccount_number": 0,
        }
        if not plan.get("omit_from_exchange", False):
            self.orders.append(order_row)
            if not plan.get("omit_fills_from_exchange", False):
                self.fills.extend(new_fills)

        if "raise_after_apply" in plan:
            raise plan["raise_after_apply"]

        ack = {
            "order_id": oid,
            "client_order_id": coid,
            "ticker": ticker,
            "book_side": side,
            "yes_price_dollars": str(ypx),
            "initial_count_fp": str(initial),
            "fill_count_fp": str(filled),
            "remaining_count_fp": str(remaining),
            "status": status,
            "post_only": bool(post_only),
            "created_time": ts,
        }
        return order_receipts.created(
            ack,
            ticker=ticker,
            client_id=coid,
            contracts=contracts,
            post_only=post_only,
            immediate=(tif == "immediate_or_cancel"),
        )

    def cancel_order(self, **kwargs: Any) -> dict[str, Any]:
        self.cancel_calls.append(kwargs)
        raise AssertionError("post_submit_check must never cancel orders")

    def amend_order(self, **kwargs: Any) -> dict[str, Any]:
        self.amend_calls.append(kwargs)
        raise AssertionError("post_submit_check must never amend orders")

    def evidence(self) -> account_audit.AccountEvidence:
        return account_audit.AccountEvidence(
            orders=[deepcopy(o) for o in self.orders],
            fills=[deepcopy(f) for f in self.fills],
            settlements=[deepcopy(s) for s in self.settlements],
            positions=self._compute_positions(),
            resting=[deepcopy(o) for o in self.orders if o["status"] == "resting"],
            venue=self.base_url,
        )


def _make_guard(tmp_path, *, max_contracts: int = 5, kill_switch: bool = False) -> SafetyGuard:
    limits = SafetyLimits(
        trading_env="demo",
        kill_switch=kill_switch,
        kill_switch_file=tmp_path / "kill.flag",
        min_cash_reserve_dollars=0.50,
        max_open_exposure_dollars=20.0,
        max_single_market_exposure_dollars=10.0,
        max_contracts_per_order=max_contracts,
        max_orders_per_hour=20,
        max_daily_loss_dollars=10.0,
    )
    return SafetyGuard(DEFAULT_DEMO_TRADING_BASE_URL, limits)


def _submit_via_storage_and_receipts(
    storage: WeatherStorage,
    exchange: FakeExchange,
    *,
    ticker: str = AUSTIN_TICKER,
    series_ticker: str = AUSTIN_SERIES,
    side: str = "bid",
    contracts: int = 1,
    yes_price: float = 0.25,
    post_only: bool = False,
    reduce_only: bool = True,
    cycle_bucket: str = "c1-autoexit",
    time_in_force: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Submit an order through actual WeatherStorage + order_receipts.record_create APIs."""
    coid = storage.make_deterministic_client_order_id(
        trading_env="demo",
        market_ticker=ticker,
        side=side,
        price=yes_price,
        contracts=contracts,
        cycle_bucket=cycle_bucket,
        reduce_only=reduce_only,
    )
    _, created = storage.create_order_intent(
        client_order_id=coid,
        trading_env="demo",
        market_ticker=ticker,
        series_ticker=series_ticker,
        side=side,
        price=yes_price,
        count=contracts,
        post_only=post_only,
        reduce_only=reduce_only,
        intent_key=f"{ticker}:{side}:{cycle_bucket}",
    )
    assert created
    principal = 0.0 if reduce_only else round(contracts * (yes_price if side == "bid" else 1.0 - yes_price), 4)
    ctx = OrderSafetyContext(
        contracts=contracts,
        order_max_loss_dollars=principal,
        current_open_exposure_dollars=0.0,
        orders_placed_last_hour=0,
        realized_daily_loss_dollars=0.0,
        is_reduce_only=reduce_only,
    )
    tif = time_in_force or ("good_till_canceled" if post_only else "immediate_or_cancel")
    resp = exchange.create_order(
        ticker=ticker,
        side=side,
        contracts=contracts,
        yes_price=yes_price,
        post_only=post_only,
        reduce_only=reduce_only,
        time_in_force=tif,
        client_order_id=coid,
        safety_ctx=ctx,
    )
    recorded = order_receipts.record_create(
        storage,
        resp,
        trading_env="demo",
        ticker=ticker,
        series_ticker=series_ticker,
        client_id=coid,
        side=side,
        price=yes_price,
        contracts=contracts,
        post_only=post_only,
        immediate=(tif == "immediate_or_cancel"),
        now=resp.get("created_time") or T1,
    )
    return coid, recorded


def _try_open_next_trade(storage: WeatherStorage, *, suffix: str = "next") -> tuple[dict[str, Any], bool]:
    return storage.create_order_intent(
        client_order_id=f"coid-open-{suffix}",
        trading_env="demo",
        market_ticker=OTHER_TICKER,
        series_ticker="KXHIGHNY",
        side="ask",
        price=0.22,
        count=1,
        post_only=True,
        reduce_only=False,
        intent_key=f"open-{suffix}",
    )


def _configure_austin_demo_trader(
    tmp_path,
    monkeypatch,
    *,
    exchange: FakeExchange,
    max_contracts_per_order: int = 1,
) -> DemoTrader:
    cfg = BotSettings(
        _env_file=None,
        db_path=tmp_path / "austin.sqlite",
        safety=SafetyLimits(
            trading_env="demo",
            kill_switch=False,
            kill_switch_file=tmp_path / "kill.flag",
            min_cash_reserve_dollars=0.50,
            max_open_exposure_dollars=20.0,
            max_single_market_exposure_dollars=10.0,
            max_contracts_per_order=max_contracts_per_order,
            max_orders_per_hour=20,
            max_daily_loss_dollars=10.0,
        ),
    )
    cfg.strategy.use_prod_reference_oracle = False
    trader = DemoTrader(settings=cfg, dry_run=True)
    trader.demo_client = exchange
    trader.dry_run = False
    exchange.safety_guard = trader.safety_guard
    monkeypatch.setattr(trader.storage, "get_active_series_tickers", lambda: [AUSTIN_SERIES])
    monkeypatch.setattr(
        trader.demo_public,
        "list_markets",
        lambda **kw: [
            {
                "ticker": AUSTIN_TICKER,
                "yes_bid_dollars": "0.20",
                "yes_ask_dollars": "0.25",
                "yes_bid_size_fp": "10",
                "yes_ask_size_fp": "10",
            }
        ],
    )
    for fn in (
        "_refresh_live_asos_metars",
        "_refresh_highres_conus_forecasts",
        "_refresh_live_nws_forecasts",
        "_refresh_live_mos_bulletins",
    ):
        monkeypatch.setattr(trader, fn, lambda: 0)
    monkeypatch.setattr(
        trader,
        "_price_weather_events",
        lambda *a: ({AUSTIN_TICKER: 0.90}, {AUSTIN_TICKER: False}, {AUSTIN_TICKER: True}, []),
    )
    return trader


# ----------------------------------------------------------------------
# 1. Reproduce the Austin auto-exit 1-fill-ahead lag & prove the fix
# ----------------------------------------------------------------------
def test_reproduces_austin_auto_exit_one_fill_ahead_lag(tmp_path, monkeypatch):
    """Unpatched DemoTrader.run_cycle leaves the exchange 1 fill ahead after each Austin auto-exit,
    then reconciles the prior cycle at the start of the next cycle and allows another trade."""
    exchange = FakeExchange(balance="100.00")
    with _configure_austin_demo_trader(tmp_path, monkeypatch, exchange=exchange, max_contracts_per_order=1) as trader:
        exchange.seed_short_entry(trader.storage, contracts=2)

        # Negative control reproduces the old pipeline with the new hooks disabled.
        monkeypatch.setattr(trader, '_reconcile_submission', lambda ack: None)
        monkeypatch.setattr(trader, '_confirmed_ioc_exit_should_abort_before_reconcile', lambda: True)
        # Cycle 1: Austin auto-exit #1 fills immediately (-2 -> -1), returns without post-submit reconcile
        c1 = trader.run_cycle()
        assert c1.orders_submitted == 1
        assert c1.orders_filled_immediately == 1
        assert c1.fills_reconciled == 0

        local_fills_c1 = trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0]
        assert len(exchange.fills) == 2
        assert local_fills_c1 == 1  # Exchange is 1 fill ahead!
        audit_c1, _ = account_audit.compare(trader.storage.conn, "demo", exchange.evidence())
        assert not audit_c1["matched"]
        assert audit_c1["errors"]["missing_local_fill"] == 1
        assert audit_c1["errors"]["unresolved_intents"] == 1

        # Cycle 2: starts by reconciling Cycle 1's Austin fill (prior cycle reconciles),
        # so another trade is allowed — Austin auto-exit #2 fires (-1 -> 0) and leaves exchange 1 fill ahead AGAIN!
        # Advance cycle bucket so deterministic client_order_id differs cleanly across cycles.
        orig_submit = trader._submit_order_idempotent
        monkeypatch.setattr(
            trader,
            "_submit_order_idempotent",
            lambda **kw: orig_submit(**{**kw, "cycle_bucket": kw["cycle_bucket"] + "-cycle2"}),
        )
        c2 = trader.run_cycle()
        assert c2.fills_reconciled == 1  # Prior cycle reconciled at start of Cycle 2
        assert c2.orders_submitted == 1  # Another trade was allowed!
        assert c2.orders_filled_immediately == 1

        local_fills_c2 = trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0]
        assert len(exchange.fills) == 3
        assert local_fills_c2 == 2  # Still 1 fill behind!
        audit_c2, _ = account_audit.compare(trader.storage.conn, "demo", exchange.evidence())
        assert not audit_c2["matched"]
        assert audit_c2["errors"]["missing_local_fill"] == 1
        assert audit_c2["errors"]["unresolved_intents"] == 1

        # Cycle 3: reconciles Cycle 2's Austin auto-exit; now Austin is flat and a new opening trade is allowed
        c3 = trader.run_cycle()
        assert c3.fills_reconciled == 1
        assert _try_open_next_trade(trader.storage, suffix="after-c3")[1]


def test_post_submit_check_eliminates_austin_auto_exit_lag(tmp_path, monkeypatch):
    """Invoking reconcile_post_submit right after each Austin auto-exit closes the 1-fill lag immediately."""
    exchange = FakeExchange(balance="100.00")
    sleeps: list[float] = []
    with _configure_austin_demo_trader(tmp_path, monkeypatch, exchange=exchange, max_contracts_per_order=1) as trader:
        exchange.seed_short_entry(trader.storage, contracts=2)

        from kalshi_weather import post_submit_check
        post_results = []
        def observe(*args, **kw):
            result = reconcile_post_submit(*args, **kw, sleep=sleeps.append)
            post_results.append(result)
            return result

        monkeypatch.setattr(post_submit_check, "reconcile_post_submit", observe)
        orig_submit = trader._submit_order_idempotent
        def next_bucket(**kw):
            kw["cycle_bucket"] += f"-c{len(post_results)}"
            return orig_submit(**kw)
        monkeypatch.setattr(trader, "_submit_order_idempotent", next_bucket)

        # Cycle 1: Austin auto-exit #1 reconciles immediately post-submit -> zero lag!
        c1 = trader.run_cycle()
        assert c1.orders_submitted == 1
        assert c1.fills_reconciled == 1
        assert len(post_results) == 1
        p1 = post_results[0]
        assert p1.reconciled and not p1.exposure_blocked
        assert p1.fills_new == 1
        assert p1.order_fill_count == D("1")
        assert p1.order_fee_dollars == D("0.02")
        assert p1.order_avg_fill_price == D("0.25")
        assert p1.audit_matched and p1.audit_errors == {}
        assert trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == 2
        audit_c1, _ = account_audit.compare(trader.storage.conn, "demo", exchange.evidence())
        assert audit_c1["matched"] and audit_c1["errors"] == {}

        # Cycle 2 starts caught up and reports only the new Austin exit.
        c2 = trader.run_cycle()
        assert c2.fills_reconciled == 1
        assert c2.orders_submitted == 1
        assert len(post_results) == 2
        p2 = post_results[1]
        assert p2.reconciled and not p2.exposure_blocked
        assert p2.fills_new == 1
        assert p2.audit_matched and p2.audit_errors == {}
        assert trader.storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == 3
        audit_c2, _ = account_audit.compare(trader.storage.conn, "demo", exchange.evidence())
        assert audit_c2["matched"] and audit_c2["errors"] == {}
        assert sleeps == []


# ----------------------------------------------------------------------
# 2. Immediate partial fills (IOC auto-exit multi-fill split & GTC partial) + zero-fill cancel
# ----------------------------------------------------------------------
def test_partial_ioc_auto_exit_multi_fill_preserves_canceled_status_weighted_price_and_fees(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "partial.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=2)
        exchange.next_create_plan.append(
            {
                "order_id": "ord-aus-partial",
                "fill_splits": [
                    (D("0.50"), D("0.24"), D("0.01"), True),
                    (D("0.25"), D("0.26"), D("0.005"), True),
                ],
                "remaining": D("0"),
            }
        )
        coid, ack = _submit_via_storage_and_receipts(
            storage,
            exchange,
            contracts=2,
            yes_price=0.26,
            post_only=False,
            reduce_only=True,
            cycle_bucket="aus-partial",
        )
        assert ack["status"] == "canceled"

        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            client_order_id=coid,
            submit_ack=ack,
            safety_guard=guard,
            sleep=lambda _: None,
        )
        assert res.reconciled and not res.exposure_blocked
        assert res.status == "reconciled"
        assert res.order_status == "canceled"  # Never misclassified as executed!
        assert res.order_fill_count == D("0.75")
        assert res.order_remaining_count == D("0")
        assert res.order_fee_dollars == D("0.015")
        # Weighted avg YES price: (0.50*0.24 + 0.25*0.26) / 0.75 = 0.185 / 0.75 = 0.24667
        assert res.order_avg_fill_price == D("0.24667")
        assert res.fills_new == 2
        assert len(res.order_fills) == 2
        assert res.audit_matched and res.audit_errors == {}

        row = storage.conn.execute(
            "SELECT status, fill_count, remaining_count, avg_fill_price, fee_dollars FROM demo_orders WHERE order_id='ord-aus-partial'"
        ).fetchone()
        assert row["status"] == "canceled"
        assert row["fill_count"] == pytest.approx(0.75)
        assert row["remaining_count"] == 0.0
        assert row["avg_fill_price"] == pytest.approx(0.24667, abs=1e-5)
        assert row["fee_dollars"] == pytest.approx(0.015)

        intent_state = storage.conn.execute(
            "SELECT state FROM order_intents WHERE client_order_id=?", (coid,)
        ).fetchone()[0]
        assert intent_state == "RECONCILED"


def test_immediate_partial_fill_on_gtc_order_remains_resting_with_exact_receipts(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "gtc_partial.sqlite") as storage:
        exchange.next_create_plan.append(
            {
                "order_id": "ord-gtc-part",
                "fill_splits": [(D("1.00"), D("0.25"), D("0.02"), True)],
                "remaining": D("2.00"),
            }
        )
        coid, ack = _submit_via_storage_and_receipts(
            storage,
            exchange,
            contracts=3,
            yes_price=0.25,
            post_only=False,
            reduce_only=False,
            time_in_force="good_till_canceled",
            cycle_bucket="gtc-part",
        )
        assert ack["status"] == "resting"

        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            submit_ack=ack,
            safety_guard=guard,
            sleep=lambda _: None,
        )
        assert res.reconciled and not res.exposure_blocked
        assert res.order_status == "resting"
        assert res.order_fill_count == D("1")
        assert res.order_remaining_count == D("2")
        assert res.order_fee_dollars == D("0.02")
        assert res.order_avg_fill_price == D("0.25")
        assert res.fills_new == 1
        assert len(res.resting_orders) == 1
        assert res.audit_matched
        assert storage.conn.execute(
            "SELECT state FROM order_intents WHERE client_order_id=?", (coid,)
        ).fetchone()[0] == "RECONCILED"


def test_zero_fill_ioc_auto_exit_cancellation_records_cash_observation_and_releases(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "zero_cancel.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=1)
        exchange.next_create_plan.append({"order_id": "ord-aus-zero", "fill_splits": [], "remaining": D("0")})
        coid, ack = _submit_via_storage_and_receipts(
            storage,
            exchange,
            contracts=1,
            yes_price=0.25,
            post_only=False,
            reduce_only=True,
            cycle_bucket="aus-zero",
        )
        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            submit_ack=ack,
            safety_guard=guard,
            sleep=lambda _: None,
        )
        assert res.reconciled and not res.exposure_blocked
        assert res.order_status == "canceled"
        assert res.order_fill_count == D("0")
        assert res.order_fee_dollars == D("0")
        assert res.order_avg_fill_price is None
        assert res.fills_new == 0
        assert res.audit_matched
        assert storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == 1
        assert storage.conn.execute(
            "SELECT COUNT(*) FROM account_cash_observations WHERE kind='cancellation' AND identity='ord-aus-zero'"
        ).fetchone()[0] == 1
        assert _try_open_next_trade(storage, suffix="after-zero-cancel")[1]


# ----------------------------------------------------------------------
# 3. Bounded retries on transient visibility lag & never inferring from order summary
# ----------------------------------------------------------------------
def test_bounded_retry_recovers_after_transient_fill_and_position_lag(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "lag.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=2)
        coid, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )
        # Attempt 1: /portfolio/fills lags (still only has the entry fill, missing exit fill)
        exchange.read_hooks["get_fills"].append([deepcopy(exchange.fills[0])])
        # Attempt 2: /portfolio/fills caught up, but /portfolio/positions lags (still -2 instead of -1)
        exchange.read_hooks["get_positions"].extend(
            [
                exchange._compute_positions(),  # Attempt 1 (fails at fills before positions? No, positions read first)
                [{"ticker": AUSTIN_TICKER, "position_fp": "-2", "market_exposure_dollars": "1.60", "subaccount_number": 0}],
            ]
        )

        sleeps: list[float] = []
        clock = {"t": 0.0}

        def fake_sleep(dt: float) -> None:
            sleeps.append(dt)
            clock["t"] += dt

        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            submit_ack=ack,
            safety_guard=guard,
            bounds=PostSubmitBounds(max_attempts=4, retry_delay_seconds=0.2, max_duration_seconds=2.0),
            monotonic=lambda: clock["t"],
            sleep=fake_sleep,
        )
        assert res.reconciled and not res.exposure_blocked
        assert res.attempts == 3
        assert sleeps == [0.2, 0.2]
        assert res.fills_new == 1
        assert res.audit_matched
        assert storage.conn.execute(
            "SELECT state FROM order_intents WHERE client_order_id=?", (coid,)
        ).fetchone()[0] == "RECONCILED"


def test_never_infers_execution_from_order_summary_when_fill_receipt_absent(tmp_path):
    """Order ack + /portfolio/orders both claim fill_count_fp=1 executed, but /portfolio/fills
    never returns a fill receipt -> MUST NOT fabricate demo_fills and MUST block exposure."""
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "no_infer.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=2)
        exchange.next_create_plan.append({"order_id": "ord-aus-nofill", "omit_fills_from_exchange": True})
        coid, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )
        assert ack["fill_count_fp"] == "1"
        assert ack["status"] == "executed"

        sleeps: list[float] = []
        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            submit_ack=ack,
            safety_guard=guard,
            bounds=PostSubmitBounds(max_attempts=3, retry_delay_seconds=0.1, max_duration_seconds=2.0),
            sleep=sleeps.append,
        )
        assert not res.reconciled
        assert res.exposure_blocked
        assert res.status == "uncertain_partial_visibility"
        assert res.attempts == 3
        assert len(sleeps) == 2
        assert res.blocking_reason is not None

        # Strictly ZERO inferred fills written!
        assert storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == 1
        assert storage.conn.execute(
            "SELECT COUNT(*) FROM demo_fills WHERE order_id='ord-aus-nofill'"
        ).fetchone()[0] == 0
        ord_row = storage.conn.execute(
            "SELECT avg_fill_price, fee_dollars FROM demo_orders WHERE order_id='ord-aus-nofill'"
        ).fetchone()
        assert ord_row["avg_fill_price"] is None
        assert ord_row["fee_dollars"] == 0.0

        # Intent remains SUBMITTED -> blocks opening exposure even on fresh connection (restart)
        assert storage.conn.execute(
            "SELECT state FROM order_intents WHERE client_order_id=?", (coid,)
        ).fetchone()[0] == "SUBMITTED"
        with WeatherStorage(tmp_path / "no_infer.sqlite") as restarted:
            with pytest.raises(RuntimeError, match="Reconcile"):
                _try_open_next_trade(restarted, suffix="blocked-after-restart")

        # SafetyGuard also blocks opening exposure using res.blocking_reason
        with pytest.raises(SafetyViolationError, match="reconciliation failure"):
            guard.check_order_allowed(
                OrderSafetyContext(
                    contracts=1,
                    order_max_loss_dollars=0.78,
                    current_open_exposure_dollars=0.0,
                    orders_placed_last_hour=1,
                    realized_daily_loss_dollars=0.0,
                    is_reduce_only=False,
                    reconciliation_failed_reason=res.blocking_reason,
                )
            )
        # No blind resubmits ever occurred
        assert len(exchange.create_calls) == 1


# ----------------------------------------------------------------------
# 4. Uncertainty blocks subsequent exposure (timeouts, deadline, partial visibility, cash drift)
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "fault,expected_status",
    [
        ("timeout_fills", "uncertain_timeout"),
        ("timeout_orders", "uncertain_timeout"),
        ("timeout_balance", "uncertain_timeout"),
        ("missing_order", "uncertain_partial_visibility"),
        ("partial_fill_visibility", "uncertain_partial_visibility"),
        ("cash_drift", "uncertain_cash_drift"),
        ("foreign_subaccount", "uncertain_mismatch"),
    ],
)
def test_uncertainty_faults_block_subsequent_exposure_and_never_resubmit(
    tmp_path, fault: str, expected_status: str
):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / f"fault_{fault}.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=2)
        coid, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )

        if fault == "timeout_fills":
            exchange.read_hooks["get_fills"] = [TimeoutError("fills timeout")] * 3
        elif fault == "timeout_orders":
            exchange.read_hooks["list_orders_all"] = [TimeoutError("orders timeout")] * 3
        elif fault == "timeout_balance":
            exchange.read_hooks["get_balance"] = [TimeoutError("balance timeout")] * 3
        elif fault == "missing_order":
            exchange.orders = [o for o in exchange.orders if o["client_order_id"] != coid]
            exchange.fills = [f for f in exchange.fills if f["order_id"] != ack["order_id"]]
        elif fault == "partial_fill_visibility":
            # Order reports fill_count_fp=1, but fills page only exposes 0.50
            mutated = deepcopy(exchange.fills)
            mutated[-1]["count_fp"] = "0.50"
            exchange.read_hooks["get_fills"] = [deepcopy(mutated) for _ in range(3)]
        elif fault == "cash_drift":
            # 1st balance read != 2nd balance read on every attempt
            b1 = DemoBalance(float(exchange.balance), 0.0, 1)
            b2 = DemoBalance(float(exchange.balance) - 0.50, 0.0, 2)
            exchange.read_hooks["get_balance"] = [b1, b2, b1, b2, b1, b2]
        elif fault == "foreign_subaccount":
            exchange.fills[-1]["subaccount_number"] = 2

        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            submit_ack=ack,
            safety_guard=guard,
            bounds=PostSubmitBounds(max_attempts=3, retry_delay_seconds=0.05, max_duration_seconds=1.0),
            sleep=lambda _: None,
        )
        assert not res.reconciled
        assert res.exposure_blocked
        assert res.status == expected_status
        assert res.blocking_reason is not None
        assert len(exchange.create_calls) == 1  # Zero blind resubmits!
        assert exchange.cancel_calls == []
        assert exchange.amend_calls == []

        # Opening exposure is blocked in SQLite AND in SafetyGuard
        with pytest.raises(RuntimeError, match="Reconcile"):
            _try_open_next_trade(storage, suffix=fault)
        with pytest.raises(SafetyViolationError, match="reconciliation failure"):
            guard.check_order_allowed(
                OrderSafetyContext(
                    contracts=1,
                    order_max_loss_dollars=0.50,
                    current_open_exposure_dollars=0.0,
                    orders_placed_last_hour=1,
                    realized_daily_loss_dollars=0.0,
                    is_reduce_only=False,
                    reconciliation_failed_reason=res.blocking_reason,
                )
            )
        # Reduce-only emergency risk reduction remains allowed by SafetyGuard
        guard.check_order_allowed(
            OrderSafetyContext(
                contracts=1,
                order_max_loss_dollars=0.0,
                current_open_exposure_dollars=0.0,
                orders_placed_last_hour=1,
                realized_daily_loss_dollars=0.0,
                is_reduce_only=True,
                reconciliation_failed_reason=res.blocking_reason,
            )
        )


def test_max_duration_deadline_stops_bounded_polling_early(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "deadline.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=1)
        _, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )
        exchange.read_hooks["get_fills"] = [TimeoutError("slow")] * 10
        clock = {"t": 0.0}

        def advance_monotonic() -> float:
            # Each check advances virtual clock by 0.6s
            clock["t"] += 0.6
            return clock["t"]

        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            submit_ack=ack,
            safety_guard=guard,
            bounds=PostSubmitBounds(max_attempts=10, retry_delay_seconds=0.25, max_duration_seconds=1.0),
            monotonic=advance_monotonic,
            sleep=lambda _: None,
        )
        assert not res.reconciled and res.exposure_blocked
        assert res.status == "uncertain_timeout"
        assert res.attempts < 10  # Stopped early by max_duration_seconds!


def test_concurrent_new_submission_during_scan_blocks_release(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "concurrent.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=2)
        coid1, ack1 = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True, cycle_bucket="c1"
        )
        injected = {"done": False}

        def second_balance_hook(ex: FakeExchange) -> DemoBalance:
            if not injected["done"]:
                injected["done"] = True
                # Another reduce-only exit arrives while the scan is mid-flight
                storage.create_order_intent(
                    client_order_id="coid-concurrent-exit",
                    trading_env="demo",
                    market_ticker=AUSTIN_TICKER,
                    series_ticker=AUSTIN_SERIES,
                    side="bid",
                    price=0.25,
                    count=1,
                    post_only=False,
                    reduce_only=True,
                    intent_key="concurrent-exit",
                )
            return DemoBalance(float(ex.balance), 0.0, 2)

        exchange.read_hooks["get_balance"] = [
            DemoBalance(float(exchange.balance), 0.0, 1),
            second_balance_hook,
        ]
        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            submit_ack=ack1,
            safety_guard=guard,
            bounds=PostSubmitBounds(max_attempts=1, retry_delay_seconds=0.0, max_duration_seconds=1.0),
            sleep=lambda _: None,
        )
        assert not res.reconciled and res.exposure_blocked
        assert res.status == "uncertain_cash_drift"
        assert storage.conn.execute(
            "SELECT state FROM order_intents WHERE client_order_id=?", (coid1,)
        ).fetchone()[0] == "SUBMITTED"


# ----------------------------------------------------------------------
# 5. Lost acknowledgement (PENDING intent) recovery vs fail-closed
# ----------------------------------------------------------------------
def test_pending_intent_timeout_never_assumes_rejection_and_blocks_without_resubmit(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "pending_lost.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=1)
        coid = "coid-pending-lost"
        storage.create_order_intent(
            client_order_id=coid,
            trading_env="demo",
            market_ticker=AUSTIN_TICKER,
            series_ticker=AUSTIN_SERIES,
            side="bid",
            price=0.25,
            count=1,
            post_only=False,
            reduce_only=True,
            intent_key="pending-lost",
        )
        # Order never appeared on exchange pages -> missing does NOT prove rejection
        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            client_order_id=coid,
            safety_guard=guard,
            bounds=PostSubmitBounds(max_attempts=2, retry_delay_seconds=0.0, max_duration_seconds=1.0),
            sleep=lambda _: None,
        )
        assert not res.reconciled and res.exposure_blocked
        assert res.status == "uncertain_partial_visibility"
        assert len(exchange.create_calls) == 0  # Zero blind resubmits
        assert len(storage.get_pending_order_intents(trading_env="demo")) == 1
        with WeatherStorage(tmp_path / "pending_lost.sqlite") as restarted:
            with pytest.raises(RuntimeError, match="Reconcile"):
                _try_open_next_trade(restarted, suffix="pending-blocked")


def test_pending_intent_recovers_cleanly_when_exchange_returns_full_authenticated_receipts(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "pending_recover.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=1)
        coid = "coid-pending-landed"
        storage.create_order_intent(
            client_order_id=coid,
            trading_env="demo",
            market_ticker=AUSTIN_TICKER,
            series_ticker=AUSTIN_SERIES,
            side="bid",
            price=0.25,
            count=1,
            post_only=False,
            reduce_only=True,
            intent_key="pending-landed",
        )
        # Exchange accepted & filled the order, then the HTTP response timed out before record_create ran
        exchange.next_create_plan.append(
            {"order_id": "ord-aus-landed", "raise_after_apply": TimeoutError("ack dropped")}
        )
        with pytest.raises(TimeoutError):
            exchange.create_order(
                ticker=AUSTIN_TICKER,
                side="bid",
                contracts=1,
                yes_price=0.25,
                post_only=False,
                reduce_only=True,
                client_order_id=coid,
                safety_ctx=OrderSafetyContext(1, 0.0, 0.0, 0, 0.0, is_reduce_only=True),
            )
        assert len(storage.get_pending_order_intents(trading_env="demo")) == 1

        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            client_order_id=coid,
            safety_guard=guard,
            sleep=lambda _: None,
        )
        assert res.reconciled and not res.exposure_blocked
        assert res.order_id == "ord-aus-landed"
        assert res.order_fill_count == D("1")
        assert res.order_fee_dollars == D("0.02")
        assert res.fills_new == 1
        assert res.audit_matched
        assert len(storage.get_pending_order_intents(trading_env="demo")) == 0
        assert storage.conn.execute(
            "SELECT state, order_id FROM order_intents WHERE client_order_id=?", (coid,)
        ).fetchone()[:] == ("RECONCILED", "ord-aus-landed")
        assert len(exchange.create_calls) == 1  # No blind resubmit!


def test_pending_intent_with_conflicting_exchange_terms_stays_pending_and_blocks(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "pending_conflict.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=1)
        coid = "coid-pending-badterms"
        storage.create_order_intent(
            client_order_id=coid,
            trading_env="demo",
            market_ticker=AUSTIN_TICKER,
            series_ticker=AUSTIN_SERIES,
            side="bid",
            price=0.25,
            count=1,
            post_only=False,
            reduce_only=True,
            intent_key="pending-badterms",
        )
        exchange.next_create_plan.append(
            {"order_id": "ord-aus-bad", "raise_after_apply": TimeoutError("ack dropped")}
        )
        with pytest.raises(TimeoutError):
            exchange.create_order(
                ticker=AUSTIN_TICKER,
                side="bid",
                contracts=1,
                yes_price=0.25,
                post_only=False,
                reduce_only=True,
                client_order_id=coid,
                safety_ctx=OrderSafetyContext(1, 0.0, 0.0, 0, 0.0, is_reduce_only=True),
            )
        # Tamper with exchange price vs reserved intent
        exchange.orders[-1]["yes_price_dollars"] = "0.26"

        res = reconcile_post_submit(
            storage,
            exchange,
            trading_env="demo",
            client_order_id=coid,
            safety_guard=guard,
            sleep=lambda _: None,
        )
        assert not res.reconciled and res.exposure_blocked
        assert res.status == "uncertain_mismatch"
        assert len(storage.get_pending_order_intents(trading_env="demo")) == 1
        assert storage.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == 1


# ----------------------------------------------------------------------
# 6. Idempotency across restarts, tamper rejection & historical archive recovery
# ----------------------------------------------------------------------
def test_idempotent_across_repeat_calls_and_restarts_with_zero_double_application(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    db_path = tmp_path / "idempotent.sqlite"

    with WeatherStorage(db_path) as storage:
        exchange.seed_short_entry(storage, contracts=2)
        coid, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )
        r1 = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert r1.reconciled and r1.fills_new == 1 and r1.orders_updated == 1

        # Second call in same process: zero new rows, exact same totals
        r2 = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert r2.reconciled and not r2.exposure_blocked
        assert r2.fills_new == 0
        assert r2.settlements_new == 0
        assert r2.orders_updated == 0
        assert r2.order_fill_count == r1.order_fill_count
        assert r2.order_fee_dollars == r1.order_fee_dollars
        assert r2.order_avg_fill_price == r1.order_avg_fill_price

    # Simulated process restart: reopen fresh WeatherStorage against the same ledger
    with WeatherStorage(db_path) as restarted:
        r3 = reconcile_post_submit(
            restarted,
            exchange,
            trading_env="demo",
            client_order_id=coid,
            order_id=ack["order_id"],
            safety_guard=guard,
            sleep=lambda _: None,
        )
        assert r3.reconciled and not r3.exposure_blocked
        assert r3.fills_new == 0
        assert r3.settlements_new == 0
        assert r3.orders_updated == 0
        assert restarted.conn.execute("SELECT COUNT(*) FROM demo_fills").fetchone()[0] == 2
        assert r3.audit_matched

        # Mutating an already-stored fill receipt MUST fail closed and never overwrite
        exchange.fills[-1]["fee_cost"] = "0.05"
        exchange.orders[-1]["taker_fees_dollars"] = "0.05"
        r4 = reconcile_post_submit(
            restarted,
            exchange,
            trading_env="demo",
            client_order_id=coid,
            order_id=ack["order_id"],
            safety_guard=guard,
            sleep=lambda _: None,
        )
        assert not r4.reconciled and r4.exposure_blocked
        assert r4.status == "uncertain_mismatch"
        assert r4.attempts == 1  # Non-retryable tamper fails immediately
        stored_fee = restarted.conn.execute(
            "SELECT fee_dollars FROM demo_fills WHERE order_id=?", (ack["order_id"],)
        ).fetchone()[0]
        assert stored_fee == pytest.approx(0.02)


def test_ack_fill_count_regression_is_rejected(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "regress.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=2)
        _, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )
        # Exchange order/fills silently shrink below the acknowledged fill_count=1
        exchange.orders[-1]["fill_count_fp"] = "0.50"
        exchange.orders[-1]["status"] = "canceled"
        exchange.orders[-1]["taker_fill_cost_dollars"] = "0.125"
        exchange.orders[-1]["taker_fees_dollars"] = "0.01"
        exchange.fills[-1]["count_fp"] = "0.50"
        exchange.fills[-1]["fee_cost"] = "0.01"

        res = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert not res.reconciled and res.exposure_blocked
        assert res.status == "uncertain_mismatch"


def test_historical_archive_tier_recovery_and_tier_disagreement_rejection(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "archive.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=2)
        _, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )
        # Move older entry order + entry fill into historical archive tier
        exchange.archive_orders.append(exchange.orders.pop(0))
        exchange.archive_fills.append(exchange.fills.pop(0))

        r_ok = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert r_ok.reconciled and not r_ok.exposure_blocked
        assert r_ok.fills_new == 1
        assert r_ok.audit_matched

        # Now inject a conflicting duplicate across active + archive tiers -> must fail closed
        conflicting = deepcopy(exchange.fills[0])
        conflicting["fee_cost"] = "0.99"
        exchange.archive_fills.append(conflicting)
        r_bad = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert not r_bad.reconciled and r_bad.exposure_blocked
        assert r_bad.status == "uncertain_mismatch"


# ----------------------------------------------------------------------
# 7. Safety invariants & helper validation
# ----------------------------------------------------------------------
def test_safety_checks_remain_intact_venue_lock_kill_switch_and_bounds(tmp_path):
    guard = _make_guard(tmp_path)
    bad_exchange = FakeExchange(
        balance="100.00",
        base_url="https://api.elections.kalshi.com/trade-api/v2",
        safety_guard=guard,
    )
    with WeatherStorage(tmp_path / "safety.sqlite") as storage:
        with pytest.raises(SafetyViolationError):
            reconcile_post_submit(
                storage,
                bad_exchange,
                trading_env="demo",
                client_order_id="any",
                safety_guard=guard,
            )

        with pytest.raises(ValueError, match="Unsupported trading_env"):
            reconcile_post_submit(
                storage,
                FakeExchange(balance="100.00"),
                trading_env="staging",
                client_order_id="any",
            )

        # Kill switch engaged still blocks new orders even after a clean post-submit reconcile
        ks_guard = _make_guard(tmp_path, kill_switch=True)
        ex = FakeExchange(balance="100.00", safety_guard=ks_guard)
        ex.seed_short_entry(storage, contracts=1)
        # Reconcile an existing order read-only while kill switch is engaged
        r = reconcile_post_submit(
            storage,
            ex,
            trading_env="demo",
            client_order_id="coid-aus-entry",
            order_id="ord-aus-entry",
            safety_guard=ks_guard,
        )
        assert r.reconciled
        with pytest.raises(SafetyViolationError, match="Kill switch"):
            ks_guard.check_order_allowed(
                OrderSafetyContext(
                    contracts=1,
                    order_max_loss_dollars=0.50,
                    current_open_exposure_dollars=0.0,
                    orders_placed_last_hour=0,
                    realized_daily_loss_dollars=0.0,
                    is_reduce_only=False,
                    reconciliation_failed_reason=r.blocking_reason,
                )
            )

    # Invalid bounds rejected
    for kwargs in (
        {"max_attempts": 0},
        {"max_attempts": 21},
        {"retry_delay_seconds": -0.1},
        {"retry_delay_seconds": float("nan")},
        {"max_duration_seconds": -1.0},
        {"max_duration_seconds": float("inf")},
        {"fills_limit": 0},
    ):
        with pytest.raises(ValueError):
            PostSubmitBounds(**kwargs)


def test_should_reconcile_post_submit_classification():
    assert should_reconcile_post_submit(post_only=False, reduce_only=True)
    assert should_reconcile_post_submit(post_only=False, reduce_only=False)
    assert should_reconcile_post_submit(
        post_only=True, reduce_only=False, submit_error=TimeoutError("lost")
    )
    assert should_reconcile_post_submit(
        post_only=True,
        reduce_only=False,
        submit_ack={"fill_count_fp": "1", "remaining_count_fp": "0", "status": "executed"},
    )
    assert not should_reconcile_post_submit(
        post_only=True,
        reduce_only=False,
        submit_ack={"fill_count_fp": "0", "remaining_count_fp": "2", "status": "resting"},
    )


def test_realized_fifo_pnl_updates_immediately_after_auto_exit_and_never_doubles_on_restart(tmp_path):
    """Closing a short Austin position at a loss updates FIFO daily PnL immediately, with zero double-counting."""
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    db_path = tmp_path / "fifo_pnl.sqlite"

    with WeatherStorage(db_path) as storage:
        # Short 1 contract at YES=$0.20 (collected $0.20 / risked $0.80); exit buys YES at $0.85 + $0.02 fee => -$0.67 PnL
        exchange.seed_short_entry(storage, contracts=1, yes_price="0.20", fee="0.00")
        exchange.next_create_plan.append(
            {
                "order_id": "ord-aus-loss-exit",
                "fill_splits": [(D("1"), D("0.85"), D("0.02"), True)],
                "remaining": D("0"),
                "created_time": T1,
            }
        )
        _, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.85, post_only=False, reduce_only=True
        )
        # Before post-submit check: lag hides the realized loss!
        assert storage.realized_fill_pnl_today_dollars(trading_env="demo", today_utc="2026-12-16") == 0.0

        r1 = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert r1.reconciled and r1.fills_new == 1
        pnl_after = storage.realized_fill_pnl_today_dollars(trading_env="demo", today_utc="2026-12-16")
        assert pnl_after == pytest.approx(-0.67, abs=1e-4)

    with WeatherStorage(db_path) as restarted:
        r2 = reconcile_post_submit(
            restarted, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert r2.reconciled and r2.fills_new == 0
        assert restarted.realized_fill_pnl_today_dollars(trading_env="demo", today_utc="2026-12-16") == pytest.approx(
            -0.67, abs=1e-4
        )


def test_immediate_taker_entry_with_prior_settlement_is_idempotent_and_client_none_fails_closed(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "taker_settle.sqlite") as storage:
        # Prior settled Austin contract on account
        exchange.seed_short_entry(
            storage, ticker=OTHER_TICKER, series_ticker="KXHIGHNY", contracts=1, yes_price="0.20",
            order_id="ord-settled", client_order_id="coid-settled", fill_id="fill-settled",
        )
        exchange.settlements.append(
            {
                "ticker": OTHER_TICKER,
                "event_ticker": "KXHIGHNY-26DEC17",
                "market_result": "no",
                "yes_count_fp": "0",
                "no_count_fp": "1",
                "yes_total_cost_dollars": "0",
                "no_total_cost_dollars": "0.80",
                "revenue_dollars": "1.00",
                "fee_cost": "0",
                "settled_time": T1,
                "subaccount_number": 0,
            }
        )
        exchange.balance += D("1.00")

        coid, ack = _submit_via_storage_and_receipts(
            storage,
            exchange,
            ticker=AUSTIN_TICKER,
            series_ticker=AUSTIN_SERIES,
            side="bid",
            contracts=1,
            yes_price=0.75,
            post_only=False,
            reduce_only=False,
            cycle_bucket="taker-entry",
        )
        r1 = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert r1.reconciled and r1.fills_new == 1 and r1.settlements_new == 1 and r1.audit_matched

        r2 = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard, sleep=lambda _: None
        )
        assert r2.reconciled and r2.fills_new == 0 and r2.settlements_new == 0 and r2.orders_updated == 0

        r_none = reconcile_post_submit(
            storage, None, trading_env="demo", client_order_id=coid, order_id=ack["order_id"]
        )
        assert not r_none.reconciled and r_none.exposure_blocked and r_none.status == "uncertain_error"



def test_late_complete_readback_leaves_exit_reserved(tmp_path):
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "late.sqlite") as storage:
        exchange.seed_short_entry(storage, contracts=1)
        _, ack = _submit_via_storage_and_receipts(
            storage, exchange, contracts=1, yes_price=0.25, post_only=False, reduce_only=True
        )
        ticks = iter([0.0, 0.0])
        result = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack, safety_guard=guard,
            bounds=PostSubmitBounds(max_attempts=1, max_duration_seconds=1.0),
            monotonic=lambda: next(ticks, 2.0),
        )
        assert result.status == "uncertain_timeout" and result.exposure_blocked
        assert not result.reconciled
        assert order_transitions.awaiting_account(storage.conn, "demo")


def test_kalshi_v2_ask_fill_with_outcome_side_no_and_action_sell_reconciles(tmp_path):
    """Real Kalshi Production V2 ask fills return book_side='ask', outcome_side='no', side='no', action='sell'."""
    guard = _make_guard(tmp_path)
    exchange = FakeExchange(balance="100.00", safety_guard=guard)
    with WeatherStorage(tmp_path / "v2_ask.sqlite") as storage:
        # Open long YES position first
        coid_buy, ack_buy = _submit_via_storage_and_receipts(
            storage, exchange, side="bid", contracts=2, yes_price=0.45,
            post_only=False, reduce_only=False, cycle_bucket="v2-buy",
        )
        exchange.fills[-1]["outcome_side"] = "yes"
        r_buy = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack_buy, safety_guard=guard, sleep=lambda _: None
        )
        assert r_buy.reconciled and r_buy.audit_matched

        # Reduce-only sell (book_side='ask') formatted like live Kalshi Production V2
        coid_sell, ack_sell = _submit_via_storage_and_receipts(
            storage, exchange, side="ask", contracts=1, yes_price=0.43,
            post_only=False, reduce_only=True, cycle_bucket="v2-sell",
        )
        exchange.fills[-1]["side"] = "no"
        exchange.fills[-1]["outcome_side"] = "no"
        exchange.fills[-1]["action"] = "sell"
        r_sell = reconcile_post_submit(
            storage, exchange, trading_env="demo", submit_ack=ack_sell, safety_guard=guard, sleep=lambda _: None
        )
        assert r_sell.reconciled and not r_sell.exposure_blocked and r_sell.audit_matched

        # Corrupted outcome_side conflicting with book_side must still fail closed
        exchange.fills[-1]["outcome_side"] = "yes"
        r_bad = reconcile_post_submit(
            storage, exchange, trading_env="demo", client_order_id=coid_sell, safety_guard=guard, sleep=lambda _: None
        )
        assert not r_bad.reconciled and r_bad.exposure_blocked and r_bad.status == "uncertain_mismatch"
