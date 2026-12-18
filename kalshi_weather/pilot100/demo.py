"""Isolated pilot execution controls. PilotTrader itself accepts only the demo venue."""
from dataclasses import replace
from datetime import datetime, timezone
from time import monotonic
from decimal import Decimal as D, InvalidOperation
import json
import logging
import time

logger = logging.getLogger(__name__)

from kalshi_weather import demo_cancellations, order_receipts, order_transitions
from kalshi_weather.config import DEFAULT_DEMO_TRADING_BASE_URL
from kalshi_weather.demo_trader import DemoTrader
from kalshi_weather.safety import EmergencyCancelResult, SafetyViolationError, is_kill_switch_engaged
from kalshi_weather.stations import build_target_key, is_celsius_contract
from kalshi_weather.strategy import get_station_region
from . import deadlines, freshness, order_history, worker
from .checks import config_issues
from .partitions import complete_temperature
from .policy import LIMITS, entry_block, strategy


def demo_settings(source, db_path):
    """Build an in-memory profile without touching any env files or disabling stops."""
    if (source.safety.trading_env != "demo" or source.safety.live_production_confirmation.strip()
            or source.trading_base_url != DEFAULT_DEMO_TRADING_BASE_URL):
        raise SafetyViolationError("Pilot requires an unarmed demo account")
    old = source.safety
    safety = old.model_copy(update=dict(
        max_contracts_per_order=1, max_single_market_exposure_dollars=min(
            old.max_single_market_exposure_dollars or 1, LIMITS.market),
        max_open_exposure_dollars=min(old.max_open_exposure_dollars, LIMITS.open_risk),
        max_daily_loss_dollars=min(old.max_daily_loss_dollars, LIMITS.daily_loss),
        max_orders_per_hour=min(old.max_orders_per_hour, LIMITS.hourly),
        min_cash_reserve_dollars=max(old.min_cash_reserve_dollars, LIMITS.bankroll-LIMITS.total_loss)))
    if (db_path.resolve() == source.db_path.resolve()
            or (db_path.exists() and source.db_path.exists() and db_path.samefile(source.db_path))):
        raise SafetyViolationError("Pilot requires an isolated ledger")
    return source.model_copy(update=dict(db_path=db_path, safety=safety, strategy=strategy()))


def require(condition, message):
    if not condition:
        raise SafetyViolationError(message)


def _amount(row, field):
    """A missing or malformed amount must never turn into a zero charge."""
    try:
        value = D(str(row[field]))
    except (KeyError, InvalidOperation) as exc:
        raise SafetyViolationError(f"Invalid amount {field}") from exc
    require(value.is_finite() and value >= 0, f"Invalid amount {field}")
    return value


class PilotTrader(DemoTrader):
    """Use the existing pricing, intent, safety, order and reconciliation paths on demo only."""
    settlement_only = True
    # Preserve frozen pilot100 lockbox / cutoff replay invariants independently of live guards.
    _enforce_d0_obs_freshness = False
    _enforce_rolling_mid_window = False
    # Local refresh-to-dispatch budget. Network and matching latency are additional.
    refresh_budget_seconds = 2.0

    _profile_issues = staticmethod(config_issues)
    _venue = DEFAULT_DEMO_TRADING_BASE_URL
    _environment = "demo"

    @property
    def _max_size(self):
        return self.settings.safety.max_contracts_per_order if self._environment == "production" else 1

    def _bound_client(self):
        return (self._trading_env == self._environment and self.demo_client is not None
                and self.demo_client.base_url == self._venue)

    def __init__(self, settings, *, require_stream=False):
        require(not self._profile_issues(settings) and settings.trading_base_url == self._venue,
                "Unsafe pilot settings")
        require(type(require_stream) is bool, "Invalid stream requirement")
        super().__init__(settings)
        if require_stream and not self._stream_required:
            # Operational protection is independent of the frozen signal profile.
            self._stream_required = True
            self._init_ws_supervisor()
        self._ready = False
        self._worker_path = worker.identity_path(self.demo_client)
        self._snapshot = self._dispatch = None
        self._risk = {}
        self._cycle_terms = {}
        self._cycle_weather = {}
        self._execution_history = {}
        self._pricing_cutoff = None
        self._cash = self._settled = self._gross = D(0)

    def _price_weather_events(self, weather, demo_markets_by_series, series_fee_map):
        self._pricing_cutoff = weather.cutoff
        try:
            return super()._price_weather_events(weather, demo_markets_by_series, series_fee_map)
        finally:
            self._pricing_cutoff = None

    def _accept_temperature_event(self, series, event, day, mapping, markets):
        """Never price a partial event or normalize an incomplete set of books."""
        if not super()._accept_temperature_event(series, event, day, mapping, markets):
            return False
        names, meta, terms = [], {}, {}
        try:
            for m in markets:
                tk = m["ticker"]
                if (m["event_ticker"] != event or m["status"] != "active"
                        or not 0 <= D(str(m["yes_bid_dollars"])) < D(str(m["yes_ask_dollars"])) <= 1):
                    return False
                names.append(tk)
                meta[tk] = dict(m, series_ticker=series, target_date_lst=day,
                                station_icao=mapping["icao_station"], timezone=mapping["timezone"],
                                floor_strike=m.get("floor_strike"), cap_strike=m.get("cap_strike"))
                terms[tk] = self._contract_terms(m)
        except (KeyError, InvalidOperation, ValueError, TypeError, AttributeError):
            return False
        if not complete_temperature(names, meta) or len({v[-1] for v in terms.values()}) != 1:
            return False
        station, zone = mapping["icao_station"], mapping["timezone"]
        cutoff = self._pricing_cutoff or datetime.now(timezone.utc)
        valid_until = freshness.station_valid_until(
            self.storage.conn, station, day, self.settings.safety, cutoff,
        )
        if valid_until is None:
            return False
        self._cycle_weather.update(dict.fromkeys(names, (station, zone, day, valid_until)))
        self._cycle_terms.update(terms)
        return True

    @staticmethod
    def _contract_terms(m):
        if is_celsius_contract(m["ticker"], m):
            raise ValueError("Unsupported Celsius contract")
        close = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00"))
        if close.tzinfo is None:
            raise ValueError("Missing close timezone")
        return (m["event_ticker"], m["strike_type"], m.get("floor_strike"), m.get("cap_strike"),
                D(str(m["yes_bid_dollars"])), D(str(m["yes_ask_dollars"])), close)

    def run_cycle(self):
        self._ready = False
        self._snapshot = None
        # Stopping the account must work even when another cycle owns the lock.
        engaged, reason = is_kill_switch_engaged(self.settings.safety)
        if engaged:
            stop = self.cancel_all_resting_orders(reason=reason)
            require(not stop.failed, "Pilot halted. Resting orders may remain.")
            raise SafetyViolationError("Kill switch engaged. " + reason)
        with worker.cycle(self._worker_path):
            return self._run_owned_cycle()

    def _run_owned_cycle(self):
        """The parent logs individual submission errors. Never sleep through an ambiguous POST."""
        self._cycle_terms = {}
        self._cycle_weather = {}
        try:
            summary = super().run_cycle()
            require(self._ready and self._last_reconciliation_ok
                    and not self.storage.get_pending_order_intents(trading_env=self._trading_env),
                    "Pilot cycle ended with uncertain account or order state")
            return summary
        except Exception as cause:
            logger.error("Pilot cycle interrupted (%s): %s", type(cause).__name__, cause)
            self._ready = False
            try:
                stop = self.cancel_all_resting_orders(reason="Pilot cycle interrupted")
            except Exception as cancel_error:
                raise SafetyViolationError("Pilot halted. Cannot verify emergency cancellation.") from cancel_error
            if stop.failed:
                raise SafetyViolationError("Pilot halted. Resting orders may remain.") from cause
            raise
        finally:
            self._cycle_terms.clear()
            self._cycle_weather.clear()

    def _region(self, ticker):
        target = build_target_key(ticker.split("-")[0], {"ticker": ticker})
        mapping = self.storage.get_station_mapping_by_target(target)
        require(mapping and mapping.get("icao_station"), "Unknown station")
        return get_station_region(mapping["icao_station"])

    def cancel_all_resting_orders(self, *, reason="emergency"):
        """The parent can invoke this before reconciliation. Never cancel a foreign order."""
        self._ready = False
        client = self.demo_client
        require(self._bound_client(),
                "Demo lock changed")
        self._snapshot = None
        try:
            worker.revoke(self._worker_path)
            coordination_error = None
        except (OSError, worker.WorkerConflict) as exc:
            # Even a missing coordination file cannot block emergency deletes.
            coordination_error = str(exc)
        owned = {row["client_order_id"]: row for row in self.storage.conn.execute(
            "SELECT * FROM order_intents WHERE trading_env=? AND intent_key LIKE '%-pilot100'", (self._trading_env,))}

        def ours():
            result = {}
            for order in client.list_orders(status="resting"):
                intent = owned.get(order.get("client_order_id"))
                if (intent and order["ticker"] == intent["market_ticker"]
                        and (order["order_id"] == intent["order_id"]
                             or (intent["state"] == "PENDING" and not intent["order_id"]))):
                    result[order["order_id"]] = order
            return result

        pending = ours()
        errors, sent = ([coordination_error] if coordination_error else []), set()
        for oid, order in pending.items():
            try:
                order_receipts.cancel_observed(client, order, emergency=True)
                sent.add(oid)
            except Exception as exc:
                errors.append(str(exc))
        remaining = ours()
        for delay in (0.2, 0.4, 0.8):
            if not sent.intersection(remaining):
                break
            time.sleep(delay)
            remaining = ours()
        confirmed = sent.difference(remaining)
        # A verified full reduction plus a fresh empty readback removes the watch.
        # Otherwise stopping the supervisor sends a second DELETE for the same order.
        if self.ws_supervisor is not None:
            for oid in confirmed:
                self.ws_supervisor.unregister_resting_order(oid)
        return EmergencyCancelResult(reason=reason, attempted=len(pending), canceled=len(confirmed),
                                     failed=len(set(pending).union(remaining)-confirmed),
                                     order_ids_canceled=tuple(sorted(confirmed)), errors=tuple(errors))

    def _validate_account_rows(self, positions, resting, fills, settlements):
        super()._validate_account_rows(positions, resting, fills, settlements)
        for page in (positions, resting, fills, settlements):
            for item in page:
                sub = item.get("subaccount_number", 0)
                require(type(sub) is int and sub == 0, "Unexpected pilot subaccount")
        # This isolated, settlement-only pilot has at most one open NO order or position per ticker.
        # Check raw pages before INSERT OR IGNORE or normalization can hide corrections.
        costs, counts, current = {}, {}, {}
        for f in fills:
            tk = f["ticker"]
            count, yes, no = (_amount(f, key) for key in
                              ("count_fp", "yes_price_dollars", "no_price_dollars"))
            require(f.get("book_side") == "ask" and f.get("is_taker") is False
                    and _amount(f, "fee_cost") == 0 and 0 < count <= self._max_size and yes + no == 1,
                    "Unknown fill or unexpected fee")
            current[f["fill_id"]] = (f["order_id"], tk, count, yes, f.get("created_time"))
            costs[tk] = costs.get(tk, D(0)) + count * no
            counts[tk] = counts.get(tk, D(0)) + count
        for prior in self.storage.conn.execute("SELECT * FROM demo_fills WHERE trading_env=?", (self._trading_env,)):
            require(current.get(prior["fill_id"]) == (
                prior["order_id"], prior["market_ticker"], D(str(prior["count"])),
                D(str(prior["yes_price"])), json.loads(prior["raw_json"]).get("created_time")),
                "Missing or changed pilot fill")
        history = {}
        for s in settlements:
            tk = s["ticker"]
            count = _amount(s, "no_count_fp")
            result = s.get("market_result")
            require(result in ("yes", "no") and _amount(s, "fee_cost") == 0
                    and _amount(s, "yes_count_fp") == _amount(s, "yes_total_cost_dollars") == 0
                    and 0 < count <= self._max_size and count == counts.get(tk)
                    and _amount(s, "no_total_cost_dollars") == costs.get(tk)
                    and _amount(s, "revenue_dollars") == (count if result == "no" else 0),
                    "Invalid settlement amounts")
            history[tk] = (result, s.get("settled_time"))
        for prior in self.storage.conn.execute("SELECT * FROM demo_settlements WHERE trading_env=?", (self._trading_env,)):
            require(history.get(prior["market_ticker"]) == (prior["market_result"], prior["settled_time"]),
                    "Missing or changed pilot settlement")

        # Include full history in the same timed account read as the working book.
        # Do not resolve a lost acknowledgment until every raw page has passed.
        recorded = {r[0] for r in self.storage.conn.execute(
            "SELECT order_id FROM demo_orders WHERE trading_env=?", (self._trading_env,))}
        if self._trading_env == "demo":
            recorded.update(demo_cancellations.expected(self.storage.conn))
        exchange = order_transitions.with_archive(self.demo_client, "orders",
            self.demo_client.list_orders(status=None), recorded)
        self._execution_history, recovered = order_history.validate(
            self.storage.conn, exchange, resting, fills, settlements, datetime.now(timezone.utc), env=self._trading_env)
        expected = {tk:-n for tk,n in counts.items() if tk not in history}
        actual = {p["ticker"]: D(p["position_fp"]) for p in positions if D(p["position_fp"])}
        require(expected == actual, "Position mismatch")
        if self._trading_env == "demo":
            demo_cancellations.observe(self.storage.conn, exchange)
        if recovered:
            count = self._reconcile_pending_order_intents(
                resting_orders=[], all_recent_orders=recovered, norm_fills=[])
            require(count == len(recovered), "Unresolved intent after cancellation")
        return exchange

    def _gross_loss_on_receipt(self, settlements, now):
        """Charge a loss to both affected UTC budgets but debit settled equity once.

        On a legacy ledger with no first-seen times, conservatively use the first
        verified reconciliation. Re-reading the same result cannot move its date.
        """
        db = self.storage.conn
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS pilot100_settlement_receipts(
                market_ticker TEXT PRIMARY KEY, settled_at TEXT NOT NULL,
                first_received_at TEXT NOT NULL, net_dollars TEXT NOT NULL)""")
            db.executemany("""INSERT INTO pilot100_settlement_receipts
                (market_ticker,settled_at,first_received_at,net_dollars) VALUES(?,?,?,?)
                ON CONFLICT(market_ticker) DO NOTHING""",
                [(tk,when.isoformat(),now.isoformat(),str(pnl))
                 for tk,(when,pnl) in settlements.items()])
            gross = D(0)
            for tk, settled_at, first, net in db.execute(
                "SELECT market_ticker,settled_at,first_received_at,net_dollars FROM pilot100_settlement_receipts"
            ):
                require(tk in settlements, "Missing pilot settlement receipt history")
                when, pnl = settlements[tk]
                try:
                    received = datetime.fromisoformat(first)
                except (ValueError, TypeError) as exc:
                    raise SafetyViolationError("Invalid pilot receipt time") from exc
                require(when.isoformat() == settled_at and str(pnl) == net and received.tzinfo is not None
                        and when <= received <= now, "Changed or invalid pilot settlement receipt")
                if now.date() in (when.date(), received.astimezone(timezone.utc).date()):
                    gross += max(D(0), -pnl)
            return gross

    def _reconcile_account(self):
        self._ready = False
        self._snapshot = None
        with worker.exclusive(self._worker_path, self.storage.conn) as check:
            result = self._read_pilot_account()
            self._snapshot = check()
            self._ready = True
            return result

    def _read_pilot_account(self):
        client, db = self.demo_client, self.storage.conn
        require(not self._profile_issues(self.settings) and self._bound_client(), "Demo lock or limits changed")
        try:
            result = super()._reconcile_account()
            by_id = self._execution_history
        finally:
            self._execution_history = {}
        intents = {r["client_order_id"]: dict(r) for r in db.execute(
            "SELECT * FROM order_intents WHERE trading_env=?", (self._trading_env,))}
        authorized = deadlines.read(db)
        exchange = by_id.values()
        require(self._last_reconciliation_ok,
                f"Incomplete demo reconciliation. {self._last_reconciliation_error}")
        cash, value, positions, resting, _, _ = result
        if not intents:
            require(cash == LIMITS.bankroll and value == 0 and not positions and not resting,
                    "Start with an isolated, flat $100 demo account")
        require({o["order_id"] for o in resting} ==
                {o["order_id"] for o in exchange if o["status"] == "resting"}, "Resting book changed")
        quantities = {}
        for f in db.execute("SELECT * FROM demo_fills WHERE trading_env=?", (self._trading_env,)):
            raw = json.loads(f["raw_json"])
            oid = f["order_id"]
            require(oid in by_id and raw.get("is_taker") is False and raw.get("book_side") == "ask"
                    and f["market_ticker"] == by_id[oid]["ticker"]
                    and D(str(f["yes_price"])) == D(by_id[oid]["yes_price_dollars"])
                    and f["fee_dollars"] == 0 and f["count"] > 0, "Unknown fill or unexpected fee")
            quantities[oid] = quantities.get(oid, D(0)) + D(str(f["count"]))
        now = datetime.now(timezone.utc)
        self._gross = D(0)
        self._settled = D(LIMITS.bankroll)
        settled = {}
        settlement_times = {}
        for row in db.execute("SELECT * FROM demo_settlements WHERE trading_env=?", (self._trading_env,)):
            pnl = D(str(row["net_pnl_dollars"]))
            require(row["yes_count"] == 0 and 0 < row["no_count"] <= self._max_size
                    and row["fee_cost_dollars"] == 0 and row["settled_time"], "Invalid settlement")
            settled[row["market_ticker"]] = D(str(row["no_count"]))
            self._settled += pnl
            try:
                stamp = datetime.fromisoformat(row["settled_time"].replace("Z", "+00:00"))
                require(stamp.tzinfo is not None, "Invalid settlement timestamp")
                stamp = stamp.astimezone(timezone.utc)
            except (TypeError, ValueError, AttributeError, OverflowError) as exc:
                raise SafetyViolationError("Invalid settlement timestamp") from exc
            require(stamp <= now, "Invalid settlement in future")
            settlement_times[row["market_ticker"]] = (stamp, pnl)
        reported_cash = D(str(cash))
        self._risk = {}
        expected = {}
        filled_cost = D(0)
        closed = {}
        for o in exchange:
            i = intents[o["client_order_id"]]
            tk = i["market_ticker"]
            require(o["ticker"] == tk and o["order_id"] == i["order_id"] and o["book_side"] == "ask"
                    and D(o["yes_price_dollars"]) == D(str(i["price"]))
                    and i["side"] == "ask" and 1 <= i["count"] <= self._max_size
                    and D(o["initial_count_fp"]) == i["count"] and i["post_only"] and not i["reduce_only"]
                    and o["status"] in ("resting", "canceled", "executed"), "Unexpected order")
            filled, rem = D(o["fill_count_fp"]), D(o["remaining_count_fp"])
            require(filled == quantities.get(o["order_id"], 0), "Fill quantity mismatch")
            require(0 <= filled <= filled+rem <= i["count"] and (rem > 0) == (o["status"] == "resting")
                    and (o["status"] == "canceled" or filled+rem == i["count"]),
                    "Invalid exchange quantity")
            if tk in settled:
                require(not rem, "Resting order after settlement")
                closed[tk] = closed.get(tk, D(0)) + filled
            elif filled + rem:
                require(tk not in self._risk, "Duplicate market exposure")
                self._risk[tk] = (1-D(str(i["price"]))) * (filled+rem)
                if filled:
                    expected[tk] = -filled
                    filled_cost += (1-D(str(i["price"]))) * filled
        actual = {p["ticker"]: D(p["position_fp"]) for p in positions if D(p["position_fp"])}
        require(expected == actual, "Position mismatch")
        require(closed == settled, "Settlement mismatch")
        risk = sum(self._risk.values(), D(0))
        # Kalshi V2 /portfolio/balance reports settled cash excluding resting order
        # collateral (`settled - filled_cost`), while some fixtures withhold resting
        # collateral (`settled - risk`). Accept only exact matches and always reserve
        # full `risk` locally in `self._cash`.
        if self._trading_env == "production":
            delta_gross = reported_cash - (self._settled - filled_cost)
            delta_net = reported_cash - (self._settled - risk)
            require(
                abs(delta_gross) < D(".0001") or abs(delta_net) < D(".0001"),
                f"Cash mismatch (delta_gross={delta_gross}, delta_net={delta_net})",
            )
        else:
            require(abs(reported_cash - (self._settled - filled_cost)) < D(".0001"), "Cash mismatch")
        self._gross = self._gross_loss_on_receipt(settlement_times, now)
        self._cash = self._settled - risk
        limits = self.settings.safety
        require(self._cash >= D(str(limits.min_cash_reserve_dollars)), "Experiment floor or cash reserve")
        require(risk <= D(str(limits.max_open_exposure_dollars))
                and all(0 <= amount <= D(str(limits.max_single_market_exposure_dollars))
                        for amount in self._risk.values()), "Existing exposure exceeds limits")
        if self._environment == "demo":
            require(self._gross < D(str(limits.max_daily_loss_dollars))
                and self._gross + risk <= D(str(limits.max_daily_loss_dollars)), "Daily loss budget")
        if self._environment == "demo" and risk > LIMITS.region:
            regional = {}
            for tk, amount in self._risk.items():
                region = self._region(tk)
                regional[region] = regional.get(region, D(0)) + amount
                require(regional[region] <= LIMITS.region, "Existing regional exposure exceeds limit")
        verified_at = datetime.now(timezone.utc)
        for active in resting:
            oid = active["order_id"]
            full = by_id[oid]
            cid = full["client_order_id"]
            intent = intents[cid]
            for page in (full, active):
                deadlines.check_resting(page, cid=cid, oid=oid, ticker=intent["market_ticker"],
                    price=D(str(intent["price"])), filled=quantities.get(oid, D(0)),
                    expected=authorized.get(cid), now=verified_at, contracts=intent["count"])
        if self._stream_required:
            require(self.ws_supervisor is not None, "Pilot stream unavailable")
            self.ws_supervisor.protection.require_account()
            # Recover only orders validated on both pages against durable intents,
            # deadlines and the complete account ledger above.
            for active in resting:
                self._watch_verified_order(active["order_id"], active["ticker"], active["yes_price_dollars"],
                                           order_receipts.quantity(active, "remaining_count"))
            current = {o["order_id"] for o in resting}
            for oid in self.ws_supervisor.toxic_watcher.watched_order_ids() - current:
                self.ws_supervisor.unregister_resting_order(oid)
        return result

    def _watch_verified_order(self, oid, tk, px, remaining):
        from kalshi_weather.kalshi_ws import RestingOrderWatch
        guard = self.ws_supervisor
        require(guard is not None, "Pilot stream unavailable")
        prior = next((w for w in guard.toxic_watcher.watches() if w.order_id == oid), None)
        if prior is None:
            # No fair value is inferred on restart. The next weather update
            # replaces this neutral value before evaluating the order's edge.
            guard.register_resting_order(RestingOrderWatch(oid, tk, "ask", float(px), float(px),
                                                          remaining_contracts=remaining))
        elif prior.remaining_contracts != remaining:
            guard.register_resting_order(replace(prior, remaining_contracts=remaining))
        guard.require_healthy(tk)
        require(oid in guard.toxic_watcher.watched_order_ids(), "Missing pilot order watch")

    def _check_opening_stream(self, ticker):
        super()._check_opening_stream(ticker)
        if self._stream_required:
            terms = self._cycle_terms.get(ticker)
            require(terms and not self._profile_issues(self.settings), "Missing pilot terms or changed limits")
            prices = self.ws_supervisor.protection.require(ticker)
            require(tuple(D(str(px)) for px in prices) == terms[4:6],
                    "Pilot REST and WebSocket prices disagree")

    def _check_opening_dispatch(self, ticker):
        super()._check_opening_dispatch(ticker)
        require(self._dispatch is not None, "Missing pilot authorization")
        expected, limits, check = self._dispatch
        issues = self._profile_issues(self.settings)
        require(not issues, "Pilot settings changed. " + ", ".join(issues))
        require(expected == ticker and limits == self.settings.safety.model_dump(),
                "Pilot limits changed before dispatch")
        check()

    def _submit_order_idempotent(self, **kw):
        limits = self.settings.safety.model_dump()
        tk, px, ctx = kw["ticker"], D(str(kw["yes_price"])), kw["safety_ctx"]
        require(self._ready and self._last_reconciliation_ok and not self._profile_issues(self.settings)
                and self._bound_client(), "Demo account unavailable")
        require(kw["contracts"] == ctx.contracts and 1 <= ctx.contracts <= self._max_size and kw["side"] == "ask"
                and kw["post_only"] is True and not kw.get("reduce_only") and not ctx.is_reduce_only
                and kw.get("level_index", 1) == 1 and kw.get("time_in_force") in (None, "good_till_canceled")
                and tk.startswith(("KXHIGH", "KXLOWT")) and kw["series_ticker"] == tk.split("-")[0]
                and D(".05") <= px <= D(".25") and px == px.quantize(D(".01")), "Outside pilot scope")
        require(not self.storage.conn.execute(
            "SELECT 1 FROM demo_settlements WHERE trading_env=? AND market_ticker=?", (self._trading_env, tk)
        ).fetchone(), "Market already settled")
        fee = self.storage.conn.execute("SELECT fee_type,fee_multiplier FROM series WHERE ticker=?",
                                        (kw["series_ticker"],)).fetchone()
        require(fee and tuple(fee) == ("quadratic", 1), "Unverified fee schedule")
        region = self._region(tk)
        risk = sum(self._risk.values(), D(0))
        regional = sum((v for t,v in self._risk.items() if self._region(t) == region), D(0))
        cost = (1-px)*kw["contracts"]
        require(abs(D(str(ctx.order_max_loss_dollars))-cost) < D(".000001"), "Incorrect order liability")
        require(self._cash-cost >= D(str(self.settings.safety.min_cash_reserve_dollars)), "Cash reserve")
        require(cost <= D(str(self.settings.safety.max_single_market_exposure_dollars)),
                "Single market exposure limit")
        require(risk+cost <= D(str(self.settings.safety.max_open_exposure_dollars))
                and (self._environment == "production" or self._gross+risk+cost <= D(str(self.settings.safety.max_daily_loss_dollars))),
                "Insufficient open risk or daily loss budget")
        # An ACK may have been committed just before a crash, prior to logging the order.
        recent = self.storage.conn.execute("""SELECT COUNT(*) FROM order_intents WHERE trading_env=?
            AND state!='FAILED' AND julianday(created_at) >= julianday('now','-1 hour')""", (self._trading_env,)).fetchone()[0]
        hourly = max(recent, ctx.orders_placed_last_hour, self.storage.count_demo_orders_last_hour(trading_env=self._trading_env))
        require(hourly < self.settings.safety.max_orders_per_hour, "Hourly order limit")
        if self._environment == "production":
            require(tk not in self._risk and risk+cost <= min(D(LIMITS.bankroll),self._settled),
                    "Duplicate market or insufficient funds")
        else:
            reason = entry_block(cost=cost, settled_equity=self._settled, open_risk=risk,
                                 region_risk=regional, gross_daily_losses=self._gross,
                                 hourly_orders=hourly,
                                 existing=tk in self._risk)
            require(not reason, reason)
        require(not self.storage.get_pending_order_intents(trading_env=self._trading_env), "Unresolved intent")
        deadline = monotonic() + self.refresh_budget_seconds
        if ctx.quote_deadline_monotonic is not None:
            self.safety_guard.check_order_allowed(ctx)
            deadline = min(deadline, ctx.quote_deadline_monotonic)
        market = self.demo_public.get_market(tk)
        require(monotonic() < deadline, "Quote expired during refresh")
        require(market["ticker"] == tk and market["status"] == "active"
                and D(market["yes_bid_dollars"]) < px <= D(market["yes_ask_dollars"]), "Quote moved")
        close = datetime.fromisoformat(market["close_time"].replace("Z", "+00:00"))
        require(close.tzinfo is not None, "Missing close timezone")
        now = int(time.time())
        expires = min(now+LIMITS.ttl_seconds, int(close.timestamp())-self.settings.strategy.min_minutes_to_close*60)
        require(expires > now, "Inside market close window")
        require(tk in self._cycle_terms, "Market outside verified temperature event")
        require(not is_celsius_contract(tk, market), "Unsupported Celsius contract")
        require(self._contract_terms(market) == self._cycle_terms[tk],
                "Quote moved or market outside verified temperature event")
        require(tk in self._cycle_weather, "Missing station freshness check")
        station, zone, day, valid_until = self._cycle_weather[tk]
        mapping = self.storage.get_station_mapping_by_target(kw["series_ticker"])
        require(mapping and (mapping.get("icao_station"), mapping.get("timezone")) == (station, zone),
                "Station changed after pricing")
        anchor = monotonic()
        check_at = datetime.now(timezone.utc)
        renewed = freshness.station_valid_until(
            self.storage.conn, station, day, self.settings.safety, check_at,
        )
        require(renewed is not None and valid_until > check_at, "Stale station or forecast")
        # A later poll cannot extend the lifetime of the already priced order.
        weather_end = min(valid_until, renewed)
        deadline = min(deadline, anchor + (weather_end - check_at).total_seconds())
        expires = min(expires, int(weather_end.timestamp()))
        require(expires > time.time(), "Station data expires before order dispatch")
        kw["safety_ctx"] = replace(ctx, quote_deadline_monotonic=deadline)
        kw["cycle_bucket"] += "-pilot100"
        kw["expiration_time"] = expires
        # Price disagreement at this point is a skipped quote, before any
        # reservation or POST. Still recheck after claiming and after signing.
        self._check_opening_stream(tk)
        self._ready = False
        previous, self._snapshot = self._snapshot, None
        require(previous is not None, "Missing pilot account snapshot")
        with worker.exclusive(self._worker_path, self.storage.conn, previous=previous) as check:
            self._dispatch = (tk, limits, check)
            try:
                resp = self._send_and_verify(kw, tk, px, expires)
                self._snapshot = check()
            finally:
                self._dispatch = None
        self._risk[tk] = cost
        self._cash -= cost
        self._ready = True
        return resp

    def _before_pilot_intent(self, cid, ticker, price, expires, contracts):
        """Optional durable decision evidence, inside the worker lock."""

    def _send_and_verify(self, kw, tk, px, expires):
        cid = self.storage.make_deterministic_client_order_id(
            trading_env=self._trading_env, market_ticker=tk, side="ask", price=kw["yes_price"],
            contracts=kw["contracts"], cycle_bucket=kw["cycle_bucket"])
        deadlines.remember(self.storage.conn, cid, tk, expires)
        self._before_pilot_intent(cid, tk, px, expires, kw["contracts"])
        resp = super()._submit_order_idempotent(**kw)
        rem = D(str(resp.get("remaining_count_fp", resp.get("remaining_count"))))
        filled = D(str(resp.get("fill_count_fp", resp.get("fill_count"))))
        require(filled == 0 and rem == kw["contracts"] and resp.get("client_order_id") in {
            r[0] for r in self.storage.conn.execute(
                "SELECT client_order_id FROM order_intents WHERE order_id=? AND trading_env=?",
                (resp["order_id"], self._trading_env))}, "Unexpected maker acknowledgement. Reconcile before continuing.")
        # A successful V2 create receipt need not echo expiration_time.
        # Confirm the actual resting terms before allowing another submission.
        oid = resp["order_id"]
        if self._stream_required:
            self._watch_verified_order(oid, tk, px, rem)
        rows = []
        for delay in (0.0, 0.2, 0.4, 0.8):
            if delay:
                time.sleep(delay)
            rows = [r for r in self.demo_client.list_orders(status="resting", ticker=tk)
                    if r.get("ticker") == tk or r.get("order_id") == oid or r.get("client_order_id") == cid]
            if rows:
                break
        require(len(rows) == 1, "Missing or ambiguous pilot order readback")
        order_history.check_readback(self.storage.conn, rows[0], cid, oid, tk, px, expires,
                                     datetime.now(timezone.utc), env=self._trading_env)
        if self._stream_required:
            self.ws_supervisor.require_healthy(tk)
            require(oid in self.ws_supervisor.toxic_watcher.watched_order_ids(),
                    "Order changed while confirming the pilot readback")
        return resp
