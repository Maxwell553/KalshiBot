"""Offline, side-effect-free, fail-closed preflight review for the $100 pilot.

Independently checks a candidate configuration, graduation status, read-only
ledger, and the live runner / CLI implementation against the frozen $100 pilot
policy, graduation gates, stream protection, real-time and cumulative loss
stops, stale-price/freshness guards, unresolved-order handling, startup locks,
and smoke-test bypass invariants.

This module makes zero network or exchange calls, never reads `.env` files or
private keys, never mutates caller inputs or databases, never grants forward
evidence credit, and never authorizes live or demo trading.
"""

from __future__ import annotations

import ast
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import urlparse

from kalshi_weather import cli as cli_module
from kalshi_weather import demo_trader as demo_trader_module
from kalshi_weather import live_trader as live_trader_module
from kalshi_weather.config import BotSettings
from kalshi_weather.graduation import GraduationStatus
from kalshi_weather.safety import (
    SafetyViolationError,
    assert_demo_execution,
    assert_trading_url_allowed,
    is_kill_switch_engaged,
)
from kalshi_weather.trial100 import LIMITS as TRIAL_LIMITS
from kalshi_weather.ws_protection import REQUIRED as REQUIRED_WS_CHANNELS

from .policy import LIMITS as PILOT_LIMITS, strategy as pilot_strategy

CATEGORIES: tuple[str, ...] = (
    "pilot_policy",
    "graduation_gates",
    "stream_protection",
    "loss_stops",
    "stale_prices",
    "unresolved_orders",
    "startup",
    "smoke_test_bypasses",
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Finding:
    """One concrete preflight compatibility failure or integration gap."""

    code: str
    category: str
    file: str
    line: int | None
    detail: str
    blocking: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "category": self.category,
            "file": self.file,
            "line": self.line,
            "detail": self.detail,
            "blocking": self.blocking,
        }


@dataclass(frozen=True)
class ReviewReport:
    """Non-authorizing, fail-closed compatibility review result."""

    compatible: bool
    findings: tuple[Finding, ...]
    summary_by_category: dict[str, int]
    checks: dict[str, bool]
    scope: str = "offline_preflight_only"
    live_authorized: bool = field(default=False, init=False)
    forward_credit_granted: bool = field(default=False, init=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "compatible": self.compatible,
            "scope": self.scope,
            "live_authorized": self.live_authorized,
            "forward_credit_granted": self.forward_credit_granted,
            "checks": dict(self.checks),
            "summary_by_category": dict(self.summary_by_category),
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


def _finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _rel_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(_PACKAGE_ROOT.parent.resolve()).as_posix()
    except ValueError:
        return path.name


def _parse_python(path: Path) -> tuple[ast.Module | None, str | None, str | None]:
    """Read and parse a Python source file without importing or executing it."""
    try:
        if not path.is_file():
            return None, None, f"Source file not found: {path}"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        return tree, source, None
    except (OSError, UnicodeDecodeError, SyntaxError) as exc:
        return None, None, f"Cannot parse {path.name}: {type(exc).__name__}: {exc}"


def _find_func(
    tree: ast.AST,
    name: str,
    *,
    class_name: str | None = None,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if class_name is None:
        for node in getattr(tree, "body", ()):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return node
        return None
    for node in getattr(tree, "body", ()):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name:
                    return item
    return None


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _call_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            if isinstance(child.func, ast.Name):
                names.add(child.func.id)
            elif isinstance(child.func, ast.Attribute):
                names.add(child.func.attr)
    return names


def _attr_names(node: ast.AST) -> set[str]:
    return {child.attr for child in ast.walk(node) if isinstance(child, ast.Attribute)}


def _string_literals(node: ast.AST) -> set[str]:
    return {
        child.value
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str)
    }


def _find_cli_command_branch(main_fn: ast.FunctionDef, command_name: str) -> ast.If | None:
    for node in ast.walk(main_fn):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Attribute)
            and test.left.attr == "command"
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == command_name
        ):
            return node
    return None


def _find_add_argument_line(tree: ast.AST, flag: str) -> int | None:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and any(
                isinstance(arg, ast.Constant) and arg.value == flag
                for arg in node.args
            )
        ):
            return node.lineno
    return None


def _const_number(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return -float(node.operand.value)
    return None


# ----------------------------------------------------------------------
# 1. Configuration & $100 Pilot Policy Compatibility (Side-Effect-Free)
# ----------------------------------------------------------------------
def check_pilot_policy_settings(
    settings: BotSettings | None,
    *,
    strict_trial: bool = False,
    require_production_venue: bool = True,
    allow_ws_guard_override: bool = False,
    funded_cost: bool = False,
) -> list[Finding]:
    """Validate `BotSettings` against the frozen $100 pilot (and optional strict trial) caps.

    Never reads `.env`, credentials, or private key files. Fails closed on
    missing, non-finite, boolean-as-int, or out-of-policy fields.
    """
    findings: list[Finding] = []
    if not isinstance(settings, BotSettings):
        return [
            Finding(
                code="missing_or_invalid_settings",
                category="pilot_policy",
                file="kalshi_weather/config.py",
                line=None,
                detail="Candidate BotSettings object is missing or invalid.",
            )
        ]

    safety = settings.safety
    strat = settings.strategy

    # Venue and host lock
    try:
        if require_production_venue:
            if (safety.trading_env or "").strip().lower() != "production":
                raise SafetyViolationError(
                    f"Production preflight requires trading_env='production' (got {safety.trading_env!r})."
                )
            assert_trading_url_allowed(settings.trading_base_url, safety)
            if urlparse(settings.trading_base_url).path.rstrip("/") != "/trade-api/v2":
                raise SafetyViolationError("Production trading URL must end with /trade-api/v2.")
        else:
            assert_demo_execution(settings.trading_base_url, safety)
            if (safety.live_production_confirmation or "").strip():
                raise SafetyViolationError("Demo preflight requires blank live production confirmation.")
    except (SafetyViolationError, ValueError, TypeError) as exc:
        findings.append(
            Finding(
                code="venue_lock_violation",
                category="startup",
                file="kalshi_weather/config.py",
                line=None,
                detail=str(exc),
            )
        )

    try:
        engaged, ks_reason = is_kill_switch_engaged(safety)
    except OSError as exc:
        engaged, ks_reason = True, f"Kill switch inspection failed: {exc}"
    if engaged:
        findings.append(
            Finding(
                code="kill_switch_engaged",
                category="startup",
                file="kalshi_weather/safety.py",
                line=None,
                detail=ks_reason or "Kill switch engaged.",
            )
        )

    if settings.mirror_public_makers is not False:
        findings.append(
            Finding(
                code="mirror_public_makers_enabled",
                category="pilot_policy",
                file="kalshi_weather/config.py",
                line=None,
                detail="mirror_public_makers must be False.",
            )
        )
    if strat.use_prod_reference_oracle is not False:
        findings.append(
            Finding(
                code="prod_reference_oracle_enabled",
                category="pilot_policy",
                file="kalshi_weather/config.py",
                line=None,
                detail="use_prod_reference_oracle must be False.",
            )
        )

    from .policy import FUNDED_CONTRACTS, funded_strategy
    if funded_cost and (strict_trial or not require_production_venue):
        raise ValueError("Funded cost policy is exclusive to the production cost experiment")
    # Hard risk caps (pilot100 or stricter trial100)
    daily_cap = min(PILOT_LIMITS.daily_loss, TRIAL_LIMITS.daily_loss) if strict_trial else PILOT_LIMITS.daily_loss
    cum_loss_cap = min(PILOT_LIMITS.total_loss, TRIAL_LIMITS.cumulative_loss) if strict_trial else PILOT_LIMITS.total_loss
    min_reserve = PILOT_LIMITS.bankroll - cum_loss_cap

    if funded_cost:
        min_reserve = 0
        daily_cap = PILOT_LIMITS.bankroll
    int_caps = {
        "max_contracts_per_order": FUNDED_CONTRACTS if funded_cost else 1,
        "max_orders_per_hour": PILOT_LIMITS.hourly,
    }
    for name, cap in int_caps.items():
        val = getattr(safety, name, None)
        if type(val) is not int or not (1 <= val <= cap):
            findings.append(
                Finding(
                    code=f"invalid_{name}",
                    category="pilot_policy",
                    file="kalshi_weather/config.py",
                    line=None,
                    detail=f"{name} must be an int in [1, {cap}] (got {val!r}).",
                )
            )

    float_caps = {
        "max_single_market_exposure_dollars": float(PILOT_LIMITS.bankroll if funded_cost else PILOT_LIMITS.market),
        "max_open_exposure_dollars": float(PILOT_LIMITS.bankroll if funded_cost else PILOT_LIMITS.open_risk),
        "max_daily_loss_dollars": float(daily_cap),
    }
    for name, cap in float_caps.items():
        val = getattr(safety, name, None)
        if not _finite_number(val) or not (0.0 < float(val) <= cap):
            findings.append(
                Finding(
                    code=f"invalid_{name}",
                    category="loss_stops" if name == "max_daily_loss_dollars" else "pilot_policy",
                    file="kalshi_weather/config.py",
                    line=None,
                    detail=f"{name} must be finite in (0, {cap}] (got {val!r}).",
                )
            )

    reserve_val = getattr(safety, "min_cash_reserve_dollars", None)
    if not _finite_number(reserve_val) or not (min_reserve <= float(reserve_val) < float(PILOT_LIMITS.bankroll)):
        findings.append(
            Finding(
                code="invalid_min_cash_reserve_dollars",
                category="loss_stops",
                file="kalshi_weather/config.py",
                line=None,
                detail=(
                    f"min_cash_reserve_dollars must be in [{min_reserve}, {PILOT_LIMITS.bankroll}) "
                    f"(got {reserve_val!r})."
                ),
            )
        )

    # Freshness caps must remain finite and strictly within pilot bounds
    obs_age = getattr(safety, "max_obs_age_minutes", None)
    fc_age = getattr(safety, "max_forecast_age_hours", None)
    if type(obs_age) is not int or not (15 <= obs_age <= 120):
        findings.append(
            Finding(
                code="invalid_max_obs_age_minutes",
                category="stale_prices",
                file="kalshi_weather/config.py",
                line=None,
                detail=f"max_obs_age_minutes must be an int in [15, 120] (got {obs_age!r}).",
            )
        )
    if type(fc_age) is not int or not (6 <= fc_age <= 24):
        findings.append(
            Finding(
                code="invalid_max_forecast_age_hours",
                category="stale_prices",
                file="kalshi_weather/config.py",
                line=None,
                detail=f"max_forecast_age_hours must be an int in [6, 24] (got {fc_age!r}).",
            )
        )

    # Frozen strategy profile parity (plus explicit WS stream protection check)
    expected_strategy = (funded_strategy() if funded_cost else pilot_strategy()).model_dump()
    for field_name, expected in expected_strategy.items():
        actual = getattr(strat, field_name, None)
        if field_name == "enable_ws_toxic_guard":
            if actual is not True:
                findings.append(
                    Finding(
                        code="ws_toxic_guard_disabled",
                        category="stream_protection",
                        file="kalshi_weather/config.py",
                        line=None,
                        detail=(
                            "enable_ws_toxic_guard is False; live pilot execution requires "
                            "verified WebSocket stream protection."
                        ),
                    )
                )
            elif not allow_ws_guard_override:
                findings.append(
                    Finding(
                        code="ws_guard_conflicts_with_frozen_replay_profile",
                        category="stream_protection",
                        file="kalshi_weather/pilot100/checks.py",
                        line=39,
                        detail=(
                            "enable_ws_toxic_guard=True differs from policy.strategy() (False) and "
                            "fails pilot100.checks.config_issues / Gate 2 unless the live runner "
                            "decouples stream protection via an explicit require_stream flag."
                        ),
                    )
                )
            continue
        if type(actual) is not type(expected) or actual != expected:
            findings.append(
                Finding(
                    code=f"strategy_mismatch_{field_name}",
                    category="pilot_policy",
                    file="kalshi_weather/pilot100/policy.py",
                    line=25,
                    detail=f"strategy.{field_name}={actual!r} differs from frozen $100 pilot ({expected!r}).",
                )
            )

    return findings


# ----------------------------------------------------------------------
# 2. Graduation Gate Compatibility (Fail-Closed)
# ----------------------------------------------------------------------
def check_graduation_compatibility(
    status: GraduationStatus | None,
    *,
    min_bankroll_dollars: float = float(PILOT_LIMITS.bankroll),
) -> list[Finding]:
    """Fail-closed check that Gate 1 and Gate 2 operational constraints passed."""
    findings: list[Finding] = []
    if not isinstance(status, GraduationStatus):
        return [
            Finding(
                code="missing_graduation_status",
                category="graduation_gates",
                file="kalshi_weather/graduation.py",
                line=673,
                detail="No GraduationStatus evaluation was supplied; refusing ungraded live candidate.",
            )
        ]

    if status.live_authorized is not False:
        findings.append(
            Finding(
                code="unexpected_live_authorized_flag",
                category="graduation_gates",
                file="kalshi_weather/graduation.py",
                line=58,
                detail="GraduationStatus must never self-authorize live trading.",
            )
        )

    if status.gate1.passed is not True:
        blockers = "; ".join(status.gate1.blockers) or "Gate 1 failed."
        findings.append(
            Finding(
                code="gate1_shadow_not_passed",
                category="graduation_gates",
                file="kalshi_weather/graduation.py",
                line=173,
                detail=f"Gate 1 production shadow requirement unmet: {blockers}",
            )
        )

    g2_metrics = status.gate2.metrics if isinstance(status.gate2.metrics, dict) else {}
    if g2_metrics.get("operational_ok") is not True:
        blockers = "; ".join(status.gate2.blockers) or "Gate 2 operational checks failed."
        findings.append(
            Finding(
                code="gate2_operational_not_ok",
                category="graduation_gates",
                file="kalshi_weather/graduation.py",
                line=323,
                detail=f"Gate 2 operational constraints failed: {blockers}",
            )
        )

    disc = g2_metrics.get("settlement_discrepancies")
    if type(disc) is not int or disc != 0:
        findings.append(
            Finding(
                code="unresolved_settlement_discrepancies",
                category="graduation_gates",
                file="kalshi_weather/graduation.py",
                line=392,
                detail=f"Gate 2 requires zero settlement discrepancies (got {disc!r}).",
            )
        )

    if status.current_stage == "SHADOW_ONLY":
        findings.append(
            Finding(
                code="stage_shadow_only",
                category="graduation_gates",
                file="kalshi_weather/graduation.py",
                line=715,
                detail="Graduation stage is SHADOW_ONLY; live capital recommendation is $0.",
            )
        )

    if (
        not _finite_number(status.recommended_max_bankroll_dollars)
        or status.recommended_max_bankroll_dollars < min_bankroll_dollars
    ):
        findings.append(
            Finding(
                code="insufficient_recommended_bankroll",
                category="graduation_gates",
                file="kalshi_weather/graduation.py",
                line=726,
                detail=(
                    f"Recommended bankroll ${status.recommended_max_bankroll_dollars} is below "
                    f"required pilot bankroll ${min_bankroll_dollars:.2f}."
                ),
            )
        )

    if type(status.recommended_ladder_levels) is not int or status.recommended_ladder_levels != 1:
        findings.append(
            Finding(
                code="non_l1_recommended_ladder",
                category="pilot_policy",
                file="kalshi_weather/graduation.py",
                line=728,
                detail=f"$100 pilot requires single-level L1 (got ladder_levels={status.recommended_ladder_levels!r}).",
            )
        )

    return findings


# ----------------------------------------------------------------------
# 3. Read-Only Ledger / Unresolved-Order / Halt Check
# ----------------------------------------------------------------------
def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _valid_pilot_price(raw_price: object) -> bool:
    try:
        px = Decimal(str(raw_price))
    except (InvalidOperation, ValueError, TypeError):
        return False
    return px.is_finite() and Decimal("0.05") <= px <= Decimal("0.25") and px == px.quantize(Decimal("0.01"))


def check_ledger_compatibility(
    db_path: Path | None,
    *,
    trading_env: str = "production",
    require_pilot_intent_suffix: bool = True,
) -> list[Finding]:
    """Inspect a candidate SQLite ledger strictly read-only (`?mode=ro`).

    Blocks on persisted manual-review halts, unresolved PENDING order intents,
    unreconciled non-passive submissions, foreign/smoke-test orders outside the
    $100 pilot scope, and unmatched or fee-bearing fills.
    """
    if trading_env not in ("demo", "production"):
        return [
            Finding(
                code="invalid_ledger_environment",
                category="startup",
                file="kalshi_weather/pilot100/candidate_review.py",
                line=None,
                detail=f"Unsupported trading_env={trading_env!r}.",
            )
        ]

    if db_path is None:
        return [
            Finding(
                code="missing_ledger_path",
                category="startup",
                file="kalshi_weather/pilot100/candidate_review.py",
                line=None,
                detail="Candidate ledger path is required for fail-closed preflight review.",
            )
        ]

    path = Path(db_path)
    if not path.is_file():
        return [
            Finding(
                code="ledger_file_missing",
                category="startup",
                file=str(path.name),
                line=None,
                detail=f"Candidate SQLite ledger not found: {path.name}.",
            )
        ]

    findings: list[Finding] = []
    label = _rel_label(path)
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN")

            # 1. Persistent manual-review halt latch (e.g. trial100_halt)
            if _table_exists(conn, "trial100_halt"):
                halt = conn.execute("SELECT stopped_utc, cause FROM trial100_halt LIMIT 1").fetchone()
                if halt is not None:
                    findings.append(
                        Finding(
                            code="manual_review_halt_latched",
                            category="loss_stops",
                            file=label,
                            line=None,
                            detail=(
                                f"Persistent halt active since {halt['stopped_utc']} "
                                f"(cause={halt['cause']}); manual review required."
                            ),
                        )
                    )

            # 2. Unresolved order intents and pilot intent scope
            if _table_exists(conn, "order_intents"):
                pending_cnt = conn.execute(
                    "SELECT COUNT(*) FROM order_intents WHERE trading_env=? AND state='PENDING'",
                    (trading_env,),
                ).fetchone()[0]
                if pending_cnt:
                    findings.append(
                        Finding(
                            code="unresolved_pending_order_intents",
                            category="unresolved_orders",
                            file=label,
                            line=None,
                            detail=f"Found {pending_cnt} unresolved PENDING order intent(s) for {trading_env}.",
                        )
                    )

                awaiting_cnt = conn.execute(
                    "SELECT COUNT(*) FROM order_intents WHERE trading_env=? AND state='SUBMITTED' AND post_only=0",
                    (trading_env,),
                ).fetchone()[0]
                if awaiting_cnt:
                    findings.append(
                        Finding(
                            code="unreconciled_immediate_order_intents",
                            category="unresolved_orders",
                            file=label,
                            line=None,
                            detail=(
                                f"Found {awaiting_cnt} non-passive SUBMITTED intent(s) awaiting "
                                f"account confirmation for {trading_env}."
                            ),
                        )
                    )

                bad_intents = 0
                for row in conn.execute(
                    """
                    SELECT market_ticker, side, price, count, post_only, reduce_only, intent_key
                    FROM order_intents
                    WHERE trading_env=?
                    """,
                    (trading_env,),
                ):
                    tk = str(row["market_ticker"] or "")
                    ik = str(row["intent_key"] or "")
                    out_of_scope = (
                        not tk.startswith(("KXHIGH", "KXLOWT"))
                        or row["side"] != "ask"
                        or not _valid_pilot_price(row["price"])
                        or row["count"] != 1
                        or row["post_only"] != 1
                        or row["reduce_only"] != 0
                        or (require_pilot_intent_suffix and not ik.endswith("-pilot100"))
                    )
                    if out_of_scope:
                        bad_intents += 1
                if bad_intents:
                    findings.append(
                        Finding(
                            code="non_pilot_order_intents",
                            category="pilot_policy",
                            file=label,
                            line=None,
                            detail=(
                                f"Found {bad_intents} order_intents row(s) outside the isolated "
                                f"$100 pilot scope (e.g., smoke-test bid @ $0.01 or foreign orders)."
                            ),
                        )
                    )

            # 3. Persisted order history contamination
            if _table_exists(conn, "demo_orders"):
                bad_orders = 0
                for row in conn.execute(
                    """
                    SELECT market_ticker, side, price, count, post_only, fee_dollars
                    FROM demo_orders
                    WHERE trading_env=?
                    """,
                    (trading_env,),
                ):
                    tk = str(row["market_ticker"] or "")
                    fee = row["fee_dollars"]
                    out_of_scope = (
                        not tk.startswith(("KXHIGH", "KXLOWT"))
                        or row["side"] != "ask"
                        or not _valid_pilot_price(row["price"])
                        or row["count"] != 1
                        or row["post_only"] != 1
                        or (fee is not None and fee != 0)
                    )
                    if out_of_scope:
                        bad_orders += 1
                if bad_orders:
                    findings.append(
                        Finding(
                            code="non_pilot_orders_in_ledger",
                            category="pilot_policy",
                            file=label,
                            line=None,
                            detail=f"Found {bad_orders} demo_orders row(s) outside the $100 pilot scope.",
                        )
                    )

            # 4. Unmatched, taker, or fee-bearing fills
            if _table_exists(conn, "demo_fills"):
                if _table_exists(conn, "demo_orders"):
                    row = conn.execute(
                        """
                        SELECT
                            COALESCE(SUM(CASE WHEN o.order_id IS NULL THEN 1 ELSE 0 END), 0) AS unmatched,
                            COALESCE(SUM(CASE WHEN f.is_taker != 0 THEN 1 ELSE 0 END), 0) AS taker,
                            COALESCE(SUM(CASE WHEN COALESCE(f.fee_dollars, 0) != 0 THEN 1 ELSE 0 END), 0) AS fees
                        FROM demo_fills f
                        LEFT JOIN demo_orders o
                          ON f.order_id = o.order_id AND f.trading_env = o.trading_env
                        WHERE f.trading_env = ?
                        """,
                        (trading_env,),
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(*) AS unmatched,
                            COALESCE(SUM(CASE WHEN is_taker != 0 THEN 1 ELSE 0 END), 0) AS taker,
                            COALESCE(SUM(CASE WHEN COALESCE(fee_dollars, 0) != 0 THEN 1 ELSE 0 END), 0) AS fees
                        FROM demo_fills
                        WHERE trading_env = ?
                        """,
                        (trading_env,),
                    ).fetchone()
                if row["unmatched"] or row["taker"] or row["fees"]:
                    findings.append(
                        Finding(
                            code="unmatched_or_fee_bearing_fills",
                            category="unresolved_orders",
                            file=label,
                            line=None,
                            detail=(
                                f"Ledger fills violate pilot invariants for {trading_env}: "
                                f"unmatched={row['unmatched']}, taker={row['taker']}, nonzero_fees={row['fees']}."
                            ),
                        )
                    )
    except (sqlite3.Error, OSError, ValueError) as exc:
        return [
            Finding(
                code="ledger_unreadable",
                category="startup",
                file=label,
                line=None,
                detail=f"Cannot inspect candidate ledger read-only: {type(exc).__name__}: {exc}",
            )
        ]

    return findings


# ----------------------------------------------------------------------
# 4. Static / Structural Audit of live_trader.py, cli.py, and DemoTrader
# ----------------------------------------------------------------------
def _audit_live_trader_source(
    tree: ast.Module,
    source: str,
    file_label: str,
    live_trader_cls: type[Any] | None,
) -> list[Finding]:
    findings: list[Finding] = []
    live_cls_node = _find_class(tree, "LiveTrader")
    preflight_fn = _find_func(tree, "assert_production_execution")
    init_fn = _find_func(tree, "__init__", class_name="LiveTrader")
    deadman_fn = _find_func(tree, "_compute_deadman_expiry", class_name="LiveTrader")
    submit_fn = _find_func(tree, "_submit_order_idempotent", class_name="LiveTrader")
    cycle_fn = _find_func(tree, "run_cycle", class_name="LiveTrader")
    loop_fn = _find_func(tree, "run_loop", class_name="LiveTrader")
    pick_fn = _find_func(tree, "_pick_smoke_test_market")
    ws_smoke_fn = _find_func(tree, "_run_ws_smoke_check")
    smoke_fn = _find_func(tree, "run_live_smoke_test")
    penny_fn = _find_func(tree, "_execute_penny_order_roundtrip")

    # Fail closed if expected core definitions are absent
    if live_cls_node is None or preflight_fn is None:
        findings.append(
            Finding(
                code="missing_live_trader_entrypoints",
                category="startup",
                file=file_label,
                line=1,
                detail="live_trader.py is missing LiveTrader or assert_production_execution.",
            )
        )
        return findings

    # --- Pilot policy checks on LiveTrader ---
    # 1. settlement_only must be explicitly True on LiveTrader (not inherited False from DemoTrader)
    settlement_only_ok = False
    for stmt in live_cls_node.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if (
                    isinstance(tgt, ast.Name)
                    and tgt.id == "settlement_only"
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is True
                ):
                    settlement_only_ok = True
    if live_trader_cls is not None and getattr(live_trader_cls, "settlement_only", False) is not True:
        settlement_only_ok = False
    if not settlement_only_ok:
        findings.append(
            Finding(
                code="settlement_only_disabled",
                category="pilot_policy",
                file=file_label,
                line=live_cls_node.lineno,
                detail=(
                    "LiveTrader does not set settlement_only = True (inherits False from DemoTrader), "
                    "leaving IOC auto-exits, passive TP exits, collateral preemption, and capital recycling active."
                ),
            )
        )

    # 2. assert_production_execution must enforce maker-only, single-level L1, and $100 pilot caps
    preflight_attrs = _attr_names(preflight_fn)
    preflight_calls = _call_names(preflight_fn)
    required_preflight_attrs = {
        "allow_taker",
        "ladder_levels",
        "max_contracts_per_order",
        "max_open_exposure_dollars",
        "max_daily_loss_dollars",
        "min_cash_reserve_dollars",
    }
    if not (
        {"config_issues", "check_pilot_policy_settings"} & preflight_calls
        or required_preflight_attrs <= preflight_attrs
    ):
        missing = sorted(required_preflight_attrs - preflight_attrs)
        findings.append(
            Finding(
                code="pilot_policy_not_enforced_in_preflight",
                category="pilot_policy",
                file=file_label,
                line=preflight_fn.lineno,
                detail=(
                    "assert_production_execution does not enforce $100 pilot strategy/risk limits "
                    f"(unchecked attributes: {', '.join(missing)})."
                ),
            )
        )

    # 3. Deadman expiry TTL vs pilot 900s cap & silent None fallback (unbounded GTC)
    if deadman_fn is not None:
        returns_none = any(
            isinstance(n, ast.Return)
            and (n.value is None or (isinstance(n.value, ast.Constant) and n.value.value is None))
            for n in ast.walk(deadman_fn)
        )
        # Check if TTL floors stale_order_minutes at 60 or adds 900s buffer (> 900s pilot cap)
        large_constants = {
            int(c)
            for n in ast.walk(deadman_fn)
            if (c := _const_number(n)) is not None and c in (60.0, 900.0)
        }
        exceeds_pilot_ttl = (60 in large_constants and 900 in large_constants)
        if returns_none or exceeds_pilot_ttl:
            findings.append(
                Finding(
                    code="deadman_expiry_violates_pilot_ttl_or_allows_unbounded_gtc",
                    category="pilot_policy",
                    file=file_label,
                    line=deadman_fn.lineno,
                    detail=(
                        "LiveTrader._compute_deadman_expiry computes >=75m TTL (vs 15m / 900s pilot cap) "
                        "and returns None on missing/unparseable close_time so GTC orders submit without expiration_time."
                    ),
                )
            )
    else:
        findings.append(
            Finding(
                code="missing_order_expiry_guard",
                category="pilot_policy",
                file=file_label,
                line=live_cls_node.lineno,
                detail="LiveTrader does not define an explicit exchange order expiry guard.",
            )
        )

    # 4. Pilot order scope + post-submit readback + pending intent check on _submit_order_idempotent
    if submit_fn is None:
        findings.append(
            Finding(
                code="pilot_order_scope_not_enforced",
                category="pilot_policy",
                file=file_label,
                line=live_cls_node.lineno,
                detail="LiveTrader does not override _submit_order_idempotent to enforce pilot order scope.",
            )
        )
    else:
        sub_calls = _call_names(submit_fn)
        sub_strs = _string_literals(submit_fn)
        if not ({"KXHIGH", "KXLOWT"} <= sub_strs and "ask" in sub_strs and {"entry_block", "check_budget"} & sub_calls):
            findings.append(
                Finding(
                    code="pilot_order_scope_not_enforced",
                    category="pilot_policy",
                    file=file_label,
                    line=submit_fn.lineno,
                    detail=(
                        "LiveTrader._submit_order_idempotent does not enforce pilot scope "
                        "(1-contract passive SELL YES temperature [$0.05..$0.25], zero-fee quadratic*1, "
                        "no duplicate ticker exposure, or entry_block/check_budget)."
                    ),
                )
            )
        if not ({"check_readback", "list_orders"} & sub_calls):
            findings.append(
                Finding(
                    code="missing_post_submit_resting_readback",
                    category="unresolved_orders",
                    file=file_label,
                    line=submit_fn.lineno,
                    detail=(
                        "LiveTrader._submit_order_idempotent does not verify the created order on the "
                        "exchange resting book (readback of expiration_time, post_only, cancel_order_on_pause, "
                        "price, and remaining quantity) before permitting subsequent submissions."
                    ),
                )
            )
        if not ({"get_market", "station_valid_until"} <= sub_calls and "quote_deadline_monotonic" in sub_strs | _attr_names(submit_fn)):
            findings.append(
                Finding(
                    code="maker_orders_lack_pre_dispatch_quote_refresh_and_deadline",
                    category="stale_prices",
                    file=file_label,
                    line=submit_fn.lineno,
                    detail=(
                        "LiveTrader._submit_order_idempotent does not refresh live market quotes, "
                        "verify per-station weather validity, or attach quote_deadline_monotonic before dispatch."
                    ),
                )
            )

    # --- Graduation gates ---
    mod_calls = _call_names(tree)
    if not ({"evaluate_graduation_protocol", "evaluate_gate1_shadow", "evaluate_gate2_micro_live"} & mod_calls):
        findings.append(
            Finding(
                code="graduation_gates_not_enforced_in_live_trader",
                category="graduation_gates",
                file=file_label,
                line=preflight_fn.lineno,
                detail=(
                    "live_trader.py never evaluates the 3-gate graduation protocol, Lockbox shadow integrity, "
                    "or settlement discrepancy/backlog audits before live trading or smoke-test reporting."
                ),
            )
        )

    if smoke_fn is not None:
        for node in ast.walk(smoke_fn):
            if (
                isinstance(node, ast.Constant)
                and node.value == "ready_to_trade_live"
            ):
                if "evaluate_graduation_protocol" not in _call_names(smoke_fn):
                    findings.append(
                        Finding(
                            code="smoke_test_overclaims_ready_to_trade_live",
                            category="graduation_gates",
                            file=file_label,
                            line=node.lineno,
                            detail=(
                                "run_live_smoke_test reports 'ready_to_trade_live' solely from engineering "
                                "readiness, clock, optional WS, dry-run, and optional penny order without "
                                "passing Gate 1/Gate 2 graduation or returning live_authorized=False."
                            ),
                        )
                    )
                break

    # --- Stream protection ---
    preflight_and_init_attrs = preflight_attrs | (_attr_names(init_fn) if init_fn else set())
    init_arg_names = (
        {a.arg for a in init_fn.args.args + init_fn.args.kwonlyargs} if init_fn else set()
    )
    if "enable_ws_toxic_guard" not in preflight_and_init_attrs and "require_stream" not in init_arg_names:
        findings.append(
            Finding(
                code="ws_stream_protection_not_required",
                category="stream_protection",
                file=file_label,
                line=(init_fn.lineno if init_fn else preflight_fn.lineno),
                detail=(
                    "Neither assert_production_execution nor LiveTrader.__init__ requires WebSocket "
                    "stream protection (ProtectedStream / LiveExecutionSupervisor) or exposes a "
                    "require_stream parameter decoupled from frozen StrategyConfig."
                ),
            )
        )

    if ws_smoke_fn is not None:
        ws_strs = _string_literals(ws_smoke_fn)
        ws_attrs = _attr_names(ws_smoke_fn)
        ws_calls = _call_names(ws_smoke_fn)
        # Map Kalshi CLI alias order_update -> user_orders
        effective_channels = set(ws_strs)
        if "order_update" in effective_channels:
            effective_channels.add("user_orders")
        missing_ch = sorted(REQUIRED_WS_CHANNELS - effective_channels)
        uses_protection = "ProtectedStream" in ws_calls or "protection" in ws_attrs
        # Check if passed line relies only on messages_received > 0
        passed_line = ws_smoke_fn.lineno
        weak_pass = False
        for node in ast.walk(ws_smoke_fn):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value == "passed":
                        v_attrs = _attr_names(v)
                        if "messages_received" in v_attrs and "has_snapshot" not in v_attrs:
                            weak_pass = True
                            passed_line = k.lineno
        if missing_ch or not uses_protection or weak_pass:
            findings.append(
                Finding(
                    code="ws_smoke_check_incomplete",
                    category="stream_protection",
                    file=file_label,
                    line=passed_line,
                    detail=(
                        f"_run_ws_smoke_check omits required WS channels ({', '.join(missing_ch)}), "
                        "does not attach ProtectedStream sequence/freshness validation, and passes on "
                        "messages_received > 0 without verifying snapshots or two-sided quotes."
                    ),
                )
            )

    # --- Real-time & cumulative loss stops and reconciliation fail-closed ---
    loss_helpers = {"_gross_loss_on_receipt", "losses", "check_budget", "entry_block", "record_halt", "require_running"}
    if not (loss_helpers & mod_calls):
        findings.append(
            Finding(
                code="missing_gross_daily_and_cumulative_loss_stops",
                category="loss_stops",
                file=file_label,
                line=live_cls_node.lineno,
                detail=(
                    "LiveTrader lacks non-offsetting gross settlement loss tracking (including late-receipt dates), "
                    "open-risk reservation against the daily loss budget, cumulative gross loss floor ($20 pilot / "
                    "$15 trial), and a restart-surviving manual-review halt latch."
                ),
            )
        )

    # Check LiveTrader.run_cycle reconciliation failure handling (alerts without canceling)
    if cycle_fn is not None:
        for node in ast.walk(cycle_fn):
            if isinstance(node, ast.If) and "_last_reconciliation_ok" in _attr_names(node.test):
                branch_calls = _call_names(node)
                raises = any(isinstance(n, ast.Raise) for n in ast.walk(node))
                if "cancel_all_resting_orders" not in branch_calls or not raises:
                    findings.append(
                        Finding(
                            code="failed_reconciliation_skips_cancel_and_does_not_raise",
                            category="loss_stops",
                            file=file_label,
                            line=node.lineno,
                            detail=(
                                "LiveTrader.run_cycle only dispatches an alert when _last_reconciliation_ok is False; "
                                "it neither cancels resting orders nor raises, so run_loop resets "
                                "_consecutive_cycle_failures = 0 and leaves resting orders exposed."
                            ),
                        )
                    )
                break

    # Check LiveTrader.run_loop failure counter reset & cancel_res.failed handling
    if loop_fn is not None:
        for while_node in ast.walk(loop_fn):
            if not isinstance(while_node, ast.While):
                continue
            for node in ast.walk(while_node):
                if (
                    isinstance(node, ast.Assign)
                    and any(
                        isinstance(t, ast.Attribute) and t.attr == "_consecutive_cycle_failures"
                        for t in node.targets
                    )
                    and _const_number(node.value) == 0.0
                ):
                    if "_last_reconciliation_ok" not in _attr_names(while_node):
                        findings.append(
                            Finding(
                                code="run_loop_resets_failure_counter_after_unreconciled_cycle",
                                category="unresolved_orders",
                                file=file_label,
                                line=node.lineno,
                                detail=(
                                    "LiveTrader.run_loop unconditionally resets _consecutive_cycle_failures = 0 "
                                    "after run_cycle() returns, even when reconciliation failed or an order submission errored."
                                ),
                            )
                        )
                    break
            break

        # Check whether cancel_res.failed triggers a fail-closed halt / raise
        loop_attrs = _attr_names(loop_fn)
        has_cancel_fail_check = any(
            isinstance(n, ast.If) and "failed" in _attr_names(n.test)
            for n in ast.walk(loop_fn)
        )
        if "cancel_all_resting_orders" in _call_names(loop_fn) and not has_cancel_fail_check:
            findings.append(
                Finding(
                    code="run_loop_cancel_all_failures_not_fail_closed",
                    category="loss_stops",
                    file=file_label,
                    line=loop_fn.lineno,
                    detail=(
                        "LiveTrader.run_loop logs/alerts cancel_res.failed but never raises or latches a "
                        "persistent halt when emergency cancel-all fails, and its finally block skips "
                        "cancel-all unless _stop_requested is True."
                    ),
                )
            )
        elif "record_halt" not in _call_names(loop_fn) and "trial100_halt" not in _string_literals(loop_fn):
            findings.append(
                Finding(
                    code="run_loop_missing_persistent_halt",
                    category="loss_stops",
                    file=file_label,
                    line=loop_fn.lineno,
                    detail="LiveTrader.run_loop does not persist a restart-surviving halt on safety stops.",
                )
            )

    # --- Startup: permissive private key only warns; run_cycle lacks ProcessLock ---
    for node in ast.walk(preflight_fn):
        if (
            isinstance(node, ast.If)
            and any(isinstance(c, ast.Constant) and c.value == 0o077 for c in ast.walk(node.test))
        ):
            if not any(isinstance(n, ast.Raise) for n in ast.walk(node)):
                findings.append(
                    Finding(
                        code="permissive_private_key_not_blocked",
                        category="startup",
                        file=file_label,
                        line=node.lineno,
                        detail=(
                            "assert_production_execution only logs a warning when the production private key "
                            "has group/world permissions (mode & 0o077) instead of failing closed."
                        ),
                    )
                )
            break

    if cycle_fn is not None and "ProcessLock" not in _call_names(cycle_fn) and "cycle" not in _call_names(cycle_fn):
        findings.append(
            Finding(
                code="single_cycle_lacks_process_lock",
                category="startup",
                file=file_label,
                line=cycle_fn.lineno,
                detail=(
                    "LiveTrader.run_cycle acquires no ProcessLock (only run_loop does), allowing "
                    "concurrent single-cycle live-trade or smoke-test runs to race a running daemon."
                ),
            )
        )

    # --- Smoke-test bypasses ---
    if pick_fn is not None:
        for node in ast.walk(pick_fn):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "explicit_ticker"
            ):
                branch_strs = _string_literals(node)
                branch_calls = _call_names(node)
                checks_series = {"KXHIGH", "KXLOWT"} <= branch_strs
                checks_touch = "yes_bid_dollars" in branch_strs and "yes_ask_dollars" in branch_strs
                # Check if is_celsius_contract is called with 2 args (ticker + fetched mkt)
                checks_mkt_celsius = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Name)
                    and c.func.id == "is_celsius_contract"
                    and len(c.args) >= 2
                    for c in ast.walk(node)
                )
                if not (checks_series and checks_touch and checks_mkt_celsius):
                    findings.append(
                        Finding(
                            code="smoke_test_explicit_ticker_bypasses_scope_and_touch_guards",
                            category="smoke_test_bypasses",
                            file=file_label,
                            line=node.lineno,
                            detail=(
                                "_pick_smoke_test_market(explicit_ticker=...) skips US temperature series "
                                "filtering (KXHIGH/KXLOWT), skips market-dict Celsius verification, and skips "
                                "the yes_bid >= $0.05 / yes_ask <= $0.95 non-crossing guard."
                            ),
                        )
                    )
                break

    if smoke_fn is not None:
        # Check if execute_order_test gates on cash < 1.0 instead of min_cash_reserve_dollars
        for node in ast.walk(smoke_fn):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "execute_order_test"
            ):
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Compare)
                        and isinstance(sub.left, ast.Name)
                        and sub.left.id == "cash"
                        and len(sub.ops) == 1
                        and isinstance(sub.ops[0], ast.Lt)
                        and len(sub.comparators) == 1
                        and _const_number(sub.comparators[0]) == 1.0
                    ):
                        findings.append(
                            Finding(
                                code="smoke_test_bypasses_cash_reserve",
                                category="smoke_test_bypasses",
                                file=file_label,
                                line=sub.lineno,
                                detail=(
                                    "run_live_smoke_test gates --execute-order-test on cash < $1.00 "
                                    "instead of settings.safety.min_cash_reserve_dollars ($80/$85 pilot floor)."
                                ),
                            )
                        )
                        break
                break

    if penny_fn is not None:
        # 1. Hardcoded realized_daily_loss_dollars=0.0 / current_market_exposure_dollars=0.0
        for node in ast.walk(penny_fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "OrderSafetyContext"
            ):
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                zero_daily = (
                    "realized_daily_loss_dollars" in kw_map
                    and _const_number(kw_map["realized_daily_loss_dollars"]) == 0.0
                )
                zero_mkt = (
                    "current_market_exposure_dollars" in kw_map
                    and _const_number(kw_map["current_market_exposure_dollars"]) == 0.0
                )
                if zero_daily or zero_mkt:
                    findings.append(
                        Finding(
                            code="smoke_test_bypasses_daily_loss_and_market_cap",
                            category="smoke_test_bypasses",
                            file=file_label,
                            line=node.lineno,
                            detail=(
                                "_execute_penny_order_roundtrip hardcodes realized_daily_loss_dollars=0.0 "
                                "and current_market_exposure_dollars=0.0 (and omits intraday_drawdown_dollars "
                                "and data_stale_reason), bypassing SafetyGuard daily-loss and single-market stops."
                            ),
                        )
                    )
                break

        # 2. Resting exposure calculation ignores side (uses yes_price_dollars instead of resting_principal)
        penny_calls = _call_names(penny_fn)
        if "resting_principal" not in penny_calls:
            exp_line = penny_fn.lineno
            for node in ast.walk(penny_fn):
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "current_exp" for t in node.targets
                ):
                    exp_line = node.lineno
                    break
            findings.append(
                Finding(
                    code="smoke_test_understates_resting_ask_exposure",
                    category="smoke_test_bypasses",
                    file=file_label,
                    line=exp_line,
                    detail=(
                        "_execute_penny_order_roundtrip estimates resting exposure as remaining * yes_price_dollars "
                        "instead of safety.resting_principal(o), understating SELL YES (ask) risk."
                    ),
                )
            )

        # 3. Out-of-scope bid @ $0.01 GTC without expiration_time, unchecked create_order_intent,
        #    no ProcessLock/before_opening_dispatch, and orphan-order hazard if record_create fails
        create_order_call: ast.Call | None = None
        ignored_intent_line: int | None = None
        for node in ast.walk(penny_fn):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "create_order_intent"
            ):
                ignored_intent_line = node.lineno
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "create_order"
            ):
                create_order_call = node

        if create_order_call is not None:
            ckw = {kw.arg: kw.value for kw in create_order_call.keywords if kw.arg}
            is_bid = isinstance(ckw.get("side"), ast.Constant) and ckw["side"].value == "bid"
            is_penny = _const_number(ckw.get("yes_price")) == 0.01 if "yes_price" in ckw else False
            has_expiry = "expiration_time" in ckw
            has_lock = "ProcessLock" in penny_calls
            has_dispatch_hook = "before_opening_dispatch" in _attr_names(penny_fn)
            if is_bid or is_penny or not has_expiry or ignored_intent_line is not None or not has_lock or not has_dispatch_hook:
                findings.append(
                    Finding(
                        code="smoke_test_out_of_scope_order_and_unsafe_lifecycle",
                        category="smoke_test_bypasses",
                        file=file_label,
                        line=ignored_intent_line or create_order_call.lineno,
                        detail=(
                            "_execute_penny_order_roundtrip submits a real production bid @ $0.01 (outside pilot "
                            "ask [$0.05..$0.25] scope, contaminating clean pilot history) with no expiration_time, "
                            "no ProcessLock, no WS/before_opening_dispatch hook, ignored create_order_intent return "
                            "value, and no cancel fallback if record_create fails before order_id is assigned."
                        ),
                    )
                )

    return findings


def _audit_cli_source(tree: ast.Module, file_label: str) -> list[Finding]:
    findings: list[Finding] = []
    parser_fn = _find_func(tree, "build_parser")
    main_fn = _find_func(tree, "main")
    if parser_fn is None or main_fn is None:
        return [
            Finding(
                code="missing_cli_entrypoints",
                category="startup",
                file=file_label,
                line=1,
                detail="cli.py is missing build_parser or main.",
            )
        ]

    # 1. --skip-clock-check bypass on live-trade
    skip_clk_line = _find_add_argument_line(parser_fn, "--skip-clock-check")
    if skip_clk_line is not None:
        findings.append(
            Finding(
                code="cli_live_trade_allows_skip_clock_check",
                category="startup",
                file=file_label,
                line=skip_clk_line,
                detail=(
                    "CLI `live-trade` exposes --skip-clock-check, allowing live production trading "
                    "to bypass Kalshi ±30s auth clock sync verification."
                ),
            )
        )

    # 2. --skip-ws bypass on live-smoke-test
    skip_ws_line = _find_add_argument_line(parser_fn, "--skip-ws")
    if skip_ws_line is not None:
        findings.append(
            Finding(
                code="cli_smoke_test_allows_skip_ws",
                category="stream_protection",
                file=file_label,
                line=skip_ws_line,
                detail=(
                    "CLI `live-smoke-test` exposes --skip-ws, allowing smoke-test pass and "
                    "--execute-order-test without verifying WebSocket connectivity."
                ),
            )
        )

    # 3. live-trade command branch checks
    lt_branch = _find_cli_command_branch(main_fn, "live-trade")
    if lt_branch is not None:
        lt_calls = _call_names(lt_branch)
        if not ({"evaluate_graduation_protocol", "LockboxLedger"} & lt_calls):
            findings.append(
                Finding(
                    code="cli_live_trade_skips_graduation_gates",
                    category="graduation_gates",
                    file=file_label,
                    line=lt_branch.lineno,
                    detail="CLI `live-trade` proceeds directly to LiveTrader without evaluating graduation gates or Lockbox integrity.",
                )
            )

        # Check if LiveTrader(...) context manager sits outside try/except SafetyViolationError
        with_outside_try = [
            stmt
            for stmt in lt_branch.body
            if isinstance(stmt, ast.With) and "LiveTrader" in _call_names(stmt)
        ]
        if with_outside_try:
            findings.append(
                Finding(
                    code="cli_live_trade_unhandled_safety_violation_after_preflight",
                    category="startup",
                    file=file_label,
                    line=with_outside_try[0].lineno,
                    detail=(
                        "CLI `live-trade` constructs LiveTrader (clock check) and runs single-cycle "
                        "run_cycle() outside its try/except SafetyViolationError handler, and single-cycle "
                        "mode acquires no ProcessLock."
                    ),
                )
            )

    # 4. live-smoke-test command branch checks
    ls_branch = _find_cli_command_branch(main_fn, "live-smoke-test")
    if ls_branch is not None:
        for node in ast.walk(ls_branch):
            if isinstance(node, ast.Return) and node.value is not None:
                ret_strs = _string_literals(node.value)
                if "checks_passed" in ret_strs and "ready_to_trade_live" not in ret_strs:
                    findings.append(
                        Finding(
                            code="cli_smoke_test_exit_ignores_funding_gate",
                            category="graduation_gates",
                            file=file_label,
                            line=node.lineno,
                            detail=(
                                "CLI `live-smoke-test` returns exit code 0 whenever checks_passed is True, "
                                "even if funded_above_cash_reserve / ready_to_trade_live is False."
                            ),
                        )
                    )
                    break

    return findings


def _audit_demo_trader_inherited_paths(tree: ast.Module, file_label: str) -> list[Finding]:
    """Audit DemoTrader methods inherited directly by LiveTrader."""
    findings: list[Finding] = []
    run_cycle_fn = _find_func(tree, "run_cycle", class_name="DemoTrader")
    stale_fn = _find_func(tree, "_cancel_stale_orders", class_name="DemoTrader")
    reconcile_pending_fn = _find_func(tree, "_reconcile_pending_order_intents", class_name="DemoTrader")

    if run_cycle_fn is not None:
        # 1. Global-only weather freshness check
        for node in ast.walk(run_cycle_fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get_latest_data_freshness"
            ):
                findings.append(
                    Finding(
                        code="weather_freshness_global_only_in_inherited_cycle",
                        category="stale_prices",
                        file=file_label,
                        line=node.lineno,
                        detail=(
                            "Inherited DemoTrader.run_cycle only checks DB-wide newest obs/forecast via "
                            "get_latest_data_freshness() rather than per-station/target-day freshness "
                            "for non-mirror production orders."
                        ),
                    )
                )
                break

        # 2. ws_supervisor started after _reconcile_account without recovering resting orders
        reconcile_line: int | None = None
        ws_start_line: int | None = None
        for node in ast.walk(run_cycle_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "_reconcile_account" and reconcile_line is None:
                    reconcile_line = node.lineno
                if (
                    node.func.attr == "start"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "ws_supervisor"
                    and ws_start_line is None
                ):
                    ws_start_line = node.lineno
        if (
            reconcile_line is not None
            and ws_start_line is not None
            and ws_start_line > reconcile_line
            and "_watch_verified_order" not in _call_names(run_cycle_fn)
        ):
            findings.append(
                Finding(
                    code="ws_supervisor_started_after_reconcile_without_order_recovery",
                    category="stream_protection",
                    file=file_label,
                    line=ws_start_line,
                    detail=(
                        "Inherited DemoTrader.run_cycle starts ws_supervisor after _reconcile_account() "
                        "and never re-registers pre-existing resting orders (or passive exits) into "
                        "ws_supervisor.toxic_watcher after restart."
                    ),
                )
            )

        # 3. Netted daily loss without open-risk reservation
        for node in ast.walk(run_cycle_fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "effective_daily_loss_today_dollars"
            ):
                findings.append(
                    Finding(
                        code="inherited_daily_loss_nets_wins_and_omits_open_risk_reservation",
                        category="loss_stops",
                        file=file_label,
                        line=node.lineno,
                        detail=(
                            "Inherited DemoTrader.run_cycle computes daily loss via effective_daily_loss_today_dollars "
                            "(which nets wins against losses and ignores late-receipt dates) and does not reserve "
                            "open + proposed worst-case risk against the daily loss cap."
                        ),
                    )
                )
                break

        # 4. Taker L2 fallback to stale quote on get_orderbook failure
        for node in ast.walk(run_cycle_fn):
            if isinstance(node, ast.FunctionDef) and node.name == "_refine_taker_l2":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ExceptHandler):
                        returns_tuple = any(
                            isinstance(r, ast.Return) and isinstance(r.value, ast.Tuple)
                            for r in sub.body
                        )
                        if returns_tuple:
                            findings.append(
                                Finding(
                                    code="taker_l2_falls_back_to_stale_quote_on_error",
                                    category="stale_prices",
                                    file=file_label,
                                    line=sub.lineno,
                                    detail=(
                                        "Inherited _refine_taker_l2 falls back to the stale cycle-start quote "
                                        "if get_orderbook raises an exception instead of failing closed."
                                    ),
                                )
                            )
                            break
                break

    # 5. Stale order age floored at 60m in Real-World Mode (vs 15m pilot TTL)
    if stale_fn is not None:
        for node in ast.walk(stale_fn):
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "opening_stale_mins" for t in node.targets)
                and any(_const_number(c) == 60.0 for c in ast.walk(node.value))
            ):
                findings.append(
                    Finding(
                        code="inherited_stale_cancel_floors_ttl_at_60m",
                        category="pilot_policy",
                        file=file_label,
                        line=node.lineno,
                        detail=(
                            "Inherited DemoTrader._cancel_stale_orders overrides opening_stale_mins to "
                            "at least 60 minutes in Real-World Mode and skips age cancels when hourly budget is tight, "
                            "violating the $100 pilot's 15-minute (900s) order lifetime."
                        ),
                    )
                )
                break

    # 6. Pending intent reconciler auto-recovers resting/executed ambiguous orders
    if reconcile_pending_fn is not None:
        rp_strs = _string_literals(reconcile_pending_fn)
        if {"resting", "executed"} <= rp_strs:
            findings.append(
                Finding(
                    code="pending_intent_reconciler_auto_accepts_filled_or_resting_orders",
                    category="unresolved_orders",
                    file=file_label,
                    line=reconcile_pending_fn.lineno,
                    detail=(
                        "Inherited _reconcile_pending_order_intents automatically marks ambiguous PENDING "
                        "intents RECONCILED even when status is 'resting' or 'executed' (pilot policy only "
                        "permits automatic recovery of an exact zero-fill 'canceled' order)."
                    ),
                )
            )

    return findings


def audit_live_runner_and_cli(
    *,
    live_trader_path: Path | None = None,
    cli_path: Path | None = None,
    demo_trader_path: Path | None = None,
    live_trader_cls: type[Any] | None = None,
) -> list[Finding]:
    """Static, side-effect-free safety audit of live_trader.py, cli.py, and inherited DemoTrader paths."""
    lt_path = Path(live_trader_path) if live_trader_path is not None else Path(live_trader_module.__file__)
    c_path = Path(cli_path) if cli_path is not None else Path(cli_module.__file__)
    dt_path = Path(demo_trader_path) if demo_trader_path is not None else Path(demo_trader_module.__file__)
    lt_cls = live_trader_cls if live_trader_cls is not None else (
        live_trader_module.LiveTrader if live_trader_path is None else None
    )

    findings: list[Finding] = []

    lt_tree, lt_src, lt_err = _parse_python(lt_path)
    if lt_err or lt_tree is None or lt_src is None:
        findings.append(
            Finding(
                code="live_trader_source_unreadable",
                category="startup",
                file=_rel_label(lt_path),
                line=None,
                detail=lt_err or "Failed to parse live_trader.py.",
            )
        )
    else:
        findings.extend(_audit_live_trader_source(lt_tree, lt_src, _rel_label(lt_path), lt_cls))

    cli_tree, _, cli_err = _parse_python(c_path)
    if cli_err or cli_tree is None:
        findings.append(
            Finding(
                code="cli_source_unreadable",
                category="startup",
                file=_rel_label(c_path),
                line=None,
                detail=cli_err or "Failed to parse cli.py.",
            )
        )
    else:
        findings.extend(_audit_cli_source(cli_tree, _rel_label(c_path)))

    dt_tree, _, dt_err = _parse_python(dt_path)
    if dt_err or dt_tree is None:
        findings.append(
            Finding(
                code="demo_trader_source_unreadable",
                category="startup",
                file=_rel_label(dt_path),
                line=None,
                detail=dt_err or "Failed to parse demo_trader.py.",
            )
        )
    else:
        findings.extend(_audit_demo_trader_inherited_paths(dt_tree, _rel_label(dt_path)))

    return findings


# ----------------------------------------------------------------------
# 5. Combined Fail-Closed Candidate Review Entrypoint
# ----------------------------------------------------------------------
def review_live_candidate(
    *,
    settings: BotSettings | None = None,
    graduation_status: GraduationStatus | None = None,
    db_path: Path | None = None,
    strict_trial: bool = False,
    require_production_venue: bool = True,
    allow_ws_guard_override: bool = False,
    require_pilot_intent_suffix: bool = True,
    include_code_audit: bool = True,
    live_trader_path: Path | None = None,
    cli_path: Path | None = None,
    demo_trader_path: Path | None = None,
    live_trader_cls: type[Any] | None = None,
) -> ReviewReport:
    """Run all offline preflight compatibility checks and fail closed on any gap.

    Never makes network/exchange calls, never reads env files or private keys,
    never writes to disk, never grants forward credit, and never authorizes trading.
    """
    settings_findings = check_pilot_policy_settings(
        settings,
        strict_trial=strict_trial,
        require_production_venue=require_production_venue,
        allow_ws_guard_override=allow_ws_guard_override,
    )
    grad_findings = check_graduation_compatibility(graduation_status)
    ledger_env = "production" if require_production_venue else "demo"
    ledger_findings = check_ledger_compatibility(
        db_path,
        trading_env=ledger_env,
        require_pilot_intent_suffix=require_pilot_intent_suffix,
    )
    code_findings = (
        audit_live_runner_and_cli(
            live_trader_path=live_trader_path,
            cli_path=cli_path,
            demo_trader_path=demo_trader_path,
            live_trader_cls=live_trader_cls,
        )
        if include_code_audit
        else [
            Finding(
                code="code_audit_omitted",
                category="startup",
                file="kalshi_weather/pilot100/candidate_review.py",
                line=None,
                detail="Static runner/CLI code audit was omitted; preflight fails closed.",
            )
        ]
    )

    all_findings = tuple(settings_findings + grad_findings + ledger_findings + code_findings)
    counts = Counter(f.category for f in all_findings if f.blocking)
    summary = {cat: counts.get(cat, 0) for cat in CATEGORIES}
    checks = {
        "pilot_settings_compatible": not any(f.blocking for f in settings_findings),
        "graduation_gates_compatible": not any(f.blocking for f in grad_findings),
        "ledger_compatible": not any(f.blocking for f in ledger_findings),
        "runner_and_cli_compatible": not any(f.blocking for f in code_findings),
    }
    compatible = not any(f.blocking for f in all_findings)
    return ReviewReport(
        compatible=compatible,
        findings=all_findings,
        summary_by_category=summary,
        checks=checks,
    )
