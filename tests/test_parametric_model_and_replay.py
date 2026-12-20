"""Tests for parametric Student-t market fitting, DSM-pinned-tail guard, and posterior calibration."""

from __future__ import annotations

from kalshi_weather.model import (
    BracketSpec,
    fit_parametric_market_temp_probs,
    shrink_event_probs_with_traded_books,
)


def _sample_six_brackets() -> dict[str, BracketSpec]:
    return {
        "EVT-T44": BracketSpec("EVT-T44", "less", None, 44.0),
        "EVT-B44.5": BracketSpec("EVT-B44.5", "between", 44.0, 45.0),
        "EVT-B46.5": BracketSpec("EVT-B46.5", "between", 46.0, 47.0),
        "EVT-B48.5": BracketSpec("EVT-B48.5", "between", 48.0, 49.0),
        "EVT-B50.5": BracketSpec("EVT-B50.5", "between", 50.0, 51.0),
        "EVT-T51": BracketSpec("EVT-T51", "greater", 51.0, None),
    }


def test_fit_parametric_market_temp_probs_preserves_tight_core_and_removes_overround() -> None:
    specs = _sample_six_brackets()
    # Tight core brackets around 46-49F, with wide-spread overpriced tail books pushing sum(mids) > 1.15
    quotes = [
        ("EVT-T44", specs["EVT-T44"], 0.01, 0.15),      # mid=0.08 wide tail
        ("EVT-B44.5", specs["EVT-B44.5"], 0.10, 0.14),  # mid=0.12
        ("EVT-B46.5", specs["EVT-B46.5"], 0.37, 0.39),  # mid=0.38 tight core
        ("EVT-B48.5", specs["EVT-B48.5"], 0.34, 0.36),  # mid=0.35 tight core
        ("EVT-B50.5", specs["EVT-B50.5"], 0.09, 0.13),  # mid=0.11
        ("EVT-T51", specs["EVT-T51"], 0.02, 0.22),      # mid=0.12 wide tail
    ]
    probs = fit_parametric_market_temp_probs(quotes)
    assert probs is not None
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    # Tight core brackets stay close to their 2c tight quotes instead of being dragged down ~15%
    assert 0.33 <= probs["EVT-B46.5"] <= 0.43
    assert 0.30 <= probs["EVT-B48.5"] <= 0.40
    # Wide overpriced tail books get priced substantially below their bloated midpoints
    assert probs["EVT-T44"] < 0.08
    assert probs["EVT-T51"] < 0.12


def test_shrink_event_probs_blocks_non_dsm_lock_override_on_pinned_tail() -> None:
    specs = _sample_six_brackets()
    # Market is pinned at 0.98/1.00 on B48.5 and 0.00/0.02 on all others; coarse non-DSM METAR
    # mistakenly sets locked=True with p_weather=0.75 on B46.5. Without DSM confirmation,
    # the posterior must NOT override the pinned market!
    entries = [
        ("EVT-T44", 0.01, 0.00, 0.02, True, True),
        ("EVT-B44.5", 0.02, 0.00, 0.02, True, True),
        ("EVT-B46.5", 0.75, 0.00, 0.02, True, True),
        ("EVT-B48.5", 0.18, 0.98, 1.00, True, True),
        ("EVT-B50.5", 0.03, 0.00, 0.02, True, True),
        ("EVT-T51", 0.01, 0.00, 0.02, True, True),
    ]
    probs, _ = shrink_event_probs_with_traded_books(
        entries,
        is_partition=True,
        bracket_specs=specs,
        obs_is_dsm_confirmed=False,
    )
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert probs["EVT-B48.5"] > 0.90
    assert probs["EVT-B46.5"] < 0.05


def test_shrink_event_probs_allows_dsm_confirmed_lock_on_open_non_pinned_book() -> None:
    specs = _sample_six_brackets()
    entries = [
        ("EVT-T44", 0.005, 0.00, 0.02, True, True),
        ("EVT-B44.5", 0.005, 0.02, 0.06, True, True),
        ("EVT-B46.5", 0.01, 0.15, 0.25, True, True),
        ("EVT-B48.5", 0.96, 0.55, 0.65, True, True),
        ("EVT-B50.5", 0.01, 0.10, 0.20, True, True),
        ("EVT-T51", 0.01, 0.00, 0.04, True, True),
    ]
    probs, _ = shrink_event_probs_with_traded_books(
        entries,
        is_partition=True,
        bracket_specs=specs,
        obs_is_dsm_confirmed=True,
    )
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert probs["EVT-B48.5"] > 0.85


def test_parametric_fit_does_not_let_penny_pins_erase_live_dal_favorite() -> None:
    """Narrow tail quotes must not displace the two-sided favorite."""
    specs = {
        "KXLOWTDAL-26DEC20-T35": BracketSpec("KXLOWTDAL-26DEC20-T35", "less", None, 35.0),
        "KXLOWTDAL-26DEC20-B35.5": BracketSpec("KXLOWTDAL-26DEC20-B35.5", "between", 35.0, 36.0),
        "KXLOWTDAL-26DEC20-B37.5": BracketSpec("KXLOWTDAL-26DEC20-B37.5", "between", 37.0, 38.0),
        "KXLOWTDAL-26DEC20-B39.5": BracketSpec("KXLOWTDAL-26DEC20-B39.5", "between", 39.0, 40.0),
        "KXLOWTDAL-26DEC20-B41.5": BracketSpec("KXLOWTDAL-26DEC20-B41.5", "between", 41.0, 42.0),
        "KXLOWTDAL-26DEC20-T42": BracketSpec("KXLOWTDAL-26DEC20-T42", "greater", 42.0, None),
    }
    quotes = [
        ("KXLOWTDAL-26DEC20-T35", specs["KXLOWTDAL-26DEC20-T35"], 0.25, 0.49),
        ("KXLOWTDAL-26DEC20-B35.5", specs["KXLOWTDAL-26DEC20-B35.5"], 0.02, 0.03),
        ("KXLOWTDAL-26DEC20-B37.5", specs["KXLOWTDAL-26DEC20-B37.5"], 0.53, 0.74),
        ("KXLOWTDAL-26DEC20-B39.5", specs["KXLOWTDAL-26DEC20-B39.5"], 0.00, 0.01),
        ("KXLOWTDAL-26DEC20-B41.5", specs["KXLOWTDAL-26DEC20-B41.5"], 0.00, 0.01),
        ("KXLOWTDAL-26DEC20-T42", specs["KXLOWTDAL-26DEC20-T42"], 0.00, 0.01),
    ]
    fit = fit_parametric_market_temp_probs(quotes)
    assert fit is not None
    assert fit["KXLOWTDAL-26DEC20-B37.5"] > fit["KXLOWTDAL-26DEC20-T35"]
    assert fit["KXLOWTDAL-26DEC20-B37.5"] > 0.50
    entries = [
        ("KXLOWTDAL-26DEC20-T35", 0.0068, 0.25, 0.49, False, False),
        ("KXLOWTDAL-26DEC20-B35.5", 0.0183, 0.02, 0.03, False, False),
        ("KXLOWTDAL-26DEC20-B37.5", 0.0876, 0.53, 0.74, False, False),
        ("KXLOWTDAL-26DEC20-B39.5", 0.4713, 0.00, 0.01, False, False),
        ("KXLOWTDAL-26DEC20-B41.5", 0.4150, 0.00, 0.01, False, False),
        ("KXLOWTDAL-26DEC20-T42", 0.0010, 0.00, 0.01, False, False),
    ]
    probs, _ = shrink_event_probs_with_traded_books(
        entries,
        is_partition=True,
        bracket_specs=specs,
        obs_is_dsm_confirmed=False,
        use_parametric_model=True,
    )
    assert probs["KXLOWTDAL-26DEC20-B37.5"] > probs["KXLOWTDAL-26DEC20-T35"]
    assert probs["KXLOWTDAL-26DEC20-B37.5"] <= 0.80
    assert probs["KXLOWTDAL-26DEC20-B39.5"] < 0.20
