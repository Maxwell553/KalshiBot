"""Distinguish historical demo discrepancies from changes without waiving either."""
from datetime import datetime, timezone

from research.cancellation_history import _gap_activity, _gaps


def snapshot(local, remote):
    return {
        "local_only_terms": local,
        "exchange_receipts": {
            key: {"terms": term, "receipt": f"receipt-{term}", "local_match": False}
            for key, term in remote.items()
        },
    }


def at(hour, report):
    return datetime(2026, 12, 17, hour, tzinfo=timezone.utc), _gaps(report)


def test_new_baseline_and_identical_history():
    sample = snapshot({"a": "terms"}, {"b": "other"})
    assert _gap_activity(sample, [])["status"] == "no_baseline"
    result = _gap_activity(sample, [at(10, sample), at(9, sample)])
    assert result["status"] == "unchanged"
    assert result["unchanged_across_all"] == result["current"] == 2
    assert result["new_since_previous"] == 0


def test_same_total_can_hide_replacement_and_revised_terms():
    first = snapshot({"old": "x"}, {"b": "y"})
    latest = snapshot({"new": "x"}, {"b": "z"})
    result = _gap_activity(latest, [at(10, first), at(9, latest)])
    assert result["status"] == "changed"
    assert result["unchanged_across_all"] == 0
    assert result["new_since_previous"] == result["absent_since_previous"] == 1
    assert result["changed_since_previous"] == 1


def test_changed_direction_and_reappearing_gap_never_called_stable():
    first = snapshot({"a": "x"}, {})
    flipped = snapshot({}, {"a": "x"})
    result = _gap_activity(first, [at(9, first), at(10, flipped), at(11, first)])
    assert result["status"] == "changed"
    assert result["unchanged_across_all"] == 0
    assert result["new_since_previous"] == 0
