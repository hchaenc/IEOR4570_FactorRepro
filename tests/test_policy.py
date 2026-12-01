"""C3 labeling policy: labels A/B/C/D, technical errors, failure retention."""

from tests.loaders import load_outcome
from factorrepro.policy import assign_label
from factorrepro.schemas import Verdict


def test_exact_within_tolerance_is_a():
    result = assign_label(Verdict.EXACT, load_outcome("F1"), tolerance_bps=0.5)
    assert result.label == "A"
    assert result.notes


def test_exact_without_reference_is_b():
    outcome = load_outcome("F1").model_copy(update={"reference_comparison": None})
    result = assign_label(Verdict.EXACT, outcome, tolerance_bps=0.5)
    assert result.label == "B"


def test_approved_approximation_keeps_c():
    result = assign_label(Verdict.APPROXIMATION_REQUIRED, load_outcome("F3"), tolerance_bps=0.5)
    assert result.label == "C"


def test_reference_mismatch_keeps_failure():
    result = assign_label(Verdict.EXACT, load_outcome("F4"), tolerance_bps=0.5)
    assert result.label == "FAILURE"
    assert "tolerance" in result.explanation


def test_missing_months_are_reported():
    result = assign_label(Verdict.EXACT, load_outcome("F4"), tolerance_bps=0.5)
    assert any("missing" in note for note in result.notes)


def test_technical_failure_is_not_d():
    outcome = load_outcome("F1").model_copy(
        update={"technical_failure": True, "failure_reason": "model timeout"}
    )
    result = assign_label(Verdict.EXACT, outcome, tolerance_bps=0.5)
    assert result.label == "TECHNICAL_ERROR"


def test_computation_failure_keeps_failure():
    outcome = load_outcome("F1").model_copy(
        update={"success": False, "failure_reason": "missing column"}
    )
    result = assign_label(Verdict.EXACT, outcome, tolerance_bps=0.5)
    assert result.label == "FAILURE"


def test_not_feasible_is_d_even_without_outcome():
    result = assign_label(Verdict.NOT_FEASIBLE, None, tolerance_bps=0.5)
    assert result.label == "D"
