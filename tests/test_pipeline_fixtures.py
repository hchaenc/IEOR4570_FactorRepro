"""End-to-end runs of the C pipeline over fixtures F1-F4."""

from evals.runner import run_c_pipeline
from tests.loaders import load_cap, load_outcome, load_rules, load_spec
from factorrepro.schemas import Verdict
from factorrepro.state import Step


def test_f1_end_to_end_exact_to_label_a():
    state, execution, label = run_c_pipeline(
        "T-F1", load_spec("F1"), load_cap("F1"), load_rules(), "none", load_outcome("F1")
    )
    assert state.verdict == Verdict.EXACT
    assert execution is not None
    assert label.label == "A"
    assert state.step == Step.LABELED


def test_f2_never_executes_without_answers():
    state, execution, label = run_c_pipeline(
        "T-F2", load_spec("F2"), load_cap("F2"), load_rules(), "none", None
    )
    assert state.step == Step.WAITING_USER
    assert execution is None
    assert label is None


def test_f3_pending_then_accept_then_c():
    rules, spec, cap, outcome = load_rules(), load_spec("F3"), load_cap("F3"), load_outcome("F3")

    pending, _, _ = run_c_pipeline("T-F3", spec, cap, rules, "none", None)
    assert pending.step == Step.PENDING_CONFIRMATION  # nothing executes without a decision

    state, execution, label = run_c_pipeline("T-F3", spec, cap, rules, "accept", outcome)
    assert execution.approximations
    assert label.label == "C"
    assert state.step == Step.LABELED


def test_f3_cancel_stops():
    state, execution, label = run_c_pipeline(
        "T-F3", load_spec("F3"), load_cap("F3"), load_rules(), "cancel", None
    )
    assert state.step == Step.STOPPED
    assert execution is None
    assert label is None


def test_f4_failure_label_survives():
    state, execution, label = run_c_pipeline(
        "T-F4", load_spec("F4"), load_cap("F4"), load_rules(), "none", load_outcome("F4")
    )
    assert execution is not None  # computation ran
    assert label.label == "FAILURE"
    assert state.step == Step.LABELED
