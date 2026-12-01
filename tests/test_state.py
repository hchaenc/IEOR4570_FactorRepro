"""C3 state machine: valid flow, invalid jumps, confirmation lifecycle."""

import pytest

from factorrepro.state import InvalidTransition, Step, TaskState


def _state() -> TaskState:
    return TaskState(task_id="T", spec_id="S")


def test_happy_exact_path():
    state = _state()
    state.record_checked("exact")
    state.to_compiled()
    state.to_computed()
    state.to_labeled("A")
    assert state.step == Step.LABELED


def test_invalid_jump_rejected():
    state = _state()
    with pytest.raises(InvalidTransition):
        state.to_compiled()  # EXTRACTED -> COMPILED is not allowed


def test_accept_then_cannot_cancel():
    state = _state()
    state.record_checked("approximation_required")
    state.open_confirmation("h1")
    state.accept_confirmation()
    with pytest.raises(InvalidTransition):
        state.cancel_confirmation()  # already accepted, no longer pending
    state.to_compiled()
    state.to_computed()
    state.to_labeled("C")


def test_cancel_stops_without_execution():
    state = _state()
    state.record_checked("approximation_required")
    state.open_confirmation("h1")
    state.cancel_confirmation()
    assert state.step == Step.STOPPED
    assert state.confirmation.status == "cancelled"


def test_param_change_invalidates_accepted_confirmation():
    state = _state()
    state.record_checked("approximation_required")
    state.open_confirmation("h1")
    state.accept_confirmation()
    state.update_params({"date_range": {"start": "2025-01", "end": "2025-06"}})
    assert state.confirmation.status == "invalidated"


def test_param_change_invalidates_pending_confirmation():
    state = _state()
    state.record_checked("approximation_required")
    state.open_confirmation("h1")
    state.update_params({"date_range": {"start": "2025-01", "end": "2025-06"}})
    assert state.confirmation.status == "invalidated"
    assert state.step == Step.CHECKED  # back to checked, must re-confirm
