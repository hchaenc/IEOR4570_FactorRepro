"""C3: task state machine for the C-side pipeline.

Tracks where a task is, holds the user confirmation, and invalidates it when
parameters change. Pure backend logic: no UI and no API here (those belong to
B and A).

Valid flow:
    extracted -> checked -> compiled -> computed -> labeled            (exact)
    checked -> pending_confirmation -> compiled -> computed -> labeled (accepted approximation)
    checked -> pending_confirmation -> stopped                         (cancelled)
    checked -> waiting_user -> checked                                 (missing info supplied)
Any parameter change invalidates the confirmation; a pending confirmation
returns to checked, and re-checking is required before anything executes.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from factorrepro.schemas import Confirmation, Verdict


class Step(str, Enum):
    EXTRACTED = "extracted"
    CHECKED = "checked"
    PENDING_CONFIRMATION = "pending_confirmation"
    WAITING_USER = "waiting_user"
    COMPILED = "compiled"
    COMPUTED = "computed"
    LABELED = "labeled"
    STOPPED = "stopped"


ALLOWED_TRANSITIONS: dict[Step, set[Step]] = {
    Step.EXTRACTED: {Step.CHECKED},
    Step.CHECKED: {Step.PENDING_CONFIRMATION, Step.WAITING_USER, Step.COMPILED, Step.LABELED},
    Step.PENDING_CONFIRMATION: {Step.COMPILED, Step.STOPPED, Step.CHECKED},
    Step.WAITING_USER: {Step.CHECKED, Step.STOPPED},
    Step.COMPILED: {Step.COMPUTED},
    Step.COMPUTED: {Step.LABELED},
    Step.LABELED: set(),
    Step.STOPPED: set(),
}


class InvalidTransition(Exception):
    pass


class TaskState(BaseModel):
    task_id: str
    spec_id: str
    step: Step = Step.EXTRACTED
    verdict: Optional[Verdict] = None
    spec_hash: Optional[str] = None
    confirmation: Optional[Confirmation] = None
    params: dict = Field(default_factory=dict)
    history: list[str] = Field(default_factory=list)

    def _transition(self, new_step: Step, note: str) -> None:
        if new_step not in ALLOWED_TRANSITIONS.get(self.step, set()):
            raise InvalidTransition(
                f"invalid transition {self.step.value} -> {new_step.value}: {note}"
            )
        self.step = new_step
        self.history.append(f"{self.step.value}: {note}")

    def record_checked(self, verdict: Verdict | str, note: str = "") -> None:
        if self.step != Step.EXTRACTED or self.verdict is not None:
            raise InvalidTransition(
                "compatibility already recorded; use recheck() after user input"
            )
        self.verdict = Verdict(verdict)
        self._transition(Step.CHECKED, note or f"compatibility verdict: {self.verdict.value}")

    def recheck(self, verdict: Verdict | str, note: str = "") -> None:
        """New verdict after the user supplied information or parameters changed."""
        if self.step not in {Step.WAITING_USER, Step.CHECKED}:
            raise InvalidTransition(f"cannot re-check from step {self.step.value}")
        self.verdict = Verdict(verdict)
        self.confirmation = None
        if self.step == Step.WAITING_USER:
            self._transition(Step.CHECKED, note or f"re-check verdict: {self.verdict.value}")

    def to_waiting_user(self, note: str) -> None:
        self._transition(Step.WAITING_USER, note)

    def to_stopped(self, note: str) -> None:
        self._transition(Step.STOPPED, note)

    def open_confirmation(self, spec_hash: str) -> None:
        self.spec_hash = spec_hash
        self.confirmation = Confirmation(status="pending", spec_hash=spec_hash)
        self._transition(Step.PENDING_CONFIRMATION, "approximation awaiting user confirmation")

    def accept_confirmation(self) -> None:
        if (
            self.step != Step.PENDING_CONFIRMATION
            or self.confirmation is None
            or self.confirmation.status != "pending"
        ):
            raise InvalidTransition("no pending approximation to accept")
        self.confirmation.status = "accepted"
        self.history.append("user accepted the approximation")

    def cancel_confirmation(self) -> None:
        if (
            self.step != Step.PENDING_CONFIRMATION
            or self.confirmation is None
            or self.confirmation.status != "pending"
        ):
            raise InvalidTransition("no pending approximation to cancel")
        self.confirmation.status = "cancelled"
        self._transition(Step.STOPPED, "user cancelled; no execution spec is produced")

    def invalidate_confirmation(self, reason: str = "parameters changed") -> None:
        if self.confirmation is not None and self.confirmation.status in {"pending", "accepted"}:
            self.confirmation.status = "invalidated"
            self.history.append(f"confirmation invalidated: {reason}")
            if self.step == Step.PENDING_CONFIRMATION:
                self._transition(Step.CHECKED, "re-run compatibility after invalidation")

    def update_params(self, new_params: dict) -> None:
        """Any parameter change invalidates an existing confirmation."""
        if new_params != self.params:
            self.params = dict(new_params)
            self.invalidate_confirmation("parameters changed")

    def to_compiled(self) -> None:
        self._transition(Step.COMPILED, "execution spec compiled")

    def to_computed(self) -> None:
        self._transition(Step.COMPUTED, "engine returned results")

    def to_labeled(self, label: str) -> None:
        self._transition(Step.LABELED, f"final label: {label}")
