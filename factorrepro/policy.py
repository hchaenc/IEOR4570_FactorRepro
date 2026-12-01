"""C3: labeling and confirmation policy.

Rules implemented here:
- technical failures (timeout, unreadable PDF, model API error) are reported
  as TECHNICAL_ERROR, never as D ("not feasible");
- computation failure or reference mismatch keeps the FAILURE label; it is
  never flipped to success;
- approved approximations keep label C even if the numbers happen to match;
- the tolerance is fixed in advance (registry/methods.yaml) and never relaxed
  after seeing results.
"""

from __future__ import annotations

from factorrepro.schemas import ComputationOutcome, Label, LabelResult, Verdict


def assign_label(
    verdict: Verdict,
    outcome: ComputationOutcome | None,
    tolerance_bps: float,
) -> LabelResult:
    if verdict == Verdict.NOT_FEASIBLE:
        return LabelResult(
            label=Label.D,
            explanation="missing data or capability; the specific gap is listed in the diff report",
        )

    if outcome is None:
        raise ValueError("a computation outcome is required to label anything except NOT_FEASIBLE")

    if outcome.technical_failure:
        return LabelResult(
            label=Label.TECHNICAL_ERROR,
            explanation=(
                "technical failure (timeout / unreadable input / model API error); "
                "reported as a technical issue, not as 'not reproducible'"
            ),
            notes=[outcome.failure_reason or ""],
        )

    if not outcome.success:
        return LabelResult(
            label=Label.FAILURE,
            explanation="computation failed; the failure label is kept and never reported as success",
            notes=[outcome.failure_reason or ""],
        )

    if verdict == Verdict.APPROXIMATION_REQUIRED:
        return LabelResult(
            label=Label.C,
            explanation=(
                "user-approved approximation was executed; results keep the approximate "
                "label even if they numerically match a reference"
            ),
        )

    if verdict == Verdict.EXACT:
        ref = outcome.reference_comparison
        if ref is None:
            return LabelResult(
                label=Label.B,
                explanation="rebuilt with exact definitions, but no independent reference series exists",
            )
        notes: list[str] = []
        if ref.missing_months:
            notes.append(
                f"{len(ref.missing_months)} month(s) missing from the comparison: "
                + ", ".join(ref.missing_months[:12])
            )
        if ref.max_err_bps <= tolerance_bps:
            notes.append(
                f"mean error {ref.mean_err_bps:.3f} bps, max error {ref.max_err_bps:.3f} bps, "
                f"tolerance {tolerance_bps} bps, {ref.n_months} months compared"
            )
            return LabelResult(
                label=Label.A,
                explanation="rebuilt and matches the independent reference within tolerance",
                notes=notes,
            )
        return LabelResult(
            label=Label.FAILURE,
            explanation=(
                f"reference mismatch: max error {ref.max_err_bps:.3f} bps exceeds the "
                f"pre-agreed tolerance {tolerance_bps} bps; the failure label is kept "
                "and the tolerance is not relaxed"
            ),
            notes=notes,
        )

    raise ValueError(
        f"cannot label a task whose verdict is {verdict.value}; supply the missing information first"
    )
