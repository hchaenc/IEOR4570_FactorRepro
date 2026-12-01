"""Owner: A. Run C's ExecutionSpec on the engine and answer in C's terms (schemas.ComputationOutcome).

    outcome, payload = run_execution_spec(execution_spec)
    label = policy.assign_label(verdict, outcome, rules["reference_comparison"]["tolerance_bps"])

`payload` is metrics.export_payload(...) (what the report and charts use); `outcome` is what C's policy
labels. Both come from the same computed series. Errors in the spec (bad columns, dates) become
success=False with the engine's message; they are failures of the plan, not technical errors.
"""

from factorrepro.engine import constructions, metrics, reference
from factorrepro.schemas import ComputationOutcome, ExecutionSpec
from factorrepro.schemas import ReferenceComparison as CReferenceComparison


def to_long_short_spec(ex: ExecutionSpec) -> constructions.LongShortSpec:
    legs = tuple(constructions.Leg(l.column, float(l.signed_weight)) for l in ex.construction.legs)
    return constructions.LongShortSpec(ex.dataset_id, legs, ex.date_range.start, ex.date_range.end,
                                       construction_id=ex.preset_id or ex.construction.fn_name)


def run_execution_spec(ex: ExecutionSpec) -> tuple[ComputationOutcome, dict | None]:
    if ex.unit_conversion != "none":
        return ComputationOutcome(execution_id=ex.execution_id, success=False,
                                  failure_reason="the engine works in percent; unit_conversion must be 'none'"), None
    try:
        result = constructions.compute_long_short(to_long_short_spec(ex))
    except (constructions.SpecError, constructions.ReferenceAccessError) as e:
        return ComputationOutcome(execution_id=ex.execution_id, success=False, failure_reason=str(e)), None
    cmp = reference.compare_to_preset_reference(result, ex.preset_id) if ex.preset_id else None
    payload = metrics.export_payload(result, cmp)
    ref = None
    if cmp is not None and not cmp.n_overlap:
        return ComputationOutcome(execution_id=ex.execution_id, success=False,
                                  failure_reason="the official series has no months in this window, so the "
                                                 "rebuild cannot be checked"), payload
    if cmp is not None:
        ref = CReferenceComparison(mean_err_bps=cmp.mean_abs_error * 100, max_err_bps=cmp.max_abs_error * 100,
                                   n_months=cmp.n_overlap, missing_months=cmp.missing_in_computed)
    return ComputationOutcome(
        execution_id=ex.execution_id, success=True, reference_comparison=ref,
        monthly_returns=[{"month": r["month"], "return_pct": r["return"]} for r in payload["series"]],
    ), payload
