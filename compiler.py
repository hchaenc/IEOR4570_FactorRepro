"""C2: turn an approved match into an ExecutionSpec that A's engine can run.

Hard rules:
- an ExecutionSpec is produced ONLY when the verdict is exact, or when the
  verdict is approximation_required AND the user explicitly accepted it;
- column names come from the dataset capability only (never invented);
- confirmable differences are recorded on the ExecutionSpec as approximations;
- the confirmation binds to the spec hash, so any parameter change invalidates
  it and compilation is refused until the user confirms again.
"""

from __future__ import annotations

import fnmatch
from enum import Enum
from typing import Any, Optional

from schemas import (
    ApproximationRecord,
    Confirmation,
    Construction,
    DataCapability,
    DateRange,
    DiffReport,
    DiffSeverity,
    ExecutionSpec,
    Leg,
    ResearchSpec,
    TableDef,
    Verdict,
    compute_spec_hash,
)


class CompilerError(Exception):
    """Raised when no executable plan may be produced. The message states why."""


def _jsonable(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _fatal_summary(diff: DiffReport) -> str:
    parts = [
        f"{d.field}: spec={_jsonable(d.spec_value)} vs data={_jsonable(d.data_value)}"
        for d in diff.diffs
        if d.severity == DiffSeverity.FATAL
    ]
    return "; ".join(parts) or "not feasible"


def _resolve_monthly_table(cap: DataCapability) -> TableDef:
    monthly = [t for t in cap.tables_in_file if "monthly" in t.name.lower()]
    if not monthly:
        raise CompilerError(
            f"dataset '{cap.dataset_id}' exposes no monthly table; refusing to guess"
        )
    return monthly[0]


def _resolve_legs(template: dict, cap: DataCapability) -> list[Leg]:
    """Resolve the method's column patterns against the dataset's real columns.

    Patterns are matched case-insensitively (fnmatch glob). Each pattern must
    resolve; missing columns are an error, never silently skipped.
    """
    by_lower = {c.name.lower(): c.name for c in cap.columns}
    legs: list[Leg] = []
    for side, sign in (("long", 1.0), ("short", -1.0)):
        patterns = template["legs"][side]
        matched: list[str] = []
        for pattern in patterns:
            hits = [original for low, original in by_lower.items() if fnmatch.fnmatch(low, pattern.lower())]
            if not hits:
                raise CompilerError(
                    f"construction '{template['fn_name']}' needs a column matching "
                    f"'{pattern}' but dataset '{cap.dataset_id}' has none; "
                    "refusing to invent columns"
                )
            matched.append(hits[0])
        if not matched:
            raise CompilerError(f"construction '{template['fn_name']}' has an empty {side} leg")
        weight = sign / len(matched)
        legs.extend(Leg(column=name, signed_weight=weight) for name in matched)
    return legs


def compile_execution(
    spec: ResearchSpec,
    cap: DataCapability,
    diff: DiffReport,
    confirmation: Optional[Confirmation],
    rules: dict,
) -> ExecutionSpec:
    if diff.spec_id != spec.spec_id or diff.dataset_id != cap.dataset_id:
        raise CompilerError("diff report does not match the given spec/dataset")

    spec_hash = compute_spec_hash(spec)

    if diff.verdict == Verdict.NEEDS_INFO:
        raise CompilerError(
            "not executable: required information is missing (" + "; ".join(diff.questions) + ")"
        )
    if diff.verdict == Verdict.NOT_FEASIBLE:
        raise CompilerError("not executable: " + _fatal_summary(diff))
    if diff.verdict == Verdict.APPROXIMATION_REQUIRED:
        if confirmation is None or confirmation.status != "accepted":
            raise CompilerError(
                "not executable: approximation requires explicit user confirmation"
            )
        if confirmation.spec_hash and confirmation.spec_hash != spec_hash:
            raise CompilerError(
                "confirmation is stale: parameters changed after the user accepted "
                "(spec hash mismatch); confirm again"
            )

    method = spec.target_method.value
    template = rules.get("constructions", {}).get(method)
    if template is None:
        raise CompilerError(f"no construction template registered for method '{method}'")

    table = _resolve_monthly_table(cap)
    legs = _resolve_legs(template, cap)
    approximations = [
        ApproximationRecord(
            field=d.field,
            spec_value=_jsonable(d.spec_value),
            executed_value=_jsonable(d.data_value),
            reason="user-approved approximation recorded in the diff report",
        )
        for d in diff.diffs
        if d.severity == DiffSeverity.CONFIRMABLE
    ]

    if diff.verdict == Verdict.EXACT:
        label_target = "A" if (cap.reference_series and cap.reference_series.definition_match) else "B"
    else:
        label_target = "C"

    confirmation_used = confirmation or Confirmation(status="not_required", spec_hash=spec_hash)

    return ExecutionSpec(
        execution_id=f"{spec.spec_id}::{cap.dataset_id}",
        spec_id=spec.spec_id,
        spec_hash=spec_hash,
        dataset_id=cap.dataset_id,
        table_name=table.name,
        construction=Construction(fn_name=template["fn_name"], legs=legs),
        date_range=DateRange(start=cap.coverage_start, end=cap.coverage_end),
        frequency="monthly",
        unit_conversion="percent_to_decimal" if cap.units == "percent" else "none",
        approximations=approximations,
        confirmation=confirmation_used,
        label_target=label_target,
    )
