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
import re
from enum import Enum
from typing import Any, Optional

from factorrepro.schemas import (
    ApproximationRecord,
    Confirmation,
    Construction,
    DataCapability,
    DateRange,
    DiffItem,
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


def _preset_legs(preset_id: str, cap: DataCapability) -> list[Leg]:
    """Legs of one of A's presets. Columns come from A's registry; each must exist in the capability."""
    from factorrepro.engine import constructions

    legs = [Leg(column=l.column, signed_weight=l.weight) for l in constructions.spec_from_preset(preset_id).legs]
    have = {c.name for c in cap.columns}
    missing = [l.column for l in legs if l.column not in have]
    if missing:
        raise CompilerError(f"preset '{preset_id}' uses columns {missing} that dataset '{cap.dataset_id}' lacks")
    return legs


def compile_execution(
    spec: ResearchSpec,
    cap: DataCapability,
    diff: DiffReport,
    confirmation: Optional[Confirmation],
    rules: dict,
    preset_id: Optional[str] = None,
    date_range: Optional[DateRange] = None,
    preview: bool = False,
) -> ExecutionSpec:
    """preset_id: take the legs from A's preset instead of the column-pattern template.
    date_range: months to run (default: the dataset's whole coverage).
    preview: build the plan of an approximation the user has NOT accepted yet, so it can be shown for
    approval; the result carries confirmation status 'pending' and must not be executed as is."""
    if diff.spec_id != spec.spec_id or diff.dataset_id != cap.dataset_id:
        raise CompilerError("diff report does not match the given spec/dataset")

    spec_hash = compute_spec_hash(spec)

    if diff.verdict == Verdict.NEEDS_INFO:
        raise CompilerError(
            "not executable: required information is missing (" + "; ".join(diff.questions) + ")"
        )
    if diff.verdict == Verdict.NOT_FEASIBLE:
        raise CompilerError("not executable: " + _fatal_summary(diff))
    if diff.verdict == Verdict.APPROXIMATION_REQUIRED and preview:
        confirmation = Confirmation(status="pending", spec_hash=spec_hash)
    elif diff.verdict == Verdict.APPROXIMATION_REQUIRED:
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
    table = _resolve_monthly_table(cap)
    if preset_id:
        fn_name, legs = preset_id, _preset_legs(preset_id, cap)
    else:
        template = rules.get("constructions", {}).get(method)
        if template is None:
            raise CompilerError(f"no construction template registered for method '{method}'")
        fn_name, legs = template["fn_name"], _resolve_legs(template, cap)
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
        preset_id=preset_id,
        spec_id=spec.spec_id,
        spec_hash=spec_hash,
        dataset_id=cap.dataset_id,
        table_name=table.name,
        construction=Construction(fn_name=fn_name, legs=legs),
        date_range=date_range or DateRange(start=cap.coverage_start, end=cap.coverage_end),
        frequency="monthly",
        unit_conversion="none",  # A's engine and reference check work in percent
        approximations=approximations,
        confirmation=confirmation_used,
        label_target=label_target,
    )


# ---------------------------------------------------------------------------------------------------------
# Real-data entry point used by B's orchestrator (factorrepro/orchestrator.py calls plan_execution).

_RANK = {Verdict.EXACT: 0, Verdict.APPROXIMATION_REQUIRED: 1, Verdict.NEEDS_INFO: 2, Verdict.NOT_FEASIBLE: 3}
_STATUS = {Verdict.EXACT: "exact", Verdict.APPROXIMATION_REQUIRED: "approximate",
           Verdict.NEEDS_INFO: "needs_information", Verdict.NOT_FEASIBLE: "unsupported"}
_SEVERITY = {DiffSeverity.FATAL: "blocking", DiffSeverity.CONFIRMABLE: "approximation",
             DiffSeverity.INFORMATIONAL: "unverified"}


# registry/datasets.yaml documents this universe for every current portfolio dataset.
_PORTFOLIO_MARKET = "us"


def _market_differences(market: str | None) -> list[DiffItem]:
    if market == _PORTFOLIO_MARKET:
        return []
    if market is None:
        return [DiffItem(
            field="market_universe", spec_value=None, data_value=_PORTFOLIO_MARKET,
            severity=DiffSeverity.INFORMATIONAL,
            evidence="The paper's market is unknown. The portfolio data covers U.S. stocks.",
        )]
    return [DiffItem(
        field="market_universe", spec_value=market, data_value=_PORTFOLIO_MARKET,
        severity=DiffSeverity.FATAL, evidence="The portfolio data covers U.S. stocks only.",
    )]


_REQUESTED_MONTH = re.compile(r"(?!0000)[0-9]{4}-(?:0[1-9]|1[0-2])")


def requested_window_issue(start: str | None, end: str | None) -> DiffItem | None:
    for label, month in (("Start", start), ("End", end)):
        if month and _REQUESTED_MONTH.fullmatch(month) is None:
            return DiffItem(field="sample_window", spec_value=[start, end], data_value=None,
                            severity=DiffSeverity.FATAL,
                            evidence=f"{label} month {month!r} must be a valid YYYY-MM month.")
    if start and end and start > end:
        return DiffItem(field="sample_window", spec_value=[start, end], data_value=None,
                        severity=DiffSeverity.FATAL, evidence="Start month is after end month.")
    return None


def sample_window(spec: ResearchSpec, cap: DataCapability, start: Optional[str] = None,
                  end: Optional[str] = None) -> tuple[Optional[DateRange], list]:
    """Months to run: the user's override, else the paper's sample, clipped to the data.

    Clipping is a confirmable difference (the paper's own window cannot be run in full); an unstated
    sample is informational (all available months are used and the report says so)."""
    want_s, want_e = start or spec.sample_start, end or spec.sample_end
    diffs = []
    if want_s is None or want_e is None:
        diffs.append(DiffItem(field="sample_window", spec_value=[want_s, want_e],
                              data_value=[cap.coverage_start, cap.coverage_end],
                              severity=DiffSeverity.INFORMATIONAL,
                              evidence="sample period not fully stated; the missing end uses the data's limit"))
    s, e = want_s or cap.coverage_start, want_e or cap.coverage_end
    if s > e:
        diffs.append(DiffItem(field="sample_window", spec_value=[s, e], data_value=None,
                              severity=DiffSeverity.FATAL, evidence="start is after end"))
        return None, diffs
    # Dates the user typed in are kept as typed: the orchestrator clips them to the data and says so.
    # Only the paper's own window is clipped here, and that is an approximation the user must accept.
    cs = s if start else max(s, cap.coverage_start)
    ce = e if end else min(e, cap.coverage_end)
    if max(cs, cap.coverage_start) > min(ce, cap.coverage_end):
        diffs.append(DiffItem(field="sample_window", spec_value=[s, e],
                              data_value=[cap.coverage_start, cap.coverage_end], severity=DiffSeverity.FATAL,
                              evidence="the requested months are entirely outside the data"))
        return None, diffs
    if (cs, ce) != (s, e):
        diffs.append(DiffItem(field="sample_window", spec_value=[s, e], data_value=[cs, ce],
                              severity=DiffSeverity.CONFIRMABLE,
                              evidence=f"data covers {cap.coverage_start}..{cap.coverage_end}; the paper's "
                                       f"sample can only be run as {cs}..{ce}"))
    return DateRange(start=cs, end=ce), diffs


def _with_extra_diffs(report: DiffReport, extra: list) -> DiffReport:
    diffs = list(report.diffs) + list(extra)
    if any(d.severity == DiffSeverity.FATAL for d in diffs):
        verdict = Verdict.NOT_FEASIBLE
    elif report.verdict == Verdict.NEEDS_INFO:
        verdict = Verdict.NEEDS_INFO
    elif any(d.severity == DiffSeverity.CONFIRMABLE for d in diffs):
        verdict = Verdict.APPROXIMATION_REQUIRED
    else:
        verdict = Verdict.EXACT
    return report.model_copy(update={"diffs": diffs, "verdict": verdict,
                                     "can_execute_without_confirmation": verdict == Verdict.EXACT})


def _direction_difference(pid: str, paper: str, preset: str) -> DiffItem:
    """The paper reports the opposite spread of the preset (e.g. high-minus-low volatility).

    The same legs with swapped signs give exactly the paper's spread, so this never blocks. A preset with an
    official series keeps its own sign (so the reference check still means something) and asks the user to
    accept that; a preset without one is simply built in the paper's direction."""
    from factorrepro.engine import reference

    if reference.preset_reference(pid) is not None:
        return DiffItem(field="direction", spec_value=paper, data_value=preset, severity=DiffSeverity.CONFIRMABLE,
                        evidence=f"The paper reports {paper.replace('_', ' ')}; the official series is "
                                 f"{preset.replace('_', ' ')}. It is computed and checked in the official "
                                 "direction, so the paper's spread is this series with the sign flipped.")
    return DiffItem(field="direction", spec_value=paper, data_value=preset, severity=DiffSeverity.INFORMATIONAL,
                    evidence=f"Built as {paper.replace('_', ' ')}, as the paper reports it "
                             "(the library's legs with the signs swapped).")


def _plan_difference(diff: DiffItem) -> dict:
    return {"field": diff.field, "paper": _jsonable(diff.spec_value), "data": _jsonable(diff.data_value),
            "severity": _SEVERITY[diff.severity], "detail": diff.evidence}


def _explain(verdict: Verdict, report: DiffReport, preset_id: Optional[str]) -> str:
    if verdict == Verdict.EXACT:
        return f"Matches {preset_id} on every checked field."
    if verdict == Verdict.APPROXIMATION_REQUIRED:
        n = sum(d.severity == DiffSeverity.CONFIRMABLE for d in report.diffs)
        return (f"Closest available construction is {preset_id}; {n} field(s) differ from the paper. "
                "Approve to run it as an approximation (label C).")
    if verdict == Verdict.NEEDS_INFO:
        return "The paper does not state: " + "; ".join(report.questions)
    fatal = [d for d in report.diffs if d.severity == DiffSeverity.FATAL]
    return "Not possible with the current data: " + "; ".join(
        f"{d.field} paper={_jsonable(d.spec_value)!r} data={_jsonable(d.data_value)!r}" for d in fatal)


def plan_execution(spec, start: Optional[str] = None, end: Optional[str] = None,
                   rules: Optional[dict] = None) -> dict:
    """B's ResearchSpec -> C's verdict over every candidate dataset -> A's execution input.

    Returns the dict documented in factorrepro/orchestrator.py, plus C's own records
    (c_verdict, label_target, candidates, execution_spec) for the report and the evals."""
    from factorrepro import bridge
    from factorrepro.compatibility import _unknown_required, check_compatibility, load_rules
    from factorrepro.engine import capability, constructions

    rules = rules or load_rules()
    c_spec, notes = bridge.to_c_spec(spec)
    base = {"interim": False, "missing": [], "differences": [], "execution": None,
            "requires_confirmation": False, "notes": notes, "candidates": [], "execution_spec": None,
            "label_target": "D"}
    if issue := requested_window_issue(start, end):
        return dict(base, status="unsupported", c_verdict=Verdict.NOT_FEASIBLE.value,
                    differences=[_plan_difference(issue)], explanation=issue.evidence)
    method = c_spec.target_method.value
    if spec.factor_family.value is None:
        return dict(base, status="needs_information", c_verdict=Verdict.NEEDS_INFO.value, missing=["factor_family"],
                    explanation="The paper text did not identify which factor to build.")
    presets = rules.get("presets_by_method", {}).get(method)
    if not presets:
        return dict(base, status="unsupported", c_verdict=Verdict.NOT_FEASIBLE.value,
                    explanation=f"No construction for factor family '{spec.factor_family.value}' "
                                "in the current data library.")

    market_diffs = _market_differences(c_spec.definition.market_universe)
    paper_direction = c_spec.definition.direction
    preset_defs = constructions.list_presets()
    checked = []
    for i, pid in enumerate(presets):
        cap = capability.preset_capability(pid)
        report = check_compatibility(c_spec, cap, rules)
        window, wdiffs = sample_window(c_spec, cap, start, end)
        extra_diffs = market_diffs + wdiffs
        # SMB's custom legs buy the three small portfolios and sell the three big ones.
        preset_direction = "low_minus_high" if pid == "smb_2x3" else preset_defs[pid].get("direction")
        if paper_direction and preset_direction and paper_direction != preset_direction:
            extra_diffs.append(_direction_difference(pid, paper_direction, preset_direction))
        report = _with_extra_diffs(report, extra_diffs)
        n_real = sum(d.severity != DiffSeverity.INFORMATIONAL for d in report.diffs)
        checked.append(((_RANK[report.verdict], n_real, i), pid, cap, report, window))
    _, pid, cap, report, window = min(checked, key=lambda c: c[0])

    out = dict(base, status=_STATUS[report.verdict], c_verdict=report.verdict.value,
               explanation=_explain(report.verdict, report, pid),
               questions=list(report.questions),
               candidates=[{"preset_id": c[1], "dataset_id": c[2].dataset_id, "verdict": c[3].verdict.value,
                            "differences": sum(d.severity != DiffSeverity.INFORMATIONAL for d in c[3].diffs)}
                           for c in checked],
               differences=[_plan_difference(d) for d in report.diffs])
    if report.verdict == Verdict.NEEDS_INFO:
        out["missing"] = sorted({bridge.C_TO_B_FIELD.get(f, f) for f in _unknown_required(c_spec, rules)})
        return out
    if report.verdict == Verdict.NOT_FEASIBLE:
        return out
    ex = compile_execution(c_spec, cap, report, None, rules, preset_id=pid, date_range=window, preview=True)
    execution = {"preset_id": pid, "dataset_id": ex.dataset_id,
                 "legs": [{"column": l.column, "weight": l.signed_weight} for l in ex.construction.legs],
                 "start": ex.date_range.start, "end": ex.date_range.end}
    if any(d.field == "direction" and d.severity == DiffSeverity.INFORMATIONAL for d in report.diffs):
        # No official series to protect: build the spread the way the paper reports it (same legs, signs swapped).
        execution = dict(execution, preset_id=None, flipped_from=pid, construction_id=f"{pid}_reversed",
                         legs=[{"column": l["column"], "weight": -l["weight"]} for l in execution["legs"]])
        ex = ex.model_copy(update={
            "preset_id": None,
            "construction": ex.construction.model_copy(update={
                "fn_name": f"{pid}_reversed",
                "legs": [l.model_copy(update={"signed_weight": -l.signed_weight}) for l in ex.construction.legs]})})
    out.update(
        execution=execution,
        requires_confirmation=report.verdict == Verdict.APPROXIMATION_REQUIRED,
        label_target=ex.label_target,
        execution_spec=ex.model_dump(mode="json"),
    )
    return out
