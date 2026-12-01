"""C1: compare a ResearchSpec against a DataCapability, field by field.

Rules (severities, aliases, required fields) live in registry/methods.yaml so
the Python code stays generic and the team can tune them without edits here.

Decision order:
1. any fatal mismatch          -> not_feasible (with the specific gap listed)
2. any required field unknown  -> needs_info (questions generated, no defaults)
3. any confirmable mismatch    -> approximation_required (user must confirm)
4. otherwise                   -> exact

Unknown fields are never treated as a match.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Optional

import yaml

from factorrepro.schemas import (
    DataCapability,
    DiffItem,
    DiffReport,
    DiffSeverity,
    ResearchSpec,
    Verdict,
    is_unknown,
)

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "registry" / "methods.yaml"

# Which spec attribute feeds each comparable field, and where the matching
# capability attribute lives.
_SPEC_FIELDS = {
    "frequency": lambda spec: spec.frequency,
    "sort_variable": lambda spec: spec.definition.sort_variable,
    "n_groups": lambda spec: spec.definition.n_groups,
    "breakpoints": lambda spec: spec.definition.breakpoints,
    "weighting": lambda spec: spec.definition.weighting,
    "formation_window_months": lambda spec: spec.definition.formation_window_months,
    "skip_months": lambda spec: spec.definition.skip_months,
    "holding_months": lambda spec: spec.definition.holding_months,
    "rebalance_frequency": lambda spec: spec.definition.rebalance_frequency,
    "market_universe": lambda spec: spec.definition.market_universe,
}

_CAP_FIELDS = {
    "frequency": lambda cap: cap.frequency,
    "sort_variable": lambda cap: cap.grouping.sort_variable,
    "n_groups": lambda cap: cap.grouping.n_groups,
    "breakpoints": lambda cap: cap.grouping.breakpoints,
    "weighting": lambda cap: cap.weighting,
    "formation_window_months": lambda cap: cap.grouping.formation_window_months,
    "skip_months": lambda cap: cap.grouping.skip_months,
    "holding_months": lambda cap: cap.grouping.holding_months,
    "rebalance_frequency": lambda cap: cap.grouping.rebalance_frequency,
    "market_universe": lambda cap: None,  # no capability field yet
}


def load_rules(path: Optional[Path] = None) -> dict:
    """Load the matching rules from registry/methods.yaml."""
    with open(path or DEFAULT_RULES_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _jsonable(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def _canonical_text(value: str, aliases: dict) -> str:
    """Map free text onto a canonical sort-variable name via the alias table."""
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")
    for canonical, variants in (aliases or {}).items():
        pool = {canonical.lower().replace("-", "_").replace(" ", "_")}
        pool |= {
            str(v).strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")
            for v in variants
        }
        if key in pool:
            return canonical.lower()
    return key


def _as_enum_text(value: Any) -> Any:
    """Enums compare as their values; numbers compare as numbers."""
    return value.value if isinstance(value, Enum) else value


def _compare_field(field: str, spec: ResearchSpec, cap: DataCapability, rules: dict) -> list[DiffItem]:
    severity = DiffSeverity(rules["match_rules"]["severity_on_mismatch"][field])
    spec_val = _SPEC_FIELDS[field](spec)
    cap_val = _CAP_FIELDS[field](cap)

    # Unknown on either side: handled by the required-field logic, never a match.
    if is_unknown(spec_val) or is_unknown(cap_val):
        return []

    if field == "sort_variable":
        aliases = rules["match_rules"].get("aliases", {}).get("sort_variable", {})
        spec_c = _canonical_text(spec_val, aliases)
        cap_c = _canonical_text(cap_val, aliases)
        if spec_c != cap_c:
            return [
                DiffItem(
                    field=field,
                    spec_value=spec_val,
                    data_value=cap_val,
                    severity=severity,
                    evidence="canonical sort variables differ",
                )
            ]
        return []

    spec_cmp = _as_enum_text(spec_val)
    cap_cmp = _as_enum_text(cap_val)
    if isinstance(spec_cmp, str) or isinstance(cap_cmp, str):
        spec_cmp = str(spec_cmp).strip().lower()
        cap_cmp = str(cap_cmp).strip().lower()
    if spec_cmp != cap_cmp:
        return [
            DiffItem(field=field, spec_value=_jsonable(spec_val), data_value=_jsonable(cap_val), severity=severity)
        ]
    return []


def _required_fields(spec: ResearchSpec, rules: dict) -> list[str]:
    by_method = rules.get("required_fields_by_method", {})
    return by_method.get(spec.target_method.value, by_method.get("_default", ["frequency"]))


def _unknown_required(spec: ResearchSpec, rules: dict) -> list[str]:
    return [f for f in _required_fields(spec, rules) if is_unknown(_SPEC_FIELDS[f](spec))]


def check_compatibility(spec: ResearchSpec, cap: DataCapability, rules: dict) -> DiffReport:
    labels = rules["match_rules"].get("labels", {})
    compare_fields = [f for f in rules["match_rules"]["severity_on_mismatch"] if f in _SPEC_FIELDS]

    diffs: list[DiffItem] = []
    for field in compare_fields:
        diffs.extend(_compare_field(field, spec, cap, rules))

    fatal = [d for d in diffs if d.severity == DiffSeverity.FATAL]
    confirmable = [d for d in diffs if d.severity == DiffSeverity.CONFIRMABLE]
    unknown = _unknown_required(spec, rules)

    if fatal:
        verdict = Verdict.NOT_FEASIBLE
        questions: list[str] = []
        proposed = None
        can_execute = False
    elif unknown:
        verdict = Verdict.NEEDS_INFO
        questions = [
            f"The paper does not state '{labels.get(f, f)}' ({f}); "
            "please supply it or stop here. No default is assumed."
            for f in unknown
        ]
        proposed = None
        can_execute = False
    elif confirmable:
        verdict = Verdict.APPROXIMATION_REQUIRED
        questions = []
        names = ", ".join(labels.get(d.field, d.field) for d in confirmable)
        proposed = (
            "Execute with the dataset's existing definitions for: "
            f"{names}. The differences above are recorded as approximations "
            "and the result will be labeled C."
        )
        can_execute = False
    else:
        verdict = Verdict.EXACT
        questions = []
        proposed = None
        can_execute = True

    return DiffReport(
        spec_id=spec.spec_id,
        dataset_id=cap.dataset_id,
        verdict=verdict,
        diffs=diffs,
        questions=questions,
        proposed_approximation=proposed,
        can_execute_without_confirmation=can_execute,
    )
