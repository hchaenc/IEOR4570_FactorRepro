"""Public data models shared across FactorRepro modules.

C owns this file (drafted by C, reviewed by A and B).
Field reference: final_proj/FactorRepro_C_IMPLEMENTATION_PLAN.md, section 3.

Conventions:
- Optional fields set to None mean "unknown" (the paper does not state a
  value). Unknown values must never be treated as a match by compatibility
  checks and must never be replaced by a default.
- Legs use signed weights: long legs sum to +1, short legs sum to -1, so the
  signed total is exactly 0. Do not require weights to sum to 1.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TargetMethod(str, Enum):
    VALUE_HML = "value_hml"
    MOMENTUM = "momentum"
    PROFITABILITY_RMW = "profitability_rmw"
    INVESTMENT_CMA = "investment_cma"
    SHORT_REVERSAL = "short_reversal"
    LONG_REVERSAL = "long_reversal"
    SIZE_SMB = "size_smb"
    ACCRUALS = "accruals"
    NET_ISSUANCE = "net_issuance"
    LOW_BETA = "low_beta"
    LOW_VOLATILITY = "low_volatility"
    IDIOSYNCRATIC_VOLATILITY = "idiosyncratic_volatility"
    EARNINGS_YIELD = "earnings_yield"
    OTHER = "other"


class Frequency(str, Enum):
    MONTHLY = "monthly"
    DAILY = "daily"
    WEEKLY = "weekly"
    QUARTERLY = "quarterly"
    ANNUAL = "annual"
    OTHER = "other"
    UNKNOWN = "unknown"


class Breakpoints(str, Enum):
    NYSE = "NYSE"
    ALL_EXCHANGES = "all_exchanges"
    UNKNOWN = "unknown"


class Weighting(str, Enum):
    VALUE_WEIGHTED = "value_weighted"
    EQUAL_WEIGHTED = "equal_weighted"
    BOTH = "both"  # DataCapability only: dataset offers several weightings
    OTHER = "other"  # ResearchSpec only: paper states a scheme we do not have (e.g. rank weights)
    UNKNOWN = "unknown"  # ResearchSpec only: paper does not state it


class Rebalance(str, Enum):
    MONTHLY = "monthly"
    ANNUAL = "annual"
    UNKNOWN = "unknown"


class Verdict(str, Enum):
    EXACT = "exact"
    APPROXIMATION_REQUIRED = "approximation_required"
    NEEDS_INFO = "needs_info"
    NOT_FEASIBLE = "not_feasible"


class DiffSeverity(str, Enum):
    FATAL = "fatal"  # cannot be approximated -> not_feasible
    CONFIRMABLE = "confirmable"  # approximation possible, user must confirm
    INFORMATIONAL = "informational"  # recorded, does not change the verdict


class Label(str, Enum):
    A = "A"  # rebuilt and matches an independent reference within tolerance
    B = "B"  # rebuilt, but no independent reference series exists
    C = "C"  # partial: user-approved approximation (or reference analysis only)
    D = "D"  # currently not possible: missing data or capability
    FAILURE = "FAILURE"  # computation failed or reference mismatch: kept, never flipped
    TECHNICAL_ERROR = "TECHNICAL_ERROR"  # timeout / unreadable input / model API error


class SourcePaper(BaseModel):
    title: str
    file: str
    pages: list[int] = Field(default_factory=list)


class Evidence(BaseModel):
    field: str
    page: int
    quote: str


class CriticReview(BaseModel):
    performed: bool = False
    changes: list[dict] = Field(default_factory=list)
    reason: Optional[str] = None


class SpecDefinition(BaseModel):
    """The method as the paper states it. None == unknown, never a default."""

    model_config = ConfigDict(extra="forbid")

    sort_variable: Optional[str] = None
    n_groups: Optional[int] = Field(default=None, ge=2, le=100)
    breakpoints: Optional[Breakpoints] = None
    weighting: Optional[Weighting] = None
    formation_window_months: Optional[int] = Field(default=None, ge=1, le=60)
    skip_months: Optional[int] = Field(default=None, ge=0, le=12)
    holding_months: Optional[int] = Field(default=None, ge=1, le=60)
    rebalance_frequency: Optional[Rebalance] = None
    market_universe: Optional[str] = None
    direction: Optional[str] = None


class ResearchSpec(BaseModel):
    """Paper requirement table produced by B (extractor)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1"] = "1"
    spec_id: str
    source_paper: SourcePaper
    target_method: TargetMethod
    definition: SpecDefinition
    frequency: Frequency
    sample_start: Optional[str] = None  # YYYY-MM, the paper's sample; None = not stated
    sample_end: Optional[str] = None
    evidence: list[Evidence] = Field(default_factory=list)
    unknown_fields: list[str] = Field(default_factory=list)
    critic_review: CriticReview = Field(default_factory=CriticReview)


class Grouping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sort_variable: Optional[str] = None
    n_groups: Optional[int] = None
    breakpoints: Optional[str] = None
    formation_window_months: Optional[int] = None
    skip_months: Optional[int] = None
    holding_months: Optional[int] = None  # months each portfolio is held (1 = re-formed every month)
    rebalance_frequency: Optional[str] = None


class ColumnDef(BaseModel):
    name: str
    meaning: str
    role: Optional[str] = None  # e.g. "sort_bucket"


class TableDef(BaseModel):
    """A CSV may hold several tables (monthly, annual, firm counts); A lists
    them all so nothing reads the wrong one."""

    name: str
    header_row: int


class ReferenceSeries(BaseModel):
    dataset_id: str
    definition_match: bool  # True only if the reference matches the paper's definition


class DataCapability(BaseModel):
    """What the data actually supports; produced by A (data pipeline)."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    source_url: str
    downloaded_at: str
    sha256: str
    coverage_start: str  # YYYY-MM
    coverage_end: str  # YYYY-MM
    frequency: Frequency
    units: Literal["percent", "decimal"]
    missing_value_marks: list[float] = Field(default_factory=lambda: [-99.99, -999.0])
    weighting: Weighting
    grouping: Grouping
    columns: list[ColumnDef]
    tables_in_file: list[TableDef]
    reference_series: Optional[ReferenceSeries] = None
    notes_url: Optional[str] = None


class DiffItem(BaseModel):
    field: str
    spec_value: Optional[Any] = None
    data_value: Optional[Any] = None
    severity: DiffSeverity
    evidence: Optional[str] = None


class DiffReport(BaseModel):
    """Compatibility verdict produced by C1 (compatibility.py)."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    dataset_id: str
    verdict: Verdict
    diffs: list[DiffItem] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    proposed_approximation: Optional[str] = None
    can_execute_without_confirmation: bool = False


class Confirmation(BaseModel):
    status: Literal["not_required", "pending", "accepted", "cancelled", "invalidated"]
    confirmed_at: Optional[str] = None
    spec_hash: Optional[str] = None


class DateRange(BaseModel):
    start: str  # YYYY-MM
    end: str  # YYYY-MM


class Leg(BaseModel):
    column: str
    signed_weight: float


class Construction(BaseModel):
    fn_name: str
    legs: list[Leg] = Field(min_length=1)

    @model_validator(mode="after")
    def _legs_sum_to_zero(self) -> "Construction":
        total = sum(leg.signed_weight for leg in self.legs)
        if abs(total) > 1e-9:
            raise ValueError(f"signed leg weights must sum to 0, got {total:.6f}")
        return self


class ApproximationRecord(BaseModel):
    field: str
    spec_value: Optional[Any] = None
    executed_value: Optional[Any] = None
    reason: str


class ExecutionSpec(BaseModel):
    """Executable plan produced by C2 (compiler.py); consumed by A (engine).

    Only produced when the verdict is exact or the user explicitly accepted an
    approximation. The confirmation binds to spec_hash: any parameter change
    invalidates it.
    """

    model_config = ConfigDict(extra="forbid")

    execution_id: str
    preset_id: Optional[str] = None  # A's preset (registry/constructions.yaml) the legs came from
    spec_id: str
    spec_hash: str
    dataset_id: str
    table_name: str
    construction: Construction
    date_range: DateRange
    frequency: Literal["monthly"]
    # A's engine and reference check both work in percent, so no conversion is applied.
    unit_conversion: Literal["percent_to_decimal", "none"] = "none"
    approximations: list[ApproximationRecord] = Field(default_factory=list)
    confirmation: Confirmation
    label_target: Literal["A", "B", "C", "D"]


class ReferenceComparison(BaseModel):
    mean_err_bps: float
    max_err_bps: float
    n_months: int
    missing_months: list[str] = Field(default_factory=list)


class ComputationOutcome(BaseModel):
    """Result returned by A (engine) for one ExecutionSpec."""

    model_config = ConfigDict(extra="forbid")

    execution_id: str
    success: bool
    monthly_returns: Optional[list[dict]] = None
    reference_comparison: Optional[ReferenceComparison] = None
    failure_reason: Optional[str] = None
    technical_failure: bool = False  # timeout / unreadable input / model API error


class LabelResult(BaseModel):
    label: Label
    explanation: str
    notes: list[str] = Field(default_factory=list)


def is_unknown(value: Any) -> bool:
    """True when a field is None or an explicit 'unknown' marker."""
    if value is None:
        return True
    if isinstance(value, Enum):
        value = value.value
    return isinstance(value, str) and value.strip().lower() == "unknown"


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def compute_spec_hash(spec: ResearchSpec) -> str:
    """Stable hash over the semantic content of a ResearchSpec.

    User confirmations bind to this hash; any change to method, definition or
    frequency produces a different hash and invalidates old confirmations.
    """
    payload = {
        "target_method": spec.target_method.value,
        "definition": spec.definition.model_dump(mode="json"),
        "frequency": spec.frequency.value,
        "sample": [spec.sample_start, spec.sample_end],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
