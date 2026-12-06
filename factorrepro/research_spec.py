"""ResearchSpec: what the paper says the factor construction is ("论文要求表").

Owner: B (proposal). Shared field format is C's call (task plan section 5): C may move these models into
schemas.py and re-export them here, but there must stay ONE definition.

Every field is a SpecField with a value, a status and page-level evidence:
  stated   - the paper says it; evidence quotes the page
  inferred - follows from what the paper says (e.g. "winners minus losers" -> high_minus_low); evidence required
  unknown  - the paper does not say it. Never filled with a default.

Normalised vocabularies (below) are what C's matcher compares against registry/datasets.yaml. Anything
outside them is kept verbatim in `raw` and the value becomes "other".
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Status = Literal["stated", "inferred", "unknown"]

# ---- vocabularies C matches against (keep aligned with registry/datasets.yaml) ----
FACTOR_FAMILIES = (
    "value", "momentum", "profitability", "investment", "size",
    "short_term_reversal", "long_term_reversal", "accruals", "net_issuance", "low_beta", "low_volatility",
    "idiosyncratic_volatility", "earnings_yield", "market", "other",
)
FREQUENCIES = ("monthly", "daily", "weekly", "quarterly", "annual", "other")
WEIGHTINGS = ("value", "equal", "other")
DIRECTIONS = ("high_minus_low", "low_minus_high")
MARKETS = ("us", "developed", "international", "emerging", "other")
SORT_VARIABLES = (
    "size", "book_to_market", "prior_return", "profitability", "investment",
    "volatility", "idiosyncratic_volatility", "accruals", "net_issuance", "beta", "earnings_to_price", "other",
)

# Fields the extractor must fill and the critic checks, in display order.
SPEC_FIELDS: tuple[str, ...] = (
    "factor_family", "market", "frequency", "sample_start", "sample_end",
    "sort_variables", "sort_shape", "breakpoints",
    "formation_start_lag", "formation_end_lag", "holding_period_months", "rebalancing",
    "weighting", "long_leg", "short_leg", "direction",
)

FIELD_HELP: dict[str, str] = {
    "factor_family": f"one of {list(FACTOR_FAMILIES)}",
    "market": f"stock universe; one of {list(MARKETS)}",
    "frequency": f"return frequency of the factor; one of {list(FREQUENCIES)}",
    "sample_start": "first month of the paper's sample, 'YYYY-MM'",
    "sample_end": "last month of the paper's sample, 'YYYY-MM'",
    "sort_variables": f"list of variables stocks are sorted on, each from {list(SORT_VARIABLES)}",
    "sort_shape": "portfolio grid, e.g. '2x3' (size x characteristic), '1x10' (deciles), '5x5', '3' ",
    "breakpoints": "how cutoffs are set, e.g. 'NYSE median size; NYSE 30th/70th percentiles'",
    "formation_start_lag": "integer months: ranking window starts at t-N (momentum 12-2 -> 12)",
    "formation_end_lag": "integer months: ranking window ends at t-N (momentum 12-2 -> 2; no skip -> 1)",
    "holding_period_months": "integer months a portfolio is held after formation",
    "rebalancing": "e.g. 'monthly', 'annually end of June'",
    "weighting": f"weighting of stocks within portfolios; one of {list(WEIGHTINGS)}",
    "long_leg": "plain words, e.g. 'small and big high-prior-return portfolios'",
    "short_leg": "plain words, e.g. 'small and big low-prior-return portfolios'",
    "direction": f"one of {list(DIRECTIONS)} with respect to the sort characteristic",
}

_ENUMS: dict[str, tuple[str, ...]] = {
    "factor_family": FACTOR_FAMILIES, "frequency": FREQUENCIES, "weighting": WEIGHTINGS,
    "direction": DIRECTIONS, "market": MARKETS,
}
_INT_FIELDS = ("formation_start_lag", "formation_end_lag", "holding_period_months")
_MONTH_FIELDS = ("sample_start", "sample_end")


class Evidence(BaseModel):
    page: int = Field(ge=1, description="1-based PDF page number")
    quote: str = Field(min_length=3, max_length=400, description="verbatim text from that page")
    verified: bool | None = None  # set by retrieval.verify_quote; None = not checked yet


class SpecField(BaseModel):
    value: Any = None
    status: Status = "unknown"
    evidence: list[Evidence] = Field(default_factory=list)
    raw: str | None = None   # the paper's wording when it does not fit the vocabulary
    note: str | None = None

    @model_validator(mode="after")
    def _unknown_has_no_value(self) -> "SpecField":
        if self.status == "unknown":
            self.value = None
        elif self.value is None:
            self.status = "unknown"
        return self


def _unknown() -> SpecField:
    return SpecField()


class ResearchSpec(BaseModel):
    paper_id: str
    user_goal: str
    target_description: str = ""  # one sentence: which factor/table of the paper this spec is about

    factor_family: SpecField = Field(default_factory=_unknown)
    market: SpecField = Field(default_factory=_unknown)
    frequency: SpecField = Field(default_factory=_unknown)
    sample_start: SpecField = Field(default_factory=_unknown)
    sample_end: SpecField = Field(default_factory=_unknown)
    sort_variables: SpecField = Field(default_factory=_unknown)
    sort_shape: SpecField = Field(default_factory=_unknown)
    breakpoints: SpecField = Field(default_factory=_unknown)
    formation_start_lag: SpecField = Field(default_factory=_unknown)
    formation_end_lag: SpecField = Field(default_factory=_unknown)
    holding_period_months: SpecField = Field(default_factory=_unknown)
    rebalancing: SpecField = Field(default_factory=_unknown)
    weighting: SpecField = Field(default_factory=_unknown)
    long_leg: SpecField = Field(default_factory=_unknown)
    short_leg: SpecField = Field(default_factory=_unknown)
    direction: SpecField = Field(default_factory=_unknown)

    ambiguities: list[str] = Field(default_factory=list)  # conflicts or unclear wording found in the paper

    @field_validator(*_ENUMS, mode="after")
    @classmethod
    def _enum(cls, f: SpecField, info) -> SpecField:
        allowed = _ENUMS[info.field_name]
        if f.value is not None:
            v = str(f.value).strip().lower().replace("-", "_").replace(" ", "_")
            if v not in allowed:
                f.raw = f.raw or str(f.value)
                v = "other" if "other" in allowed else None
            if v is None:
                raise ValueError(f"{info.field_name}: {f.value!r} not in {list(allowed)}")
            f.value = v
        return f

    @field_validator(*_INT_FIELDS, mode="after")
    @classmethod
    def _int(cls, f: SpecField, info) -> SpecField:
        if f.value is not None:
            try:
                iv = int(f.value)
            except (TypeError, ValueError) as e:
                raise ValueError(f"{info.field_name}: {f.value!r} is not an integer number of months") from e
            if iv < 0 or iv > 120 or iv != float(f.value):
                raise ValueError(f"{info.field_name}: {f.value!r} out of range 0..120")
            f.value = iv
        return f

    @field_validator(*_MONTH_FIELDS, mode="after")
    @classmethod
    def _month(cls, f: SpecField, info) -> SpecField:
        if f.value is not None:
            s = str(f.value).strip()
            if len(s) == 4 and s.isdigit():  # a bare year stays a year; note it
                f.note = (f.note or "") + " year only; month not stated"
                s = f"{s}-01" if info.field_name == "sample_start" else f"{s}-12"
            parts = s.split("-")
            if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()) or not 1 <= int(parts[1]) <= 12:
                raise ValueError(f"{info.field_name}: {f.value!r} is not 'YYYY-MM'")
            f.value = f"{int(parts[0]):04d}-{int(parts[1]):02d}"
        return f

    @field_validator("sort_variables", mode="after")
    @classmethod
    def _sort_vars(cls, f: SpecField) -> SpecField:
        if f.value is not None:
            vals = f.value if isinstance(f.value, list) else [f.value]
            out = []
            for v in vals:
                n = str(v).strip().lower().replace("-", "_").replace(" ", "_")
                n = {"me": "size", "market_equity": "size", "bm": "book_to_market", "be/me": "book_to_market",
                     "momentum": "prior_return", "past_return": "prior_return",
                     "operating_profitability": "profitability"}.get(n, n)
                out.append(n if n in SORT_VARIABLES else "other")
            f.value = out
        return f

    # ---- helpers ----
    def fields(self) -> dict[str, SpecField]:
        return {name: getattr(self, name) for name in SPEC_FIELDS}

    def unknown_fields(self) -> list[str]:
        return [n for n, f in self.fields().items() if f.status == "unknown"]

    def values(self) -> dict[str, Any]:
        """Flat {field: value} view (None for unknown), for C's matcher and for diffs."""
        return {n: f.value for n, f in self.fields().items()}

    def cited_pages(self) -> list[int]:
        return sorted({e.page for f in self.fields().values() for e in f.evidence})


def diff_specs(before: ResearchSpec, after: ResearchSpec) -> list[dict]:
    """Field-level changes, for the critic log shown in the UI."""
    out = []
    for name in SPEC_FIELDS:
        a, b = getattr(before, name), getattr(after, name)
        if (a.value, a.status) != (b.value, b.status):
            out.append({"field": name, "before": {"value": a.value, "status": a.status},
                        "after": {"value": b.value, "status": b.status}})
    return out
