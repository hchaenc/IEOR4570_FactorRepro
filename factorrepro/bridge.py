"""Translate B's paper table (factorrepro.research_spec.ResearchSpec) into C's ResearchSpec (schemas.py).

B records every field with a status and page evidence, in the paper's own terms (sort_shape "2x3",
formation lags 12 and 2, weighting "value"). C's matcher compares normalised fields (n_groups 6, window
11 months, skip 1 month, value_weighted). This module is the only place that converts between the two,
and it follows one rule: a value B could not pin down becomes None (unknown), never a default.

    c_spec, notes = to_c_spec(b_spec)
"""

from __future__ import annotations

import re
from typing import Any

from factorrepro import research_spec as B
from factorrepro.schemas import (
    Breakpoints, Evidence, Frequency, Rebalance, ResearchSpec, SourcePaper, SpecDefinition, TargetMethod,
    Weighting,
)

FAMILY_TO_METHOD = {
    "value": TargetMethod.VALUE_HML,
    "momentum": TargetMethod.MOMENTUM,
    "profitability": TargetMethod.PROFITABILITY_RMW,
    "investment": TargetMethod.INVESTMENT_CMA,
    "short_term_reversal": TargetMethod.SHORT_REVERSAL,
    "long_term_reversal": TargetMethod.LONG_REVERSAL,
    "size": TargetMethod.SIZE_SMB,
    "accruals": TargetMethod.ACCRUALS,
    "net_issuance": TargetMethod.NET_ISSUANCE,
    "low_beta": TargetMethod.LOW_BETA,
    "low_volatility": TargetMethod.LOW_VOLATILITY,
    "idiosyncratic_volatility": TargetMethod.IDIOSYNCRATIC_VOLATILITY,
    "earnings_yield": TargetMethod.EARNINGS_YIELD,
}

# C field -> the B field(s) the user should fill in when C says it is missing
C_TO_B_FIELD = {
    "frequency": "frequency", "sort_variable": "sort_variables", "n_groups": "sort_shape",
    "breakpoints": "breakpoints", "weighting": "weighting", "formation_window_months": "formation_start_lag",
    "skip_months": "formation_end_lag", "rebalance_frequency": "rebalancing", "market_universe": "market",
    "sample_window": "sample_start",
}


def _v(spec: B.ResearchSpec, name: str) -> Any:
    return getattr(spec, name).value


def n_groups_from_shape(shape: Any) -> int | None:
    """'2x3' -> 6, '1x10' -> 10, '10' -> 10, '5 x 5' -> 25. Anything else -> None (unknown)."""
    if shape is None:
        return None
    nums = [int(n) for n in re.findall(r"\d+", str(shape))]
    if not nums or len(nums) > 3:
        return None
    total = 1
    for n in nums:
        total *= n
    return total if 2 <= total <= 100 else None


def sort_variable(vars_: Any, shape: Any) -> str | None:
    """B's list of sort variables -> C's canonical name: 'size_then_<x>' for a size x characteristic grid,
    '<x>' for a one-way sort. A 2-dimensional shape like '2x3' implies a size sort even if B only listed
    the characteristic."""
    if not vars_:
        return None
    vals = [v for v in (vars_ if isinstance(vars_, list) else [vars_]) if v]
    two_way = len(re.findall(r"\d+", str(shape or ""))) == 2 and "1x" not in str(shape).replace(" ", "")
    chars = [v for v in vals if v != "size"]
    if len(chars) != 1:
        return "_then_".join(vals) if vals else None
    has_size = "size" in vals or two_way
    return f"size_then_{chars[0]}" if has_size else chars[0]


def formation(start_lag: Any, end_lag: Any) -> tuple[int | None, int | None]:
    """Ranking window t-S..t-E (B's lags) -> (window length, months skipped). 12,2 -> (11, 1); 12,1 -> (12, 0)."""
    if start_lag is None or end_lag is None or int(end_lag) < 1 or int(start_lag) < int(end_lag):
        return None, None
    return int(start_lag) - int(end_lag) + 1, int(end_lag) - 1


def breakpoints(text: Any) -> Breakpoints | None:
    if not text:
        return None
    t = str(text).lower()
    if "nyse" in t and not any(k in t for k in ("amex", "nasdaq", "all stocks", "all firms")):
        return Breakpoints.NYSE
    if any(k in t for k in ("all stocks", "all firms", "amex", "nasdaq", "all exchanges")):
        return Breakpoints.ALL_EXCHANGES
    return None


def rebalance(text: Any) -> Rebalance | None:
    if not text:
        return None
    t = str(text).lower()
    if "month" in t:
        return Rebalance.MONTHLY
    if any(k in t for k in ("annual", "year", "june")):
        return Rebalance.ANNUAL
    return None


def to_c_spec(spec: B.ResearchSpec) -> tuple[ResearchSpec, list[str]]:
    """Returns C's spec plus notes on values that could not be carried over (they become unknown)."""
    notes: list[str] = []
    fam = _v(spec, "factor_family")
    method = FAMILY_TO_METHOD.get(fam or "", TargetMethod.OTHER)
    freq = _v(spec, "frequency")
    weighting = {"value": Weighting.VALUE_WEIGHTED, "equal": Weighting.EQUAL_WEIGHTED,
                 "other": Weighting.OTHER}.get(_v(spec, "weighting") or "")
    window, skip = formation(_v(spec, "formation_start_lag"), _v(spec, "formation_end_lag"))
    shape = _v(spec, "sort_shape")
    fields = dict(
        sort_variable=sort_variable(_v(spec, "sort_variables"), shape),
        n_groups=n_groups_from_shape(shape),
        breakpoints=breakpoints(_v(spec, "breakpoints")),
        weighting=weighting,
        formation_window_months=window,
        skip_months=skip,
        holding_months=_v(spec, "holding_period_months"),
        rebalance_frequency=rebalance(_v(spec, "rebalancing")),
        market_universe=_v(spec, "market"),
        direction=_v(spec, "direction"),
    )
    if shape and fields["n_groups"] is None:
        notes.append(f"sort_shape {shape!r} could not be read as a number of portfolios")
    for k, (lo, hi) in {"formation_window_months": (1, 60), "skip_months": (0, 12), "holding_months": (1, 60)}.items():
        if fields[k] is not None and not lo <= fields[k] <= hi:
            notes.append(f"{k}={fields[k]} is outside {lo}..{hi}; treated as unknown")
            fields[k] = None
    evidence = [Evidence(field=name, page=e.page, quote=e.quote)
                for name in B.SPEC_FIELDS for e in getattr(spec, name).evidence]
    c_spec = ResearchSpec(
        spec_id=spec.paper_id,
        source_paper=SourcePaper(title=spec.target_description or spec.paper_id, file=spec.paper_id,
                                 pages=sorted({e.page for e in evidence})),
        target_method=method,
        definition=SpecDefinition(**fields),
        frequency=Frequency(freq) if freq in Frequency._value2member_map_ else Frequency.UNKNOWN,
        sample_start=_v(spec, "sample_start"),
        sample_end=_v(spec, "sample_end"),
        evidence=evidence,
        unknown_fields=spec.unknown_fields(),
    )
    return c_spec, notes
