"""Owner: A. Generic long-short construction over frozen portfolio datasets.

Input is a LongShortSpec: which portfolio dataset, which columns with which weights, which months.
C's compiler turns a paper's method into this spec (or picks a preset from registry/constructions.yaml);
this module only executes it. It never reads reference (official factor) datasets: comparing against
the official series is engine/reference.py's job, after the computation is done.

    spec = spec_from_preset("hml_2x3")                       # or build LongShortSpec by hand
    result = compute_long_short(spec)                        # result.series is monthly, in percent

Weights are applied to returns in percent, so the output is in percent per month as well.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from factorrepro.engine import loader

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONSTRUCTIONS = REPO / "registry" / "constructions.yaml"
WEIGHT_TOL = 1e-9


class SpecError(ValueError):
    """The spec cannot be executed as written (bad column, weights, dates). Message says what to fix."""


class ReferenceAccessError(PermissionError):
    """A construction tried to use an official reference series as an input."""


@dataclass(frozen=True)
class Leg:
    column: str
    weight: float  # +0.5 = half of the long side, -0.5 = half of the short side


@dataclass(frozen=True)
class LongShortSpec:
    dataset_id: str
    legs: tuple[Leg, ...]
    start: str | None = None  # "YYYY-MM", inclusive; None = first month available
    end: str | None = None    # "YYYY-MM", inclusive; None = last month available
    construction_id: str | None = None  # preset/template name, for provenance only
    require_zero_cost: bool = True       # long weights sum to +1 and short weights to -1


@dataclass
class LongShortResult:
    series: pd.Series                      # monthly returns, percent, PeriodIndex "month"
    dataset_id: str
    snapshot: str
    construction_id: str | None
    legs: tuple[Leg, ...]
    start: str
    end: str
    n_months: int
    invalid_months: list[str] = field(default_factory=list)  # dropped because a leg was missing
    units: str = "percent per month"

    def to_dict(self) -> dict:
        """JSON-friendly summary (the series itself as {month: value})."""
        return {
            "dataset_id": self.dataset_id, "snapshot": self.snapshot, "construction_id": self.construction_id,
            "legs": [{"column": l.column, "weight": l.weight} for l in self.legs],
            "start": self.start, "end": self.end, "n_months": self.n_months,
            "invalid_months": self.invalid_months, "units": self.units,
            "series": {str(k): float(v) for k, v in self.series.items()},
        }


# ---------- building specs ----------

@lru_cache(maxsize=4)
def _constructions(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def legs_2x3(dataset_id: str, characteristic: str, direction: str = "high_minus_low",
             registry_path: Path | None = None) -> tuple[Leg, ...]:
    """Legs for the standard 2x3 long-short: 1/2 (small X + big X) - 1/2 (small Y + big Y).

    The columns come from the dataset's `column_groups` in registry/datasets.yaml, not from hard-coded
    names. direction "high_minus_low" (HML, Mom) or "low_minus_high" (CMA, short-term reversal)."""
    info = loader.dataset_info(dataset_id, registry_path)
    groups = info.get("column_groups")
    if not groups:
        raise SpecError(f"{dataset_id} has no column_groups; it is not a size x characteristic sort")
    if direction not in ("high_minus_low", "low_minus_high"):
        raise SpecError(f"direction must be high_minus_low or low_minus_high, got {direction!r}")
    cells: dict[tuple[str, str], str] = {}
    for col, g in groups.items():
        if characteristic not in g:
            raise SpecError(f"{dataset_id} is not sorted on {characteristic!r}; groups: {sorted(set(g) - {'size'})}")
        cells[(g["size"], g[characteristic])] = col
    need = [(s, b) for s in ("small", "big") for b in ("low", "high")]
    missing = [c for c in need if c not in cells]
    if missing:
        raise SpecError(f"{dataset_id} lacks 2x3 cells {missing}")
    long_side, short_side = ("high", "low") if direction == "high_minus_low" else ("low", "high")
    return (
        Leg(cells[("small", long_side)], 0.5), Leg(cells[("big", long_side)], 0.5),
        Leg(cells[("small", short_side)], -0.5), Leg(cells[("big", short_side)], -0.5),
    )


def legs_extremes(dataset_id: str, characteristic: str, direction: str = "high_minus_low",
                  registry_path: Path | None = None) -> tuple[Leg, ...]:
    """Legs for a one-way sort spread: top group minus bottom group (e.g. decile 10 - decile 1).

    The dataset's column_groups must give each column an integer rank for `characteristic`
    (1 = lowest). Weights are +1 / -1 on the two extreme portfolios; the rest are unused."""
    info = loader.dataset_info(dataset_id, registry_path)
    groups = info.get("column_groups")
    if not groups:
        raise SpecError(f"{dataset_id} has no column_groups; cannot find its extreme portfolios")
    if direction not in ("high_minus_low", "low_minus_high"):
        raise SpecError(f"direction must be high_minus_low or low_minus_high, got {direction!r}")
    ranks: dict[int, str] = {}
    for col, g in groups.items():
        r = g.get(characteristic)
        if not isinstance(r, int) or isinstance(r, bool):
            raise SpecError(f"{dataset_id} has no integer {characteristic!r} rank for column {col!r}")
        if r in ranks:
            raise SpecError(f"{dataset_id}: rank {r} of {characteristic!r} used by two columns")
        ranks[r] = col
    if len(ranks) < 2:
        raise SpecError(f"{dataset_id} needs at least two {characteristic!r} groups")
    hi, lo = ranks[max(ranks)], ranks[min(ranks)]
    long_col, short_col = (hi, lo) if direction == "high_minus_low" else (lo, hi)
    return (Leg(long_col, 1.0), Leg(short_col, -1.0))


TEMPLATES = ("long_short_2x3", "extreme_spread", "custom_legs")


def spec_from_preset(preset_id: str, start: str | None = None, end: str | None = None,
                     constructions_path: Path | None = None,
                     registry_path: Path | None = None) -> LongShortSpec:
    presets = _constructions(str(constructions_path or DEFAULT_CONSTRUCTIONS)).get("presets", {})
    if preset_id not in presets:
        raise SpecError(f"unknown preset {preset_id!r}; known: {sorted(presets)}")
    p = presets[preset_id]
    template = p.get("template")
    direction = p.get("direction", "high_minus_low")
    if template == "long_short_2x3":
        legs = legs_2x3(p["dataset"], p["characteristic"], direction, registry_path)
    elif template == "extreme_spread":
        legs = legs_extremes(p["dataset"], p["characteristic"], direction, registry_path)
    elif template == "custom_legs":
        legs = tuple(Leg(l["column"], float(l["weight"])) for l in p.get("legs", []))
    else:
        raise SpecError(f"preset {preset_id!r} uses unsupported template {template!r}; known: {TEMPLATES}")
    return LongShortSpec(p["dataset"], legs, start, end, construction_id=preset_id)


def list_presets(constructions_path: Path | None = None) -> dict[str, dict]:
    """Preset id -> its entry in constructions.yaml (for C's matcher and the UI)."""
    return dict(_constructions(str(constructions_path or DEFAULT_CONSTRUCTIONS)).get("presets", {}))


# ---------- executing a spec ----------

def _month(s: str, what: str) -> pd.Period:
    try:
        return pd.Period(s, freq="M")
    except (ValueError, TypeError) as e:
        raise SpecError(f"{what} {s!r} is not a YYYY-MM month") from e


def _validate_weights(spec: LongShortSpec) -> None:
    if not spec.legs:
        raise SpecError("spec has no legs")
    cols = [l.column for l in spec.legs]
    if len(set(cols)) != len(cols):
        raise SpecError(f"a column appears in more than one leg: {cols}")
    if any(l.weight == 0 for l in spec.legs):
        raise SpecError("a leg has weight 0; drop it instead")
    if spec.require_zero_cost:
        long_w = sum(l.weight for l in spec.legs if l.weight > 0)
        short_w = sum(l.weight for l in spec.legs if l.weight < 0)
        if abs(long_w - 1) > WEIGHT_TOL or abs(short_w + 1) > WEIGHT_TOL:
            raise SpecError(f"zero-cost long-short needs long weights summing to +1 and short to -1; "
                            f"got {long_w:+g} and {short_w:+g}")


def compute_long_short(spec: LongShortSpec, registry_path: Path | None = None,
                       snapshots_root: Path | None = None) -> LongShortResult:
    info = loader.dataset_info(spec.dataset_id, registry_path, snapshots_root)
    if info.get("role") == "reference":
        raise ReferenceAccessError(f"{spec.dataset_id} is an official reference series; "
                                   "constructions must be built from portfolio datasets only")
    _validate_weights(spec)
    df = loader.load_dataset(spec.dataset_id, registry_path, snapshots_root)
    missing = [l.column for l in spec.legs if l.column not in df.columns]
    if missing:
        raise SpecError(f"columns {missing} not in {spec.dataset_id}; available: {list(df.columns)}")

    first, last = df.index[0], df.index[-1]
    start = _month(spec.start, "start") if spec.start else first
    end = _month(spec.end, "end") if spec.end else last
    if start > end:
        raise SpecError(f"start {start} is after end {end}")
    if start < first or end > last:
        raise SpecError(f"requested {start}..{end} but {spec.dataset_id} covers {first}..{last}")

    window = df.loc[start:end, [l.column for l in spec.legs]]
    weights = pd.Series({l.column: l.weight for l in spec.legs})
    bad = window.isna().any(axis=1)
    series = (window[~bad] * weights).sum(axis=1)
    series.name = spec.construction_id or "long_short"
    if series.empty:
        raise SpecError(f"no complete months in {start}..{end} (every month has a missing leg)")
    return LongShortResult(
        series=series, dataset_id=spec.dataset_id, snapshot=info["snapshot"],
        construction_id=spec.construction_id, legs=spec.legs, start=str(start), end=str(end),
        n_months=int(len(series)), invalid_months=[str(m) for m in window.index[bad]],
    )
