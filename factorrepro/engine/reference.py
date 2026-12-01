"""Owner: A. Compare a computed factor series with the official reference series.

Runs only AFTER the computation. Its verdict decides whether later performance numbers may be labelled
"validated" (see the plan's truth gate). It also tries to say WHY a comparison failed, because a
wrong-units or shifted-dates bug looks very different from a genuinely different method.

    cmp = compare_to_preset_reference(result, "hml_2x3")
    cmp.passed, cmp.max_abs_error, cmp.diagnoses
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from factorrepro.engine import constructions, loader

DEFAULT_TOL_PCT = 0.02  # 2 basis points; series are in percent


@dataclass
class ReferenceComparison:
    reference_dataset: str
    reference_column: str
    tolerance: float                 # max allowed |computed - reference|, percent
    passed: bool
    n_overlap: int
    window_start: str | None         # computed series' first month
    window_end: str | None
    mean_abs_error: float | None     # percent
    max_abs_error: float | None
    max_error_month: str | None
    rmse: float | None
    correlation: float | None
    reference_coverage: float | None  # share of computed months that the reference also has (1.0 = all)
    missing_in_computed: list[str] = field(default_factory=list)   # reference has it, we do not
    missing_in_reference: list[str] = field(default_factory=list)  # we have it, reference does not
    diagnoses: list[str] = field(default_factory=list)              # likely causes when it fails

    def to_dict(self) -> dict:
        return asdict(self)


def _corr(a: pd.Series, b: pd.Series) -> float | None:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _diagnose(computed: pd.Series, ref: pd.Series, corr: float | None) -> list[str]:
    out = []
    both = pd.concat([computed, ref], axis=1, join="inner").dropna()
    if len(both) < 3:
        return out
    c, r = both.iloc[:, 0], both.iloc[:, 1]
    if r.std() > 0 and c.std() > 0:
        ratio = c.std() / r.std()
        if 50 < ratio < 200:
            out.append(f"units: computed is ~{ratio:.0f}x the reference (decimal vs percent?)")
        elif 1 / 200 < ratio < 1 / 50:
            out.append(f"units: computed is ~1/{1 / ratio:.0f} of the reference (percent vs decimal?)")
    if corr is not None and corr < -0.9:
        out.append(f"sign: correlation {corr:.2f}; long and short sides look swapped")
    if corr is not None and abs(corr) < 0.9:
        for k in (-1, 1):
            joined = pd.concat([computed.shift(k), ref], axis=1, join="inner").dropna()
            sc = _corr(joined.iloc[:, 0], joined.iloc[:, 1])
            if sc is not None and sc > 0.95 and sc > corr + 0.2:
                late = "late" if k < 0 else "early"
                out.append(f"dates: computed looks labelled one month {late}; shifting it by {k:+d} month "
                           f"gives correlation {sc:.2f}")
    if not out and corr is not None and corr > 0.9:
        out.append("method: highly correlated but not equal; check weights, portfolios or sample window")
    elif not out:
        shown = "n/a" if corr is None else f"{corr:.2f}"
        out.append(f"method: a different series (correlation {shown}); check the sorting variable, "
                   "portfolios and weights")
    return out


def compare_series(computed: pd.Series, reference_dataset: str, reference_column: str,
                   tol_pct: float = DEFAULT_TOL_PCT, registry_path: Path | None = None,
                   snapshots_root: Path | None = None) -> ReferenceComparison:
    ref_all = loader.load_dataset(reference_dataset, registry_path, snapshots_root)
    if reference_column not in ref_all.columns:
        raise KeyError(f"{reference_column!r} not in {reference_dataset}; columns: {list(ref_all.columns)}")
    ref_all = ref_all[reference_column].dropna()
    computed = computed.dropna()
    if computed.empty:
        return ReferenceComparison(reference_dataset, reference_column, tol_pct, False, 0, None, None,
                                   None, None, None, None, None, None, diagnoses=["computed series is empty"])
    w0, w1 = computed.index[0], computed.index[-1]
    ref = ref_all.loc[w0:w1]
    missing_in_computed = [str(m) for m in ref.index.difference(computed.index)]
    missing_in_reference = [str(m) for m in computed.index.difference(ref.index)]
    both = pd.concat([computed.rename("c"), ref.rename("r")], axis=1, join="inner")
    if both.empty:
        return ReferenceComparison(reference_dataset, reference_column, tol_pct, False, 0, str(w0), str(w1),
                                   None, None, None, None, None, 0.0, missing_in_computed, missing_in_reference,
                                   ["no common months between computed and reference"])
    err = (both["c"] - both["r"]).abs()
    corr = _corr(both["c"], both["r"])
    passed = bool(err.max() <= tol_pct + 1e-12 and not missing_in_computed)
    cmp = ReferenceComparison(
        reference_dataset=reference_dataset, reference_column=reference_column, tolerance=tol_pct,
        passed=passed, n_overlap=int(len(both)), window_start=str(w0), window_end=str(w1),
        mean_abs_error=float(err.mean()), max_abs_error=float(err.max()),
        max_error_month=str(err.idxmax()), rmse=float(np.sqrt((err ** 2).mean())), correlation=corr,
        reference_coverage=float(len(both) / len(computed)),
        missing_in_computed=missing_in_computed, missing_in_reference=missing_in_reference,
    )
    if not passed:
        # values all match: the only problem is months we failed to produce, so do not guess a method issue
        cmp.diagnoses = _diagnose(computed, ref, corr) if err.max() > tol_pct + 1e-12 else []
        if missing_in_computed:
            cmp.diagnoses.insert(0, f"{len(missing_in_computed)} reference months missing from computed series")
    return cmp


def preset_reference(preset_id: str, constructions_path: Path | None = None) -> tuple[str, str] | None:
    """(dataset, column) of the official series a preset should match, or None if it has none."""
    presets = constructions._constructions(str(constructions_path or constructions.DEFAULT_CONSTRUCTIONS))
    ref = presets.get("presets", {}).get(preset_id, {}).get("reference")
    return (ref["dataset"], ref["column"]) if ref else None


def compare_to_preset_reference(result: constructions.LongShortResult, preset_id: str | None = None,
                                tol_pct: float = DEFAULT_TOL_PCT) -> ReferenceComparison | None:
    """None means there is no official series to check against (not the same as passing)."""
    ref = preset_reference(preset_id or result.construction_id or "")
    if ref is None:
        return None
    return compare_series(result.series, ref[0], ref[1], tol_pct)
