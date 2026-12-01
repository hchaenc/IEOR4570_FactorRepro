"""Owner: A. Deliberately wrong rebuilds of a preset, used to show that the reference check catches them.

Each case is a realistic mistake a paper-to-code pipeline makes. For every case we know which
diagnosis engine/reference.py should give, so tests (and the demo) can check the gate end to end:

    for case in error_cases("hml_2x3"):
        cmp = reference.compare_to_preset_reference(case.result, "hml_2x3")
        assert not cmp.passed and any(d.startswith(case.expected) for d in cmp.diagnoses)
"""

from dataclasses import dataclass, replace

from factorrepro.engine import constructions as C


@dataclass
class ErrorCase:
    name: str
    mistake: str              # what went wrong, in plain words
    expected: str             # prefix of the diagnosis reference.py should give
    result: C.LongShortResult


def _with_series(r: C.LongShortResult, series, construction_id: str) -> C.LongShortResult:
    return replace(r, series=series, construction_id=construction_id, n_months=int(series.notna().sum()),
                   start=str(series.index[0]), end=str(series.index[-1]))


def error_cases(preset_id: str, start: str | None = None, end: str | None = None) -> list[ErrorCase]:
    good_spec = C.spec_from_preset(preset_id, start, end)
    good = C.compute_long_short(good_spec)
    cases: list[ErrorCase] = []

    flipped = C.LongShortSpec(good_spec.dataset_id, tuple(C.Leg(l.column, -l.weight) for l in good_spec.legs),
                              start, end, construction_id=f"{preset_id}:flipped")
    cases.append(ErrorCase("wrong_direction", "long and short sides swapped (e.g. low minus high)", "sign",
                           C.compute_long_short(flipped)))

    cases.append(ErrorCase("decimal_units", "returns divided by 100 (decimals instead of percent)", "units",
                           _with_series(good, good.series / 100, f"{preset_id}:decimal")))

    shifted = good.series.copy()
    shifted.index = shifted.index + 1
    cases.append(ErrorCase("shifted_dates", "every return labelled one month late (look-ahead / lag bug)",
                           "dates", _with_series(good, shifted, f"{preset_id}:shifted")))

    big = [l for l in good_spec.legs if not l.column.upper().startswith(("SMALL", "ME1"))]
    if len(big) == 2:  # 2x3 presets: use only the big-stock legs, at full weight
        big_only = C.LongShortSpec(good_spec.dataset_id, tuple(C.Leg(l.column, 2 * l.weight) for l in big),
                                   start, end, construction_id=f"{preset_id}:big_only")
        cases.append(ErrorCase("wrong_weights", "only big-stock portfolios used (small-stock legs dropped)",
                               "method", C.compute_long_short(big_only)))

    gap = good.series.drop(good.series.index[len(good.series) // 2])
    cases.append(ErrorCase("missing_month", "one month silently dropped from the output",
                           "1 reference months missing", _with_series(good, gap, f"{preset_id}:gap")))
    return cases
