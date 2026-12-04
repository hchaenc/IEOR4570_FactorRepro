"""Owner: A. "Does this factor still work?" - what the UI shows after a successful rebuild.

Runs the SAME construction (same dataset and legs) over all the data we have, then reports:

1. periods: before the paper's sample, inside it, and after it (each only if it has >= MIN_MONTHS).
   After-sample returns are the honest out-of-sample test (McLean and Pontiff 2016 style).
2. regressions: alpha against CAPM and against FF5 + momentum. A model factor that IS the rebuilt
   factor (|corr| > SAME_FACTOR_CORR, e.g. Mom when we rebuild mom_2x3) is left out, so the question
   becomes "do the other factors explain it?".

    out = analyze_execution({"preset_id": "mom_2x3", ...}, paper_start="1965-01", paper_end="1989-12")

Everything is computed from frozen snapshots; nothing here changes the label or the reference check.
"""

from __future__ import annotations

import pandas as pd

from factorrepro.engine import constructions, metrics, regression

MIN_MONTHS = 24
SAME_FACTOR_CORR = 0.99
MODELS = ("capm", "ff5_mom")


def _full_series(execution: dict) -> pd.Series:
    if execution.get("preset_id"):
        ls = constructions.spec_from_preset(execution["preset_id"], start=None, end=None)
    else:
        legs = tuple(constructions.Leg(l["column"], float(l["weight"])) for l in execution["legs"])
        ls = constructions.LongShortSpec(execution["dataset_id"], legs, None, None,
                                         construction_id=execution.get("construction_id"))
    return constructions.compute_long_short(ls).series.dropna()


def _period(name: str, s: pd.Series) -> dict | None:
    if len(s) < MIN_MONTHS:
        return None
    m = metrics.summarize(s)
    return {"name": name, "start": m.start, "end": m.end, "n_months": m.n_months,
            "mean_monthly": m.mean_monthly, "t_stat": m.t_stat, "sharpe_annual": m.sharpe_annual}


def periods(s: pd.Series, paper_start: str | None, paper_end: str | None) -> list[dict]:
    if not paper_start or not paper_end:
        return []
    try:
        a, b = pd.Period(paper_start, freq="M"), pd.Period(paper_end, freq="M")
    except ValueError:
        return []
    out = [_period("before the paper's sample", s[s.index < a]),
           _period("the paper's sample", s[(s.index >= a) & (s.index <= b)]),
           _period("after the paper's sample", s[s.index > b])]
    return [p for p in out if p]


def regressions(s: pd.Series) -> list[dict]:
    out = []
    for model in MODELS:
        try:
            X = regression.load_factors(model)
            both = pd.concat([s.rename("__y__"), X], axis=1, join="inner").dropna()
            same = [f for f in X.columns if abs(both["__y__"].corr(both[f])) > SAME_FACTOR_CORR]
            if len(same) == len(X.columns):
                continue
            r = regression.factor_regression(s, model, exclude=same or None)
            out.append({"model": model, "excluded": same, "alpha_monthly": r.alpha_monthly, "alpha_t": r.alpha_t,
                        "r2": r.r2, "n_months": r.n_months, "start": r.start, "end": r.end,
                        "betas": r.betas})
        except (regression.RegressionError, KeyError, ValueError):
            continue
    return out


def analyze_execution(execution: dict, paper_start: str | None = None, paper_end: str | None = None) -> dict:
    s = _full_series(execution)
    return {"full_start": str(s.index[0]), "full_end": str(s.index[-1]), "n_months": int(len(s)),
            "paper_start": paper_start, "paper_end": paper_end,
            "periods": periods(s, paper_start, paper_end), "regressions": regressions(s)}
