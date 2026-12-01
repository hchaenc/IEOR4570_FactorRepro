"""Owner: A. Time-series factor regression ("spanning test") for a computed long-short series.

    r_t = alpha + sum_k beta_k * f_k,t + e_t        (r and f in percent per month)

Question it answers: is the rebuilt factor explained by an existing factor model, or does it keep a
significant alpha? The series is a zero-cost long-short, so no risk-free rate is subtracted.

Factor models are defined in registry/constructions.yaml under `factor_models`. Their columns are
official factor series (role: reference). Using them here is allowed: this runs AFTER the construction
and only explains the result; it never feeds the construction itself.

    reg = factor_regression(result.series, "ff5", exclude=["HML"])   # HML on the other four FF5 factors
    reg.alpha_monthly, reg.alpha_t, reg.r2

Standard errors: plain OLS by default; pass newey_west_lags=L for Newey-West (Bartlett kernel, L lags).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from factorrepro.engine import constructions, loader


class RegressionError(ValueError):
    """The regression cannot be run as asked (unknown model, too few months, collinear factors)."""


@dataclass
class FactorRegression:
    model: str
    factors: list[str]
    n_months: int
    start: str
    end: str
    alpha_monthly: float       # percent per month
    alpha_annual: float        # 12 * alpha_monthly
    alpha_t: float
    betas: dict[str, float]
    beta_t: dict[str, float]
    r2: float
    adj_r2: float
    residual_std: float        # percent per month
    se_type: str               # "ols" or "newey_west(L)"

    def to_dict(self) -> dict:
        return asdict(self)


def model_factors(model: str, constructions_path: Path | None = None) -> list[dict]:
    """[{name, dataset, column}, ...] for a factor model in constructions.yaml."""
    cfg = constructions._constructions(str(constructions_path or constructions.DEFAULT_CONSTRUCTIONS))
    models = cfg.get("factor_models", {})
    if model not in models:
        raise RegressionError(f"unknown factor model {model!r}; known: {sorted(models)}")
    out = []
    for f in models[model]["factors"]:
        out.append({"name": f.get("name", f["column"]), "dataset": f["dataset"], "column": f["column"]})
    return out


def load_factors(model: str, exclude: list[str] | None = None, constructions_path: Path | None = None,
                 registry_path: Path | None = None, snapshots_root: Path | None = None) -> pd.DataFrame:
    specs = [f for f in model_factors(model, constructions_path) if f["name"] not in set(exclude or [])]
    if not specs:
        raise RegressionError(f"no factors left in {model!r} after excluding {exclude}")
    cols = {}
    for f in specs:
        df = loader.load_dataset(f["dataset"], registry_path, snapshots_root)
        cols[f["name"]] = df[f["column"]]
    return pd.DataFrame(cols)


def ols(y: pd.Series, X: pd.DataFrame, newey_west_lags: int | None = None) -> dict:
    """OLS with an intercept. Returns coefficients, t-stats, R2. Hand-checkable; no statsmodels needed."""
    data = pd.concat([y.rename("__y__"), X], axis=1, join="inner").dropna()
    n, k = len(data), X.shape[1] + 1
    if n <= k + 1:
        raise RegressionError(f"need more than {k + 1} common months, got {n}")
    Y = data["__y__"].to_numpy()
    Z = np.column_stack([np.ones(n), data[X.columns].to_numpy()])
    ZtZ = Z.T @ Z
    if np.linalg.matrix_rank(ZtZ) < k:
        raise RegressionError("factors are collinear; drop one")
    ZtZ_inv = np.linalg.inv(ZtZ)
    b = ZtZ_inv @ Z.T @ Y
    e = Y - Z @ b
    if newey_west_lags is None:
        s2 = e @ e / (n - k)
        cov = s2 * ZtZ_inv
        se_type = "ols"
    else:
        if newey_west_lags < 0:
            raise RegressionError("newey_west_lags must be >= 0")
        Ze = Z * e[:, None]
        S = Ze.T @ Ze
        for lag in range(1, newey_west_lags + 1):
            w = 1 - lag / (newey_west_lags + 1)
            G = Ze[lag:].T @ Ze[:-lag]
            S += w * (G + G.T)
        cov = ZtZ_inv @ S @ ZtZ_inv * n / (n - k)
        se_type = f"newey_west({newey_west_lags})"
    se = np.sqrt(np.diag(cov))
    tss = ((Y - Y.mean()) ** 2).sum()
    r2 = 1 - (e @ e) / tss if tss > 0 else float("nan")
    return {"n": n, "k": k, "coef": b, "t": b / se, "r2": float(r2),
            "adj_r2": float(1 - (1 - r2) * (n - 1) / (n - k)), "resid_std": float(np.sqrt(e @ e / (n - k))),
            "index": data.index, "se_type": se_type}


def factor_regression(series: pd.Series, model: str, exclude: list[str] | None = None,
                      newey_west_lags: int | None = None, constructions_path: Path | None = None,
                      registry_path: Path | None = None, snapshots_root: Path | None = None) -> FactorRegression:
    X = load_factors(model, exclude, constructions_path, registry_path, snapshots_root)
    both = pd.concat([series.rename("__y__"), X], axis=1, join="inner").dropna()
    for f in X.columns:
        if len(both) > 2 and abs(both["__y__"].corr(both[f])) > 0.999:
            raise RegressionError(f"the series is (almost) the {f} factor itself (corr > 0.999); "
                                  f"pass exclude=[{f!r}] to test whether the other factors span it")
    r = ols(series, X, newey_west_lags)
    names = list(X.columns)
    return FactorRegression(
        model=model, factors=names, n_months=r["n"], start=str(r["index"][0]), end=str(r["index"][-1]),
        alpha_monthly=float(r["coef"][0]), alpha_annual=float(12 * r["coef"][0]), alpha_t=float(r["t"][0]),
        betas={f: float(c) for f, c in zip(names, r["coef"][1:])},
        beta_t={f: float(t) for f, t in zip(names, r["t"][1:])},
        r2=r["r2"], adj_r2=r["adj_r2"], residual_std=r["resid_std"], se_type=r["se_type"],
    )
