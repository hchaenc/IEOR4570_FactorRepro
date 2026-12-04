"""Owner: A. Performance metrics and export for a computed factor series.

Definitions (input: monthly returns in PERCENT of a zero-cost long-short, so no risk-free adjustment):
    mean_monthly     arithmetic mean of monthly returns, percent
    std_monthly      sample standard deviation (ddof=1), percent
    t_stat           mean_monthly / (std_monthly / sqrt(n))
    mean_annual      12 * mean_monthly, percent
    vol_annual       sqrt(12) * std_monthly, percent
    sharpe_annual    mean_annual / vol_annual  (= sqrt(12) * mean / std)
    cumulative       compounded total return over the window: prod(1 + r/100) - 1, in percent
    max_drawdown     worst peak-to-trough fall of compounded wealth (starting at 1), percent, <= 0
    hit_rate         share of months with return > 0
Tables and charts must both be built from export_payload(), so the numbers shown always agree.
"""

import math
from dataclasses import asdict, dataclass

import pandas as pd

from factorrepro.engine.constructions import LongShortResult
from factorrepro.engine.reference import ReferenceComparison


@dataclass
class Summary:
    n_months: int
    start: str
    end: str
    mean_monthly: float
    std_monthly: float
    t_stat: float
    mean_annual: float
    vol_annual: float
    sharpe_annual: float
    cumulative: float
    max_drawdown: float
    hit_rate: float
    best_month: str
    best_return: float
    worst_month: str
    worst_return: float

    def to_dict(self) -> dict:
        return asdict(self)


def wealth_index(series: pd.Series) -> pd.Series:
    """Compounded value of 1 invested at the start (index 1.0 before the first month)."""
    return (1 + series / 100).cumprod()


def summarize(series: pd.Series) -> Summary:
    s = series.dropna()
    n = len(s)
    if n < 2:
        raise ValueError(f"need at least 2 months to compute metrics, got {n}")
    mean, std = float(s.mean()), float(s.std(ddof=1))
    wealth = wealth_index(s)
    peak = pd.concat([pd.Series([1.0]), wealth.reset_index(drop=True)]).cummax().iloc[1:].values
    drawdown = wealth.values / peak - 1
    return Summary(
        n_months=n, start=str(s.index[0]), end=str(s.index[-1]),
        mean_monthly=mean, std_monthly=std,
        t_stat=mean / (std / math.sqrt(n)) if std > 0 else float("nan"),
        mean_annual=12 * mean, vol_annual=math.sqrt(12) * std,
        sharpe_annual=math.sqrt(12) * mean / std if std > 0 else float("nan"),
        cumulative=float((wealth.iloc[-1] - 1) * 100),
        max_drawdown=float(min(drawdown.min(), 0.0) * 100),
        hit_rate=float((s > 0).mean()),
        best_month=str(s.idxmax()), best_return=float(s.max()),
        worst_month=str(s.idxmin()), worst_return=float(s.min()),
    )


def compare_periods(series: pd.Series, split: str) -> dict:
    """Metrics before and after `split` ("YYYY-MM", first month of the second period).
    Used e.g. for in-sample vs post-publication comparisons."""
    cut = pd.Period(split, freq="M")
    before, after = series[series.index < cut], series[series.index >= cut]
    a, b = summarize(before), summarize(after)
    return {"split": str(cut), "before": a.to_dict(), "after": b.to_dict(),
            "difference": {k: getattr(b, k) - getattr(a, k)
                           for k in ("mean_monthly", "t_stat", "sharpe_annual", "vol_annual")}}


def export_payload(result: LongShortResult, comparison: ReferenceComparison | None = None) -> dict:
    """Everything the report needs, from ONE computed result: provenance, metrics, the reference
    verdict, and the series for tables/charts (monthly return + compounded wealth)."""
    summary = summarize(result.series)
    wealth = wealth_index(result.series.dropna())
    ref = _reference_values(comparison)
    series = [{"month": str(m), "return": float(r), "wealth": float(w)}
              for (m, r), w in zip(result.series.dropna().items(), wealth)]
    if ref is not None:  # the official value next to ours, month by month (for the overlay chart)
        for row, m in zip(series, result.series.dropna().index):
            v = ref.get(m)
            row["reference"] = None if v is None or pd.isna(v) else float(v)
    return {
        "construction": {k: v for k, v in result.to_dict().items() if k != "series"},
        "metrics": summary.to_dict(),
        "reference": comparison.to_dict() if comparison else None,
        "validated": bool(comparison and comparison.passed),
        "units": result.units,
        "series": series,
    }


def _reference_values(comparison: ReferenceComparison | None) -> pd.Series | None:
    if comparison is None or not comparison.n_overlap:
        return None
    from factorrepro.engine import loader
    try:
        return loader.load_dataset(comparison.reference_dataset)[comparison.reference_column]
    except Exception:  # noqa: BLE001 - the chart overlay is optional; the comparison itself already ran
        return None


def export_csv(result: LongShortResult, path) -> None:
    df = pd.DataFrame({"return_pct": result.series})
    df["wealth"] = wealth_index(result.series)
    df.index = df.index.astype(str)
    df.to_csv(path, index_label="month")
