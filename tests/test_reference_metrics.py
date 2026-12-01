"""Owner: A. Tests for engine/reference.py (A3) and engine/metrics.py (A4)."""

import math

import numpy as np
import pandas as pd
import pytest
import yaml

from factorrepro.engine import constructions as C
from factorrepro.engine import loader, metrics
from factorrepro.engine import reference as R


def _months(n, start="2000-01"):
    return pd.period_range(start, periods=n, freq="M", name="month")


@pytest.fixture
def ref_fx(tmp_path):
    """A reference dataset of 36 months with a known, varied pattern."""
    idx = _months(36)
    vals = np.round(np.sin(np.arange(36) * 0.7) * 3 + 0.4, 2)
    snap = tmp_path / "snapshots" / "2000-12-31"
    snap.mkdir(parents=True)
    pd.DataFrame({"HML": vals}, index=idx.astype(str)).to_csv(snap / "ref.csv", index_label="month")
    reg = tmp_path / "datasets.yaml"
    reg.write_text(yaml.safe_dump({"active_snapshot": "2000-12-31", "datasets": {
        "ref": {"file": "ref.csv", "role": "reference", "columns": ["HML"]}}}))
    series = pd.Series(vals, index=idx)
    return series, {"registry_path": reg, "snapshots_root": tmp_path / "snapshots"}


def cmp(computed, fx, **kw):
    return R.compare_series(computed, "ref", "HML", **kw, **fx)


# ---------- A3 reference comparison ----------

def test_identical_series_passes(ref_fx):
    s, fx = ref_fx
    c = cmp(s, fx)
    assert c.passed and c.max_abs_error == 0 and c.n_overlap == 36 and c.diagnoses == []


def test_rounding_noise_within_2bps_passes(ref_fx):
    s, fx = ref_fx
    c = cmp(s + 0.005, fx)
    assert c.passed and abs(c.max_abs_error - 0.005) < 1e-9


def test_one_month_off_by_3bps_fails_and_names_the_month(ref_fx):
    s, fx = ref_fx
    bad = s.copy()
    bad.iloc[10] += 0.03
    c = cmp(bad, fx)
    assert not c.passed and c.max_error_month == str(s.index[10])
    assert any("method" in d for d in c.diagnoses)


def test_decimal_units_are_diagnosed(ref_fx):
    s, fx = ref_fx
    c = cmp(s / 100, fx)
    assert not c.passed and any(d.startswith("units") for d in c.diagnoses)


def test_swapped_sign_is_diagnosed(ref_fx):
    s, fx = ref_fx
    c = cmp(-s, fx)
    assert not c.passed and any(d.startswith("sign") for d in c.diagnoses)


def test_shifted_dates_are_diagnosed(ref_fx):
    s, fx = ref_fx
    shifted = pd.Series(s.values, index=s.index + 1)  # every value labelled one month late
    c = cmp(shifted, fx)
    assert not c.passed and any(d.startswith("dates") for d in c.diagnoses)


def test_missing_month_in_computed_fails(ref_fx):
    s, fx = ref_fx
    c = cmp(s.drop(s.index[5]), fx)
    assert not c.passed and c.missing_in_computed == [str(s.index[5])]


def test_comparison_only_uses_computed_window(ref_fx):
    s, fx = ref_fx
    c = cmp(s.iloc[12:24], fx)
    assert c.passed and c.n_overlap == 12 and (c.window_start, c.window_end) == ("2001-01", "2001-12")


def test_no_overlap(ref_fx):
    s, fx = ref_fx
    c = cmp(pd.Series([1.0, 2.0], index=_months(2, "1990-01")), fx)
    assert not c.passed and c.n_overlap == 0


def test_preset_without_reference_returns_none():
    assert R.preset_reference("does_not_exist") is None


# ---------- A4 metrics (hand-calculated) ----------

def test_summary_matches_hand_calculation():
    s = pd.Series([1.0, -1.0, 2.0, 0.0], index=_months(4))
    m = metrics.summarize(s)
    # mean = 0.5; deviations .5,-1.5,1.5,-.5 -> sum sq 5 -> var 5/3 -> std 1.290994
    assert m.mean_monthly == 0.5
    assert abs(m.std_monthly - math.sqrt(5 / 3)) < 1e-12
    assert abs(m.t_stat - 0.5 / (math.sqrt(5 / 3) / 2)) < 1e-12           # 0.7746
    assert abs(m.sharpe_annual - math.sqrt(12) * 0.5 / math.sqrt(5 / 3)) < 1e-12
    assert m.mean_annual == 6.0
    # wealth: 1.01, 0.9999, 1.019898, 1.019898 -> cumulative 1.9898%
    assert abs(m.cumulative - 1.9898) < 1e-9
    # peak 1.01 then 0.9999 -> drawdown 0.9999/1.01 - 1 = -1%
    assert abs(m.max_drawdown - (-1.0)) < 1e-9
    assert m.hit_rate == 0.5  # 0.0 is not a positive month
    assert (m.best_month, m.worst_month) == ("2000-03", "2000-02")


def test_drawdown_counts_a_loss_in_the_first_month():
    m = metrics.summarize(pd.Series([-10.0, 5.0], index=_months(2)))
    assert abs(m.max_drawdown - (-10.0)) < 1e-9


def test_summary_needs_two_months():
    with pytest.raises(ValueError):
        metrics.summarize(pd.Series([1.0], index=_months(1)))


def test_compare_periods_splits_at_given_month():
    s = pd.Series([1.0, 3.0, -1.0, 1.0], index=_months(4))
    d = metrics.compare_periods(s, "2000-03")
    assert d["before"]["n_months"] == 2 and d["after"]["n_months"] == 2
    assert d["before"]["mean_monthly"] == 2.0 and d["after"]["mean_monthly"] == 0.0
    assert d["difference"]["mean_monthly"] == -2.0


# ---------- real data, end to end (skipped until the snapshot exists) ----------

def _real() -> bool:
    try:
        return all(loader.dataset_info(d).get("provenance") for d in loader.list_datasets())
    except Exception:
        return False


real = pytest.mark.skipif(not _real(), reason="active snapshot not built yet")


@real
@pytest.mark.parametrize("preset", ["hml_2x3", "mom_2x3"])
def test_real_presets_validate(preset):
    r = C.compute_long_short(C.spec_from_preset(preset))
    c = R.compare_to_preset_reference(r)
    assert c is not None and c.passed and c.correlation > 0.9999
    payload = metrics.export_payload(r, c)
    assert payload["validated"] is True
    assert len(payload["series"]) == r.n_months
    # table and chart come from the same numbers
    assert payload["series"][-1]["wealth"] == pytest.approx(1 + payload["metrics"]["cumulative"] / 100)


@real
def test_real_wrong_direction_fails_with_sign_diagnosis():
    legs = C.legs_2x3("port6_size_bm_vw_monthly", "book_to_market", "low_minus_high")
    r = C.compute_long_short(C.LongShortSpec("port6_size_bm_vw_monthly", legs, construction_id="hml_2x3"))
    c = R.compare_to_preset_reference(r)
    assert not c.passed and any(d.startswith("sign") for d in c.diagnoses)
