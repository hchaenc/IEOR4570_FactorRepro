"""Owner: A. Tests for A5-A7: equal-weighted parsing, decile spreads, custom legs, factor regression,
error cases. Hand-calculated expectations are worked out in the comments."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from factorrepro.data_pipeline.parse_french import FrenchParseError, parse_french_csv
from factorrepro.engine import constructions as C
from factorrepro.engine import error_cases as E
from factorrepro.engine import loader, metrics
from factorrepro.engine import reference as R
from factorrepro.engine import regression as G

FIX = Path(__file__).parent / "fixtures"
PORTFOLIOS = (FIX / "french_sample_portfolios.csv").read_text()


def _months(n, start="2000-01"):
    return pd.period_range(start, periods=n, freq="M", name="month")


# ---------- equal-weighted block ----------

def test_equal_weighted_block_is_selected():
    p = parse_french_csv(PORTFOLIOS, "equal_weighted_monthly")
    assert p.block_title == "Average Equal Weighted Returns -- Monthly"
    assert p.table.loc[pd.Period("2000-01", "M"), "BIG HiBM"] == 60.0  # EW block, not VW (6.0)


def test_missing_equal_weighted_block_raises():
    with pytest.raises(FrenchParseError, match="Equal Weighted"):
        parse_french_csv(PORTFOLIOS.replace("Equal Weighted", "Something"), "equal_weighted_monthly")


# ---------- fixture registry: a 4-group one-way sort and a factor dataset ----------

@pytest.fixture
def fx(tmp_path):
    idx = _months(4).astype(str)
    snap = tmp_path / "snapshots" / "2000-12-31"
    snap.mkdir(parents=True)
    pd.DataFrame({"Lo": [1.0, 2.0, 3.0, 4.0], "Q2": [0.0] * 4, "Q3": [0.0] * 4, "Hi": [2.0, 1.0, 5.0, 4.0]},
                 index=idx).to_csv(snap / "q.csv", index_label="month")
    # factor x = 0,1,2,3 and a series y = 1,3,2,5 (used for the regression hand calculation)
    pd.DataFrame({"X": [0.0, 1.0, 2.0, 3.0], "Z": [1.0, 0.0, 0.0, 1.0]}, index=idx).to_csv(
        snap / "f.csv", index_label="month")
    reg = tmp_path / "datasets.yaml"
    reg.write_text(yaml.safe_dump({"active_snapshot": "2000-12-31", "datasets": {
        "q": {"file": "q.csv", "role": "portfolios", "columns": ["Lo", "Q2", "Q3", "Hi"],
              "column_groups": {"Lo": {"prior_return": 1}, "Q2": {"prior_return": 2},
                                "Q3": {"prior_return": 3}, "Hi": {"prior_return": 4}}},
        "f": {"file": "f.csv", "role": "reference", "columns": ["X", "Z"]}}}))
    cons = tmp_path / "constructions.yaml"
    cons.write_text(yaml.safe_dump({
        "presets": {
            "spread": {"template": "extreme_spread", "dataset": "q", "characteristic": "prior_return"},
            "rev_spread": {"template": "extreme_spread", "dataset": "q", "characteristic": "prior_return",
                           "direction": "low_minus_high"},
            "custom": {"template": "custom_legs", "dataset": "q",
                       "legs": [{"column": "Hi", "weight": 1}, {"column": "Q2", "weight": -0.5},
                                {"column": "Lo", "weight": -0.5}]},
            "bad": {"template": "nope", "dataset": "q"}},
        "factor_models": {"one": {"factors": [{"name": "X", "dataset": "f", "column": "X"}]},
                          "two": {"factors": [{"name": "X", "dataset": "f", "column": "X"},
                                              {"name": "Z", "dataset": "f", "column": "Z"}]}}}))
    return {"registry_path": reg, "snapshots_root": tmp_path / "snapshots", "constructions_path": cons}


def _preset(name, fx):
    spec = C.spec_from_preset(name, constructions_path=fx["constructions_path"], registry_path=fx["registry_path"])
    return C.compute_long_short(spec, fx["registry_path"], fx["snapshots_root"])


# ---------- decile / extreme spread ----------

def test_extreme_spread_is_top_minus_bottom(fx):
    r = _preset("spread", fx)
    assert {(l.column, l.weight) for l in r.legs} == {("Hi", 1.0), ("Lo", -1.0)}
    assert r.series.tolist() == [1.0, -1.0, 2.0, 0.0]  # Hi - Lo: 2-1, 1-2, 5-3, 4-4


def test_extreme_spread_low_minus_high(fx):
    assert _preset("rev_spread", fx).series.tolist() == [-1.0, 1.0, -2.0, 0.0]


def test_extreme_spread_needs_integer_ranks(fx):
    with pytest.raises(C.SpecError, match="integer"):
        C.legs_extremes("q", "book_to_market", registry_path=fx["registry_path"])


def test_custom_legs_preset(fx):
    r = _preset("custom", fx)
    # Hi - 0.5*Q2 - 0.5*Lo: 2-0-0.5, 1-0-1, 5-0-1.5, 4-0-2
    assert r.series.tolist() == [1.5, 0.0, 3.5, 2.0]


def test_unknown_template(fx):
    with pytest.raises(C.SpecError, match="unsupported template"):
        _preset("bad", fx)


# ---------- factor regression (hand calculation) ----------

def test_ols_matches_hand_calculation(fx):
    y = pd.Series([1.0, 3.0, 2.0, 5.0], index=_months(4))
    g = G.factor_regression(y, "one", constructions_path=fx["constructions_path"],
                            registry_path=fx["registry_path"], snapshots_root=fx["snapshots_root"])
    # xbar 1.5, ybar 2.75, Sxx 5, Sxy 5.5 -> beta 1.1, alpha 2.75 - 1.65 = 1.1
    # residuals -0.1, 0.8, -1.3, 0.6 -> SSE 2.7, s2 = 2.7/2 = 1.35, SST 8.75
    assert g.alpha_monthly == pytest.approx(1.1) and g.betas["X"] == pytest.approx(1.1)
    assert g.beta_t["X"] == pytest.approx(1.1 / math.sqrt(1.35 / 5))
    assert g.alpha_t == pytest.approx(1.1 / math.sqrt(1.35 * (1 / 4 + 1.5 ** 2 / 5)))
    assert g.r2 == pytest.approx(1 - 2.7 / 8.75)
    assert g.alpha_annual == pytest.approx(13.2) and g.n_months == 4 and g.se_type == "ols"


def test_newey_west_zero_lags_is_white_errors(fx):
    y = pd.Series([1.0, 3.0, 2.0, 5.0], index=_months(4))
    g = G.factor_regression(y, "one", newey_west_lags=0, constructions_path=fx["constructions_path"],
                            registry_path=fx["registry_path"], snapshots_root=fx["snapshots_root"])
    # White variance of the slope: sum((x-xbar)^2 e^2) / Sxx^2, times n/(n-k) = 4/2
    xd, e = np.array([-1.5, -0.5, 0.5, 1.5]), np.array([-0.1, 0.8, -1.3, 0.6])
    var_b = (xd ** 2 * e ** 2).sum() / 5 ** 2 * 2
    assert g.beta_t["X"] == pytest.approx(1.1 / math.sqrt(var_b))
    assert g.se_type == "newey_west(0)"


def test_regression_refuses_the_factor_itself(fx):
    x = pd.Series([0.0, 1.0, 2.0, 3.0], index=_months(4))
    kw = dict(constructions_path=fx["constructions_path"], registry_path=fx["registry_path"],
              snapshots_root=fx["snapshots_root"])
    with pytest.raises(G.RegressionError, match="exclude"):
        G.factor_regression(x, "one", **kw)
    with pytest.raises(G.RegressionError, match="no factors left"):
        G.factor_regression(x, "one", exclude=["X"], **kw)


def test_regression_needs_enough_months(fx):
    y = pd.Series([1.0, 3.0, 2.0, 5.0], index=_months(4))
    with pytest.raises(G.RegressionError, match="common months"):
        G.factor_regression(y, "two", constructions_path=fx["constructions_path"],
                            registry_path=fx["registry_path"], snapshots_root=fx["snapshots_root"])


def test_unknown_factor_model(fx):
    with pytest.raises(G.RegressionError, match="unknown factor model"):
        G.model_factors("ff99", fx["constructions_path"])


# ---------- reference: only months missing ----------

def test_only_missing_months_gives_no_method_guess(fx):
    ref = loader.load_dataset("f", fx["registry_path"], fx["snapshots_root"])["X"]
    c = R.compare_series(ref.drop(ref.index[1]), "f", "X", registry_path=fx["registry_path"],
                         snapshots_root=fx["snapshots_root"])
    assert not c.passed and c.diagnoses == ["1 reference months missing from computed series"]
    assert c.reference_coverage == 1.0


# ---------- real data (skipped until the snapshot exists) ----------

def _real() -> bool:
    try:
        return all(loader.dataset_info(d).get("provenance") for d in loader.list_datasets())
    except Exception:
        return False


real = pytest.mark.skipif(not _real(), reason="active snapshot not built yet")
WITH_REF = ["hml_2x3", "mom_2x3", "rmw_2x3", "cma_2x3", "hml_2x3_ff5", "st_rev_2x3", "lt_rev_2x3"]


@real
@pytest.mark.parametrize("preset", WITH_REF)
def test_real_every_preset_with_reference_validates(preset):
    r = C.compute_long_short(C.spec_from_preset(preset))
    c = R.compare_to_preset_reference(r)
    assert c.passed and c.max_abs_error <= 0.02 and c.correlation > 0.9999


@real
def test_real_cma_is_low_minus_high():
    legs = C.spec_from_preset("cma_2x3").legs
    assert {(l.column, l.weight) for l in legs} == {
        ("SMALL LoINV", 0.5), ("BIG LoINV", 0.5), ("SMALL HiINV", -0.5), ("BIG HiINV", -0.5)}


@real
def test_real_ff5_reference_covers_only_from_1963():
    c = R.compare_to_preset_reference(C.compute_long_short(C.spec_from_preset("hml_2x3_ff5")))
    assert c.passed and c.window_start == "1926-07" and c.missing_in_reference[-1] == "1963-06"
    assert c.reference_coverage < 1


@real
@pytest.mark.parametrize("preset", ["mom_decile_vw", "mom_decile_ew"])
def test_real_decile_presets_have_no_reference_and_are_not_validated(preset):
    r = C.compute_long_short(C.spec_from_preset(preset))
    assert {(l.column, l.weight) for l in r.legs} == {("Hi PRIOR", 1.0), ("Lo PRIOR", -1.0)}
    assert R.compare_to_preset_reference(r) is None
    assert metrics.export_payload(r, None)["validated"] is False


@real
def test_real_vw_and_ew_deciles_differ():
    vw = C.compute_long_short(C.spec_from_preset("mom_decile_vw")).series
    ew = C.compute_long_short(C.spec_from_preset("mom_decile_ew")).series
    assert (vw - ew).abs().max() > 1


@real
def test_real_hml_is_spanned_by_other_ff5_factors():
    # Fama-French (2015): HML has no alpha once Mkt, SMB, RMW and CMA are in the model.
    hml = C.compute_long_short(C.spec_from_preset("hml_2x3")).series
    g = G.factor_regression(hml, "ff5", exclude=["HML"], newey_west_lags=6)
    assert g.n_months == 759 and abs(g.alpha_t) < 2 and g.r2 > 0.3


@real
def test_real_momentum_survives_ff5():
    mom = C.compute_long_short(C.spec_from_preset("mom_2x3")).series
    g = G.factor_regression(mom, "ff5", newey_west_lags=6)
    assert g.alpha_monthly > 0.4 and g.alpha_t > 3


@real
@pytest.mark.parametrize("preset", ["hml_2x3", "mom_2x3", "rmw_2x3", "cma_2x3", "st_rev_2x3", "lt_rev_2x3"])
def test_real_error_cases_are_caught(preset):
    cases = E.error_cases(preset)
    assert {c.name for c in cases} == {"wrong_direction", "decimal_units", "shifted_dates", "wrong_weights",
                                       "missing_month"}
    for case in cases:
        c = R.compare_to_preset_reference(case.result, preset)
        assert not c.passed, case.name
        assert any(d.startswith(case.expected) for d in c.diagnoses), (case.name, c.diagnoses)


# ---------------------------------------------------------------- UI extras: overlay + "does it still work?"

def test_payload_carries_official_value_each_month():
    r = C.compute_long_short(C.spec_from_preset("hml_2x3", start="2000-01", end="2000-12"))
    p = metrics.export_payload(r, R.compare_to_preset_reference(r))
    assert all(abs(row["return"] - row["reference"]) <= 0.02 for row in p["series"])


def test_analysis_splits_at_paper_sample_and_drops_the_factor_itself():
    from factorrepro.engine import analysis
    out = analysis.analyze_execution({"preset_id": "mom_2x3"}, "1965-01", "1989-12")
    assert [p["name"] for p in out["periods"]] == ["before the paper's sample", "the paper's sample",
                                                  "after the paper's sample"]
    assert out["periods"][1]["start"] == "1965-01" and out["periods"][2]["start"] == "1990-01"
    ff = {g["model"]: g for g in out["regressions"]}["ff5_mom"]
    assert ff["excluded"] == ["Mom"] and "Mom" not in ff["betas"]


def test_analysis_without_paper_dates_still_regresses():
    from factorrepro.engine import analysis
    out = analysis.analyze_execution({"preset_id": "hml_2x3"})
    assert out["periods"] == [] and {g["model"] for g in out["regressions"]} == {"capm", "ff5_mom"}
