"""Owner: A. Engine tests: hand-calculated fixture cases, error cases, and real-data reference checks.

The fixture numbers are fake (tests/fixtures/french_sample_portfolios.csv). Expected values are worked
out by hand in the comments, never by calling the code under test.
"""

import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from factorrepro.data_pipeline.parse_french import parse_french_csv
from factorrepro.data_pipeline.snapshot import write_table
from factorrepro.engine import constructions as C
from factorrepro.engine import loader

FIX = Path(__file__).parent / "fixtures"
COLS_BM = ["SMALL LoBM", "ME1 BM2", "SMALL HiBM", "BIG LoBM", "ME2 BM2", "BIG HiBM"]
GROUPS_BM = {
    "SMALL LoBM": {"size": "small", "book_to_market": "low"},
    "ME1 BM2": {"size": "small", "book_to_market": "mid"},
    "SMALL HiBM": {"size": "small", "book_to_market": "high"},
    "BIG LoBM": {"size": "big", "book_to_market": "low"},
    "ME2 BM2": {"size": "big", "book_to_market": "mid"},
    "BIG HiBM": {"size": "big", "book_to_market": "high"},
}


@pytest.fixture
def fx(tmp_path):
    """A tiny registry + snapshot: one portfolio dataset and one reference dataset."""
    snap = tmp_path / "snapshots" / "2000-12-31"
    snap.mkdir(parents=True)
    write_table(parse_french_csv((FIX / "french_sample_portfolios.csv").read_text(), "value_weighted_monthly"),
                snap / "port.csv")
    write_table(parse_french_csv((FIX / "french_sample_factors.csv").read_text(), "monthly_factors"),
                snap / "ref.csv")
    reg = tmp_path / "datasets.yaml"
    reg.write_text(yaml.safe_dump({
        "active_snapshot": "2000-12-31",
        "datasets": {
            "port": {"file": "port.csv", "role": "portfolios", "columns": COLS_BM, "column_groups": GROUPS_BM},
            "ref": {"file": "ref.csv", "role": "reference", "columns": ["Mkt-RF", "SMB", "HML", "RF"]},
        },
    }))
    return {"registry_path": reg, "snapshots_root": tmp_path / "snapshots"}


def run(spec, fx):
    return C.compute_long_short(spec, **fx)


# ---------- hand-calculated cases ----------

def test_hml_style_2x3_matches_hand_calculation(fx):
    legs = C.legs_2x3("port", "book_to_market", registry_path=fx["registry_path"])
    r = run(C.LongShortSpec("port", legs), fx)
    # 2000-01: (3 + 6)/2 - (1 + 4)/2       = 4.5 - 2.5     = 2.0
    # 2000-02: (0.5 + 0.75)/2 - (-1.5 + 2.25)/2 = 0.625 - 0.375 = 0.25  (ME1 BM2 is missing but unused)
    # 2000-03: (0.3 + 0.6)/2 - (0.1 + 0.4)/2   = 0.45 - 0.25   = 0.2
    assert r.series.round(10).tolist() == [2.0, 0.25, 0.2]
    assert r.n_months == 3 and r.invalid_months == []
    assert (r.start, r.end, r.snapshot) == ("2000-01", "2000-03", "2000-12-31")


def test_low_minus_high_flips_the_sign(fx):
    hml = run(C.LongShortSpec("port", C.legs_2x3("port", "book_to_market", "high_minus_low",
                                                 fx["registry_path"])), fx).series
    lmh = run(C.LongShortSpec("port", C.legs_2x3("port", "book_to_market", "low_minus_high",
                                                 fx["registry_path"])), fx).series
    assert (hml + lmh).abs().max() < 1e-12


def test_date_window_is_inclusive(fx):
    legs = C.legs_2x3("port", "book_to_market", registry_path=fx["registry_path"])
    r = run(C.LongShortSpec("port", legs, start="2000-02", end="2000-03"), fx)
    assert [str(m) for m in r.series.index] == ["2000-02", "2000-03"]


def test_month_with_missing_leg_is_dropped_and_reported(fx):
    # custom spec that uses the missing cell (ME1 BM2 in 2000-02): 1.0 * ME1 BM2 - 1.0 * SMALL LoBM
    spec = C.LongShortSpec("port", (C.Leg("ME1 BM2", 1.0), C.Leg("SMALL LoBM", -1.0)))
    r = run(spec, fx)
    assert r.invalid_months == ["2000-02"]
    assert r.series.round(10).tolist() == [1.0, 0.1]  # 2-1, 0.2-0.1


# ---------- error cases ----------

def test_reference_dataset_cannot_be_an_input(fx):
    with pytest.raises(C.ReferenceAccessError):
        run(C.LongShortSpec("ref", (C.Leg("HML", 1.0), C.Leg("SMB", -1.0))), fx)


def test_unknown_column(fx):
    with pytest.raises(C.SpecError, match="not in port"):
        run(C.LongShortSpec("port", (C.Leg("SMALL HiBM", 1.0), C.Leg("NOPE", -1.0))), fx)


def test_weights_must_be_zero_cost(fx):
    with pytest.raises(C.SpecError, match="zero-cost"):
        run(C.LongShortSpec("port", (C.Leg("SMALL HiBM", 1.0), C.Leg("SMALL LoBM", -0.5))), fx)


def test_non_zero_cost_allowed_when_asked(fx):
    r = run(C.LongShortSpec("port", (C.Leg("SMALL HiBM", 1.0),), require_zero_cost=False), fx)
    assert r.series.tolist() == [3.0, 0.5, 0.3]


def test_duplicate_column_rejected(fx):
    with pytest.raises(C.SpecError, match="more than one leg"):
        run(C.LongShortSpec("port", (C.Leg("SMALL HiBM", 1.0), C.Leg("SMALL HiBM", -1.0))), fx)


def test_dates_outside_data_rejected(fx):
    legs = C.legs_2x3("port", "book_to_market", registry_path=fx["registry_path"])
    with pytest.raises(C.SpecError, match="covers"):
        run(C.LongShortSpec("port", legs, start="1999-12"), fx)
    with pytest.raises(C.SpecError, match="after end"):
        run(C.LongShortSpec("port", legs, start="2000-03", end="2000-01"), fx)
    with pytest.raises(C.SpecError, match="YYYY-MM"):
        run(C.LongShortSpec("port", legs, start="Jan 2000x"), fx)


def test_wrong_characteristic_rejected(fx):
    with pytest.raises(C.SpecError, match="not sorted on"):
        C.legs_2x3("port", "prior_return", registry_path=fx["registry_path"])


def test_unknown_preset():
    with pytest.raises(C.SpecError, match="unknown preset"):
        C.spec_from_preset("nope")


# ---------- real data (skipped until the active snapshot exists) ----------

def _real() -> bool:
    try:
        return all(loader.dataset_info(d).get("provenance") for d in loader.list_datasets())
    except Exception:
        return False


real = pytest.mark.skipif(not _real(), reason="active snapshot not built yet")
TOL_PCT = 0.02  # 2 basis points, in percent units


@real
@pytest.mark.parametrize("preset,ref_ds,ref_col", [
    ("hml_2x3", "ff3_factors_monthly", "HML"),
    ("mom_2x3", "ff_momentum_monthly", "Mom"),
])
def test_real_rebuild_matches_official_within_2bps(preset, ref_ds, ref_col):
    r = C.compute_long_short(C.spec_from_preset(preset))
    ref = loader.load_dataset(ref_ds)[ref_col]  # the TEST reads the reference; the engine never does
    both = pd.concat([r.series, ref], axis=1, join="inner").dropna()
    assert len(both) == r.n_months
    err = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
    assert err.max() <= TOL_PCT, f"{preset}: max error {err.max():.4f}%"


@real
def test_real_preset_columns_come_from_registry():
    legs = C.spec_from_preset("hml_2x3").legs
    assert {(l.column, l.weight) for l in legs} == {
        ("SMALL HiBM", 0.5), ("BIG HiBM", 0.5), ("SMALL LoBM", -0.5), ("BIG LoBM", -0.5)}
    legs = C.spec_from_preset("mom_2x3").legs
    assert {(l.column, l.weight) for l in legs} == {
        ("SMALL HiPRIOR", 0.5), ("BIG HiPRIOR", 0.5), ("SMALL LoPRIOR", -0.5), ("BIG LoPRIOR", -0.5)}


@real
def test_real_subperiod_and_result_dict():
    r = C.compute_long_short(C.spec_from_preset("hml_2x3", start="1963-07", end="1990-12"))
    assert (r.start, r.end, r.n_months) == ("1963-07", "1990-12", 330)
    d = r.to_dict()
    assert d["units"] == "percent per month" and len(d["series"]) == 330
    assert not math.isnan(sum(d["series"].values()))
