"""Owner: A. Parser, snapshot and loader tests.

Fixture tests use small hand-written files in tests/fixtures/ (fake numbers, structure copied from real
Ken French files). Real-data tests run only when the active snapshot exists.
"""

import json
import math
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

from factorrepro.data_pipeline.parse_french import FrenchParseError, parse_french_csv
from factorrepro.data_pipeline.snapshot import build_snapshot
from factorrepro.data_pipeline.sources import Source
from factorrepro.engine import loader

FIX = Path(__file__).parent / "fixtures"
PORTFOLIOS = (FIX / "french_sample_portfolios.csv").read_text()
FACTORS = (FIX / "french_sample_factors.csv").read_text()


# ---------- parser ----------

def test_portfolio_file_keeps_only_value_weighted_monthly():
    p = parse_french_csv(PORTFOLIOS, "value_weighted_monthly")
    t = p.table
    assert list(t.columns) == ["SMALL LoBM", "ME1 BM2", "SMALL HiBM", "BIG LoBM", "ME2 BM2", "BIG HiBM"]
    assert [str(m) for m in t.index] == ["2000-01", "2000-02", "2000-03"]
    assert t.loc[pd.Period("2000-01", "M"), "BIG HiBM"] == 6.0  # VW block, not EW (60.0)
    assert p.block_title == "Average Value Weighted Returns -- Monthly"
    assert p.crsp_vintage == "202609"


def test_missing_marker_becomes_nan_and_units_stay_percent():
    t = parse_french_csv(PORTFOLIOS, "value_weighted_monthly").table
    assert math.isnan(t.loc[pd.Period("2000-02", "M"), "ME1 BM2"])
    assert t.loc[pd.Period("2000-02", "M"), "SMALL LoBM"] == -1.5  # percent, not -0.015


def test_factor_file_keeps_monthly_block_not_annual():
    t = parse_french_csv(FACTORS, "monthly_factors").table
    assert list(t.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(t) == 2
    assert t.loc[pd.Period("2000-02", "M"), "HML"] == -9.72


def test_missing_value_weighted_section_raises():
    no_vw = PORTFOLIOS.replace("Average Value Weighted Returns -- Monthly", "Average Something Else")
    with pytest.raises(FrenchParseError, match="Value Weighted"):
        parse_french_csv(no_vw, "value_weighted_monthly")


def test_bad_date_raises_instead_of_truncating():
    bad = PORTFOLIOS.replace("200002,", "2000-2,", 1)
    with pytest.raises(FrenchParseError, match="bad date"):
        parse_french_csv(bad, "value_weighted_monthly")


def test_impossible_month_raises():
    bad = FACTORS.replace("200002,", "200013,", 1)
    with pytest.raises(FrenchParseError):
        parse_french_csv(bad, "monthly_factors")


def test_ragged_row_raises():
    bad = FACTORS.replace("200002,   2.45,", "200002,", 1)
    with pytest.raises(FrenchParseError):
        parse_french_csv(bad, "monthly_factors")


def test_duplicate_month_raises():
    bad = FACTORS.replace("200002,", "200001,", 1)
    with pytest.raises(FrenchParseError, match="duplicate"):
        parse_french_csv(bad, "monthly_factors")


# ---------- snapshot + loader on fixtures ----------

def _fixture_snapshot(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, src in [("p.zip", "french_sample_portfolios.csv"), ("f.zip", "french_sample_factors.csv")]:
        with zipfile.ZipFile(raw / name, "w") as zf:
            zf.write(FIX / src, arcname=src.upper())
    sources = {
        "port_fixture": Source("port_fixture", "p.zip", "value_weighted_monthly"),
        "fac_fixture": Source("fac_fixture", "f.zip", "monthly_factors"),
    }
    snaps = tmp_path / "snapshots"
    build_snapshot(raw, snaps, "2000-12-31", sources)
    reg = {
        "active_snapshot": "2000-12-31",
        "datasets": {
            "port_fixture": {"file": "port_fixture.csv",
                             "columns": ["SMALL LoBM", "ME1 BM2", "SMALL HiBM", "BIG LoBM", "ME2 BM2", "BIG HiBM"]},
            "fac_fixture": {"file": "fac_fixture.csv", "columns": ["Mkt-RF", "SMB", "HML", "RF"]},
        },
    }
    reg_path = tmp_path / "datasets.yaml"
    reg_path.write_text(yaml.safe_dump(reg))
    return reg_path, snaps


def test_snapshot_manifest_records_provenance(tmp_path):
    _, snaps = _fixture_snapshot(tmp_path)
    m = json.loads((snaps / "2000-12-31" / "manifest.json").read_text())
    d = m["datasets"]["port_fixture"]
    assert d["rows"] == 3 and d["start"] == "2000-01" and d["end"] == "2000-03"
    assert len(d["zip_sha256"]) == 64
    assert d["crsp_vintage"] == "202609" and d["missing_values"] == 1
    assert m["crsp_vintages"] == ["202609"] and "warning" not in m


def test_loader_round_trip(tmp_path):
    reg, snaps = _fixture_snapshot(tmp_path)
    df = loader.load_dataset("port_fixture", reg, snaps)
    assert isinstance(df.index, pd.PeriodIndex) and df.index.name == "month"
    assert df.loc[pd.Period("2000-03", "M"), "BIG HiBM"] == 0.6
    assert math.isnan(df.loc[pd.Period("2000-02", "M"), "ME1 BM2"])
    info = loader.dataset_info("port_fixture", reg, snaps)
    assert info["provenance"]["rows"] == 3


def test_loader_unknown_id(tmp_path):
    reg, snaps = _fixture_snapshot(tmp_path)
    with pytest.raises(loader.UnknownDatasetError):
        loader.load_dataset("nope", reg, snaps)


def test_loader_missing_file(tmp_path):
    reg, snaps = _fixture_snapshot(tmp_path)
    (snaps / "2000-12-31" / "fac_fixture.csv").unlink()
    with pytest.raises(loader.SnapshotFileMissingError):
        loader.load_dataset("fac_fixture", reg, snaps)


def test_loader_column_mismatch(tmp_path):
    reg, snaps = _fixture_snapshot(tmp_path)
    data = yaml.safe_load(reg.read_text())
    data["datasets"]["fac_fixture"]["columns"] = ["Mkt-RF", "SMB", "HML"]
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(data))
    with pytest.raises(loader.ColumnMismatchError):
        loader.load_dataset("fac_fixture", other, snaps)


# ---------- real snapshot (skipped until data/snapshots/<active> exists) ----------

def _real_available() -> bool:
    try:
        return all(loader.dataset_info(d).get("provenance") for d in loader.list_datasets())
    except Exception:
        return False


real = pytest.mark.skipif(not _real_available(), reason="active snapshot not built yet")


@real
def test_real_datasets_load_with_registry_columns():
    for ds in loader.list_datasets():
        df = loader.load_dataset(ds)
        assert len(df) >= 759, ds  # 1963-07 onward at least (OP/INV data start then); most go back to 1926
        assert df.index.is_monotonic_increasing and str(df.index[-1]) == "2026-09", ds
        assert not df.isna().any().any(), ds
        assert (df.index[1:] - df.index[:-1]).map(lambda d: d.n).unique().tolist() == [1], ds  # no gaps


@real
def test_real_snapshot_single_crsp_vintage():
    vintages = {loader.dataset_info(d)["provenance"]["crsp_vintage"] for d in loader.list_datasets()}
    assert len(vintages) == 1, vintages


@real
def test_real_values_look_like_percent_not_decimals():
    hml = loader.load_dataset("ff3_factors_monthly")["HML"]
    assert 1.0 < hml.abs().mean() < 10.0  # monthly HML in percent averages ~2-3 in absolute value
