"""Owner: A. Load frozen snapshot tables by dataset ID (runtime; filesystem only, never the network).

    from factorrepro.engine.loader import load_dataset, dataset_info
    df = load_dataset("port6_size_bm_vw_monthly")   # PeriodIndex "month", values in percent

registry/datasets.yaml says which snapshot is active and what each dataset contains;
data/snapshots/<active_snapshot>/manifest.json records where each file came from.
"""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = REPO / "registry" / "datasets.yaml"
DEFAULT_SNAPSHOTS = REPO / "data" / "snapshots"


class UnknownDatasetError(KeyError):
    """The dataset ID is not in registry/datasets.yaml."""


class SnapshotFileMissingError(FileNotFoundError):
    """The registry names a file that is not in the active snapshot folder."""


class ColumnMismatchError(ValueError):
    """The snapshot file's columns differ from what the registry promises."""


@lru_cache(maxsize=4)
def _registry(path: str) -> dict:
    with open(path) as f:
        reg = yaml.safe_load(f) or {}
    if "active_snapshot" not in reg or "datasets" not in reg:
        raise ValueError(f"{path}: needs 'active_snapshot' and 'datasets'")
    return reg


def _paths(registry_path: Path | None, snapshots_root: Path | None) -> tuple[dict, Path]:
    reg = _registry(str(registry_path or DEFAULT_REGISTRY))
    return reg, Path(snapshots_root or DEFAULT_SNAPSHOTS) / str(reg["active_snapshot"])


def list_datasets(registry_path: Path | None = None) -> list[str]:
    reg, _ = _paths(registry_path, None)
    return sorted(reg["datasets"])


def dataset_info(dataset_id: str, registry_path: Path | None = None,
                 snapshots_root: Path | None = None) -> dict:
    """Registry entry plus provenance from the manifest (source URL, sha256, CRSP vintage, date range).
    This is A's "data capability" description that C compares paper requirements against."""
    reg, snap_dir = _paths(registry_path, snapshots_root)
    if dataset_id not in reg["datasets"]:
        raise UnknownDatasetError(f"unknown dataset {dataset_id!r}; known: {sorted(reg['datasets'])}")
    info = dict(reg["datasets"][dataset_id])
    info["dataset_id"] = dataset_id
    info["snapshot"] = str(reg["active_snapshot"])
    manifest = snap_dir / "manifest.json"
    if manifest.exists():
        info["provenance"] = json.loads(manifest.read_text())["datasets"].get(dataset_id)
    return info


def load_dataset(dataset_id: str, registry_path: Path | None = None,
                 snapshots_root: Path | None = None) -> pd.DataFrame:
    info = dataset_info(dataset_id, registry_path, snapshots_root)
    _, snap_dir = _paths(registry_path, snapshots_root)
    path = snap_dir / info["file"]
    if not path.exists():
        raise SnapshotFileMissingError(f"{dataset_id}: {path} not found (active snapshot {info['snapshot']})")
    df = pd.read_csv(path, dtype={"month": str})
    if "month" not in df.columns:
        raise ColumnMismatchError(f"{path}: no 'month' column")
    df.index = pd.PeriodIndex(df.pop("month"), freq="M", name="month")
    expected = list(info["columns"])
    if list(df.columns) != expected:
        raise ColumnMismatchError(f"{dataset_id}: file columns {list(df.columns)} != registry {expected}")
    if df.index.has_duplicates:
        raise ColumnMismatchError(f"{dataset_id}: duplicate months in {path}")
    return df.astype(float)
