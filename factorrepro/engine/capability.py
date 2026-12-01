"""Owner: A. Describe a frozen portfolio dataset in C's terms (schemas.DataCapability).

C's matcher (factorrepro/compatibility.py) compares a paper's ResearchSpec against this, field by field.
Everything comes from registry/datasets.yaml (the `capability` block and columns) and the snapshot
manifest (URL, sha256, coverage), so C never has to know how the files were parsed.

    cap = data_capability("port6_size_bm_vw_monthly")
    cap = preset_capability("hml_2x3")   # the preset's dataset, plus its official reference if it has one
"""

from pathlib import Path

from factorrepro.engine import constructions, loader
from factorrepro.schemas import ColumnDef, DataCapability, Frequency, Grouping, ReferenceSeries, TableDef, Weighting


class CapabilityError(ValueError):
    """The dataset cannot be described for matching (not a portfolio dataset, or no capability block)."""


def _column_meaning(groups: dict, col: str) -> str:
    g = groups.get(col, {})
    return ", ".join(f"{k}={v}" for k, v in g.items()) or col


def data_capability(dataset_id: str, reference: tuple[str, str] | None = None,
                    registry_path: Path | None = None, snapshots_root: Path | None = None) -> DataCapability:
    info = loader.dataset_info(dataset_id, registry_path, snapshots_root)
    if info.get("role") != "portfolios":
        raise CapabilityError(f"{dataset_id} is a {info.get('role')} dataset; only portfolio datasets can be "
                              "matched against a paper's construction")
    cap = info.get("capability")
    if not cap:
        raise CapabilityError(f"{dataset_id} has no `capability` block in registry/datasets.yaml")
    prov = info.get("provenance") or {}
    groups = info.get("column_groups") or {}
    return DataCapability(
        dataset_id=dataset_id,
        source_url=prov.get("source_url", ""),
        downloaded_at=info["snapshot"],
        sha256=prov.get("zip_sha256", ""),
        coverage_start=prov.get("start", ""),
        coverage_end=prov.get("end", ""),
        frequency=Frequency(info.get("frequency", "monthly")),
        units=info.get("units", "percent"),
        weighting=Weighting(cap["weighting"]),
        grouping=Grouping(
            sort_variable=cap.get("sort_variable"), n_groups=cap.get("n_groups"),
            breakpoints=cap.get("breakpoints"), formation_window_months=cap.get("formation_window_months"),
            skip_months=cap.get("skip_months"), holding_months=cap.get("holding_months"),
            rebalance_frequency=cap.get("rebalance_frequency"),
        ),
        columns=[ColumnDef(name=c, meaning=_column_meaning(groups, c), role="sort_bucket") for c in info["columns"]],
        tables_in_file=[TableDef(name=prov.get("block_title", "monthly returns"), header_row=0)],
        reference_series=ReferenceSeries(dataset_id=f"{reference[0]}:{reference[1]}", definition_match=True)
        if reference else None,
    )


def preset_capability(preset_id: str, registry_path: Path | None = None,
                      snapshots_root: Path | None = None) -> DataCapability:
    """Capability of the dataset a preset runs on. reference_series is set only when the preset has an
    official series with the same definition (definition_match=True)."""
    presets = constructions.list_presets()
    if preset_id not in presets:
        raise CapabilityError(f"unknown preset {preset_id!r}")
    p = presets[preset_id]
    ref = p.get("reference")
    return data_capability(p["dataset"], (ref["dataset"], ref["column"]) if ref else None,
                           registry_path, snapshots_root)
