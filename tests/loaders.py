"""Shared helpers for loading fixtures and rules in tests."""

from __future__ import annotations

from pathlib import Path

import yaml

from factorrepro.schemas import ComputationOutcome, DataCapability, ResearchSpec

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "evals" / "fixtures"


def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_spec(fixture: str) -> ResearchSpec:
    return ResearchSpec(**load_yaml(FIXTURES / fixture / "research_spec.yaml"))


def load_cap(fixture: str) -> DataCapability:
    return DataCapability(**load_yaml(FIXTURES / fixture / "data_capability.yaml"))


def load_outcome(fixture: str, filename: str = "computation_outcome.yaml") -> ComputationOutcome:
    return ComputationOutcome(**load_yaml(FIXTURES / fixture / filename))


def load_rules() -> dict:
    from factorrepro.compatibility import load_rules as _load_rules

    return _load_rules()
