"""Shared fixtures. Paper text is cached under a per-test temp folder, never the real WORKDIR."""

from pathlib import Path

import pytest

from factorrepro import retrieval

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "WORKDIR", tmp_path)
    return tmp_path


@pytest.fixture
def paper(workdir):
    return retrieval.ingest_pdf(FIX / "synthetic_paper.pdf")


# Make the project root importable (schemas, compatibility, ...) from C tests.
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
