"""Shared pytest fixtures for the DefectOps test suite."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the absolute path to the repository root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def fixture_manifest_path(repo_root: Path) -> Path:
    """Return the path to the tracked procedural fixture manifest."""
    return repo_root / "tests" / "fixtures" / "manifest.json"
