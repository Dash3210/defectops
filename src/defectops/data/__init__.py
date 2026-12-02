"""Synthetic fixture generation and manifest verification for defectops."""

from defectops.data.fixtures import (
    CATEGORIES,
    SPLITS,
    FixtureManifest,
    FixtureSample,
    array_sha256,
    generate_fixtures,
    generate_sample_arrays,
    verify_fixture_manifest,
)

__all__ = [
    "CATEGORIES",
    "SPLITS",
    "FixtureManifest",
    "FixtureSample",
    "array_sha256",
    "generate_fixtures",
    "generate_sample_arrays",
    "verify_fixture_manifest",
]
