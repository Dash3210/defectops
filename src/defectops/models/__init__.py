"""Model contracts and anomaly detection predictors for DefectOps.

Base prediction contracts are imported eagerly without pulling PyTorch into
memory; PyTorch-backed predictors are lazy-loaded via ``__getattr__``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from defectops.models.base import DefectPredictor, PredictionOutput

if TYPE_CHECKING:
    from defectops.models.baseline import PatchCoreConfig, ResNet18PatchCore

__all__ = [
    "DefectPredictor",
    "PredictionOutput",
    "PatchCoreConfig",
    "ResNet18PatchCore",
]


def __getattr__(name: str) -> Any:
    if name in ("PatchCoreConfig", "ResNet18PatchCore"):
        from defectops.models import baseline

        return getattr(baseline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
