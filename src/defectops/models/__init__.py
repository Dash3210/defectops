"""Model contracts, pure-NumPy tiling, and anomaly detection predictors for DefectOps.

Base prediction contracts and SAHI tiling utilities are imported eagerly without
pulling PyTorch into memory; PyTorch-backed predictors are lazy-loaded via
``__getattr__``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from defectops.models.base import DefectPredictor, PredictionOutput
from defectops.models.tiling import (
    TileBox,
    TiledDefectPredictor,
    TilingConfig,
    compute_tile_grid,
    make_feather_weight,
    slice_image_tiles,
    stitch_tile_maps,
)

if TYPE_CHECKING:
    from defectops.models.baseline import PatchCoreConfig, ResNet18PatchCore
    from defectops.models.dinov2_head import (
        BackboneMode,
        DINOv2AnomalyNet,
        DINOv2Config,
        DINOv2DefectPredictor,
        MultiScaleAnomalyAdapter,
        OfflineTinyViTBackbone,
    )
    from defectops.models.dinov2_patchcore import (
        DINOv2PatchCore,
        DINOv2PatchCoreConfig,
    )
    from defectops.models.distill import (
        DistillConfig,
        DistillRunSummary,
        InvertedBottleneckBlock,
        StudentConfig,
        StudentDefectNet,
        StudentDefectPredictor,
        compute_distillation_loss,
        run_distillation,
    )

__all__ = [
    "BackboneMode",
    "DINOv2AnomalyNet",
    "DINOv2Config",
    "DINOv2DefectPredictor",
    "DINOv2PatchCore",
    "DINOv2PatchCoreConfig",
    "DefectPredictor",
    "DistillConfig",
    "DistillRunSummary",
    "InvertedBottleneckBlock",
    "MultiScaleAnomalyAdapter",
    "OfflineTinyViTBackbone",
    "PatchCoreConfig",
    "PredictionOutput",
    "ResNet18PatchCore",
    "StudentConfig",
    "StudentDefectNet",
    "StudentDefectPredictor",
    "TileBox",
    "TiledDefectPredictor",
    "TilingConfig",
    "compute_distillation_loss",
    "compute_tile_grid",
    "make_feather_weight",
    "run_distillation",
    "slice_image_tiles",
    "stitch_tile_maps",
]

_BASELINE_EXPORTS = frozenset({"PatchCoreConfig", "ResNet18PatchCore"})
_DINOV2_EXPORTS = frozenset(
    {
        "BackboneMode",
        "DINOv2AnomalyNet",
        "DINOv2Config",
        "DINOv2DefectPredictor",
        "MultiScaleAnomalyAdapter",
        "OfflineTinyViTBackbone",
    }
)
_DINOV2_PATCHCORE_EXPORTS = frozenset({"DINOv2PatchCore", "DINOv2PatchCoreConfig"})
_DISTILL_EXPORTS = frozenset(
    {
        "DistillConfig",
        "DistillRunSummary",
        "InvertedBottleneckBlock",
        "StudentConfig",
        "StudentDefectNet",
        "StudentDefectPredictor",
        "compute_distillation_loss",
        "run_distillation",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily load PyTorch-dependent predictors so core model imports stay torch-free."""
    if name in _BASELINE_EXPORTS:
        from defectops.models import baseline

        return getattr(baseline, name)
    if name in _DINOV2_EXPORTS:
        from defectops.models import dinov2_head

        return getattr(dinov2_head, name)
    if name in _DINOV2_PATCHCORE_EXPORTS:
        from defectops.models import dinov2_patchcore

        return getattr(dinov2_patchcore, name)
    if name in _DISTILL_EXPORTS:
        from defectops.models import distill

        return getattr(distill, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
