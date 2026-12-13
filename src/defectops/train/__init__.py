"""Training configuration, CU budget guards, smoke checks, and DINOv2 runner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from defectops.train.config import (
    COLAB_CU_PER_HOUR,
    BudgetExceededError,
    CUBudgetConfig,
    CUBudgetEstimate,
    HardwareTier,
    TrainConfig,
    estimate_cu_budget,
    estimate_from_smoke,
    seed_everything,
)

if TYPE_CHECKING:
    from defectops.train.runner import (
        DINOv2TrainConfig,
        TrainRunSummary,
        compute_anomaly_loss,
        run_training,
        synthesize_training_anomaly,
    )
    from defectops.train.smoke import (
        SmokeTrainResult,
        TinyDefectSmokeNet,
        resolve_device,
        run_smoke_train,
    )

__all__ = [
    "COLAB_CU_PER_HOUR",
    "BudgetExceededError",
    "CUBudgetConfig",
    "CUBudgetEstimate",
    "DINOv2TrainConfig",
    "HardwareTier",
    "SmokeTrainResult",
    "TinyDefectSmokeNet",
    "TrainConfig",
    "TrainRunSummary",
    "compute_anomaly_loss",
    "estimate_cu_budget",
    "estimate_from_smoke",
    "resolve_device",
    "run_smoke_train",
    "run_training",
    "seed_everything",
    "synthesize_training_anomaly",
]

_SMOKE_EXPORTS = frozenset(
    {
        "SmokeTrainResult",
        "TinyDefectSmokeNet",
        "resolve_device",
        "run_smoke_train",
    }
)
_RUNNER_EXPORTS = frozenset(
    {
        "DINOv2TrainConfig",
        "TrainRunSummary",
        "compute_anomaly_loss",
        "run_training",
        "synthesize_training_anomaly",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily load PyTorch-dependent training symbols so config imports stay torch-free."""
    if name in _SMOKE_EXPORTS:
        from defectops.train import smoke

        return getattr(smoke, name)
    if name in _RUNNER_EXPORTS:
        from defectops.train import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
