"""Training configuration, CU budget guards, and smoke verification."""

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
    "HardwareTier",
    "SmokeTrainResult",
    "TinyDefectSmokeNet",
    "TrainConfig",
    "estimate_cu_budget",
    "estimate_from_smoke",
    "resolve_device",
    "run_smoke_train",
    "seed_everything",
]

_SMOKE_EXPORTS = frozenset(
    {
        "SmokeTrainResult",
        "TinyDefectSmokeNet",
        "resolve_device",
        "run_smoke_train",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily load PyTorch-dependent smoke symbols so config imports stay torch-free."""
    if name in _SMOKE_EXPORTS:
        from defectops.train import smoke

        return getattr(smoke, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
