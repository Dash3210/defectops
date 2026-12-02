"""Training configuration, reproducibility seeding, and Colab CU budget guards.

This module intentionally avoids top-level PyTorch imports so lightweight serving
and ONNX environments can import configuration and budget primitives without torch.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

HardwareTier = Literal["local_cpu", "local_rtx3080", "colab_t4", "colab_l4", "colab_a100"]

COLAB_CU_PER_HOUR: Mapping[HardwareTier, float] = MappingProxyType(
    {
        "local_cpu": 0.0,
        "local_rtx3080": 0.0,
        "colab_t4": 1.96,
        "colab_l4": 4.82,
        "colab_a100": 11.77,
    }
)


def _reject_bool_input(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for numeric fields")
    return value


class BudgetExceededError(ValueError):
    """Raised when projected Colab Compute Unit usage exceeds an active cap."""


class CUBudgetConfig(BaseModel):
    """Hard Compute Unit budget caps across training and export phases."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_cap_cu: float = Field(default=350.0, gt=0.0, le=350.0, allow_inf_nan=False)
    p3_cap_cu: float = Field(default=250.0, ge=0.0, le=250.0, allow_inf_nan=False)
    p4_cap_cu: float = Field(default=100.0, ge=0.0, le=100.0, allow_inf_nan=False)
    spent_cu: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @field_validator("total_cap_cu", "p3_cap_cu", "p4_cap_cu", "spent_cu", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @model_validator(mode="after")
    def _validate_caps(self) -> CUBudgetConfig:
        if self.p3_cap_cu + self.p4_cap_cu > self.total_cap_cu:
            raise ValueError(
                f"p3_cap_cu ({self.p3_cap_cu}) + p4_cap_cu ({self.p4_cap_cu}) "
                f"exceeds total_cap_cu ({self.total_cap_cu})"
            )
        if self.spent_cu > self.total_cap_cu:
            raise ValueError(
                f"spent_cu ({self.spent_cu}) exceeds total_cap_cu ({self.total_cap_cu})"
            )
        return self


class CUBudgetEstimate(BaseModel):
    """Projected Compute Unit estimate and budget compliance summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hardware: HardwareTier
    estimated_hours: float
    cu_per_hour: float
    estimated_cu: float
    projected_total_cu: float
    remaining_cu: float
    within_budget: bool


class TrainConfig(BaseModel):
    """Immutable configuration for training and smoke verification runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_name: str = Field(default="smoke", min_length=1)
    seed: int = Field(default=42, ge=0)
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=4, ge=1)
    image_size: int = Field(default=128, ge=32)
    learning_rate: float = Field(default=1e-3, gt=0.0, allow_inf_nan=False)
    hardware: HardwareTier = "local_rtx3080"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    budget: CUBudgetConfig = Field(default_factory=CUBudgetConfig)

    @field_validator("seed", "epochs", "batch_size", "image_size", "learning_rate", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("run_name")
    @classmethod
    def _validate_run_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("run_name must not be empty or whitespace")
        return value

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError(f"image_size ({value}) must be divisible by 8")
        return value


def _validate_non_negative_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _validate_int_ge(value: int, minimum: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def estimate_cu_budget(
    hardware: HardwareTier,
    estimated_hours: float,
    budget: CUBudgetConfig | None = None,
    phase_cap_cu: float | None = None,
    enforce: bool = True,
) -> CUBudgetEstimate:
    """Estimate Colab CU consumption and optionally enforce budget caps."""
    if hardware not in COLAB_CU_PER_HOUR:
        raise ValueError(f"Unsupported hardware tier: {hardware!r}")
    _validate_non_negative_finite(estimated_hours, "estimated_hours")
    if phase_cap_cu is not None:
        _validate_non_negative_finite(phase_cap_cu, "phase_cap_cu")

    active_budget = budget if budget is not None else CUBudgetConfig()
    cu_per_hour = COLAB_CU_PER_HOUR[hardware]
    raw_estimated_cu = estimated_hours * cu_per_hour
    raw_projected_total_cu = active_budget.spent_cu + raw_estimated_cu
    within_budget = raw_projected_total_cu <= active_budget.total_cap_cu and (
        phase_cap_cu is None or raw_estimated_cu <= phase_cap_cu
    )

    estimated_cu = round(raw_estimated_cu, 4)
    projected_total_cu = round(raw_projected_total_cu, 4)
    remaining_cu = round(active_budget.total_cap_cu - raw_projected_total_cu, 4)

    if enforce and not within_budget:
        raise BudgetExceededError(
            f"Projected CU {raw_projected_total_cu:.6f} (run={raw_estimated_cu:.6f}, "
            f"spent={active_budget.spent_cu}) exceeds cap "
            f"(total={active_budget.total_cap_cu}, phase={phase_cap_cu}) "
            f"on {hardware}"
        )

    return CUBudgetEstimate(
        hardware=hardware,
        estimated_hours=estimated_hours,
        cu_per_hour=cu_per_hour,
        estimated_cu=estimated_cu,
        projected_total_cu=projected_total_cu,
        remaining_cu=remaining_cu,
        within_budget=within_budget,
    )


def estimate_from_smoke(
    step_time_sec: float,
    steps_per_epoch: int,
    epochs: int,
    hardware: HardwareTier,
    budget: CUBudgetConfig | None = None,
    phase_cap_cu: float | None = None,
    enforce: bool = True,
) -> CUBudgetEstimate:
    """Project CU budget from a measured per-step smoke runtime."""
    _validate_non_negative_finite(step_time_sec, "step_time_sec")
    _validate_int_ge(steps_per_epoch, 1, "steps_per_epoch")
    _validate_int_ge(epochs, 1, "epochs")

    estimated_hours = (step_time_sec * steps_per_epoch * epochs) / 3600.0
    return estimate_cu_budget(
        hardware=hardware,
        estimated_hours=estimated_hours,
        budget=budget,
        phase_cap_cu=phase_cap_cu,
        enforce=enforce,
    )


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and lazily PyTorch RNGs for reproducible runs."""
    _validate_int_ge(seed, 0, "seed")

    random.seed(seed)
    np.random.seed(seed % (2**32))

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
