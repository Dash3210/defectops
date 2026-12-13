"""Framework-agnostic prediction contracts for DefectOps models.

This module intentionally avoids importing PyTorch so lightweight ONNX-only
serving containers can depend on it without pulling torch into memory.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class PredictionOutput:
    """Immutable prediction payload returned by all DefectPredictor implementations."""

    image_score: float
    anomaly_map: np.ndarray
    model_name: str
    variant: str
    latency_ms: float
    metadata: dict[str, float | int | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.image_score, bool) or not isinstance(self.image_score, int | float):
            raise ValueError(
                f"image_score must be a real number, got {type(self.image_score).__name__}"
            )
        score = float(self.image_score)
        if not math.isfinite(score) or score < 0.0:
            raise ValueError(f"image_score must be finite and non-negative, got {score!r}")
        object.__setattr__(self, "image_score", score)

        if not isinstance(self.anomaly_map, np.ndarray):
            raise ValueError(
                f"anomaly_map must be a numpy.ndarray, got {type(self.anomaly_map).__name__}"
            )
        if (
            self.anomaly_map.ndim != 2
            or self.anomaly_map.shape[0] <= 0
            or self.anomaly_map.shape[1] <= 0
        ):
            raise ValueError(
                f"anomaly_map must have shape (H, W) with H, W > 0, got {self.anomaly_map.shape}"
            )
        if self.anomaly_map.dtype != np.float32:
            raise ValueError(f"anomaly_map must have dtype float32, got {self.anomaly_map.dtype}")
        if not bool(np.all(np.isfinite(self.anomaly_map))):
            raise ValueError("anomaly_map must contain only finite values")
        if float(self.anomaly_map.min()) < 0.0:
            raise ValueError("anomaly_map values must be non-negative")

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(self.variant, str) or not self.variant.strip():
            raise ValueError("variant must be a non-empty string")

        if isinstance(self.latency_ms, bool) or not isinstance(self.latency_ms, int | float):
            raise ValueError(
                f"latency_ms must be a real number, got {type(self.latency_ms).__name__}"
            )
        latency = float(self.latency_ms)
        if not math.isfinite(latency) or latency < 0.0:
            raise ValueError(f"latency_ms must be finite and >= 0.0, got {latency!r}")
        object.__setattr__(self, "latency_ms", latency)


@runtime_checkable
class DefectPredictor(Protocol):
    """Protocol implemented by all anomaly detection predictors."""

    @property
    def model_name(self) -> str:
        """Canonical model family identifier."""
        ...

    @property
    def variant(self) -> str:
        """Runtime precision or backend variant (e.g. 'fp32', 'onnx_int8')."""
        ...

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        """Predict anomaly score and pixel heatmap for a single (H, W, 3) uint8 RGB image."""
        ...

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        """Predict anomaly scores and heatmaps for a sequence of RGB images."""
        ...
