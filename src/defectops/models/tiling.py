"""SAHI-style overlapping sliding-window tiling and feather stitching for DefectOps.

This module uses pure NumPy, Pydantic, and the Python standard library so
lightweight ONNX and CPU serving environments never import PyTorch.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from defectops.models.base import DefectPredictor, PredictionOutput

_MIN_TILE_SIZE = 16
_MAX_OVERLAP_RATIO = 0.75
_MIN_FEATHER_WEIGHT = 1e-3


def _reject_bool_input(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean values are not allowed for numeric fields")
    return value


def _validate_positive_int(value: int, name: str) -> int:
    _reject_bool_input(value)
    if not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_non_negative_int(value: int, name: str) -> int:
    _reject_bool_input(value)
    if not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _validate_tiling_params(tile_size: int, overlap_ratio: float) -> tuple[int, float]:
    _reject_bool_input(tile_size)
    if not isinstance(tile_size, (int, np.integer)) or int(tile_size) < _MIN_TILE_SIZE:
        raise ValueError(f"tile_size must be an integer >= {_MIN_TILE_SIZE}, got {tile_size!r}")

    _reject_bool_input(overlap_ratio)
    if not isinstance(overlap_ratio, (int, float, np.integer, np.floating)):
        raise ValueError(f"overlap_ratio must be a real number, got {type(overlap_ratio).__name__}")
    overlap = float(overlap_ratio)
    if not math.isfinite(overlap) or overlap < 0.0 or overlap >= _MAX_OVERLAP_RATIO:
        raise ValueError(
            f"overlap_ratio must be finite and in [0.0, {_MAX_OVERLAP_RATIO}), got {overlap!r}"
        )
    return int(tile_size), overlap


def _validate_rgb_image(rgb: np.ndarray) -> tuple[int, int]:
    if not isinstance(rgb, np.ndarray):
        raise ValueError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"rgb must have shape (H, W, 3) with H, W > 0, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")
    return int(rgb.shape[0]), int(rgb.shape[1])


class TileBox(BaseModel):
    """Immutable pixel-space bounding box ``[y0, y1) x [x0, x1)`` for a single tile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    y0: int = Field(ge=0)
    x0: int = Field(ge=0)
    y1: int = Field(gt=0)
    x1: int = Field(gt=0)

    @field_validator("y0", "x0", "y1", "x1", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @model_validator(mode="after")
    def _validate_non_empty_span(self) -> TileBox:
        if self.y0 >= self.y1:
            raise ValueError(f"Expected 0 <= y0 < y1, got y0={self.y0}, y1={self.y1}")
        if self.x0 >= self.x1:
            raise ValueError(f"Expected 0 <= x0 < x1, got x0={self.x0}, x1={self.x1}")
        return self


class TilingConfig(BaseModel):
    """Immutable configuration for SAHI-style tiled inference and fusion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tile_size: int = Field(default=224, ge=_MIN_TILE_SIZE)
    overlap_ratio: float = Field(default=0.25, ge=0.0, lt=_MAX_OVERLAP_RATIO, allow_inf_nan=False)
    include_global: bool = True
    fusion_mode: Literal["max", "weighted"] = "max"
    global_weight: float = Field(default=0.35, ge=0.0, le=1.0, allow_inf_nan=False)
    model_name: str = "dinov2_tiled_sahi"

    @field_validator("tile_size", "overlap_ratio", "global_weight", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model_name must be a non-empty string")
        return value


def _compute_axis_spans(
    length: int, tile_size: int, overlap_ratio: float
) -> tuple[tuple[int, int], ...]:
    if length <= tile_size:
        return ((0, length),)

    stride = max(1, int(round(tile_size * (1.0 - overlap_ratio))))
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        if start + tile_size >= length:
            clamped = (length - tile_size, length)
            if not spans or spans[-1] != clamped:
                spans.append(clamped)
            break
        spans.append((start, start + tile_size))
        start += stride
    return tuple(spans)


def compute_tile_grid(
    height: int,
    width: int,
    *,
    tile_size: int = 224,
    overlap_ratio: float = 0.25,
) -> tuple[TileBox, ...]:
    """Compute deterministic row-major tile boxes covering ``[0, height) x [0, width)``."""
    h = _validate_positive_int(height, "height")
    w = _validate_positive_int(width, "width")
    t_size, overlap = _validate_tiling_params(tile_size, overlap_ratio)

    y_spans = _compute_axis_spans(h, t_size, overlap)
    x_spans = _compute_axis_spans(w, t_size, overlap)

    return tuple(
        TileBox(y0=y0, x0=x0, y1=y1, x1=x1)
        for y0, y1 in y_spans
        for x0, x1 in x_spans
    )


def slice_image_tiles(
    rgb: np.ndarray,
    *,
    tile_size: int = 224,
    overlap_ratio: float = 0.25,
) -> list[tuple[TileBox, np.ndarray]]:
    """Slice an ``(H, W, 3)`` uint8 RGB image into independent contiguous tile copies."""
    height, width = _validate_rgb_image(rgb)
    boxes = compute_tile_grid(height, width, tile_size=tile_size, overlap_ratio=overlap_ratio)
    return [
        (box, np.ascontiguousarray(rgb[box.y0 : box.y1, box.x0 : box.x1, :].copy()))
        for box in boxes
    ]


def _build_1d_feather(
    length: int,
    *,
    touch_start: bool,
    touch_end: bool,
    margin: int,
) -> np.ndarray:
    weights = np.ones(length, dtype=np.float64)
    if margin <= 0:
        return weights

    span = min(margin, length)
    t = (np.arange(span, dtype=np.float64) + 0.5) / float(span)
    ramp = 0.5 * (1.0 - np.cos(math.pi * t))

    if not touch_start:
        weights[:span] *= ramp
    if not touch_end:
        weights[length - span :] *= ramp[::-1]
    return weights


def make_feather_weight(
    tile_h: int,
    tile_w: int,
    *,
    touch_top: bool,
    touch_bottom: bool,
    touch_left: bool,
    touch_right: bool,
    margin_y: int,
    margin_x: int,
) -> np.ndarray:
    """Create a ``(tile_h, tile_w)`` float32 raised-cosine feather mask in ``[1e-3, 1.0]``.

    Outer image borders (``touch_* == True``) retain weight ``1.0`` so border defects are
    never attenuated, while interior overlap edges taper smoothly with ``0.5 * (1 - cos(pi * t))``.
    """
    h = _validate_positive_int(tile_h, "tile_h")
    w = _validate_positive_int(tile_w, "tile_w")
    my = _validate_non_negative_int(margin_y, "margin_y")
    mx = _validate_non_negative_int(margin_x, "margin_x")

    wy = _build_1d_feather(h, touch_start=touch_top, touch_end=touch_bottom, margin=my)
    wx = _build_1d_feather(w, touch_start=touch_left, touch_end=touch_right, margin=mx)
    weight_2d = np.outer(wy, wx)
    return np.ascontiguousarray(
        np.clip(weight_2d, _MIN_FEATHER_WEIGHT, 1.0).astype(np.float32)
    )


def stitch_tile_maps(
    tile_maps: Sequence[tuple[TileBox, np.ndarray]],
    height: int,
    width: int,
    *,
    overlap_ratio: float = 0.25,
) -> np.ndarray:
    """Blend per-tile anomaly maps into a full ``(height, width)`` float32 heatmap."""
    h = _validate_positive_int(height, "height")
    w = _validate_positive_int(width, "width")
    _, overlap = _validate_tiling_params(_MIN_TILE_SIZE, overlap_ratio)

    if not tile_maps:
        raise ValueError("tile_maps must not be empty")

    weighted_sum = np.zeros((h, w), dtype=np.float64)
    weight_sum = np.zeros((h, w), dtype=np.float64)

    for box, tile_map in tile_maps:
        if not isinstance(box, TileBox):
            raise ValueError(f"Expected TileBox key, got {type(box).__name__}")
        if box.y1 > h or box.x1 > w:
            raise ValueError(
                f"TileBox {box} exceeds target canvas dimensions ({h}, {w})"
            )
        if not isinstance(tile_map, np.ndarray) or tile_map.ndim != 2:
            raise ValueError("Each tile_map must be a 2D numpy.ndarray")

        tile_h = box.y1 - box.y0
        tile_w = box.x1 - box.x0
        if tile_map.shape != (tile_h, tile_w):
            raise ValueError(
                f"tile_map shape {tile_map.shape} does not match TileBox size {(tile_h, tile_w)}"
            )
        if not bool(np.all(np.isfinite(tile_map))):
            raise ValueError("tile_map must contain only finite values")

        margin_y = int(round(tile_h * overlap))
        margin_x = int(round(tile_w * overlap))
        feather = make_feather_weight(
            tile_h,
            tile_w,
            touch_top=(box.y0 == 0),
            touch_bottom=(box.y1 == h),
            touch_left=(box.x0 == 0),
            touch_right=(box.x1 == w),
            margin_y=margin_y,
            margin_x=margin_x,
        ).astype(np.float64)

        weighted_sum[box.y0 : box.y1, box.x0 : box.x1] += (
            tile_map.astype(np.float64, copy=False) * feather
        )
        weight_sum[box.y0 : box.y1, box.x0 : box.x1] += feather

    if not bool(np.all(weight_sum > 0.0)):
        raise ValueError(
            "Every pixel in (height, width) must be covered by at least one tile (weight_sum > 0)"
        )

    stitched = (weighted_sum / weight_sum).astype(np.float32)
    return np.ascontiguousarray(stitched, dtype=np.float32)


class TiledDefectPredictor:
    """SAHI-style tiled predictor wrapper implementing the ``DefectPredictor`` protocol."""

    def __init__(
        self,
        base_predictor: DefectPredictor,
        config: TilingConfig | None = None,
    ) -> None:
        if not isinstance(base_predictor, DefectPredictor):
            raise ValueError("base_predictor must implement the DefectPredictor protocol")
        self.base_predictor = base_predictor
        self.config = config if config is not None else TilingConfig()
        if not isinstance(self.config, TilingConfig):
            raise ValueError(f"config must be a TilingConfig, got {type(self.config).__name__}")

    @property
    def model_name(self) -> str:
        """Canonical tiled model identifier."""
        return self.config.model_name

    @property
    def variant(self) -> str:
        """Runtime precision or backend variant delegated from the wrapped predictor."""
        return self.base_predictor.variant

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        """Run overlapping tiled inference (plus optional global fusion) on one RGB image."""
        height, width = _validate_rgb_image(rgb)
        start = time.perf_counter()

        tiles = slice_image_tiles(
            rgb,
            tile_size=self.config.tile_size,
            overlap_ratio=self.config.overlap_ratio,
        )
        tile_preds = self.base_predictor.predict_batch([tile for _, tile in tiles])
        if len(tile_preds) != len(tiles):
            raise RuntimeError(
                f"base_predictor.predict_batch returned {len(tile_preds)} results "
                f"for {len(tiles)} tiles"
            )

        tiled_map = stitch_tile_maps(
            [(box, pred.anomaly_map) for (box, _), pred in zip(tiles, tile_preds, strict=True)],
            height,
            width,
            overlap_ratio=self.config.overlap_ratio,
        )
        tile_scores = [float(pred.image_score) for pred in tile_preds]
        max_tile_score = max(tile_scores)

        if self.config.include_global:
            global_pred = self.base_predictor.predict(rgb)
            global_map = np.asarray(global_pred.anomaly_map, dtype=np.float32)
            if global_map.shape != (height, width):
                raise ValueError(
                    f"Global anomaly_map shape {global_map.shape} does not match {(height, width)}"
                )
            global_score = float(global_pred.image_score)
            if self.config.fusion_mode == "max":
                fused_map = np.maximum(tiled_map, global_map)
                image_score = max(max_tile_score, global_score)
            else:
                w = float(self.config.global_weight)
                fused_map = ((1.0 - w) * tiled_map + w * global_map).astype(np.float32)
                image_score = (1.0 - w) * max_tile_score + w * global_score
        else:
            fused_map = tiled_map
            image_score = max_tile_score

        fused_map = np.ascontiguousarray(np.maximum(fused_map, 0.0), dtype=np.float32)
        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)

        return PredictionOutput(
            image_score=image_score,
            anomaly_map=fused_map,
            model_name=self.model_name,
            variant=self.variant,
            latency_ms=latency_ms,
            metadata={
                "num_tiles": len(tiles),
                "tile_size": self.config.tile_size,
                "overlap_ratio": self.config.overlap_ratio,
                "include_global": int(self.config.include_global),
            },
        )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        """Run tiled inference over a sequence of ``(H, W, 3)`` uint8 RGB images."""
        return [self.predict(img) for img in images]
