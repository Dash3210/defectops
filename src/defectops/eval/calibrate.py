"""Split-isolated isotonic PAVA calibration for anomaly detection scores."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from defectops.eval.metrics import (
    _reject_bool_input,
    _to_1d_float_array,
    _validate_non_bool_float,
    compute_recall_at_fpr,
)

ALLOWED_CALIBRATION_SPLITS: frozenset[str] = frozenset({"cal", "val"})


class CalibrationLeakageError(ValueError):
    """Raised when non-calibration splits (e.g. 'train' or 'test') enter calibration."""


class CalibrationInput(BaseModel):
    """Single sample score record eligible for calibration validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    label: int
    raw_score: float = Field(allow_inf_nan=False)

    @field_validator("sample_id", "split")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("String field must not be blank")
        return value

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
            raise ValueError(f"label must be integer 0 or 1, got {value!r}")
        return value

    @field_validator("raw_score", mode="before")
    @classmethod
    def _reject_raw_score_bool(cls, value: Any) -> Any:
        return _reject_bool_input(value)


class IsotonicCalibrator(BaseModel):
    """Immutable piecewise-linear isotonic PAVA probability calibrator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    method: Literal["isotonic_pava"] = "isotonic_pava"
    source_splits: tuple[str, ...]
    knot_x: tuple[float, ...]
    knot_y: tuple[float, ...]
    threshold: float = Field(ge=0.0, le=1.0 + 1e-6, allow_inf_nan=False)
    target_fpr: float = Field(default=0.05, ge=0.0, le=1.0, allow_inf_nan=False)
    achieved_cal_fpr: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    achieved_cal_recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "threshold",
        "target_fpr",
        "achieved_cal_fpr",
        "achieved_cal_recall",
        mode="before",
    )
    @classmethod
    def _reject_scalar_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("source_splits")
    @classmethod
    def _validate_source_splits(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("source_splits must be non-empty")
        disallowed = sorted({s for s in value if s not in ALLOWED_CALIBRATION_SPLITS})
        if disallowed:
            raise CalibrationLeakageError(
                f"Disallowed calibration split(s) {disallowed}; "
                f"expected subset of {sorted(ALLOWED_CALIBRATION_SPLITS)}"
            )
        return value

    @field_validator("knot_x", "knot_y", mode="before")
    @classmethod
    def _reject_knot_bools(cls, value: Any) -> Any:
        if isinstance(value, Sequence) and not isinstance(value, str | bytes):
            for item in value:
                _reject_bool_input(item)
        return value

    @model_validator(mode="after")
    def _validate_knots(self) -> IsotonicCalibrator:
        if not self.knot_x or len(self.knot_x) != len(self.knot_y):
            raise ValueError("knot_x and knot_y must be non-empty and of equal length")
        for idx, (kx, ky) in enumerate(zip(self.knot_x, self.knot_y, strict=True)):
            if not math.isfinite(kx) or not math.isfinite(ky):
                raise ValueError("knot_x and knot_y must be finite")
            if not (0.0 <= ky <= 1.0):
                raise ValueError(f"knot_y[{idx}]={ky} must lie in [0.0, 1.0]")
            if idx > 0:
                if kx < self.knot_x[idx - 1]:
                    raise ValueError("knot_x must be non-decreasing")
                if ky < self.knot_y[idx - 1]:
                    raise ValueError("knot_y must be monotonically non-decreasing")
        return self

    def predict_proba(self, raw_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Map 1D raw anomaly scores to calibrated probabilities in `[0.0, 1.0]`."""
        scores = _to_1d_float_array(raw_scores, "raw_scores", allow_empty=True)
        if scores.size == 0:
            return np.empty(0, dtype=np.float64)
        probs = np.interp(scores, self.knot_x, self.knot_y)
        return np.clip(probs, 0.0, 1.0).astype(np.float64, copy=False)

    def predict_label(self, raw_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Threshold calibrated probabilities at `self.threshold` to `{0, 1}` int64."""
        return (self.predict_proba(raw_scores) >= self.threshold).astype(np.int64)


@dataclass
class _PavaBlock:
    """Mutable weighted pooling block used internally during PAVA fitting."""

    xs: list[float]
    sum_y: float
    weight: int

    @property
    def mean(self) -> float:
        return self.sum_y / float(self.weight)


def fit_calibrator(
    records: Sequence[CalibrationInput],
    *,
    target_fpr: float = 0.05,
) -> IsotonicCalibrator:
    """Fit a split-isolated isotonic PAVA calibrator and operating threshold."""
    fpr_target = _validate_non_bool_float(target_fpr, "target_fpr", min_value=0.0, max_value=1.0)
    if not records:
        raise ValueError("records must be non-empty")

    disallowed = sorted(
        {rec.split for rec in records if rec.split not in ALLOWED_CALIBRATION_SPLITS}
    )
    if disallowed:
        raise CalibrationLeakageError(
            f"Calibration leakage detected: disallowed split(s) {disallowed} "
            f"(only {sorted(ALLOWED_CALIBRATION_SPLITS)} allowed)"
        )

    labels = np.asarray([rec.label for rec in records], dtype=np.int64)
    raw_scores = np.asarray([rec.raw_score for rec in records], dtype=np.float64)
    if not bool(np.any(labels == 0)) or not bool(np.any(labels == 1)):
        raise ValueError("records must contain both normal (0) and defective (1) samples")

    # Sort ascending by raw_score and aggregate tied raw_scores before pooling.
    order = np.argsort(raw_scores, kind="mergesort")
    sorted_x = raw_scores[order]
    sorted_y = labels[order]

    blocks: list[_PavaBlock] = []
    idx = 0
    n = sorted_x.size
    while idx < n:
        x_val = float(sorted_x[idx])
        end = idx + 1
        while end < n and float(sorted_x[end]) == x_val:
            end += 1
        sum_y = float(np.sum(sorted_y[idx:end]))
        weight = int(end - idx)
        blocks.append(_PavaBlock(xs=[x_val], sum_y=sum_y, weight=weight))
        while len(blocks) >= 2 and blocks[-2].mean > blocks[-1].mean:
            right = blocks.pop()
            left = blocks[-1]
            left.xs.extend(right.xs)
            left.sum_y += right.sum_y
            left.weight += right.weight
        idx = end

    knot_x_list: list[float] = []
    knot_y_list: list[float] = []
    for block in blocks:
        mean_y = float(np.clip(block.mean, 0.0, 1.0))
        for x_val in block.xs:
            knot_x_list.append(x_val)
            knot_y_list.append(mean_y)

    knot_x = tuple(knot_x_list)
    knot_y = tuple(knot_y_list)
    cal_probs = np.clip(np.interp(raw_scores, knot_x, knot_y), 0.0, 1.0)
    best_recall, chosen_threshold = compute_recall_at_fpr(labels, cal_probs, max_fpr=fpr_target)
    achieved_cal_fpr = float(np.mean(cal_probs[labels == 0] >= chosen_threshold))
    source_splits = tuple(sorted({rec.split for rec in records}))

    return IsotonicCalibrator(
        source_splits=source_splits,
        knot_x=knot_x,
        knot_y=knot_y,
        threshold=chosen_threshold,
        target_fpr=fpr_target,
        achieved_cal_fpr=achieved_cal_fpr,
        achieved_cal_recall=best_recall,
    )
