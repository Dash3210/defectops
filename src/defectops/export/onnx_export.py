"""ONNX opset-17 export, numerical parity gate, and PyTorch-free ORT predictor."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from defectops.data.fetch import file_sha256
from defectops.eval.metrics import (
    _reject_bool_input,
    _validate_non_bool_float,
    _validate_non_bool_int,
)
from defectops.models.base import PredictionOutput

_IMAGENET_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
_IMAGENET_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


class OnnxParityError(RuntimeError):
    """Raised when exported ONNX outputs diverge from PyTorch reference beyond tolerance."""


class OnnxExportResult(BaseModel):
    """Immutable metadata and parity verification summary for an exported ONNX artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    onnx_path: str = Field(min_length=1)
    onnx_sha256: str = Field(min_length=64, max_length=64)
    model_size_mb: float = Field(gt=0.0, allow_inf_nan=False)
    opset_version: int = Field(ge=11)
    image_size: int = Field(ge=1)
    max_abs_diff_score: float = Field(ge=0.0, allow_inf_nan=False)
    max_abs_diff_map: float = Field(ge=0.0, allow_inf_nan=False)
    parity_passed: bool

    @field_validator(
        "model_size_mb",
        "opset_version",
        "image_size",
        "max_abs_diff_score",
        "max_abs_diff_map",
        mode="before",
    )
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("onnx_path", "onnx_sha256")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("String field must not be blank")
        return value


def _validate_rgb_uint8(rgb: np.ndarray) -> tuple[int, int]:
    """Validate that input is a non-empty (H, W, 3) uint8 numpy array."""
    if not isinstance(rgb, np.ndarray):
        raise ValueError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"rgb must have shape (H, W, 3) with H, W > 0, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")
    return int(rgb.shape[0]), int(rgb.shape[1])


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable pure-NumPy sigmoid activation."""
    clipped = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32, copy=False)


def _resize_prob_map(prob_map: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Resize a 2D float32 probability map to (orig_h, orig_w) using bilinear interpolation."""
    arr = np.asarray(prob_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {arr.shape}")
    if arr.shape != (orig_h, orig_w):
        pil_map = Image.fromarray(arr, mode="F").resize(
            (orig_w, orig_h), resample=Image.Resampling.BILINEAR
        )
        arr = np.asarray(pil_map, dtype=np.float32)
    clipped = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
    return np.ascontiguousarray(clipped, dtype=np.float32)


def preprocess_rgb_for_onnx(rgb: np.ndarray, image_size: int) -> np.ndarray:
    """Preprocess an (H, W, 3) uint8 RGB image to (1, 3, image_size, image_size) float32."""
    size = _validate_non_bool_int(image_size, "image_size", min_value=1)
    orig_h, orig_w = _validate_rgb_uint8(rgb)

    if (orig_h, orig_w) != (size, size):
        resized = Image.fromarray(rgb, mode="RGB").resize(
            (size, size), resample=Image.Resampling.BILINEAR
        )
        rgb_float = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    else:
        rgb_float = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)

    normalized = (rgb_float - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = normalized.transpose(2, 0, 1)[np.newaxis, ...]
    return np.ascontiguousarray(chw, dtype=np.float32)


def verify_onnx_parity(
    model: Any,
    onnx_path: Path,
    *,
    image_size: int = 112,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    seed: int = 42,
    num_samples: int = 2,
) -> tuple[float, float]:
    """Verify numerical parity between a PyTorch model and an exported ONNX artifact."""
    size = _validate_non_bool_int(image_size, "image_size", min_value=1)
    samples = _validate_non_bool_int(num_samples, "num_samples", min_value=1)
    seed_val = _validate_non_bool_int(seed, "seed", min_value=0)
    atol_val = _validate_non_bool_float(atol, "atol", min_value=0.0)
    rtol_val = _validate_non_bool_float(rtol, "rtol", min_value=0.0)

    artifact = Path(onnx_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"ONNX model not found: {artifact}")

    import torch  # Lazy import so module-level import stays PyTorch-free.

    rng = np.random.default_rng(seed_val)
    inputs_np = rng.standard_normal((samples, 3, size, size)).astype(np.float32)

    model.eval()
    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    with torch.no_grad():
        torch_in = torch.from_numpy(inputs_np).to(device)
        torch_outputs = model(torch_in)

    if not isinstance(torch_outputs, tuple | list) or len(torch_outputs) != 2:
        raise ValueError("Model forward must return a 2-tuple (image_logits, mask_logits)")

    torch_img = np.asarray(torch_outputs[0].detach().cpu().numpy(), dtype=np.float32)
    torch_mask = np.asarray(torch_outputs[1].detach().cpu().numpy(), dtype=np.float32)

    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_outputs = session.run(None, {input_name: inputs_np})
    if len(ort_outputs) < 2:
        raise OnnxParityError(
            f"Expected at least 2 ONNX outputs, got {len(ort_outputs)}"
        )

    ort_img = np.asarray(ort_outputs[0], dtype=np.float32)
    ort_mask = np.asarray(ort_outputs[1], dtype=np.float32)

    if torch_img.shape != ort_img.shape or torch_mask.shape != ort_mask.shape:
        raise OnnxParityError(
            f"Shape mismatch: torch=({torch_img.shape}, {torch_mask.shape}) "
            f"vs onnx=({ort_img.shape}, {ort_mask.shape})"
        )
    if not (
        bool(np.all(np.isfinite(torch_img)))
        and bool(np.all(np.isfinite(torch_mask)))
        and bool(np.all(np.isfinite(ort_img)))
        and bool(np.all(np.isfinite(ort_mask)))
    ):
        raise OnnxParityError("Non-finite values detected during ONNX parity check")

    max_abs_diff_score = float(np.max(np.abs(torch_img - ort_img)))
    max_abs_diff_map = float(np.max(np.abs(torch_mask - ort_mask)))

    score_ok = bool(np.allclose(torch_img, ort_img, rtol=rtol_val, atol=atol_val))
    mask_ok = bool(np.allclose(torch_mask, ort_mask, rtol=rtol_val, atol=atol_val))
    if not (score_ok and mask_ok):
        raise OnnxParityError(
            f"ONNX parity check failed: max_abs_diff_score={max_abs_diff_score:.3e}, "
            f"max_abs_diff_map={max_abs_diff_map:.3e} (atol={atol_val}, rtol={rtol_val})"
        )
    return max_abs_diff_score, max_abs_diff_map


def export_model_to_onnx(
    model: Any,
    output_path: Path,
    *,
    image_size: int = 112,
    opset_version: int = 17,
    verify_parity: bool = True,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    seed: int = 42,
) -> OnnxExportResult:
    """Export a PyTorch dual-head anomaly model to ONNX opset 17 with parity verification."""
    size = _validate_non_bool_int(image_size, "image_size", min_value=1)
    opset = _validate_non_bool_int(opset_version, "opset_version", min_value=11)
    seed_val = _validate_non_bool_int(seed, "seed", min_value=0)
    atol_val = _validate_non_bool_float(atol, "atol", min_value=0.0)
    rtol_val = _validate_non_bool_float(rtol, "rtol", min_value=0.0)

    import onnx  # Lazy import so serving-only containers stay onnx-free.
    import torch  # Lazy import so module-level import stays PyTorch-free.

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")

    model_cpu = model.cpu()
    model_cpu.eval()
    rng = np.random.default_rng(seed_val)
    dummy_np = rng.standard_normal((1, 3, size, size)).astype(np.float32)
    dummy_input = torch.from_numpy(dummy_np)

    try:
        torch.onnx.export(
            model_cpu,
            (dummy_input,),
            str(tmp_path),
            input_names=["input"],
            output_names=["image_logits", "mask_logits"],
            dynamic_axes={
                "input": {0: "batch"},
                "image_logits": {0: "batch"},
                "mask_logits": {0: "batch"},
            },
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(tmp_path))

        if verify_parity:
            max_diff_score, max_diff_map = verify_onnx_parity(
                model_cpu,
                tmp_path,
                image_size=size,
                atol=atol_val,
                rtol=rtol_val,
                seed=seed_val,
            )
            parity_passed = True
        else:
            max_diff_score = 0.0
            max_diff_map = 0.0
            parity_passed = False

        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    onnx_sha256 = file_sha256(target_path)
    model_size_mb = float(target_path.stat().st_size) / (1024.0 * 1024.0)

    return OnnxExportResult(
        onnx_path=str(target_path),
        onnx_sha256=onnx_sha256,
        model_size_mb=model_size_mb,
        opset_version=opset,
        image_size=size,
        max_abs_diff_score=max_diff_score,
        max_abs_diff_map=max_diff_map,
        parity_passed=parity_passed,
    )


class OnnxDefectPredictor:
    """PyTorch-free ``DefectPredictor`` implementation backed by ONNX Runtime."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        image_size: int = 112,
        model_name: str = "student_distilled",
        variant: str = "fp32",
        expected_sha256: str | None = None,
        providers: Sequence[str] | None = None,
    ) -> None:
        size = _validate_non_bool_int(image_size, "image_size", min_value=1)
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(variant, str) or not variant.strip():
            raise ValueError("variant must be a non-empty string")

        artifact = Path(onnx_path)
        if not artifact.is_file():
            raise FileNotFoundError(f"ONNX model not found: {artifact}")

        actual_sha256 = file_sha256(artifact)
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or not expected_sha256.strip():
                raise ValueError("expected_sha256 must be a non-empty string when provided")
            normalized_expected = expected_sha256.strip().lower()
            if actual_sha256 != normalized_expected:
                raise ValueError(
                    f"ONNX SHA-256 mismatch for {artifact}: "
                    f"expected {normalized_expected}, got {actual_sha256}"
                )

        resolved_providers = (
            list(providers) if providers is not None else ["CPUExecutionProvider"]
        )
        if not resolved_providers:
            raise ValueError("providers must be non-empty when specified")

        self.onnx_path = artifact
        self.onnx_sha256 = actual_sha256
        self.image_size = size
        self._model_name = model_name
        self._variant = variant
        self._session = ort.InferenceSession(str(artifact), providers=resolved_providers)

        inputs = self._session.get_inputs()
        if not inputs:
            raise ValueError(f"ONNX model {artifact} exposes no inputs")
        self._input_name = inputs[0].name
        self._supports_dynamic_batch = not isinstance(inputs[0].shape[0], int)

    @property
    def model_name(self) -> str:
        """Canonical model family identifier."""
        return self._model_name

    @property
    def variant(self) -> str:
        """Runtime precision or backend variant."""
        return self._variant

    def _to_prediction(
        self,
        image_logit: np.ndarray,
        mask_logit: np.ndarray,
        orig_h: int,
        orig_w: int,
        latency_ms: float,
    ) -> PredictionOutput:
        image_prob = float(np.clip(_sigmoid_np(image_logit).reshape(-1)[0], 0.0, 1.0))
        mask_2d = np.asarray(mask_logit, dtype=np.float32)
        if mask_2d.ndim == 3 and mask_2d.shape[0] == 1:
            mask_2d = mask_2d[0]
        if mask_2d.ndim != 2:
            raise ValueError(f"Expected 2D or (1, H, W) mask_logit, got shape {mask_2d.shape}")

        mask_prob = _sigmoid_np(mask_2d)
        anomaly_map = _resize_prob_map(mask_prob, orig_h, orig_w)
        return PredictionOutput(
            image_score=image_prob,
            anomaly_map=anomaly_map,
            model_name=self._model_name,
            variant=self._variant,
            latency_ms=latency_ms,
            metadata={
                "onnx_sha256": self.onnx_sha256,
                "image_size": self.image_size,
            },
        )

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        """Predict anomaly score and pixel heatmap for a single (H, W, 3) uint8 RGB image."""
        orig_h, orig_w = _validate_rgb_uint8(rgb)
        tensor = preprocess_rgb_for_onnx(rgb, self.image_size)

        start = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: tensor})
        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)

        if len(outputs) < 2:
            raise ValueError(f"Expected 2 ONNX outputs, got {len(outputs)}")
        img_logits = np.asarray(outputs[0], dtype=np.float32)
        mask_logits = np.asarray(outputs[1], dtype=np.float32)
        return self._to_prediction(
            image_logit=img_logits[0],
            mask_logit=mask_logits[0],
            orig_h=orig_h,
            orig_w=orig_w,
            latency_ms=latency_ms,
        )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        """Predict anomaly scores and heatmaps for a sequence of RGB images."""
        if not images:
            return []

        dims = [_validate_rgb_uint8(img) for img in images]
        if not self._supports_dynamic_batch and len(images) > 1:
            return [self.predict(img) for img in images]

        batch_tensors = [preprocess_rgb_for_onnx(img, self.image_size) for img in images]
        batch_input = np.ascontiguousarray(np.concatenate(batch_tensors, axis=0), dtype=np.float32)

        start = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: batch_input})
        total_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        per_image_ms = total_ms / float(len(images))

        if len(outputs) < 2:
            raise ValueError(f"Expected 2 ONNX outputs, got {len(outputs)}")
        img_logits = np.asarray(outputs[0], dtype=np.float32)
        mask_logits = np.asarray(outputs[1], dtype=np.float32)

        return [
            self._to_prediction(
                image_logit=img_logits[idx],
                mask_logit=mask_logits[idx],
                orig_h=orig_h,
                orig_w=orig_w,
                latency_ms=per_image_ms,
            )
            for idx, (orig_h, orig_w) in enumerate(dims)
        ]
