"""FP16 weight conversion, split-isolated static INT8 PTQ, and collapse audit."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from pydantic import BaseModel, ConfigDict, Field, field_validator

from defectops.data.fetch import file_sha256
from defectops.eval.calibrate import CalibrationLeakageError
from defectops.eval.metrics import (
    _reject_bool_input,
    _validate_non_bool_float,
    _validate_non_bool_int,
    compute_image_auroc,
    compute_recall_at_fpr,
)
from defectops.export.onnx_export import _validate_rgb_uint8, preprocess_rgb_for_onnx
from defectops.models.base import DefectPredictor

_FP16_MAX = float(np.finfo(np.float16).max)
_CONST_PARAM_INPUTS: dict[str, frozenset[int]] = {
    "Resize": frozenset({1, 2, 3}),
    "Clip": frozenset({1, 2}),
    "Pad": frozenset({1, 2, 3}),
    "Dropout": frozenset({1, 2}),
}


class QuantizationCollapseError(RuntimeError):
    """Raised when INT8 quantization degrades AUROC or micro-defect recall past threshold."""


class QuantizationCalSample(BaseModel):
    """Single labeled-split image record eligible for INT8 PTQ calibration validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    sample_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    image: np.ndarray

    @field_validator("sample_id", "split")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("String field must not be blank")
        return value

    @field_validator("image")
    @classmethod
    def _validate_image(cls, value: np.ndarray) -> np.ndarray:
        _validate_rgb_uint8(value)
        return value


class QuantizedArtifactResult(BaseModel):
    """Immutable metadata for an FP16 or INT8 quantized ONNX artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: Literal["fp16", "int8_ptq"]
    source_onnx_path: str = Field(min_length=1)
    output_onnx_path: str = Field(min_length=1)
    output_sha256: str = Field(min_length=64, max_length=64)
    source_size_mb: float = Field(gt=0.0, allow_inf_nan=False)
    output_size_mb: float = Field(gt=0.0, allow_inf_nan=False)
    size_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    num_cal_samples: int = Field(default=0, ge=0)

    @field_validator(
        "source_size_mb",
        "output_size_mb",
        "size_ratio",
        "num_cal_samples",
        mode="before",
    )
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)


class QuantizationAuditResult(BaseModel):
    """Immutable FP32 vs INT8 quantization retention and micro-defect collapse audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fp32_auroc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    int8_auroc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    auroc_retention: float = Field(ge=0.0, allow_inf_nan=False)
    fp32_micro_recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    int8_micro_recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    micro_recall_drop: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    max_score_diff: float = Field(ge=0.0, allow_inf_nan=False)
    passed: bool
    needs_qat: bool
    reasons: tuple[str, ...]

    @field_validator(
        "fp32_auroc",
        "int8_auroc",
        "auroc_retention",
        "fp32_micro_recall",
        "int8_micro_recall",
        "micro_recall_drop",
        "max_score_diff",
        mode="before",
    )
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)


def _build_calibration_reader(
    input_name: str,
    samples: Sequence[QuantizationCalSample],
    image_size: int,
) -> Any:
    """Create a deterministic CalibrationDataReader lazily without top-level torch import."""
    from onnxruntime.quantization import CalibrationDataReader

    class _OnnxCalibrationReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._tensors = [preprocess_rgb_for_onnx(s.image, image_size) for s in samples]
            self._index = 0

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._index >= len(self._tensors):
                return None
            tensor = self._tensors[self._index]
            self._index += 1
            return {input_name: tensor}

        def rewind(self) -> None:
            self._index = 0

    return _OnnxCalibrationReader()


def _smoke_run_ort_cpu(onnx_path: Path, *, fallback_hw: int = 112) -> None:
    """Load an ONNX artifact on CPUExecutionProvider and run one synthetic forward pass."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feeds: dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        dims: list[int] = []
        for axis, dim in enumerate(inp.shape):
            if isinstance(dim, int) and dim > 0:
                dims.append(dim)
            elif len(inp.shape) == 4 and axis in (2, 3):
                dims.append(fallback_hw)
            else:
                dims.append(1)

        if inp.type == "tensor(float16)":
            dtype: Any = np.float16
        elif inp.type == "tensor(int64)":
            dtype = np.int64
        elif inp.type == "tensor(int32)":
            dtype = np.int32
        else:
            dtype = np.float32
        feeds[inp.name] = np.zeros(tuple(dims), dtype=dtype)

    outputs = session.run(None, feeds)
    if not outputs:
        raise RuntimeError(f"ONNX smoke run produced no outputs for {onnx_path}")


def _protected_constant_names(graph: onnx.GraphProto) -> set[str]:
    """Identify tensor names that must stay uncast FP32 constants for shape/op invariants."""
    protected = {out.name for out in graph.output}
    for node in graph.node:
        protected_indices = _CONST_PARAM_INPUTS.get(node.op_type)
        if protected_indices:
            for idx in protected_indices:
                if idx < len(node.input) and node.input[idx]:
                    protected.add(node.input[idx])
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH and attr.HasField("g"):
                protected.update(_protected_constant_names(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    protected.update(_protected_constant_names(sub_g))
    return protected


def _pack_graph_weights_fp16(graph: onnx.GraphProto) -> None:
    """Store FP32 weight initializers as IEEE FLOAT16 and unpack via Cast(to=FLOAT)."""
    protected = _protected_constant_names(graph)
    existing_names = (
        {init.name for init in graph.initializer}
        | {inp.name for inp in graph.input}
        | {out.name for out in graph.output}
    )
    for node in graph.node:
        existing_names.update(node.output)

    converted_names: set[str] = set()
    new_initializers: list[onnx.TensorProto] = []
    cast_nodes: list[onnx.NodeProto] = []

    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT or init.name in protected:
            new_initializers.append(init)
            continue

        arr = numpy_helper.to_array(init)
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            new_initializers.append(init)
            continue
        if float(np.max(np.abs(arr))) > _FP16_MAX:
            new_initializers.append(init)
            continue

        fp16_name = f"{init.name}__fp16"
        while fp16_name in existing_names:
            fp16_name = f"{fp16_name}_w"
        existing_names.add(fp16_name)

        fp16_arr = arr.astype(np.float16)
        new_initializers.append(numpy_helper.from_array(fp16_arr, name=fp16_name))
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[init.name],
                to=TensorProto.FLOAT,
            )
        )
        converted_names.add(init.name)

    if converted_names:
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)

        remaining_inputs = [inp for inp in graph.input if inp.name not in converted_names]
        if len(remaining_inputs) != len(graph.input):
            del graph.input[:]
            graph.input.extend(remaining_inputs)

        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes + existing_nodes)

    for node in graph.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH and attr.HasField("g"):
                _pack_graph_weights_fp16(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    _pack_graph_weights_fp16(sub_g)


def convert_onnx_to_fp16(fp32_onnx_path: Path, output_path: Path) -> QuantizedArtifactResult:
    """Convert FP32 weight initializers to IEEE FLOAT16 while keeping graph I/O as FLOAT."""
    source_path = Path(fp32_onnx_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source FP32 ONNX model not found: {source_path}")

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")

    model = onnx.load(str(source_path))
    _pack_graph_weights_fp16(model.graph)

    try:
        onnx.save(model, str(tmp_path))
        onnx.checker.check_model(str(tmp_path))
        _smoke_run_ort_cpu(tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    source_bytes = source_path.stat().st_size
    output_bytes = target_path.stat().st_size
    source_size_mb = float(source_bytes) / (1024.0 * 1024.0)
    output_size_mb = float(output_bytes) / (1024.0 * 1024.0)
    size_ratio = float(output_bytes) / float(max(source_bytes, 1))

    return QuantizedArtifactResult(
        variant="fp16",
        source_onnx_path=str(source_path),
        output_onnx_path=str(target_path),
        output_sha256=file_sha256(target_path),
        source_size_mb=source_size_mb,
        output_size_mb=output_size_mb,
        size_ratio=size_ratio,
        num_cal_samples=0,
    )


def quantize_onnx_int8_static(
    fp32_onnx_path: Path,
    output_path: Path,
    cal_samples: Sequence[QuantizationCalSample],
    *,
    image_size: int = 112,
) -> QuantizedArtifactResult:
    """Run static QDQ INT8 PTQ strictly calibrated on ``cal``-split images."""
    size = _validate_non_bool_int(image_size, "image_size", min_value=1)
    source_path = Path(fp32_onnx_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source FP32 ONNX model not found: {source_path}")

    if not cal_samples:
        raise CalibrationLeakageError(
            "cal_samples must be non-empty and strictly from split == 'cal'"
        )
    disallowed = sorted({sample.split for sample in cal_samples if sample.split != "cal"})
    if disallowed:
        raise CalibrationLeakageError(
            f"Calibration leakage detected: disallowed split(s) {disallowed}; "
            "INT8 PTQ strictly requires split == 'cal'"
        )

    session = ort.InferenceSession(str(source_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if not inputs:
        raise ValueError(f"ONNX model {source_path} exposes no inputs")
    input_name = inputs[0].name

    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")

    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            preproc_path = Path(tmp_dir) / "preprocessed.onnx"
            quant_pre_process(str(source_path), str(preproc_path))
            reader = _build_calibration_reader(
                input_name=input_name,
                samples=cal_samples,
                image_size=size,
            )
            quantize_static(
                model_input=str(preproc_path),
                model_output=str(tmp_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
            )

        onnx.checker.check_model(str(tmp_path))
        _smoke_run_ort_cpu(tmp_path, fallback_hw=size)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    source_bytes = source_path.stat().st_size
    output_bytes = target_path.stat().st_size
    source_size_mb = float(source_bytes) / (1024.0 * 1024.0)
    output_size_mb = float(output_bytes) / (1024.0 * 1024.0)
    size_ratio = float(output_bytes) / float(max(source_bytes, 1))

    return QuantizedArtifactResult(
        variant="int8_ptq",
        source_onnx_path=str(source_path),
        output_onnx_path=str(target_path),
        output_sha256=file_sha256(target_path),
        source_size_mb=source_size_mb,
        output_size_mb=output_size_mb,
        size_ratio=size_ratio,
        num_cal_samples=len(cal_samples),
    )


def verify_int8_no_collapse(
    fp32_predictor: DefectPredictor,
    int8_predictor: DefectPredictor,
    eval_samples: Sequence[tuple[np.ndarray, int, bool]],
    *,
    min_auroc_retention: float = 0.97,
    max_micro_recall_drop: float = 0.03,
    raise_on_collapse: bool = True,
) -> QuantizationAuditResult:
    """Audit INT8 vs FP32 predictors for AUROC retention and micro-defect recall collapse."""
    min_ret = _validate_non_bool_float(
        min_auroc_retention, "min_auroc_retention", min_value=0.0, max_value=1.0
    )
    max_drop = _validate_non_bool_float(
        max_micro_recall_drop, "max_micro_recall_drop", min_value=0.0, max_value=1.0
    )

    if not eval_samples:
        raise ValueError("eval_samples must be non-empty")

    images: list[np.ndarray] = []
    labels_list: list[int] = []
    micro_list: list[bool] = []
    for idx, sample in enumerate(eval_samples):
        if len(sample) != 3:
            raise ValueError(f"eval_samples[{idx}] must be a 3-tuple (rgb, label, is_micro)")
        rgb, label, is_micro = sample
        _validate_rgb_uint8(rgb)
        if isinstance(label, bool | np.bool_) or label not in (0, 1):
            raise ValueError(f"eval_samples[{idx}] label must be integer 0 or 1, got {label!r}")
        if not isinstance(is_micro, bool | np.bool_):
            raise ValueError(
                f"eval_samples[{idx}] is_micro_defect must be bool, got {type(is_micro).__name__}"
            )
        images.append(rgb)
        labels_list.append(int(label))
        micro_list.append(bool(is_micro))

    labels = np.asarray(labels_list, dtype=np.int64)
    is_micro_arr = np.asarray(micro_list, dtype=bool)
    if not bool(np.any(labels == 0)) or not bool(np.any(labels == 1)):
        raise ValueError("eval_samples must contain both normal (0) and defective (1) samples")

    fp32_outputs = fp32_predictor.predict_batch(images)
    int8_outputs = int8_predictor.predict_batch(images)
    if len(fp32_outputs) != len(images) or len(int8_outputs) != len(images):
        raise ValueError("Predictor predict_batch output count must match eval_samples length")

    fp32_scores = np.asarray([out.image_score for out in fp32_outputs], dtype=np.float64)
    int8_scores = np.asarray([out.image_score for out in int8_outputs], dtype=np.float64)

    fp32_auroc = compute_image_auroc(labels, fp32_scores)
    int8_auroc = compute_image_auroc(labels, int8_scores)
    auroc_retention = float(int8_auroc / max(fp32_auroc, 1e-8))

    _, fp32_thresh = compute_recall_at_fpr(labels, fp32_scores, max_fpr=0.05)
    _, int8_thresh = compute_recall_at_fpr(labels, int8_scores, max_fpr=0.05)

    micro_mask = (labels == 1) & is_micro_arr
    recall_mask = micro_mask if bool(np.any(micro_mask)) else (labels == 1)
    fp32_micro_recall = float(np.mean(fp32_scores[recall_mask] >= fp32_thresh))
    int8_micro_recall = float(np.mean(int8_scores[recall_mask] >= int8_thresh))
    micro_recall_drop = float(fp32_micro_recall - int8_micro_recall)
    max_score_diff = float(np.max(np.abs(fp32_scores - int8_scores)))

    reasons: list[str] = []
    if auroc_retention < min_ret:
        reasons.append(
            f"auroc_retention {auroc_retention:.4f} < min_auroc_retention {min_ret:.4f} "
            f"(fp32_auroc={fp32_auroc:.4f}, int8_auroc={int8_auroc:.4f})"
        )
    if micro_recall_drop > max_drop:
        reasons.append(
            f"micro_recall_drop {micro_recall_drop:.4f} > max_micro_recall_drop {max_drop:.4f} "
            f"(fp32_micro_recall={fp32_micro_recall:.4f}, "
            f"int8_micro_recall={int8_micro_recall:.4f})"
        )

    passed = not reasons
    needs_qat = auroc_retention < 0.98

    if raise_on_collapse and not passed:
        raise QuantizationCollapseError("; ".join(reasons))

    return QuantizationAuditResult(
        fp32_auroc=fp32_auroc,
        int8_auroc=int8_auroc,
        auroc_retention=auroc_retention,
        fp32_micro_recall=fp32_micro_recall,
        int8_micro_recall=int8_micro_recall,
        micro_recall_drop=micro_recall_drop,
        max_score_diff=max_score_diff,
        passed=passed,
        needs_qat=needs_qat,
        reasons=tuple(reasons),
    )
