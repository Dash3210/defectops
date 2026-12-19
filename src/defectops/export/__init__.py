"""PyTorch-free ONNX export contracts, serving predictor, and quantization utilities."""

from __future__ import annotations

from defectops.export.onnx_export import (
    OnnxDefectPredictor,
    OnnxExportResult,
    OnnxParityError,
    export_model_to_onnx,
    preprocess_rgb_for_onnx,
    verify_onnx_parity,
)
from defectops.export.quantize import (
    QuantizationAuditResult,
    QuantizationCalSample,
    QuantizationCollapseError,
    QuantizedArtifactResult,
    convert_onnx_to_fp16,
    quantize_onnx_int8_static,
    verify_int8_no_collapse,
)

__all__ = [
    "OnnxDefectPredictor",
    "OnnxExportResult",
    "OnnxParityError",
    "QuantizationAuditResult",
    "QuantizationCalSample",
    "QuantizationCollapseError",
    "QuantizedArtifactResult",
    "convert_onnx_to_fp16",
    "export_model_to_onnx",
    "preprocess_rgb_for_onnx",
    "quantize_onnx_int8_static",
    "verify_int8_no_collapse",
    "verify_onnx_parity",
]
