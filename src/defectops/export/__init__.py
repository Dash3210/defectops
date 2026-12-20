"""PyTorch-free ONNX export contracts, serving predictor, and quantization utilities.

All symbols are lazy-loaded via PEP 562 ``__getattr__`` so importing
``defectops.export`` or ``defectops.export.onnx_export`` in serving containers
never pulls optional ``onnx`` or ``torch`` export/quantization dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

_ONNX_EXPORT_EXPORTS = frozenset(
    {
        "OnnxDefectPredictor",
        "OnnxExportResult",
        "OnnxParityError",
        "export_model_to_onnx",
        "preprocess_rgb_for_onnx",
        "verify_onnx_parity",
    }
)
_QUANTIZE_EXPORTS = frozenset(
    {
        "QuantizationAuditResult",
        "QuantizationCalSample",
        "QuantizationCollapseError",
        "QuantizedArtifactResult",
        "convert_onnx_to_fp16",
        "quantize_onnx_int8_static",
        "verify_int8_no_collapse",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily load export and quantization symbols without importing ``onnx`` eagerly."""
    if name in _ONNX_EXPORT_EXPORTS:
        from defectops.export import onnx_export

        return getattr(onnx_export, name)
    if name in _QUANTIZE_EXPORTS:
        from defectops.export import quantize

        return getattr(quantize, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
