"""Pre-registered evaluation gate, fixture evaluation runner, and negative gate controls."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from defectops.data.fixtures import CATEGORIES, MIN_IMAGE_SIZE, generate_sample_arrays
from defectops.data.ood import CorruptionName, SeverityTier, apply_ood_corruption
from defectops.data.splits import build_splits_from_fixtures
from defectops.eval.calibrate import CalibrationInput, IsotonicCalibrator, fit_calibrator
from defectops.eval.metrics import (
    EvaluationMetrics,
    _reject_bool_input,
    _validate_non_bool_float,
    _validate_non_bool_int,
    compute_image_auroc,
    compute_recall_at_fpr,
    evaluate_predictions,
)

SCHEMA_VERSION: str = "1.0"
EvalSplit = Literal["val", "test"]

_EVAL_REGIMES: tuple[tuple[str, CorruptionName | None, SeverityTier | None], ...] = (
    ("clean", None, None),
    ("ood_s1_gaussian_blur", "gaussian_blur", "S1"),
    ("ood_s1_low_light", "low_light", "S1"),
    ("ood_s1_compound", "compound", "S1"),
    ("ood_s2_compound", "compound", "S2"),
)
_GATE_OOD_S1_REGIME: str = "ood_s1_compound"
_TARGET_FPR: float = 0.05


def _validate_non_blank_str(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _validate_eval_split(split: str) -> EvalSplit:
    if split == "val":
        return "val"
    if split == "test":
        return "test"
    raise ValueError(f"split must be 'val' or 'test', got {split!r}")


class GateThresholds(BaseModel):
    """Pre-registered ADR-011 acceptance gate thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_clean_image_auroc: float = Field(default=0.90, ge=0.0, le=1.0, allow_inf_nan=False)
    min_clean_pixel_aupro: float = Field(default=0.75, ge=0.0, le=1.0, allow_inf_nan=False)
    min_clean_recall_at_5pct_fpr: float = Field(
        default=0.75, ge=0.0, le=1.0, allow_inf_nan=False
    )
    max_clean_ece: float = Field(default=0.20, ge=0.0, le=1.0, allow_inf_nan=False)
    min_ood_s1_image_auroc: float = Field(default=0.80, ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator(
        "min_clean_image_auroc",
        "min_clean_pixel_aupro",
        "min_clean_recall_at_5pct_fpr",
        "max_clean_ece",
        "min_ood_s1_image_auroc",
        mode="before",
    )
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)


OFFLINE_CI_BASELINE_THRESHOLDS: GateThresholds = GateThresholds(
    min_clean_image_auroc=0.75,
    min_clean_pixel_aupro=0.55,
    min_clean_recall_at_5pct_fpr=0.60,
    max_clean_ece=0.25,
    min_ood_s1_image_auroc=0.52,
)

PRODUCTION_BENCHMARK_THRESHOLDS: GateThresholds = GateThresholds(
    min_clean_image_auroc=0.90,
    min_clean_pixel_aupro=0.75,
    min_clean_recall_at_5pct_fpr=0.75,
    max_clean_ece=0.20,
    min_ood_s1_image_auroc=0.80,
)


class GateCheckResult(BaseModel):
    """Outcome of a single pre-registered gate threshold check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    metric_value: float = Field(allow_inf_nan=False)
    threshold: float = Field(allow_inf_nan=False)
    comparator: Literal[">=", "<="]
    passed: bool

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _validate_non_blank_str(value, "name")

    @field_validator("metric_value", "threshold", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)


class GateVerdict(BaseModel):
    """Aggregate pass/fail verdict across all pre-registered gate checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    checks: tuple[GateCheckResult, ...]
    failed_checks: tuple[str, ...]


class EvalRow(BaseModel):
    """Evaluation metrics row for a single model, variant, regime, and split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    regime: str = Field(min_length=1)
    split: str = Field(min_length=1)
    metrics: EvaluationMetrics
    per_category_auroc: dict[str, float]

    @field_validator("model_name", "variant", "regime")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _validate_non_blank_str(value, info.field_name)

    @field_validator("split")
    @classmethod
    def _validate_split(cls, value: str) -> str:
        return _validate_eval_split(value)

    @field_validator("per_category_auroc")
    @classmethod
    def _validate_per_category_auroc(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("per_category_auroc must not be empty")
        validated: dict[str, float] = {}
        for cat, score in value.items():
            cat_name = _validate_non_blank_str(cat, "category")
            validated[cat_name] = _validate_non_bool_float(
                score, f"per_category_auroc[{cat_name!r}]", min_value=0.0, max_value=1.0
            )
        return validated


class EvalReport(BaseModel):
    """Complete evaluation report across Clean and OOD regimes plus gate verdict."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = SCHEMA_VERSION
    seed: int = Field(ge=0)
    split: str
    model_name: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    rows: tuple[EvalRow, ...]
    gate: GateVerdict

    @field_validator("seed", mode="before")
    @classmethod
    def _reject_seed_bool(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("split")
    @classmethod
    def _validate_split(cls, value: str) -> str:
        return _validate_eval_split(value)

    @field_validator("model_name", "variant", "schema_version")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _validate_non_blank_str(value, info.field_name)


class NegativeControlResult(BaseModel):
    """Outcome of a single mutation-precondition negative gate control."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    precondition_passed: bool
    precondition_detail: str = Field(min_length=1)
    gate_rejected: bool
    failed_checks: tuple[str, ...]
    passed: bool

    @field_validator("name", "precondition_detail")
    @classmethod
    def _validate_strings(cls, value: str, info: Any) -> str:
        return _validate_non_blank_str(value, info.field_name)


class NegativeGateReport(BaseModel):
    """Summary of all mutation-precondition negative controls against the gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    controls: tuple[NegativeControlResult, ...]


@dataclass(frozen=True)
class _RegimePredictions:
    """In-memory raw, normalized, calibrated, and mask arrays for one regime."""

    labels: np.ndarray
    z_scores: np.ndarray
    calibrated_probs: np.ndarray
    masks: tuple[np.ndarray, ...]
    z_maps: tuple[np.ndarray, ...]
    per_category_auroc: dict[str, float]
    operating_threshold: float


@dataclass(frozen=True)
class _FittedCategoryContext:
    """Per-category PatchCore model, calibrator, and calibration-normal z-score stats."""

    model: Any
    calibrator: IsotonicCalibrator
    score_mean: float
    score_std: float
    map_mean: float
    map_std: float
    eval_samples: tuple[tuple[str, int, np.ndarray, np.ndarray], ...]


def evaluate_gate(
    clean_metrics: EvaluationMetrics,
    ood_s1_metrics: EvaluationMetrics,
    *,
    thresholds: GateThresholds | None = None,
) -> GateVerdict:
    """Evaluate Clean and S1 OOD metrics against pre-registered gate thresholds."""
    resolved = thresholds if thresholds is not None else OFFLINE_CI_BASELINE_THRESHOLDS
    specs: tuple[tuple[str, float, float, Literal[">=", "<="]], ...] = (
        ("clean_image_auroc", clean_metrics.image_auroc, resolved.min_clean_image_auroc, ">="),
        ("clean_pixel_aupro", clean_metrics.pixel_aupro, resolved.min_clean_pixel_aupro, ">="),
        (
            "clean_recall_at_5pct_fpr",
            clean_metrics.recall_at_5pct_fpr,
            resolved.min_clean_recall_at_5pct_fpr,
            ">=",
        ),
        ("clean_ece", clean_metrics.ece, resolved.max_clean_ece, "<="),
        (
            "ood_s1_image_auroc",
            ood_s1_metrics.image_auroc,
            resolved.min_ood_s1_image_auroc,
            ">=",
        ),
    )

    checks: list[GateCheckResult] = []
    for name, value, thresh, comparator in specs:
        if not math.isfinite(value):
            raise ValueError(f"{name} metric_value must be finite, got {value!r}")
        passed = value >= thresh if comparator == ">=" else value <= thresh
        checks.append(
            GateCheckResult(
                name=name,
                metric_value=float(value),
                threshold=float(thresh),
                comparator=comparator,
                passed=passed,
            )
        )

    failed_checks = tuple(check.name for check in checks if not check.passed)
    return GateVerdict(
        passed=len(failed_checks) == 0,
        checks=tuple(checks),
        failed_checks=failed_checks,
    )


def _fit_fixture_contexts(
    *,
    split: EvalSplit,
    seed: int,
    image_size: int,
    pretrained: bool,
) -> tuple[dict[str, _FittedCategoryContext], float, str, str]:
    """Fit per-category PatchCore models on train and calibrators strictly on cal(/val)."""
    # Lazy-import PyTorch-backed PatchCore so light schema/gate imports stay torch-free.
    from defectops.models.baseline import PatchCoreConfig, ResNet18PatchCore

    manifest = build_splits_from_fixtures(seed=seed, image_size=image_size)
    cal_splits: tuple[str, ...] = ("cal",) if split == "val" else ("cal", "val")

    contexts: dict[str, _FittedCategoryContext] = {}
    pooled_cal_labels: list[int] = []
    pooled_cal_probs: list[float] = []
    model_name = ""
    variant = ""

    for category in CATEGORIES:
        model = ResNet18PatchCore(
            PatchCoreConfig(
                image_size=image_size,
                seed=seed,
                pretrained=pretrained,
                device="cpu",
            )
        )
        model_name = model.model_name
        variant = model.variant

        train_images: list[np.ndarray] = []
        cal_items: list[tuple[str, str, int, np.ndarray]] = []
        eval_items: list[tuple[str, int, np.ndarray, np.ndarray]] = []

        for assignment in manifest.assignments:
            rec = assignment.record
            if rec.category != category:
                continue
            index = int(rec.sample_id.rsplit("_", 1)[-1])
            rgb, mask, _ = generate_sample_arrays(
                category=category,
                split=assignment.split,
                index=index,
                label=rec.label,
                seed=seed,
                image_size=image_size,
            )
            if assignment.split == "train":
                train_images.append(rgb)
            elif assignment.split in cal_splits:
                cal_items.append((rec.sample_id, assignment.split, rec.label, rgb))
            elif assignment.split == split:
                eval_items.append((rec.sample_id, rec.label, rgb, mask))

        model.fit(train_images)

        cal_records: list[CalibrationInput] = []
        cal_normal_scores: list[float] = []
        cal_normal_maps: list[np.ndarray] = []
        cal_raw_scores: list[float] = []
        cal_labels: list[int] = []

        for sample_id, cal_split, label, rgb in cal_items:
            pred = model.predict(rgb)
            cal_records.append(
                CalibrationInput(
                    sample_id=sample_id,
                    split=cal_split,
                    label=label,
                    raw_score=pred.image_score,
                )
            )
            cal_raw_scores.append(pred.image_score)
            cal_labels.append(label)
            if label == 0:
                cal_normal_scores.append(pred.image_score)
                cal_normal_maps.append(pred.anomaly_map)

        calibrator = fit_calibrator(cal_records, target_fpr=_TARGET_FPR)
        cal_probs = calibrator.predict_proba(cal_raw_scores)
        pooled_cal_labels.extend(cal_labels)
        pooled_cal_probs.extend(float(p) for p in cal_probs)

        score_mean = float(np.mean(cal_normal_scores))
        score_std = max(float(np.std(cal_normal_scores)), 1e-6)
        stacked_maps = np.stack(cal_normal_maps, axis=0)
        map_mean = float(np.mean(stacked_maps))
        map_std = max(float(np.std(stacked_maps)), 1e-6)

        contexts[category] = _FittedCategoryContext(
            model=model,
            calibrator=calibrator,
            score_mean=score_mean,
            score_std=score_std,
            map_mean=map_mean,
            map_std=map_std,
            eval_samples=tuple(eval_items),
        )

    _, operating_threshold = compute_recall_at_fpr(
        pooled_cal_labels,
        pooled_cal_probs,
        max_fpr=_TARGET_FPR,
    )
    return contexts, operating_threshold, model_name, variant


def _evaluate_regime_predictions(
    contexts: dict[str, _FittedCategoryContext],
    *,
    corruption: CorruptionName | None,
    severity: SeverityTier | None,
    seed: int,
    operating_threshold: float,
) -> _RegimePredictions:
    """Predict and score one Clean or OOD regime across all fixture categories."""
    labels: list[int] = []
    z_scores: list[float] = []
    calibrated_probs: list[float] = []
    masks: list[np.ndarray] = []
    z_maps: list[np.ndarray] = []
    per_category_auroc: dict[str, float] = {}

    for category in CATEGORIES:
        ctx = contexts[category]
        cat_labels: list[int] = []
        cat_scores: list[float] = []

        for sample_id, label, rgb, mask in ctx.eval_samples:
            if corruption is not None and severity is not None:
                ood_res = apply_ood_corruption(
                    rgb,
                    mask,
                    corruption,
                    severity,
                    seed=seed,
                    sample_id=sample_id,
                )
                in_rgb, in_mask = ood_res.image, ood_res.mask
            else:
                in_rgb, in_mask = rgb, mask

            pred = ctx.model.predict(in_rgb)
            prob = float(ctx.calibrator.predict_proba([pred.image_score])[0])
            z_score = (pred.image_score - ctx.score_mean) / ctx.score_std
            z_map = ((pred.anomaly_map.astype(np.float64) - ctx.map_mean) / ctx.map_std).astype(
                np.float64, copy=False
            )

            labels.append(label)
            z_scores.append(z_score)
            calibrated_probs.append(prob)
            masks.append(in_mask)
            z_maps.append(z_map)
            cat_labels.append(label)
            cat_scores.append(pred.image_score)

        per_category_auroc[category] = compute_image_auroc(cat_labels, cat_scores)

    return _RegimePredictions(
        labels=np.asarray(labels, dtype=np.int64),
        z_scores=np.asarray(z_scores, dtype=np.float64),
        calibrated_probs=np.asarray(calibrated_probs, dtype=np.float64),
        masks=tuple(masks),
        z_maps=tuple(z_maps),
        per_category_auroc=per_category_auroc,
        operating_threshold=operating_threshold,
    )


def _metrics_from_predictions(preds: _RegimePredictions) -> EvaluationMetrics:
    """Compute EvaluationMetrics from collected regime predictions."""
    return evaluate_predictions(
        preds.labels,
        preds.z_scores,
        preds.calibrated_probs,
        preds.masks,
        preds.z_maps,
        threshold=preds.operating_threshold,
        max_fpr=_TARGET_FPR,
    )


def _validate_eval_args(
    *,
    split: str,
    seed: int,
    image_size: int,
    pretrained: bool | None = None,
) -> EvalSplit:
    """Validate shared runner arguments."""
    resolved_split = _validate_eval_split(split)
    _validate_non_bool_int(seed, "seed", min_value=0)
    size = _validate_non_bool_int(image_size, "image_size", min_value=MIN_IMAGE_SIZE)
    if size % 8 != 0:
        raise ValueError(f"image_size ({size}) must be divisible by 8")
    if pretrained is not None and not isinstance(pretrained, bool):
        raise ValueError(f"pretrained must be a bool, got {pretrained!r}")
    return resolved_split


def run_fixture_eval(
    *,
    split: Literal["val", "test"] = "val",
    seed: int = 42,
    image_size: int = 256,
    pretrained: bool = False,
    thresholds: GateThresholds | None = None,
) -> EvalReport:
    """Run zero-leakage PatchCore fixture evaluation across Clean and OOD regimes."""
    resolved_split = _validate_eval_args(
        split=split, seed=seed, image_size=image_size, pretrained=pretrained
    )
    resolved_thresholds = (
        thresholds if thresholds is not None else OFFLINE_CI_BASELINE_THRESHOLDS
    )

    contexts, operating_threshold, model_name, variant = _fit_fixture_contexts(
        split=resolved_split,
        seed=seed,
        image_size=image_size,
        pretrained=pretrained,
    )

    rows: list[EvalRow] = []
    metrics_by_regime: dict[str, EvaluationMetrics] = {}

    for regime_name, corruption, severity in _EVAL_REGIMES:
        preds = _evaluate_regime_predictions(
            contexts,
            corruption=corruption,
            severity=severity,
            seed=seed,
            operating_threshold=operating_threshold,
        )
        metrics = _metrics_from_predictions(preds)
        metrics_by_regime[regime_name] = metrics
        rows.append(
            EvalRow(
                model_name=model_name,
                variant=variant,
                regime=regime_name,
                split=resolved_split,
                metrics=metrics,
                per_category_auroc=preds.per_category_auroc,
            )
        )

    gate = evaluate_gate(
        metrics_by_regime["clean"],
        metrics_by_regime[_GATE_OOD_S1_REGIME],
        thresholds=resolved_thresholds,
    )

    return EvalReport(
        schema_version=SCHEMA_VERSION,
        seed=seed,
        split=resolved_split,
        model_name=model_name,
        variant=variant,
        rows=tuple(rows),
        gate=gate,
    )


def format_eval_markdown(report: EvalReport) -> str:
    """Format an EvalReport as a concise GitHub-flavored Markdown summary."""
    lines: list[str] = [
        f"## DefectOps Evaluation Report (`{report.model_name}` / `{report.variant}`)",
        "",
        f"- **Schema Version:** `{report.schema_version}`",
        f"- **Split:** `{report.split}`",
        f"- **Seed:** `{report.seed}`",
        f"- **Gate Verdict:** `{'PASSED' if report.gate.passed else 'FAILED'}` "
        f"(OOD S1 gate regime: `{_GATE_OOD_S1_REGIME}`)",
        "",
        "| Regime | Image AUROC | Pixel AUPRO | Recall@5%FPR | Defect F1 | ECE | FPR@Thr |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.rows:
        m = row.metrics
        lines.append(
            f"| `{row.regime}` | {m.image_auroc:.4f} | {m.pixel_aupro:.4f} | "
            f"{m.recall_at_5pct_fpr:.4f} | {m.defect_f1:.4f} | {m.ece:.4f} | "
            f"{m.fpr_at_threshold:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Gate Checks",
            "",
            "| Check | Metric | Rule | Threshold | Status |",
            "| --- | ---: | :---: | ---: | --- |",
        ]
    )
    for check in report.gate.checks:
        status = "PASS" if check.passed else "FAIL"
        lines.append(
            f"| `{check.name}` | {check.metric_value:.4f} | `{check.comparator}` | "
            f"{check.threshold:.4f} | {status} |"
        )
    return "\n".join(lines)


def run_negative_gate_controls(
    *,
    split: Literal["val", "test"] = "val",
    seed: int = 42,
    image_size: int = 256,
    thresholds: GateThresholds | None = None,
) -> NegativeGateReport:
    """Run three mutation-precondition negative controls verifying gate rejection."""
    resolved_split = _validate_eval_args(split=split, seed=seed, image_size=image_size)
    resolved_thresholds = (
        thresholds if thresholds is not None else OFFLINE_CI_BASELINE_THRESHOLDS
    )

    contexts, operating_threshold, _, _ = _fit_fixture_contexts(
        split=resolved_split,
        seed=seed,
        image_size=image_size,
        pretrained=False,
    )
    clean_preds = _evaluate_regime_predictions(
        contexts,
        corruption=None,
        severity=None,
        seed=seed,
        operating_threshold=operating_threshold,
    )
    ood_s1_preds = _evaluate_regime_predictions(
        contexts,
        corruption="compound",
        severity="S1",
        seed=seed,
        operating_threshold=operating_threshold,
    )

    baseline_clean = _metrics_from_predictions(clean_preds)
    baseline_ood_s1 = _metrics_from_predictions(ood_s1_preds)

    controls: list[NegativeControlResult] = []

    # 1. Inverted anomaly scores
    inverted_clean = evaluate_predictions(
        clean_preds.labels,
        -clean_preds.z_scores,
        clean_preds.calibrated_probs,
        clean_preds.masks,
        clean_preds.z_maps,
        threshold=clean_preds.operating_threshold,
        max_fpr=_TARGET_FPR,
    )
    inv_precondition = inverted_clean.image_auroc <= baseline_clean.image_auroc - 0.30
    inv_verdict = evaluate_gate(inverted_clean, baseline_ood_s1, thresholds=resolved_thresholds)
    inv_rejected = (not inv_verdict.passed) and (
        "clean_image_auroc" in inv_verdict.failed_checks
    )
    controls.append(
        NegativeControlResult(
            name="inverted_scores",
            precondition_passed=inv_precondition,
            precondition_detail=(
                f"mutated.image_auroc={inverted_clean.image_auroc:.4f} <= "
                f"baseline.image_auroc - 0.30 ({baseline_clean.image_auroc - 0.30:.4f})"
            ),
            gate_rejected=inv_rejected,
            failed_checks=inv_verdict.failed_checks,
            passed=inv_precondition and inv_rejected,
        )
    )

    # 2. Zeroed heatmaps
    zero_maps = tuple(np.zeros_like(amap) for amap in clean_preds.z_maps)
    zeroed_clean = evaluate_predictions(
        clean_preds.labels,
        clean_preds.z_scores,
        clean_preds.calibrated_probs,
        clean_preds.masks,
        zero_maps,
        threshold=clean_preds.operating_threshold,
        max_fpr=_TARGET_FPR,
    )
    zero_precondition = zeroed_clean.pixel_aupro <= baseline_clean.pixel_aupro - 0.25
    zero_verdict = evaluate_gate(zeroed_clean, baseline_ood_s1, thresholds=resolved_thresholds)
    zero_rejected = (not zero_verdict.passed) and (
        "clean_pixel_aupro" in zero_verdict.failed_checks
    )
    controls.append(
        NegativeControlResult(
            name="zeroed_heatmaps",
            precondition_passed=zero_precondition,
            precondition_detail=(
                f"mutated.pixel_aupro={zeroed_clean.pixel_aupro:.4f} <= "
                f"baseline.pixel_aupro - 0.25 ({baseline_clean.pixel_aupro - 0.25:.4f})"
            ),
            gate_rejected=zero_rejected,
            failed_checks=zero_verdict.failed_checks,
            passed=zero_precondition and zero_rejected,
        )
    )

    # 3. Overconfident uncalibrated probabilities (0.99 everywhere)
    overconfident_probs = np.full_like(clean_preds.calibrated_probs, 0.99)
    overconf_clean = evaluate_predictions(
        clean_preds.labels,
        clean_preds.z_scores,
        overconfident_probs,
        clean_preds.masks,
        clean_preds.z_maps,
        threshold=clean_preds.operating_threshold,
        max_fpr=_TARGET_FPR,
    )
    overconf_precondition = overconf_clean.ece >= baseline_clean.ece + 0.20
    overconf_verdict = evaluate_gate(
        overconf_clean, baseline_ood_s1, thresholds=resolved_thresholds
    )
    overconf_rejected = (not overconf_verdict.passed) and (
        "clean_ece" in overconf_verdict.failed_checks
    )
    controls.append(
        NegativeControlResult(
            name="overconfident_uncalibrated",
            precondition_passed=overconf_precondition,
            precondition_detail=(
                f"mutated.ece={overconf_clean.ece:.4f} >= "
                f"baseline.ece + 0.20 ({baseline_clean.ece + 0.20:.4f})"
            ),
            gate_rejected=overconf_rejected,
            failed_checks=overconf_verdict.failed_checks,
            passed=overconf_precondition and overconf_rejected,
        )
    )

    return NegativeGateReport(
        passed=all(ctrl.passed for ctrl in controls),
        controls=tuple(controls),
    )
