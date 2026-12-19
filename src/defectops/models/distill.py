"""Compact MobileNetV4-style student network and knowledge-distillation runner."""

from __future__ import annotations

import hashlib
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from defectops.data.fixtures import CATEGORIES, generate_sample_arrays
from defectops.models.base import DefectPredictor, PredictionOutput
from defectops.train.config import (
    COLAB_CU_PER_HOUR,
    CUBudgetConfig,
    HardwareTier,
    estimate_from_smoke,
    seed_everything,
)
from defectops.train.runner import synthesize_training_anomaly

_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_NUM_NORMAL_TRAIN_FIXTURES: int = 4
_CHECKPOINT_FORMAT_VERSION: int = 1


def _reject_bool_input(value: Any) -> Any:
    if isinstance(value, bool | np.bool_):
        raise ValueError("Boolean values are not allowed for numeric fields")
    return value


def _validate_non_bool_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and val <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {val!r}")
        if not strict_min and val < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {val!r}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {val!r}")
    return val


def _resolve_device(requested: Literal["auto", "cuda", "cpu"]) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {requested!r}")


def _validate_rgb_image(rgb: np.ndarray) -> tuple[int, int]:
    if not isinstance(rgb, np.ndarray):
        raise ValueError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"rgb must have shape (H, W, 3) with H, W > 0, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")
    return int(rgb.shape[0]), int(rgb.shape[1])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


class StudentConfig(BaseModel):
    """Immutable configuration for the MobileNetV4-style compact student network."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image_size: int = Field(default=112, ge=32)
    base_channels: int = Field(default=16, ge=8)
    seed: int = Field(default=42, ge=0)
    device: Literal["auto", "cuda", "cpu"] = "cpu"
    model_name: str = "student_distilled"

    @field_validator("image_size", "base_channels", "seed", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError(f"image_size ({value}) must be divisible by 8")
        return value

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model_name must not be empty or whitespace")
        return value


class DistillConfig(BaseModel):
    """Immutable configuration for student knowledge-distillation training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str = "pcb_micro"
    seed: int = Field(default=42, ge=0)
    epochs: int = Field(default=2, ge=1)
    batch_size: int = Field(default=4, ge=1)
    image_size: int = Field(default=112, ge=32)
    base_channels: int = Field(default=16, ge=8)
    learning_rate: float = Field(default=1e-3, gt=0.0, allow_inf_nan=False)
    weight_decay: float = Field(default=1e-4, ge=0.0, allow_inf_nan=False)
    temperature: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    alpha_logit_kd: float = Field(default=0.4, ge=0.0, le=1.0, allow_inf_nan=False)
    alpha_map_kd: float = Field(default=0.4, ge=0.0, le=1.0, allow_inf_nan=False)
    alpha_sup: float = Field(default=0.2, ge=0.0, le=1.0, allow_inf_nan=False)
    hardware: HardwareTier = "local_rtx3080"
    device: Literal["auto", "cuda", "cpu"] = "cpu"
    checkpoint_dir: Path = Path("artifacts/checkpoints")
    budget: CUBudgetConfig = Field(default_factory=CUBudgetConfig)
    preflight_only: bool = False

    @field_validator(
        "seed",
        "epochs",
        "batch_size",
        "image_size",
        "base_channels",
        "learning_rate",
        "weight_decay",
        "temperature",
        "alpha_logit_kd",
        "alpha_map_kd",
        "alpha_sup",
        mode="before",
    )
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or stripped != value:
            raise ValueError("category must be non-blank without surrounding whitespace")
        if "/" in value or "\\" in value or ".." in value or value in {".", ".."}:
            raise ValueError(
                f"category must be a single safe path component, got {value!r}"
            )
        return value

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError(f"image_size ({value}) must be divisible by 8")
        return value

    @model_validator(mode="after")
    def _validate_loss_weights(self) -> DistillConfig:
        total_alpha = self.alpha_logit_kd + self.alpha_map_kd + self.alpha_sup
        if total_alpha <= 0.0:
            raise ValueError(
                "alpha_logit_kd + alpha_map_kd + alpha_sup must be strictly positive"
            )
        return self


class DistillRunSummary(BaseModel):
    """Immutable telemetry, CU accounting, and checkpoint metadata for a distillation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    category: str
    device: str
    hardware: HardwareTier
    seed: int
    epochs_requested: int
    epochs_completed: int
    num_train_samples: int
    epoch_losses: tuple[float, ...]
    initial_loss: float
    final_loss: float
    step_time_sec: float
    runtime_sec: float
    estimated_full_run_cu: float
    actual_cu_spent: float
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    preflight_only: bool


class InvertedBottleneckBlock(nn.Module):
    """MobileNetV4-style depthwise-separable inverted residual block using ONNX/INT8-safe ops."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        if isinstance(in_channels, bool | np.bool_) or in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels!r}")
        if isinstance(out_channels, bool | np.bool_) or out_channels < 1:
            raise ValueError(f"out_channels must be >= 1, got {out_channels!r}")
        if isinstance(stride, bool | np.bool_) or stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride!r}")
        if isinstance(expand_ratio, bool | np.bool_) or expand_ratio < 1:
            raise ValueError(f"expand_ratio must be >= 1, got {expand_ratio!r}")

        hidden_dim = in_channels * expand_ratio
        self.use_residual: bool = stride == 1 and in_channels == out_channels

        self.block = nn.Sequential(
            # 1x1 pointwise expansion
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=False),
            # 3x3 depthwise spatial convolution
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_dim,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=False),
            # 1x1 linear projection
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inverted bottleneck block with optional residual skip."""
        out = self.block(x)
        if self.use_residual:
            return x + out
        return out


class StudentDefectNet(nn.Module):
    """Compact 3-stage UIB encoder + skip-connected bilinear decoder for ONNX/INT8."""

    def __init__(self, config: StudentConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else StudentConfig()

        c1 = self.config.base_channels
        c2 = c1 * 2
        c3 = c1 * 4

        with torch.random.fork_rng():
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)

            # Stage 1 (stride 2)
            self.stem = nn.Sequential(
                nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=False),
            )
            self.stage1 = InvertedBottleneckBlock(c1, c1, stride=1, expand_ratio=2)

            # Stage 2 (stride 4)
            self.stage2 = nn.Sequential(
                InvertedBottleneckBlock(c1, c2, stride=2, expand_ratio=2),
                InvertedBottleneckBlock(c2, c2, stride=1, expand_ratio=2),
            )

            # Stage 3 (stride 8)
            self.stage3 = nn.Sequential(
                InvertedBottleneckBlock(c2, c3, stride=2, expand_ratio=2),
                InvertedBottleneckBlock(c3, c3, stride=1, expand_ratio=2),
            )

            # Skip-connected decoder
            self.dec2 = nn.Sequential(
                nn.Conv2d(c3 + c2, c2, kernel_size=1, bias=False),
                nn.BatchNorm2d(c2),
                nn.ReLU(inplace=False),
                InvertedBottleneckBlock(c2, c2, stride=1, expand_ratio=2),
            )
            self.dec1 = nn.Sequential(
                nn.Conv2d(c2 + c1, c1, kernel_size=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=False),
                InvertedBottleneckBlock(c1, c1, stride=1, expand_ratio=2),
            )
            self.mask_head = nn.Sequential(
                nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.ReLU(inplace=False),
                nn.Conv2d(c1, 1, kernel_size=1, bias=True),
            )

            # Image-level classifier head from pooled bottleneck features
            self.image_head = nn.Sequential(
                nn.Linear(c3 * 2, c3),
                nn.ReLU(inplace=False),
                nn.Linear(c3, 1),
            )

            self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(image_logits[B, 1], mask_logits[B, 1, H, W])`` via ONNX-safe static ops."""
        s1 = self.stage1(self.stem(x))
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)

        avg_pool = F.adaptive_avg_pool2d(s3, 1).flatten(1)
        max_pool = torch.amax(s3, dim=(2, 3))
        image_logits = self.image_head(torch.cat((avg_pool, max_pool), dim=1))

        up2 = F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat((up2, s2), dim=1))
        up1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat((up1, s1), dim=1))
        up0 = F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        mask_logits = self.mask_head(up0)

        return image_logits, mask_logits


class StudentDefectPredictor:
    """``DefectPredictor`` wrapper around ``StudentDefectNet`` with atomic checkpointing."""

    def __init__(
        self,
        config: StudentConfig | None = None,
        net: StudentDefectNet | None = None,
    ) -> None:
        if net is not None and config is not None and net.config != config:
            raise ValueError("Provided net.config does not match config")
        resolved_cfg = (
            config if config is not None else (net.config if net is not None else StudentConfig())
        )
        self.config = resolved_cfg
        self._device = _resolve_device(self.config.device)
        self._net = (net if net is not None else StudentDefectNet(self.config)).to(self._device)
        self._net.eval()

        self._mean = torch.tensor(
            _IMAGENET_MEAN, dtype=torch.float32, device=self._device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            _IMAGENET_STD, dtype=torch.float32, device=self._device
        ).view(1, 3, 1, 1)

    @property
    def model_name(self) -> str:
        """Canonical model family identifier."""
        return self.config.model_name

    @property
    def variant(self) -> str:
        """Runtime precision variant."""
        return "fp32"

    @property
    def net(self) -> StudentDefectNet:
        """Underlying ``StudentDefectNet`` module."""
        return self._net

    def _preprocess_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        rgb_float = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0).to(self._device)
        target_hw = (self.config.image_size, self.config.image_size)
        if tensor.shape[-2:] != target_hw:
            tensor = F.interpolate(
                tensor, size=target_hw, mode="bilinear", align_corners=False
            )
        return (tensor - self._mean) / self._std

    def _build_prediction(
        self,
        image_logit: torch.Tensor,
        mask_logit: torch.Tensor,
        orig_h: int,
        orig_w: int,
        latency_ms: float,
    ) -> PredictionOutput:
        image_score = float(torch.sigmoid(image_logit).reshape(-1)[0].item())
        mask_probs = torch.sigmoid(mask_logit).unsqueeze(0)  # (1, 1, H_m, W_m)
        if mask_probs.shape[-2:] != (orig_h, orig_w):
            mask_probs = F.interpolate(
                mask_probs, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
        anomaly_map = (
            mask_probs.squeeze(0)
            .squeeze(0)
            .clamp(0.0, 1.0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        return PredictionOutput(
            image_score=image_score,
            anomaly_map=np.ascontiguousarray(anomaly_map, dtype=np.float32),
            model_name=self.model_name,
            variant=self.variant,
            latency_ms=latency_ms,
            metadata={
                "image_size": self.config.image_size,
                "base_channels": self.config.base_channels,
            },
        )

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        """Predict image anomaly score and ``(H, W)`` float32 heatmap for one RGB image."""
        orig_h, orig_w = _validate_rgb_image(rgb)
        start = time.perf_counter()

        self._net.eval()
        with torch.no_grad():
            tensor = self._preprocess_rgb(rgb)
            image_logits, mask_logits = self._net(tensor)
            latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return self._build_prediction(
                image_logit=image_logits[0],
                mask_logit=mask_logits[0],
                orig_h=orig_h,
                orig_w=orig_w,
                latency_ms=latency_ms,
            )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        """Predict anomaly scores and heatmaps for a sequence of RGB images."""
        if not images:
            return []
        for img in images:
            _validate_rgb_image(img)

        start = time.perf_counter()
        self._net.eval()
        with torch.no_grad():
            batch_tensor = torch.cat([self._preprocess_rgb(img) for img in images], dim=0)
            image_logits, mask_logits = self._net(batch_tensor)
            total_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            per_image_ms = total_ms / len(images)

            outputs: list[PredictionOutput] = []
            for idx, img in enumerate(images):
                orig_h, orig_w = img.shape[:2]
                outputs.append(
                    self._build_prediction(
                        image_logit=image_logits[idx],
                        mask_logit=mask_logits[idx],
                        orig_h=orig_h,
                        orig_w=orig_w,
                        latency_ms=per_image_ms,
                    )
                )
        return outputs

    def save_checkpoint(self, path: Path) -> str:
        """Atomically save student weights + config JSON and return SHA-256 hex digest."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")

        state_dict = {k: v.detach().cpu().clone() for k, v in self._net.state_dict().items()}
        payload: dict[str, Any] = {
            "format_version": _CHECKPOINT_FORMAT_VERSION,
            "config_json": self.config.model_dump_json(),
            "state_dict": state_dict,
        }
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, target_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

        return _sha256_file(target_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        *,
        device: Literal["auto", "cuda", "cpu"] = "cpu",
    ) -> StudentDefectPredictor:
        """Load student weights and config safely using ``weights_only=True``."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError("Invalid checkpoint payload: expected a mapping")
        if payload.get("format_version") != _CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format_version: {payload.get('format_version')!r}"
            )
        config_json = payload.get("config_json")
        state_dict = payload.get("state_dict")
        if not isinstance(config_json, str) or not isinstance(state_dict, Mapping):
            raise ValueError("Checkpoint missing valid 'config_json' or 'state_dict'")

        base_config = StudentConfig.model_validate_json(config_json)
        resolved_config = StudentConfig.model_validate(
            {**base_config.model_dump(), "device": device}
        )
        net = StudentDefectNet(resolved_config)
        net.load_state_dict(dict(state_dict), strict=True)
        return cls(config=resolved_config, net=net)


def compute_distillation_loss(
    student_image_logits: torch.Tensor,
    student_mask_logits: torch.Tensor,
    teacher_image_probs: torch.Tensor,
    teacher_mask_probs: torch.Tensor,
    image_targets: torch.Tensor,
    mask_targets: torch.Tensor,
    *,
    temperature: float = 2.0,
    alpha_logit_kd: float = 0.4,
    alpha_map_kd: float = 0.4,
    alpha_sup: float = 0.2,
) -> torch.Tensor:
    """Compute image KD (BCE+MSE), spatial map KD (MSE+L1), and supervised BCE+Dice loss."""
    temp = _validate_non_bool_float(temperature, "temperature", min_value=0.0, strict_min=True)
    w_logit = _validate_non_bool_float(
        alpha_logit_kd, "alpha_logit_kd", min_value=0.0, max_value=1.0
    )
    w_map = _validate_non_bool_float(alpha_map_kd, "alpha_map_kd", min_value=0.0, max_value=1.0)
    w_sup = _validate_non_bool_float(alpha_sup, "alpha_sup", min_value=0.0, max_value=1.0)
    if w_logit + w_map + w_sup <= 0.0:
        raise ValueError("alpha_logit_kd + alpha_map_kd + alpha_sup must be > 0")

    if teacher_image_probs.shape != student_image_logits.shape:
        teacher_image_probs = teacher_image_probs.reshape(student_image_logits.shape)
    if image_targets.shape != student_image_logits.shape:
        image_targets = image_targets.reshape(student_image_logits.shape)

    if teacher_mask_probs.ndim == 3 and student_mask_logits.ndim == 4:
        teacher_mask_probs = teacher_mask_probs.unsqueeze(1)
    if mask_targets.ndim == 3 and student_mask_logits.ndim == 4:
        mask_targets = mask_targets.unsqueeze(1)

    if teacher_mask_probs.shape != student_mask_logits.shape:
        raise ValueError(
            f"teacher_mask_probs shape {tuple(teacher_mask_probs.shape)} must match "
            f"student_mask_logits shape {tuple(student_mask_logits.shape)}"
        )
    if mask_targets.shape != student_mask_logits.shape:
        raise ValueError(
            f"mask_targets shape {tuple(mask_targets.shape)} must match "
            f"student_mask_logits shape {tuple(student_mask_logits.shape)}"
        )

    dtype_img = student_image_logits.dtype
    dtype_mask = student_mask_logits.dtype

    t_img_p = teacher_image_probs.to(dtype=dtype_img).clamp(1e-5, 1.0 - 1e-5)
    t_mask_p = teacher_mask_probs.to(dtype=dtype_mask).clamp(0.0, 1.0)
    y_img = image_targets.to(dtype=dtype_img)
    y_mask = mask_targets.to(dtype=dtype_mask)

    # Temperature-scaled image-level distillation (soft-target BCE + MSE)
    t_img_soft = torch.sigmoid(torch.logit(t_img_p) / temp)
    s_img_soft_logits = student_image_logits / temp
    s_img_soft_probs = torch.sigmoid(s_img_soft_logits)
    loss_logit_bce = F.binary_cross_entropy_with_logits(s_img_soft_logits, t_img_soft)
    loss_logit_mse = F.mse_loss(s_img_soft_probs, t_img_soft)
    loss_logit_kd = (loss_logit_bce + loss_logit_mse) * (temp * temp)

    # Spatial anomaly map distillation (MSE + L1)
    s_mask_probs = torch.sigmoid(student_mask_logits)
    loss_map_kd = F.mse_loss(s_mask_probs, t_mask_p) + F.l1_loss(s_mask_probs, t_mask_p)

    # Ground-truth supervised image BCE + pixel BCE + soft Dice
    sup_img_bce = F.binary_cross_entropy_with_logits(student_image_logits, y_img)
    sup_mask_bce = F.binary_cross_entropy_with_logits(student_mask_logits, y_mask)
    intersection = (s_mask_probs * y_mask).sum(dim=(1, 2, 3))
    denom = s_mask_probs.sum(dim=(1, 2, 3)) + y_mask.sum(dim=(1, 2, 3))
    sup_dice = (1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)).mean()
    loss_sup = sup_img_bce + sup_mask_bce + sup_dice

    return w_logit * loss_logit_kd + w_map * loss_map_kd + w_sup * loss_sup


def _load_normal_train_images(
    config: DistillConfig,
    normal_train_images: Sequence[np.ndarray] | None,
) -> list[np.ndarray]:
    if normal_train_images is None:
        if config.category not in CATEGORIES:
            raise ValueError(
                f"Unsupported category {config.category!r} for default fixtures; "
                f"expected one of {CATEGORIES}"
            )
        images: list[np.ndarray] = []
        for idx in range(_NUM_NORMAL_TRAIN_FIXTURES):
            rgb, _, _ = generate_sample_arrays(
                category=config.category,
                split="train",
                index=idx,
                label=0,
                seed=config.seed,
                image_size=config.image_size,
            )
            images.append(rgb)
        return images

    if not normal_train_images:
        raise ValueError("normal_train_images must not be empty")

    prepared: list[np.ndarray] = []
    target_hw = (config.image_size, config.image_size)
    for img in normal_train_images:
        h, w = _validate_rgb_image(img)
        if (h, w) == target_hw:
            prepared.append(np.array(img, dtype=np.uint8, copy=True))
        else:
            resized = Image.fromarray(img, mode="RGB").resize(
                target_hw,
                resample=Image.Resampling.BILINEAR,
            )
            prepared.append(np.asarray(resized, dtype=np.uint8).copy())
    return prepared


def _build_distill_epoch_tensors(
    normal_images: Sequence[np.ndarray],
    teacher: DefectPredictor,
    *,
    seed: int,
    epoch: int,
    image_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    epoch_rng = np.random.Generator(np.random.PCG64(seed + epoch))
    zero_mask = np.zeros((image_size, image_size), dtype=np.uint8)

    pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
    for img in normal_images:
        pairs.append((img, zero_mask, 0.0))
        aug_rgb, aug_mask = synthesize_training_anomaly(img, rng=epoch_rng)
        pairs.append((aug_rgb, aug_mask, 1.0))

    order = epoch_rng.permutation(len(pairs))
    ordered_pairs = [pairs[idx] for idx in order.tolist()]
    teacher_preds = teacher.predict_batch([rgb for rgb, _, _ in ordered_pairs])
    if len(teacher_preds) != len(ordered_pairs):
        raise RuntimeError(
            f"teacher.predict_batch returned {len(teacher_preds)} outputs "
            f"for {len(ordered_pairs)} training pairs"
        )

    img_tensors: list[torch.Tensor] = []
    mask_tensors: list[torch.Tensor] = []
    labels: list[list[float]] = []
    t_img_probs: list[list[float]] = []
    t_mask_tensors: list[torch.Tensor] = []

    target_hw = (image_size, image_size)
    for (rgb, mask, label), t_pred in zip(ordered_pairs, teacher_preds, strict=True):
        rgb_f = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(rgb_f).permute(2, 0, 1)
        img_t = (img_t - mean) / std
        mask_f = np.ascontiguousarray((mask > 0).astype(np.float32))
        mask_t = torch.from_numpy(mask_f).unsqueeze(0)

        t_map = np.ascontiguousarray(np.clip(t_pred.anomaly_map, 0.0, 1.0), dtype=np.float32)
        t_map_t = torch.from_numpy(t_map).unsqueeze(0)  # (1, H, W)
        if t_map_t.shape[-2:] != target_hw:
            t_map_t = F.interpolate(
                t_map_t.unsqueeze(0),
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        img_tensors.append(img_t)
        mask_tensors.append(mask_t)
        labels.append([label])
        t_img_probs.append([float(np.clip(t_pred.image_score, 0.0, 1.0))])
        t_mask_tensors.append(t_map_t)

    return (
        torch.stack(img_tensors, dim=0),
        torch.stack(mask_tensors, dim=0),
        torch.tensor(labels, dtype=torch.float32),
        torch.tensor(t_img_probs, dtype=torch.float32),
        torch.stack(t_mask_tensors, dim=0),
    )


def run_distillation(
    config: DistillConfig,
    teacher: DefectPredictor,
    normal_train_images: Sequence[np.ndarray] | None = None,
) -> DistillRunSummary:
    """Distill a compact student from a DefectPredictor teacher with Epoch-1 CU guard."""
    if not isinstance(teacher, DefectPredictor):
        raise ValueError("teacher must implement the DefectPredictor protocol")

    normal_images = _load_normal_train_images(config, normal_train_images)
    seed_everything(config.seed)
    device = _resolve_device(config.device)

    student_cfg = StudentConfig(
        image_size=config.image_size,
        base_channels=config.base_channels,
        seed=config.seed,
        device=config.device,
    )
    net = StudentDefectNet(student_cfg).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    cpu_mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    cpu_std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    epoch_losses: list[float] = []
    step_time_sec = 0.0
    estimated_full_run_cu = 0.0
    run_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        xb_all, mb_all, yb_all, t_img_all, t_mask_all = _build_distill_epoch_tensors(
            normal_images,
            teacher,
            seed=config.seed,
            epoch=epoch,
            image_size=config.image_size,
            mean=cpu_mean,
            std=cpu_std,
        )
        num_views = int(xb_all.shape[0])
        steps_per_epoch = max(1, math.ceil(num_views / config.batch_size))

        net.train()
        epoch_loss_sum = 0.0
        for start in range(0, num_views, config.batch_size):
            end = min(start + config.batch_size, num_views)
            xb = xb_all[start:end].to(device)
            mb = mb_all[start:end].to(device)
            yb = yb_all[start:end].to(device)
            t_img_b = t_img_all[start:end].to(device)
            t_mask_b = t_mask_all[start:end].to(device)

            optimizer.zero_grad(set_to_none=True)
            s_img_logits, s_mask_logits = net(xb)
            loss = compute_distillation_loss(
                s_img_logits,
                s_mask_logits,
                t_img_b,
                t_mask_b,
                yb,
                mb,
                temperature=config.temperature,
                alpha_logit_kd=config.alpha_logit_kd,
                alpha_map_kd=config.alpha_map_kd,
                alpha_sup=config.alpha_sup,
            )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite distillation loss encountered: {loss_val}")

            loss.backward()
            optimizer.step()
            epoch_loss_sum += loss_val

        epoch_losses.append(epoch_loss_sum / steps_per_epoch)

        if epoch == 1:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch1_sec = max(1e-9, time.perf_counter() - epoch_start)
            step_time_sec = epoch1_sec / steps_per_epoch
            est = estimate_from_smoke(
                step_time_sec,
                steps_per_epoch=steps_per_epoch,
                epochs=config.epochs,
                hardware=config.hardware,
                budget=config.budget,
                phase_cap_cu=config.budget.p4_cap_cu,
                enforce=True,
            )
            estimated_full_run_cu = est.estimated_cu
            if config.preflight_only:
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime_sec = max(1e-9, time.perf_counter() - run_start)
    actual_cu_spent = round((runtime_sec / 3600.0) * COLAB_CU_PER_HOUR[config.hardware], 4)

    checkpoint_path_str: str | None = None
    checkpoint_sha256: str | None = None
    if not config.preflight_only:
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = config.checkpoint_dir / f"{config.category}_student_fp32.pt"
        predictor = StudentDefectPredictor(config=student_cfg, net=net)
        checkpoint_sha256 = predictor.save_checkpoint(ckpt_path)
        checkpoint_path_str = str(ckpt_path)

    summary = DistillRunSummary(
        category=config.category,
        device=str(device),
        hardware=config.hardware,
        seed=config.seed,
        epochs_requested=config.epochs,
        epochs_completed=len(epoch_losses),
        num_train_samples=len(normal_images),
        epoch_losses=tuple(epoch_losses),
        initial_loss=epoch_losses[0],
        final_loss=epoch_losses[-1],
        step_time_sec=step_time_sec,
        runtime_sec=runtime_sec,
        estimated_full_run_cu=estimated_full_run_cu,
        actual_cu_spent=actual_cu_spent,
        checkpoint_path=checkpoint_path_str,
        checkpoint_sha256=checkpoint_sha256,
        preflight_only=config.preflight_only,
    )

    if not config.preflight_only:
        summary_path = config.checkpoint_dir / f"{config.category}_distill_summary.json"
        _atomic_write_text(summary_path, summary.model_dump_json(indent=2) + "\n")

    return summary
