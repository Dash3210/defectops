"""DINOv2 frozen-backbone synthetic-anomaly training runner with CU pre-flight guard."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from defectops.data.fixtures import CATEGORIES, generate_sample_arrays
from defectops.models.dinov2_head import (
    BackboneMode,
    DINOv2AnomalyNet,
    DINOv2Config,
    DINOv2DefectPredictor,
)
from defectops.train.config import (
    COLAB_CU_PER_HOUR,
    CUBudgetConfig,
    HardwareTier,
    estimate_from_smoke,
    seed_everything,
)

_PATCH_SIZE: int = 14
_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_NUM_NORMAL_TRAIN_FIXTURES: int = 4


def _reject_bool_input(value: Any) -> Any:
    if isinstance(value, bool | np.bool_):
        raise ValueError("Boolean values are not allowed for numeric fields")
    return value


def _validate_rgb_image(rgb: np.ndarray) -> tuple[int, int]:
    if not isinstance(rgb, np.ndarray):
        raise ValueError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"rgb must have shape (H, W, 3) with H, W > 0, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")
    return int(rgb.shape[0]), int(rgb.shape[1])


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


def _draw_line_mask(
    mask: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    *,
    radius: int = 0,
) -> None:
    height, width = mask.shape
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    cx, cy = x0, y0

    while True:
        for oy in range(-radius, radius + 1):
            rem = radius - abs(oy)
            for ox in range(-rem, rem + 1):
                ny = cy + oy
                nx = cx + ox
                if 0 <= ny < height and 0 <= nx < width:
                    mask[ny, nx] = 255
        if cx == x1 and cy == y1:
            break
        err2 = 2 * err
        if err2 >= dy:
            err += dy
            cx += sx
        if err2 <= dx:
            err += dx
            cy += sy


class DINOv2TrainConfig(BaseModel):
    """Immutable configuration for DINOv2 adapter synthetic-anomaly training."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str = "pcb_micro"
    seed: int = Field(default=42, ge=0)
    epochs: int = Field(default=2, ge=1)
    batch_size: int = Field(default=4, ge=1)
    image_size: int = Field(default=112, ge=56)
    learning_rate: float = Field(default=1e-3, gt=0.0, allow_inf_nan=False)
    weight_decay: float = Field(default=1e-4, ge=0.0, allow_inf_nan=False)
    backbone_mode: BackboneMode = "offline_tiny_vit"
    adapter_channels: int = Field(default=64, ge=16)
    hardware: HardwareTier = "local_rtx3080"
    device: Literal["auto", "cuda", "cpu"] = "cpu"
    hard_negative_ratio: float = Field(default=0.15, gt=0.0, le=1.0, allow_inf_nan=False)
    focal_gamma: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)
    checkpoint_dir: Path = Path("artifacts/checkpoints")
    budget: CUBudgetConfig = Field(default_factory=CUBudgetConfig)
    preflight_only: bool = False

    @field_validator(
        "seed",
        "epochs",
        "batch_size",
        "image_size",
        "learning_rate",
        "weight_decay",
        "adapter_channels",
        "hard_negative_ratio",
        "focal_gamma",
        mode="before",
    )
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("category must not be empty or whitespace")
        return value

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if value % _PATCH_SIZE != 0:
            raise ValueError(f"image_size ({value}) must be divisible by {_PATCH_SIZE}")
        return value


class TrainRunSummary(BaseModel):
    """Immutable telemetry, CU accounting, and checkpoint metadata for a training run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    category: str
    backbone_mode: BackboneMode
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


def synthesize_training_anomaly(
    rgb: np.ndarray,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a deterministic local synthetic defect and return ``(aug_rgb, mask_0_255)``."""
    height, width = _validate_rgb_image(rgb)
    if not isinstance(rng, np.random.Generator):
        raise ValueError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")

    aug = np.array(rgb, dtype=np.uint8, copy=True)
    mask = np.zeros((height, width), dtype=np.uint8)
    kind = int(rng.integers(0, 3))

    if kind == 0:
        # Bright or dark microscopic patch
        ph = max(2, min(height, int(rng.integers(max(2, height // 16), max(3, height // 6 + 1)))))
        pw = max(2, min(width, int(rng.integers(max(2, width // 16), max(3, width // 6 + 1)))))
        top = int(rng.integers(0, max(1, height - ph + 1)))
        left = int(rng.integers(0, max(1, width - pw + 1)))

        patch = aug[top : top + ph, left : left + pw].astype(np.int16)
        delta_mag = int(rng.integers(80, 145))
        bright = bool(rng.integers(0, 2))
        if bright and float(patch.mean()) > 210.0:
            bright = False
        elif not bright and float(patch.mean()) < 45.0:
            bright = True
        delta = delta_mag if bright else -delta_mag
        jitter = rng.integers(-8, 9, size=patch.shape, dtype=np.int16)
        aug[top : top + ph, left : left + pw] = np.clip(patch + delta + jitter, 0, 255).astype(
            np.uint8
        )
        mask[top : top + ph, left : left + pw] = 255
    elif kind == 1:
        # Hairline line stroke
        min_side = min(height, width)
        margin = max(1, min_side // 10)
        y0 = int(rng.integers(margin, max(margin + 1, height - margin)))
        x0 = int(rng.integers(margin, max(margin + 1, width - margin)))
        span_min = max(3, min_side // 8)
        span_max = max(span_min + 1, min_side // 2)
        dy = int(rng.integers(span_min, span_max)) * (1 if int(rng.integers(0, 2)) == 0 else -1)
        dx = int(rng.integers(span_min, span_max)) * (1 if int(rng.integers(0, 2)) == 0 else -1)
        y1 = min(height - 1, max(0, y0 + dy))
        x1 = min(width - 1, max(0, x0 + dx))
        if y1 == y0 and x1 == x0:
            y1 = min(height - 1, y0 + 2) if y0 + 2 < height else max(0, y0 - 2)

        radius = 1 if min_side >= 128 and int(rng.integers(0, 2)) == 1 else 0
        _draw_line_mask(mask, y0, x0, y1, x1, radius=radius)

        line_bool = mask > 0
        local_mean = float(aug[line_bool].mean())
        target_val = 30 if local_mean >= 128.0 else 235
        tint = np.array([target_val, target_val, target_val], dtype=np.int16)
        jitter = rng.integers(-12, 13, size=(int(np.count_nonzero(line_bool)), 3), dtype=np.int16)
        aug[line_bool] = np.clip(tint + jitter, 0, 255).astype(np.uint8)
    else:
        # Shifted local cut-paste patch
        ph = max(
            3, min(height // 2, int(rng.integers(max(3, height // 12), max(4, height // 4 + 1))))
        )
        pw = max(
            3, min(width // 2, int(rng.integers(max(3, width // 12), max(4, width // 4 + 1))))
        )
        sy = int(rng.integers(0, max(1, height - ph + 1)))
        sx = int(rng.integers(0, max(1, width - pw + 1)))
        dy = int(rng.integers(0, max(1, height - ph + 1)))
        dx = int(rng.integers(0, max(1, width - pw + 1)))
        if dy == sy and dx == sx:
            if height > ph:
                dy = (sy + max(1, ph // 2)) % (height - ph + 1)
            elif width > pw:
                dx = (sx + max(1, pw // 2)) % (width - pw + 1)

        src_patch = rgb[sy : sy + ph, sx : sx + pw].astype(np.int16)
        contrast_shift = int(rng.integers(24, 56)) * (1 if float(src_patch.mean()) < 128.0 else -1)
        pasted = np.clip(src_patch + contrast_shift, 0, 255).astype(np.uint8)
        aug[dy : dy + ph, dx : dx + pw] = pasted
        mask[dy : dy + ph, dx : dx + pw] = 255

    if int(np.count_nonzero(mask)) == 0:  # pragma: no cover
        mask[height // 2, width // 2] = 255

    return np.ascontiguousarray(aug, dtype=np.uint8), np.ascontiguousarray(mask, dtype=np.uint8)


def compute_anomaly_loss(
    image_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    image_targets: torch.Tensor,
    mask_targets: torch.Tensor,
    *,
    hard_negative_ratio: float = 0.15,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """Compute focal pixel BCE + soft Dice + hard-negative bg BCE + image BCE."""
    if isinstance(hard_negative_ratio, bool | np.bool_) or not (
        math.isfinite(hard_negative_ratio) and 0.0 < hard_negative_ratio <= 1.0
    ):
        raise ValueError(
            f"hard_negative_ratio must be finite in (0, 1], got {hard_negative_ratio!r}"
        )
    if isinstance(focal_gamma, bool | np.bool_) or not (
        math.isfinite(focal_gamma) and focal_gamma >= 0.0
    ):
        raise ValueError(f"focal_gamma must be finite and >= 0, got {focal_gamma!r}")

    if mask_targets.ndim == 3 and mask_logits.ndim == 4:
        mask_targets = mask_targets.unsqueeze(1)
    if image_targets.shape != image_logits.shape:
        image_targets = image_targets.reshape(image_logits.shape)
    if mask_targets.shape != mask_logits.shape:
        raise ValueError(
            f"mask_targets shape {tuple(mask_targets.shape)} must match "
            f"mask_logits shape {tuple(mask_logits.shape)}"
        )

    image_targets_f = image_targets.to(dtype=image_logits.dtype)
    mask_targets_f = mask_targets.to(dtype=mask_logits.dtype)

    bce_pixel = F.binary_cross_entropy_with_logits(mask_logits, mask_targets_f, reduction="none")
    probs = torch.sigmoid(mask_logits)
    pt = mask_targets_f * probs + (1.0 - mask_targets_f) * (1.0 - probs)
    focal_weight = (1.0 - pt).clamp(min=0.0) ** focal_gamma
    focal_pixel_loss = (focal_weight * bce_pixel).mean()

    intersection = (probs * mask_targets_f).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + mask_targets_f.sum(dim=(1, 2, 3))
    soft_dice_loss = (1.0 - (2.0 * intersection + 1.0) / (denom + 1.0)).mean()

    bg_mask = mask_targets_f < 0.5
    if bool(bg_mask.any()):
        bg_bce = bce_pixel[bg_mask]
        k = max(1, min(int(bg_bce.numel()), math.ceil(int(bg_bce.numel()) * hard_negative_ratio)))
        hard_neg_loss = torch.topk(bg_bce, k=k, sorted=False).values.mean()
    else:
        hard_neg_loss = mask_logits.sum() * 0.0

    image_bce = F.binary_cross_entropy_with_logits(image_logits, image_targets_f)
    return focal_pixel_loss + soft_dice_loss + hard_neg_loss + image_bce


def _load_normal_train_images(
    config: DINOv2TrainConfig,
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
                (config.image_size, config.image_size),
                resample=Image.Resampling.BILINEAR,
            )
            prepared.append(np.asarray(resized, dtype=np.uint8).copy())
    return prepared


def _build_epoch_tensors(
    normal_images: Sequence[np.ndarray],
    *,
    seed: int,
    epoch: int,
    image_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    epoch_rng = np.random.Generator(np.random.PCG64(seed + epoch))
    zero_mask = np.zeros((image_size, image_size), dtype=np.uint8)

    pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
    for img in normal_images:
        pairs.append((img, zero_mask, 0.0))
        aug_rgb, aug_mask = synthesize_training_anomaly(img, rng=epoch_rng)
        pairs.append((aug_rgb, aug_mask, 1.0))

    order = epoch_rng.permutation(len(pairs))
    img_tensors: list[torch.Tensor] = []
    mask_tensors: list[torch.Tensor] = []
    labels: list[list[float]] = []

    for idx in order.tolist():
        rgb, mask, label = pairs[idx]
        rgb_f = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(rgb_f).permute(2, 0, 1)
        img_t = (img_t - mean) / std
        mask_f = np.ascontiguousarray((mask > 0).astype(np.float32))
        mask_t = torch.from_numpy(mask_f).unsqueeze(0)
        img_tensors.append(img_t)
        mask_tensors.append(mask_t)
        labels.append([label])

    return (
        torch.stack(img_tensors, dim=0),
        torch.stack(mask_tensors, dim=0),
        torch.tensor(labels, dtype=torch.float32),
    )


def run_training(
    config: DINOv2TrainConfig,
    normal_train_images: Sequence[np.ndarray] | None = None,
) -> TrainRunSummary:
    """Train DINOv2 multi-scale anomaly adapter with mandatory 1-epoch CU pre-flight guard."""
    normal_images = _load_normal_train_images(config, normal_train_images)
    seed_everything(config.seed)
    device = _resolve_device(config.device)

    model_cfg = DINOv2Config(
        backbone_mode=config.backbone_mode,
        image_size=config.image_size,
        adapter_channels=config.adapter_channels,
        freeze_backbone=True,
        seed=config.seed,
        device=config.device,
    )
    net = DINOv2AnomalyNet(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        net.trainable_parameters(),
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
        xb_all, mb_all, yb_all = _build_epoch_tensors(
            normal_images,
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

            optimizer.zero_grad(set_to_none=True)
            image_logits, mask_logits = net(xb)
            loss = compute_anomaly_loss(
                image_logits,
                mask_logits,
                yb,
                mb,
                hard_negative_ratio=config.hard_negative_ratio,
                focal_gamma=config.focal_gamma,
            )
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite training loss encountered: {loss_val}")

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
                phase_cap_cu=config.budget.p3_cap_cu,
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
        ckpt_path = config.checkpoint_dir / f"{config.category}_dinov2_adapter.pt"
        predictor = DINOv2DefectPredictor(config=model_cfg, net=net)
        checkpoint_sha256 = predictor.save_checkpoint(ckpt_path)
        checkpoint_path_str = str(ckpt_path)

    summary = TrainRunSummary(
        category=config.category,
        backbone_mode=config.backbone_mode,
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
        summary_path = config.checkpoint_dir / f"{config.category}_train_summary.json"
        _atomic_write_text(summary_path, summary.model_dump_json(indent=2) + "\n")

    return summary
