"""PyTorch end-to-end smoke training harness for Phase 0 verification."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict

from defectops.train.config import TrainConfig, estimate_from_smoke, seed_everything

_DEFAULT_SMOKE_SPECS: tuple[tuple[str, str, int, int], ...] = (
    ("pcb_micro", "train", 0, 0),
    ("pcb_micro", "test", 2, 1),
    ("metal_nut", "train", 0, 0),
    ("metal_nut", "test", 2, 1),
    ("tile_surface", "train", 0, 0),
    ("tile_surface", "test", 2, 1),
    ("pcb_micro", "val", 0, 0),
    ("metal_nut", "val", 2, 1),
)


class SmokeTrainResult(BaseModel):
    """Immutable telemetry and verification summary from a smoke training run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: str
    torch_version: str
    cuda_available: bool
    seed: int
    epochs: int
    num_samples: int
    input_shape: tuple[int, int, int, int]
    output_mask_shape: tuple[int, int, int, int]
    output_score_shape: tuple[int, int]
    initial_loss: float
    final_loss: float
    loss_finite: bool
    weights_updated: bool
    runtime_sec: float
    step_time_sec: float
    colab_l4_projected_10ep_cu: float
    weights_sha256: str


class TinyDefectSmokeNet(nn.Module):
    """Compact encoder-decoder producing image-level and pixel-level logits."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.image_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 1),
        )
        self.mask_decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass returning ``(image_logits, mask_logits)``."""
        features = self.encoder(x)
        image_logits = self.image_head(features)
        mask_logits = self.mask_decoder(features)
        return image_logits, mask_logits


def resolve_device(requested: Literal["auto", "cuda", "cpu"]) -> torch.device:
    """Resolve target torch device, failing loudly if CUDA is requested but absent."""
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {requested!r}")


def _default_smoke_samples(
    image_size: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    from defectops.data.fixtures import generate_sample_arrays

    generated: list[tuple[np.ndarray, np.ndarray, int]] = []
    for category, split, index, label in _DEFAULT_SMOKE_SPECS:
        rgb, mask, _ = generate_sample_arrays(
            category=category,
            split=split,
            index=index,
            label=label,
            seed=seed,
            image_size=image_size,
        )
        generated.append((rgb, mask, label))
    return generated


def _prepare_tensors(
    samples: Sequence[tuple[np.ndarray, np.ndarray, int]],
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not samples:
        raise ValueError("samples must not be empty")

    image_tensors: list[torch.Tensor] = []
    mask_tensors: list[torch.Tensor] = []
    label_values: list[list[float]] = []

    for rgb, mask, label in samples:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {rgb.shape}")
        rgb_float = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0)
        if img_t.shape[-2:] != (image_size, image_size):
            img_t = F.interpolate(
                img_t, size=(image_size, image_size), mode="bilinear", align_corners=False
            )

        mask_2d = mask[:, :, 0] if mask.ndim == 3 else mask
        if mask_2d.ndim != 2:
            raise ValueError(f"Expected 2D mask (H, W), got {mask.shape}")
        mask_bin = np.ascontiguousarray((mask_2d > 0).astype(np.float32))
        mask_t = torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0)
        if mask_t.shape[-2:] != (image_size, image_size):
            mask_t = F.interpolate(mask_t, size=(image_size, image_size), mode="nearest")

        image_tensors.append(img_t)
        mask_tensors.append(mask_t)
        label_values.append([1.0 if label else 0.0])

    return (
        torch.cat(image_tensors, dim=0),
        torch.cat(mask_tensors, dim=0),
        torch.tensor(label_values, dtype=torch.float32),
    )


def _compute_weights_sha256(model: nn.Module) -> str:
    hasher = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state.keys()):
        tensor_cpu = state[name].detach().cpu().contiguous().to(torch.float32)
        hasher.update(name.encode("utf-8"))
        hasher.update(tensor_cpu.numpy().tobytes())
    return hasher.hexdigest()


def run_smoke_train(
    config: TrainConfig,
    samples: Sequence[tuple[np.ndarray, np.ndarray, int]] | None = None,
) -> SmokeTrainResult:
    """Execute a deterministic PyTorch smoke training loop and return telemetry."""
    seed_everything(config.seed)
    device = resolve_device(config.device)

    resolved_samples = (
        list(samples)
        if samples is not None
        else _default_smoke_samples(config.image_size, config.seed)
    )
    images, masks, labels = _prepare_tensors(resolved_samples, config.image_size)
    num_samples = images.shape[0]

    model = TinyDefectSmokeNet().to(device)
    initial_params = [param.detach().cpu().clone() for param in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    initial_loss: float | None = None
    input_shape: tuple[int, int, int, int] | None = None
    output_mask_shape: tuple[int, int, int, int] | None = None
    output_score_shape: tuple[int, int] | None = None
    last_xb: torch.Tensor | None = None
    last_yb_mask: torch.Tensor | None = None
    last_yb_label: torch.Tensor | None = None

    model.train()
    start_time = time.perf_counter()
    for _ in range(config.epochs):
        for batch_start in range(0, num_samples, config.batch_size):
            batch_end = min(batch_start + config.batch_size, num_samples)
            xb = images[batch_start:batch_end].to(device)
            yb_mask = masks[batch_start:batch_end].to(device)
            yb_label = labels[batch_start:batch_end].to(device)

            optimizer.zero_grad(set_to_none=True)
            image_logits, mask_logits = model(xb)
            loss = criterion(image_logits, yb_label) + criterion(mask_logits, yb_mask)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite smoke training loss encountered: {loss_val}")

            if initial_loss is None:
                initial_loss = loss_val
                input_shape = (
                    int(xb.shape[0]),
                    int(xb.shape[1]),
                    int(xb.shape[2]),
                    int(xb.shape[3]),
                )
                output_mask_shape = (
                    int(mask_logits.shape[0]),
                    int(mask_logits.shape[1]),
                    int(mask_logits.shape[2]),
                    int(mask_logits.shape[3]),
                )
                output_score_shape = (
                    int(image_logits.shape[0]),
                    int(image_logits.shape[1]),
                )

            last_xb = xb
            last_yb_mask = yb_mask
            last_yb_label = yb_label
            loss.backward()
            optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime_sec = max(1e-9, time.perf_counter() - start_time)

    assert initial_loss is not None
    assert input_shape is not None
    assert output_mask_shape is not None
    assert output_score_shape is not None
    assert last_xb is not None
    assert last_yb_mask is not None
    assert last_yb_label is not None

    model.eval()
    with torch.no_grad():
        final_image_logits, final_mask_logits = model(last_xb)
        final_loss = float(
            (
                criterion(final_image_logits, last_yb_label)
                + criterion(final_mask_logits, last_yb_mask)
            ).item()
        )
    if not math.isfinite(final_loss):
        raise RuntimeError(f"Non-finite post-step smoke loss encountered: {final_loss}")

    steps_per_epoch = max(1, math.ceil(num_samples / config.batch_size))
    total_steps = config.epochs * steps_per_epoch
    step_time_sec = runtime_sec / total_steps

    weights_updated = any(
        not torch.equal(p0, p1.detach().cpu())
        for p0, p1 in zip(initial_params, model.parameters(), strict=True)
    )
    weights_sha256 = _compute_weights_sha256(model)
    projected_cu = estimate_from_smoke(
        step_time_sec=step_time_sec,
        steps_per_epoch=steps_per_epoch,
        epochs=10,
        hardware="colab_l4",
        budget=config.budget,
        enforce=False,
    ).estimated_cu

    return SmokeTrainResult(
        device=str(device),
        torch_version=str(torch.__version__),
        cuda_available=bool(torch.cuda.is_available()),
        seed=config.seed,
        epochs=config.epochs,
        num_samples=num_samples,
        input_shape=input_shape,
        output_mask_shape=output_mask_shape,
        output_score_shape=output_score_shape,
        initial_loss=initial_loss,
        final_loss=final_loss,
        loss_finite=True,
        weights_updated=weights_updated,
        runtime_sec=runtime_sec,
        step_time_sec=step_time_sec,
        colab_l4_projected_10ep_cu=projected_cu,
        weights_sha256=weights_sha256,
    )
