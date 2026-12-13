"""ResNet-18 multi-scale PatchCore baseline for surface-defect anomaly detection."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, field_validator
from torchvision.models import ResNet18_Weights, resnet18

from defectops.models.base import PredictionOutput

_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _reject_bool_input(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for numeric fields")
    return value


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


def _validate_rgb_image(rgb: np.ndarray) -> None:
    if not isinstance(rgb, np.ndarray):
        raise ValueError(f"rgb must be a numpy.ndarray, got {type(rgb).__name__}")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
        raise ValueError(f"rgb must have shape (H, W, 3) with H, W > 0, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"rgb must have dtype uint8, got {rgb.dtype}")


def _greedy_k_center_coreset(
    patches: np.ndarray,
    coreset_ratio: float,
    seed: int,
) -> np.ndarray:
    """Select deterministic greedy k-center coreset rows from (N_patches, D) float32 array."""
    n_patches = patches.shape[0]
    target_size = min(n_patches, max(1, int(round(n_patches * coreset_ratio))))

    rng = np.random.Generator(np.random.PCG64(seed))
    start_idx = int(rng.integers(0, n_patches))

    selected_indices = np.empty(target_size, dtype=np.int64)
    selected_indices[0] = start_idx

    min_sq_dist = np.full(n_patches, np.inf, dtype=np.float32)
    min_sq_dist[start_idx] = -1.0
    last_idx = start_idx

    for step in range(1, target_size):
        diff = patches - patches[last_idx]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_sq_dist, dist_sq, out=min_sq_dist)
        min_sq_dist[last_idx] = -1.0
        next_idx = int(np.argmax(min_sq_dist))
        selected_indices[step] = next_idx
        last_idx = next_idx

    return np.ascontiguousarray(patches[selected_indices], dtype=np.float32)


class PatchCoreConfig(BaseModel):
    """Immutable configuration for ResNet-18 PatchCore anomaly detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image_size: int = Field(default=256, ge=32)
    coreset_ratio: float = Field(default=0.10, gt=0.0, le=1.0, allow_inf_nan=False)
    k_neighbors: int = Field(default=3, ge=1)
    seed: int = Field(default=42, ge=0)
    pretrained: bool = False
    device: Literal["auto", "cuda", "cpu"] = "cpu"

    @field_validator("image_size", "coreset_ratio", "k_neighbors", "seed", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError(f"image_size ({value}) must be divisible by 8")
        return value


class ResNet18PatchCore:
    """Multi-scale ResNet-18 PatchCore baseline with deterministic coreset memory bank."""

    def __init__(self, config: PatchCoreConfig | None = None) -> None:
        self.config = config if config is not None else PatchCoreConfig()
        self._device = _resolve_device(self.config.device)

        if self.config.pretrained:
            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            with torch.random.fork_rng():
                torch.manual_seed(self.config.seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(self.config.seed)
                backbone = resnet18(weights=None)

        for param in backbone.parameters():
            param.requires_grad_(False)
        backbone.eval()
        backbone.to(self._device)
        self._backbone = backbone

        self._mean = torch.tensor(
            _IMAGENET_MEAN, dtype=torch.float32, device=self._device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            _IMAGENET_STD, dtype=torch.float32, device=self._device
        ).view(1, 3, 1, 1)
        self._coreset: torch.Tensor | None = None

    @property
    def model_name(self) -> str:
        """Canonical model family identifier."""
        return "baseline_resnet18_patchcore"

    @property
    def variant(self) -> str:
        """Runtime precision variant."""
        return "fp32"

    @property
    def is_fitted(self) -> bool:
        """Whether the coreset memory bank has been populated via fit()."""
        return self._coreset is not None

    def _preprocess_rgb(self, rgb: np.ndarray) -> torch.Tensor:
        rgb_float = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0).to(self._device)
        target_hw = (self.config.image_size, self.config.image_size)
        if tensor.shape[-2:] != target_hw:
            tensor = F.interpolate(
                tensor, size=target_hw, mode="bilinear", align_corners=False
            )
        return (tensor - self._mean) / self._std

    @torch.no_grad()
    def _extract_patch_embeddings(
        self, batch_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, int, int]:
        x = self._backbone.conv1(batch_tensor)
        x = self._backbone.bn1(x)
        x = self._backbone.relu(x)
        x = self._backbone.maxpool(x)
        x = self._backbone.layer1(x)
        feat2 = self._backbone.layer2(x)
        feat3 = self._backbone.layer3(feat2)

        feat3_up = F.interpolate(
            feat3, size=feat2.shape[-2:], mode="bilinear", align_corners=False
        )
        combined = torch.cat((feat2, feat3_up), dim=1)
        aggregated = F.avg_pool2d(combined, kernel_size=3, stride=1, padding=1)
        normalized = F.normalize(aggregated, p=2.0, dim=1, eps=1e-8)

        batch_size, channels, feat_h, feat_w = normalized.shape
        patches = normalized.permute(0, 2, 3, 1).reshape(
            batch_size, feat_h * feat_w, channels
        )
        return patches, feat_h, feat_w

    def fit(self, normal_images: Sequence[np.ndarray]) -> ResNet18PatchCore:
        """Populate the coreset memory bank from normal-only (H, W, 3) uint8 RGB images."""
        if not normal_images:
            raise ValueError("normal_images must not be empty")
        for img in normal_images:
            _validate_rgb_image(img)

        batches = [self._preprocess_rgb(img) for img in normal_images]
        stacked = torch.cat(batches, dim=0)
        patch_tensor, _, _ = self._extract_patch_embeddings(stacked)
        all_patches = (
            patch_tensor.reshape(-1, patch_tensor.shape[-1])
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )

        coreset_np = _greedy_k_center_coreset(
            all_patches,
            coreset_ratio=self.config.coreset_ratio,
            seed=self.config.seed,
        )
        self._coreset = torch.from_numpy(coreset_np).to(self._device)
        return self

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        """Compute image anomaly score and pixel-level heatmap for a single RGB image."""
        if self._coreset is None:
            raise RuntimeError("Model must be fitted via fit() before calling predict()")
        _validate_rgb_image(rgb)

        orig_h, orig_w = rgb.shape[:2]
        start = time.perf_counter()

        with torch.no_grad():
            tensor = self._preprocess_rgb(rgb)
            patch_tensor, feat_h, feat_w = self._extract_patch_embeddings(tensor)
            patches = patch_tensor.squeeze(0)  # (H_f * W_f, 384)

            coreset_size = int(self._coreset.shape[0])
            effective_k = min(self.config.k_neighbors, coreset_size)
            dists = torch.cdist(
                patches,
                self._coreset,
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            topk_dists, _ = torch.topk(dists, k=effective_k, dim=1, largest=False)
            patch_scores = topk_dists.mean(dim=1)

            image_score = float(patch_scores.max().item())
            score_grid = patch_scores.reshape(1, 1, feat_h, feat_w)
            upsampled = F.interpolate(
                score_grid, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
            anomaly_map = (
                upsampled.squeeze(0)
                .squeeze(0)
                .clamp_min(0.0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )

        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return PredictionOutput(
            image_score=image_score,
            anomaly_map=np.ascontiguousarray(anomaly_map, dtype=np.float32),
            model_name=self.model_name,
            variant=self.variant,
            latency_ms=latency_ms,
            metadata={
                "coreset_size": coreset_size,
                "k_neighbors": effective_k,
                "image_size": self.config.image_size,
            },
        )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        """Predict anomaly scores and heatmaps for a sequence of RGB images."""
        if self._coreset is None:
            raise RuntimeError("Model must be fitted via fit() before calling predict_batch()")
        return [self.predict(img) for img in images]
