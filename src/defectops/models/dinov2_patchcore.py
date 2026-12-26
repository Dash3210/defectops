"""Frozen DINOv2 ViT-S/14 PatchCore coreset memory-bank detector for DefectOps."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, field_validator

from defectops.models.base import PredictionOutput
from defectops.models.baseline import _greedy_k_center_coreset, _validate_rgb_image
from defectops.models.dinov2_head import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _PATCH_SIZE,
    OfflineTinyViTBackbone,
    _IntermediateLayerBackbone,
    _reject_bool_input,
)

PatchCoreBackboneMode = Literal["dinov2_vits14", "offline_tiny_vit"]

_OFFLINE_EMBED_DIM: int = 64
_FIT_BATCH_SIZE: int = 16


def _resolve_device(requested: str) -> torch.device:
    normalized = requested.strip().lower()
    if not normalized:
        raise ValueError("device must not be empty")
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(requested.strip())
    except RuntimeError as exc:
        raise ValueError(f"Unsupported device: {requested!r}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return device


class DINOv2PatchCoreConfig(BaseModel):
    """Immutable configuration for frozen DINOv2 PatchCore anomaly detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backbone_mode: PatchCoreBackboneMode = "dinov2_vits14"
    image_size: int = Field(default=224, ge=28)
    coreset_ratio: float = Field(default=0.10, gt=0.0, le=1.0, allow_inf_nan=False)
    n_neighbors: int = Field(default=3, ge=1)
    top_k_ratio: float = Field(default=0.01, gt=0.0, le=1.0, allow_inf_nan=False)
    device: str = "cpu"
    seed: int = Field(default=42, ge=0)
    max_patches_per_image: int = Field(default=256, ge=1)

    @field_validator(
        "image_size",
        "coreset_ratio",
        "n_neighbors",
        "top_k_ratio",
        "seed",
        "max_patches_per_image",
        mode="before",
    )
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if value % _PATCH_SIZE != 0:
            raise ValueError(f"image_size ({value}) must be divisible by {_PATCH_SIZE}")
        return value

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("device must not be empty or whitespace")
        return value


class DINOv2PatchCore:
    """Frozen DINOv2 ViT-S/14 PatchCore detector with greedy k-center coreset memory bank.

    Image-level and pixel-level scores are raw k-NN Euclidean distances (non-negative and
    unbounded prior to downstream score calibration).
    """

    def __init__(self, config: DINOv2PatchCoreConfig | None = None) -> None:
        self.config = config if config is not None else DINOv2PatchCoreConfig()
        self._device = _resolve_device(self.config.device)

        with torch.random.fork_rng():
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)

            if self.config.backbone_mode == "offline_tiny_vit":
                backbone: nn.Module = OfflineTinyViTBackbone(
                    embed_dim=_OFFLINE_EMBED_DIM,
                    patch_size=_PATCH_SIZE,
                )
            elif self.config.backbone_mode == "dinov2_vits14":
                backbone = cast(
                    nn.Module,
                    torch.hub.load("facebookresearch/dinov2", "dinov2_vits14"),
                )
            else:  # pragma: no cover
                raise ValueError(f"Unsupported backbone_mode: {self.config.backbone_mode!r}")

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
        return "dinov2_patchcore"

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
        feature_backbone = cast(_IntermediateLayerBackbone, self._backbone)
        layers = feature_backbone.get_intermediate_layers(batch_tensor, n=2, reshape=True)
        if len(layers) != 2:
            raise RuntimeError(
                f"Expected 2 intermediate feature maps from backbone, got {len(layers)}"
            )

        combined = torch.cat((layers[0], layers[1]), dim=1)
        aggregated = F.avg_pool2d(combined, kernel_size=3, stride=1, padding=1)
        normalized = F.normalize(aggregated, p=2.0, dim=1, eps=1e-8)

        batch_size, channels, feat_h, feat_w = normalized.shape
        patches = normalized.permute(0, 2, 3, 1).reshape(
            batch_size, feat_h * feat_w, channels
        )
        return patches, feat_h, feat_w

    def fit(self, normal_images: Sequence[np.ndarray]) -> DINOv2PatchCore:
        """Populate the coreset memory bank from normal-only (H, W, 3) uint8 RGB images."""
        if not normal_images:
            raise ValueError("normal_images must not be empty")
        for img in normal_images:
            _validate_rgb_image(img)

        rng = np.random.Generator(np.random.PCG64(self.config.seed))
        patch_chunks: list[np.ndarray] = []

        for start_idx in range(0, len(normal_images), _FIT_BATCH_SIZE):
            batch_imgs = normal_images[start_idx : start_idx + _FIT_BATCH_SIZE]
            stacked = torch.cat([self._preprocess_rgb(img) for img in batch_imgs], dim=0)
            patch_tensor, _, _ = self._extract_patch_embeddings(stacked)
            batch_np = patch_tensor.detach().cpu().numpy().astype(np.float32, copy=False)

            for img_idx in range(batch_np.shape[0]):
                img_patches = batch_np[img_idx]
                if img_patches.shape[0] > self.config.max_patches_per_image:
                    chosen = rng.choice(
                        img_patches.shape[0],
                        size=self.config.max_patches_per_image,
                        replace=False,
                    )
                    chosen.sort()
                    img_patches = img_patches[chosen]
                patch_chunks.append(img_patches)

        all_patches = np.ascontiguousarray(np.concatenate(patch_chunks, axis=0), dtype=np.float32)
        coreset_np = _greedy_k_center_coreset(
            all_patches,
            coreset_ratio=self.config.coreset_ratio,
            seed=self.config.seed,
        )
        self._coreset = torch.from_numpy(coreset_np).to(self._device)
        return self

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        """Compute raw k-NN anomaly score and pixel-level heatmap for a single RGB image."""
        if self._coreset is None:
            raise RuntimeError("Model must be fitted via fit() before calling predict()")
        _validate_rgb_image(rgb)

        orig_h, orig_w = rgb.shape[:2]
        start = time.perf_counter()

        with torch.no_grad():
            tensor = self._preprocess_rgb(rgb)
            patch_tensor, feat_h, feat_w = self._extract_patch_embeddings(tensor)
            patches = patch_tensor.squeeze(0)  # (Hp * Wp, C)

            coreset_size = int(self._coreset.shape[0])
            effective_k = min(self.config.n_neighbors, coreset_size)
            dists = torch.cdist(
                patches,
                self._coreset,
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            topk_dists, _ = torch.topk(dists, k=effective_k, dim=1, largest=False)
            patch_scores = topk_dists.mean(dim=1)

            score_grid = patch_scores.reshape(1, 1, feat_h, feat_w)
            upsampled = F.interpolate(
                score_grid, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            ).clamp_min(0.0)

            flat_spatial = upsampled.reshape(-1)
            total_pixels = int(flat_spatial.numel())
            top_k_count = min(
                total_pixels,
                max(1, int(round(total_pixels * self.config.top_k_ratio))),
            )
            image_score = float(
                torch.topk(flat_spatial, k=top_k_count, largest=True).values.mean().item()
            )
            anomaly_map = (
                upsampled.squeeze(0)
                .squeeze(0)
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
                "backbone_mode": self.config.backbone_mode,
                "coreset_size": coreset_size,
                "n_neighbors": effective_k,
                "image_size": self.config.image_size,
                "top_k_ratio": self.config.top_k_ratio,
            },
        )

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[PredictionOutput]:
        """Predict anomaly scores and heatmaps for a sequence of RGB images."""
        if self._coreset is None:
            raise RuntimeError("Model must be fitted via fit() before calling predict_batch()")
        return [self.predict(img) for img in images]
