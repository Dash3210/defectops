"""Frozen DINOv2 ViT-S/14 backbone with trainable multi-scale anomaly adapter head."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from defectops.models.base import PredictionOutput

BackboneMode = Literal["offline_tiny_vit", "dinov2_vits14"]

_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
_PATCH_SIZE: int = 14
_DINOV2_VITS14_EMBED_DIM: int = 384
_CHECKPOINT_FORMAT_VERSION: int = 1


def _reject_bool_input(value: Any) -> Any:
    if isinstance(value, bool | np.bool_):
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


def _pick_group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1  # pragma: no cover


def _pick_head_count(embed_dim: int) -> int:
    for heads in (8, 6, 4, 2, 1):
        if embed_dim % heads == 0:
            return heads
    return 1  # pragma: no cover


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _IntermediateLayerBackbone(Protocol):
    """Protocol matching DINOv2's intermediate patch-token extraction interface."""

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: int = 2,
        reshape: bool = True,
    ) -> Sequence[torch.Tensor]: ...


class DINOv2Config(BaseModel):
    """Immutable configuration for DINOv2 frozen-backbone anomaly detection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backbone_mode: BackboneMode = "offline_tiny_vit"
    image_size: int = Field(default=224, ge=56)
    embed_dim: int = Field(default=64, ge=16)
    adapter_channels: int = Field(default=64, ge=16)
    freeze_backbone: bool = True
    seed: int = Field(default=42, ge=0)
    device: Literal["auto", "cuda", "cpu"] = "cpu"
    model_name: str = "dinov2_patch_adapter"

    @field_validator("image_size", "embed_dim", "adapter_channels", "seed", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool_input(value)

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, value: int) -> int:
        if value % _PATCH_SIZE != 0:
            raise ValueError(f"image_size ({value}) must be divisible by {_PATCH_SIZE}")
        return value

    @field_validator("model_name")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model_name must not be empty or whitespace")
        return value

    @model_validator(mode="after")
    def _sync_dinov2_embed_dim(self) -> DINOv2Config:
        if self.backbone_mode == "dinov2_vits14" and self.embed_dim != _DINOV2_VITS14_EMBED_DIM:
            object.__setattr__(self, "embed_dim", _DINOV2_VITS14_EMBED_DIM)
        return self


class _TinyTransformerBlock(nn.Module):
    """Lightweight pre-norm self-attention + MLP block for patch tokens."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=_pick_head_count(embed_dim),
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(tokens)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attn_out
        return tokens + self.mlp(self.norm2(tokens))


class OfflineTinyViTBackbone(nn.Module):
    """Deterministic lightweight patch-14 ViT exposing DINOv2's intermediate-layer API."""

    def __init__(self, embed_dim: int = 64, patch_size: int = _PATCH_SIZE) -> None:
        super().__init__()
        if isinstance(embed_dim, bool | np.bool_) or embed_dim < 16:
            raise ValueError(f"embed_dim must be an integer >= 16, got {embed_dim!r}")
        if isinstance(patch_size, bool | np.bool_) or patch_size < 1:
            raise ValueError(f"patch_size must be an integer >= 1, got {patch_size!r}")

        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_conv = nn.Conv2d(
            embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim
        )
        self.blocks = nn.ModuleList([_TinyTransformerBlock(embed_dim) for _ in range(2)])
        self.norm = nn.LayerNorm(embed_dim)

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: int = 2,
        reshape: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """Extract the last ``n`` block representations, optionally reshaped to (B, C, Hp, Wp)."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected input tensor shape (B, 3, H, W), got {tuple(x.shape)}")
        height, width = int(x.shape[2]), int(x.shape[3])
        if (
            height < self.patch_size
            or width < self.patch_size
            or height % self.patch_size != 0
            or width % self.patch_size != 0
        ):
            raise ValueError(
                f"Input spatial dimensions {(height, width)} must be >= {self.patch_size} "
                f"and divisible by {self.patch_size}"
            )
        if isinstance(n, bool | np.bool_) or n < 1 or n > len(self.blocks):
            raise ValueError(f"n must be in [1, {len(self.blocks)}], got {n!r}")

        patch_map = self.patch_embed(x)
        patch_map = patch_map + self.pos_conv(patch_map)
        batch_size, channels, hp, wp = patch_map.shape
        tokens = patch_map.flatten(2).transpose(1, 2)  # (B, Hp * Wp, C)

        layer_outputs: list[torch.Tensor] = []
        for block in self.blocks:
            tokens = block(tokens)
            layer_outputs.append(self.norm(tokens))

        selected = layer_outputs[-n:]
        if not reshape:
            return tuple(out.contiguous() for out in selected)
        return tuple(
            out.transpose(1, 2).reshape(batch_size, channels, hp, wp).contiguous()
            for out in selected
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return final spatial patch feature map ``(B, embed_dim, H // patch, W // patch)``."""
        return self.get_intermediate_layers(x, n=1, reshape=True)[-1]


class MultiScaleAnomalyAdapter(nn.Module):
    """Trainable multi-scale FPN-style adapter predicting image and pixel anomaly logits."""

    def __init__(self, in_channels: int, adapter_channels: int = 64) -> None:
        super().__init__()
        if isinstance(in_channels, bool | np.bool_) or in_channels < 16:
            raise ValueError(f"in_channels must be >= 16, got {in_channels!r}")
        if isinstance(adapter_channels, bool | np.bool_) or adapter_channels < 16:
            raise ValueError(f"adapter_channels must be >= 16, got {adapter_channels!r}")

        groups = _pick_group_count(adapter_channels)
        mid_channels = max(8, adapter_channels // 2)
        mid_groups = _pick_group_count(mid_channels)
        low_channels = max(4, adapter_channels // 4)

        self.in_channels = in_channels
        self.adapter_channels = adapter_channels

        self.proj_mid = nn.Sequential(
            nn.Conv2d(in_channels, adapter_channels, kernel_size=1),
            nn.GroupNorm(groups, adapter_channels),
            nn.GELU(),
        )
        self.proj_last = nn.Sequential(
            nn.Conv2d(in_channels, adapter_channels, kernel_size=1),
            nn.GroupNorm(groups, adapter_channels),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(adapter_channels * 2, adapter_channels, kernel_size=1),
            nn.GroupNorm(groups, adapter_channels),
            nn.GELU(),
        )

        # 3x3 residual refinement block
        self.refine_conv1 = nn.Conv2d(adapter_channels, adapter_channels, kernel_size=3, padding=1)
        self.refine_norm1 = nn.GroupNorm(groups, adapter_channels)
        self.refine_conv2 = nn.Conv2d(adapter_channels, adapter_channels, kernel_size=3, padding=1)
        self.refine_norm2 = nn.GroupNorm(groups, adapter_channels)

        # Progressive upsampling mask decoder
        self.decoder_stage1 = nn.Sequential(
            nn.Conv2d(adapter_channels, mid_channels, kernel_size=3, padding=1),
            nn.GroupNorm(mid_groups, mid_channels),
            nn.GELU(),
        )
        self.decoder_stage2 = nn.Sequential(
            nn.Conv2d(mid_channels, low_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(low_channels, 1, kernel_size=1),
        )

        # Image-level head combining max-pool, top-k mean, and global average pool
        self.image_head = nn.Sequential(
            nn.Linear(adapter_channels * 3, adapter_channels),
            nn.GELU(),
            nn.Linear(adapter_channels, 1),
        )

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor],
        output_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse two spatial patch maps and decode ``(image_logits, mask_logits)``."""
        if len(features) != 2:
            raise ValueError(f"Expected exactly 2 feature maps, got {len(features)}")
        f_mid, f_last = features
        if f_mid.ndim != 4 or f_last.ndim != 4:
            raise ValueError("Feature maps must be 4D tensors of shape (B, C, Hp, Wp)")
        if f_mid.shape != f_last.shape or f_mid.shape[1] != self.in_channels:
            raise ValueError(
                f"Feature map shapes {tuple(f_mid.shape)} and {tuple(f_last.shape)} "
                f"must match and have {self.in_channels} channels"
            )
        out_h, out_w = output_size
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"output_size must have positive dimensions, got {output_size}")

        projected = torch.cat((self.proj_mid(f_mid), self.proj_last(f_last)), dim=1)
        fused = self.fuse(projected)

        residual = self.refine_norm1(self.refine_conv1(fused))
        residual = F.gelu(residual)
        residual = self.refine_norm2(self.refine_conv2(residual))
        refined = F.gelu(fused + residual)

        # Image-level aggregation sensitive to small localized anomalies
        batch_size, channels, hp, wp = refined.shape
        max_pool = F.adaptive_max_pool2d(refined, 1).flatten(1)
        avg_pool = F.adaptive_avg_pool2d(refined, 1).flatten(1)
        flat_spatial = refined.reshape(batch_size, channels, hp * wp)
        topk_count = max(1, min(4, hp * wp))
        topk_pool = torch.topk(flat_spatial, k=topk_count, dim=-1).values.mean(dim=-1)
        image_features = torch.cat((max_pool, topk_pool, avg_pool), dim=1)
        image_logits = self.image_head(image_features)

        # Upsampling spatial decoder to (out_h, out_w)
        dec = F.interpolate(refined, scale_factor=2.0, mode="bilinear", align_corners=False)
        dec = self.decoder_stage1(dec)
        dec = F.interpolate(dec, size=(out_h, out_w), mode="bilinear", align_corners=False)
        mask_logits = self.decoder_stage2(dec)

        return image_logits, mask_logits


class DINOv2AnomalyNet(nn.Module):
    """Combines a DINOv2/offline ViT backbone with a trainable multi-scale anomaly adapter."""

    def __init__(self, config: DINOv2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else DINOv2Config()

        with torch.random.fork_rng():
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)

            if self.config.backbone_mode == "offline_tiny_vit":
                backbone: nn.Module = OfflineTinyViTBackbone(
                    embed_dim=self.config.embed_dim,
                    patch_size=_PATCH_SIZE,
                )
            elif self.config.backbone_mode == "dinov2_vits14":
                backbone = cast(
                    nn.Module,
                    torch.hub.load("facebookresearch/dinov2", "dinov2_vits14"),
                )
            else:  # pragma: no cover
                raise ValueError(f"Unsupported backbone_mode: {self.config.backbone_mode!r}")

            adapter = MultiScaleAnomalyAdapter(
                in_channels=self.config.embed_dim,
                adapter_channels=self.config.adapter_channels,
            )

        self.backbone = backbone
        self.adapter = adapter

        if self.config.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True) -> DINOv2AnomalyNet:
        """Set training mode while keeping a frozen backbone locked in eval mode."""
        super().train(mode)
        if self.config.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(image_logits[B, 1], mask_logits[B, 1, H, W])`` from normalized BCHW input."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected input tensor shape (B, 3, H, W), got {tuple(x.shape)}")
        height, width = int(x.shape[2]), int(x.shape[3])
        if (
            height < _PATCH_SIZE
            or width < _PATCH_SIZE
            or height % _PATCH_SIZE != 0
            or width % _PATCH_SIZE != 0
        ):
            raise ValueError(
                f"Input spatial dimensions {(height, width)} must be >= {_PATCH_SIZE} "
                f"and divisible by {_PATCH_SIZE}"
            )

        feature_backbone = cast(_IntermediateLayerBackbone, self.backbone)
        if self.config.freeze_backbone:
            with torch.no_grad():
                layers = feature_backbone.get_intermediate_layers(x, n=2, reshape=True)
        else:
            layers = feature_backbone.get_intermediate_layers(x, n=2, reshape=True)

        if len(layers) != 2:
            raise RuntimeError(
                f"Expected 2 intermediate feature maps from backbone, got {len(layers)}"
            )
        return self.adapter((layers[0], layers[1]), output_size=(height, width))

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Return a detached CPU copy of ONLY the trainable adapter weights."""
        return {k: v.detach().cpu().clone() for k, v in self.adapter.state_dict().items()}

    def load_adapter_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load adapter weights strictly without touching backbone weights."""
        self.adapter.load_state_dict(state, strict=True)

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return strictly the parameters with ``requires_grad=True``."""
        return [param for param in self.parameters() if param.requires_grad]


class DINOv2DefectPredictor:
    """``DefectPredictor`` implementation wrapping ``DINOv2AnomalyNet``."""

    def __init__(
        self,
        config: DINOv2Config | None = None,
        net: DINOv2AnomalyNet | None = None,
    ) -> None:
        if net is not None and config is not None and net.config != config:
            raise ValueError("Provided net.config does not match config")
        resolved_cfg = (
            config if config is not None else (net.config if net is not None else DINOv2Config())
        )
        self.config = resolved_cfg
        self._device = _resolve_device(self.config.device)
        self._net = (net if net is not None else DINOv2AnomalyNet(self.config)).to(self._device)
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
    def net(self) -> DINOv2AnomalyNet:
        """Underlying ``DINOv2AnomalyNet`` module."""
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
                "backbone_mode": self.config.backbone_mode,
                "image_size": self.config.image_size,
                "embed_dim": self.config.embed_dim,
                "adapter_channels": self.config.adapter_channels,
            },
        )

    def predict(self, rgb: np.ndarray) -> PredictionOutput:
        """Compute calibrated image score and ``(H, W)`` float32 anomaly map for one RGB image."""
        _validate_rgb_image(rgb)
        orig_h, orig_w = rgb.shape[:2]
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
        """Atomically save adapter weights + config JSON and return the file SHA-256 hex digest."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")

        payload: dict[str, Any] = {
            "format_version": _CHECKPOINT_FORMAT_VERSION,
            "config_json": self.config.model_dump_json(),
            "adapter_state_dict": self._net.adapter_state_dict(),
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
    ) -> DINOv2DefectPredictor:
        """Load adapter weights and config safely using ``weights_only=True``."""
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
        adapter_state = payload.get("adapter_state_dict")
        if not isinstance(config_json, str) or not isinstance(adapter_state, Mapping):
            raise ValueError("Checkpoint missing valid 'config_json' or 'adapter_state_dict'")

        base_config = DINOv2Config.model_validate_json(config_json)
        resolved_config = DINOv2Config.model_validate(
            {**base_config.model_dump(), "device": device}
        )
        net = DINOv2AnomalyNet(resolved_config)
        net.load_adapter_state_dict(adapter_state)
        return cls(config=resolved_config, net=net)
