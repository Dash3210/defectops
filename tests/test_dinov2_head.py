"""Tests for DINOv2 frozen-backbone multi-scale anomaly adapter head."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from defectops.data.fixtures import generate_sample_arrays
from defectops.models.base import DefectPredictor
from defectops.models.dinov2_head import (
    DINOv2AnomalyNet,
    DINOv2Config,
    DINOv2DefectPredictor,
    MultiScaleAnomalyAdapter,
    OfflineTinyViTBackbone,
)


def test_dinov2_config_validation_and_defaults() -> None:
    """DINOv2Config validates defaults, bounds, divisibility by 14, bools, and dinov2 dim."""
    cfg = DINOv2Config()
    assert cfg.backbone_mode == "offline_tiny_vit"
    assert cfg.image_size == 224
    assert cfg.embed_dim == 64
    assert cfg.adapter_channels == 64
    assert cfg.freeze_backbone is True
    assert cfg.seed == 42
    assert cfg.device == "cpu"
    assert cfg.model_name == "dinov2_patch_adapter"

    with pytest.raises(ValidationError):
        cfg.seed = 99

    with pytest.raises(ValidationError):
        DINOv2Config.model_validate({"unknown_field": 1})

    dino_cfg = DINOv2Config(backbone_mode="dinov2_vits14")
    assert dino_cfg.embed_dim == 384

    dino_override = DINOv2Config(backbone_mode="dinov2_vits14", embed_dim=128)
    assert dino_override.embed_dim == 384

    for bad_kwargs in (
        {"image_size": 42},
        {"image_size": 100},
        {"image_size": 256},
        {"image_size": True},
        {"image_size": np.bool_(True)},
        {"embed_dim": 8},
        {"embed_dim": False},
        {"embed_dim": np.bool_(False)},
        {"adapter_channels": 8},
        {"adapter_channels": True},
        {"adapter_channels": np.bool_(True)},
        {"seed": -1},
        {"seed": True},
        {"seed": np.bool_(True)},
        {"model_name": "   "},
        {"backbone_mode": "invalid_mode"},
    ):
        with pytest.raises(ValidationError):
            DINOv2Config(**bad_kwargs)


def test_offline_tiny_vit_backbone_intermediate_layers() -> None:
    """OfflineTinyViTBackbone exposes DINOv2-compatible get_intermediate_layers."""
    backbone = OfflineTinyViTBackbone(embed_dim=64)
    x_square = torch.randn(2, 3, 224, 224)
    feats = backbone.get_intermediate_layers(x_square, n=2, reshape=True)

    assert isinstance(feats, tuple)
    assert len(feats) == 2
    for feat in feats:
        assert feat.shape == (2, 64, 16, 16)
        assert torch.isfinite(feat).all()

    x_rect = torch.randn(1, 3, 112, 168)
    feats_rect = backbone.get_intermediate_layers(x_rect, n=2, reshape=True)
    assert len(feats_rect) == 2
    assert feats_rect[0].shape == (1, 64, 8, 12)
    assert feats_rect[1].shape == (1, 64, 8, 12)

    tokens = backbone.get_intermediate_layers(x_rect, n=1, reshape=False)
    assert len(tokens) == 1
    assert tokens[0].shape == (1, 96, 64)

    last_out = backbone(x_rect)
    assert last_out.shape == (1, 64, 8, 12)

    with pytest.raises(ValueError):
        backbone.get_intermediate_layers(torch.randn(1, 3, 100, 100), n=2, reshape=True)
    with pytest.raises(ValueError):
        backbone.get_intermediate_layers(x_rect, n=3, reshape=True)
    with pytest.raises(ValueError):
        backbone.get_intermediate_layers(torch.randn(3, 112, 112), n=2, reshape=True)
    with pytest.raises(ValueError):
        OfflineTinyViTBackbone(embed_dim=8)
    with pytest.raises(ValueError):
        OfflineTinyViTBackbone(patch_size=0)


def test_dinov2_anomaly_net_forward_and_gradient_flow() -> None:
    """DINOv2AnomalyNet emits (B, 1) and (B, 1, H, W) and isolates gradients to adapter."""
    cfg = DINOv2Config(
        backbone_mode="offline_tiny_vit",
        image_size=112,
        embed_dim=48,
        adapter_channels=32,
        freeze_backbone=True,
        seed=7,
    )
    net = DINOv2AnomalyNet(cfg)
    net.train()
    assert net.backbone.training is False

    x = torch.randn(2, 3, 112, 112)
    image_logits, mask_logits = net(x)
    assert image_logits.shape == (2, 1)
    assert mask_logits.shape == (2, 1, 112, 112)
    assert torch.isfinite(image_logits).all()
    assert torch.isfinite(mask_logits).all()

    trainable = net.trainable_parameters()
    adapter_params = list(net.adapter.parameters())
    assert len(trainable) == len(adapter_params)
    assert all(p.requires_grad for p in trainable)
    assert all(not p.requires_grad for p in net.backbone.parameters())

    loss = image_logits.sum() + mask_logits.sum()
    loss.backward()

    for name, param in net.backbone.named_parameters():
        assert param.grad is None, f"Frozen backbone param {name} unexpectedly received grad"

    for name, param in net.adapter.named_parameters():
        assert param.grad is not None, f"Adapter param {name} did not receive grad"
        assert torch.isfinite(param.grad).all(), f"Adapter param {name} grad not finite"
        assert float(param.grad.abs().sum().item()) > 0.0, (
            f"Adapter param {name} received zero gradient"
        )

    adapter_state = net.adapter_state_dict()
    assert set(adapter_state.keys()) == set(net.adapter.state_dict().keys())
    assert all(not k.startswith("backbone.") for k in adapter_state)
    net.load_adapter_state_dict(adapter_state)


def test_dinov2_anomaly_net_unfrozen_and_hub_loader_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unfrozen mode trains backbone, and dinov2_vits14 calls torch.hub.load cleanly."""
    unfrozen_net = DINOv2AnomalyNet(
        DINOv2Config(image_size=56, embed_dim=32, adapter_channels=16, freeze_backbone=False)
    )
    assert len(unfrozen_net.trainable_parameters()) == len(list(unfrozen_net.parameters()))
    assert all(p.requires_grad for p in unfrozen_net.backbone.parameters())

    unfrozen_img, unfrozen_mask = unfrozen_net(torch.randn(1, 3, 56, 56))
    assert unfrozen_img.shape == (1, 1)
    assert unfrozen_mask.shape == (1, 1, 56, 56)
    (unfrozen_img.sum() + unfrozen_mask.sum()).backward()
    assert any(p.grad is not None for p in unfrozen_net.backbone.parameters())

    with pytest.raises(ValueError):
        unfrozen_net(torch.randn(3, 56, 56))
    with pytest.raises(ValueError):
        unfrozen_net(torch.randn(1, 3, 50, 56))

    hub_calls: list[tuple[str, str]] = []

    def _fake_hub_load(repo_or_dir: str, model: str, **kwargs: Any) -> nn.Module:
        hub_calls.append((repo_or_dir, model))
        return OfflineTinyViTBackbone(embed_dim=384)

    monkeypatch.setattr(torch.hub, "load", _fake_hub_load)
    dino_cfg = DINOv2Config(backbone_mode="dinov2_vits14", image_size=56, adapter_channels=32)
    dino_net = DINOv2AnomalyNet(dino_cfg)
    assert hub_calls == [("facebookresearch/dinov2", "dinov2_vits14")]

    img_logits, mask_logits = dino_net(torch.randn(1, 3, 56, 56))
    assert img_logits.shape == (1, 1)
    assert mask_logits.shape == (1, 1, 56, 56)


def test_multiscale_adapter_validates_inputs() -> None:
    """MultiScaleAnomalyAdapter validates feature shapes and output_size."""
    with pytest.raises(ValueError):
        MultiScaleAnomalyAdapter(in_channels=8, adapter_channels=16)
    with pytest.raises(ValueError):
        MultiScaleAnomalyAdapter(in_channels=32, adapter_channels=8)

    adapter = MultiScaleAnomalyAdapter(in_channels=32, adapter_channels=16)
    f1 = torch.randn(1, 32, 4, 4)
    f2 = torch.randn(1, 32, 4, 4)

    with pytest.raises(ValueError):
        adapter((f1,), (56, 56))
    with pytest.raises(ValueError):
        adapter((torch.randn(32, 4, 4), f2), (56, 56))
    with pytest.raises(ValueError):
        adapter((f1, torch.randn(1, 32, 5, 5)), (56, 56))
    with pytest.raises(ValueError):
        adapter((f1, f2), (0, 56))


def test_predictor_protocol_validation_and_arbitrary_sizes() -> None:
    """DINOv2DefectPredictor conforms to DefectPredictor and handles arbitrary input sizes."""
    cfg = DINOv2Config(image_size=112, embed_dim=32, adapter_channels=32, seed=42)
    predictor = DINOv2DefectPredictor(cfg)
    assert isinstance(predictor, DefectPredictor)
    assert predictor.model_name == "dinov2_patch_adapter"
    assert predictor.variant == "fp32"

    for h, w in ((256, 256), (180, 240)):
        rng = np.random.default_rng(100 + h)
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        rgb_copy = rgb.copy()
        rgb.setflags(write=False)

        out = predictor.predict(rgb)
        assert np.array_equal(rgb, rgb_copy)
        assert 0.0 <= out.image_score <= 1.0
        assert out.anomaly_map.shape == (h, w)
        assert out.anomaly_map.dtype == np.float32
        assert float(out.anomaly_map.min()) >= 0.0
        assert float(out.anomaly_map.max()) <= 1.0
        assert out.latency_ms >= 0.0
        assert out.metadata["backbone_mode"] == "offline_tiny_vit"
        assert out.metadata["image_size"] == 112

    for bad_img in (
        [[[0, 0, 0]]],
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
        np.zeros((0, 64, 3), dtype=np.uint8),
    ):
        with pytest.raises(ValueError):
            predictor.predict(bad_img)  # type: ignore[arg-type]

    mismatch_cfg = DINOv2Config(image_size=56)
    with pytest.raises(ValueError, match="does not match"):
        DINOv2DefectPredictor(config=mismatch_cfg, net=DINOv2AnomalyNet(cfg))


def test_predictor_determinism_rng_isolation_and_batch() -> None:
    """Predictions are deterministic, batch-consistent, and leave global RNG untouched."""
    img_a, _, _ = generate_sample_arrays("pcb_micro", "test", 0, 0, seed=42, image_size=256)
    img_b, _, _ = generate_sample_arrays("metal_nut", "test", 2, 1, seed=42, image_size=180)

    torch.manual_seed(1337)
    np.random.seed(1337)
    random.seed(1337)

    torch_before = torch.get_rng_state()
    np_before = np.random.get_state()
    py_before = random.getstate()

    cfg = DINOv2Config(image_size=112, embed_dim=32, adapter_channels=32, seed=123)
    pred1 = DINOv2DefectPredictor(cfg)
    out1_a = pred1.predict(img_a)

    torch_after = torch.get_rng_state()
    np_after = np.random.get_state()
    py_after = random.getstate()

    assert torch.equal(torch_before, torch_after)
    assert isinstance(np_before, tuple) and isinstance(np_after, tuple)
    assert np_before[0] == np_after[0]
    assert np.array_equal(np_before[1], np_after[1])
    assert np_before[2:] == np_after[2:]
    assert py_before == py_after

    pred2 = DINOv2DefectPredictor(cfg)
    out2_a = pred2.predict(img_a)
    assert out1_a.image_score == out2_a.image_score
    assert np.array_equal(out1_a.anomaly_map, out2_a.anomaly_map)

    assert pred1.predict_batch([]) == []
    batch_out = pred1.predict_batch([img_a, img_b])
    single_b = pred1.predict(img_b)
    assert len(batch_out) == 2
    assert batch_out[0].image_score == pytest.approx(out1_a.image_score, abs=1e-6)
    assert batch_out[1].image_score == pytest.approx(single_b.image_score, abs=1e-6)
    assert np.allclose(batch_out[0].anomaly_map, out1_a.anomaly_map, atol=1e-6)
    assert np.allclose(batch_out[1].anomaly_map, single_b.anomaly_map, atol=1e-6)
    assert batch_out[0].anomaly_map.shape == (256, 256)
    assert batch_out[1].anomaly_map.shape == (180, 180)


def test_checkpoint_save_load_roundtrip_and_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checkpoint saves only adapter+config, returns SHA-256, and reloads bit-identical."""
    cfg = DINOv2Config(image_size=112, embed_dim=48, adapter_channels=32, seed=99)
    predictor = DINOv2DefectPredictor(cfg)

    # Modify adapter parameters to non-default values via a gradient step to verify persistence.
    predictor.net.train()
    optimizer = torch.optim.SGD(predictor.net.trainable_parameters(), lr=0.1)
    x = torch.randn(1, 3, 112, 112)
    img_l, mask_l = predictor.net(x)
    (img_l.sum() + mask_l.mean()).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    ckpt_path = tmp_path / "nested" / "dinov2_adapter.pt"
    digest = predictor.save_checkpoint(ckpt_path)

    assert ckpt_path.is_file()
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)
    assert digest == hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert not list(ckpt_path.parent.glob("*.tmp"))

    raw_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert set(raw_payload.keys()) == {"format_version", "config_json", "adapter_state_dict"}
    assert set(raw_payload["adapter_state_dict"].keys()) == set(
        predictor.net.adapter_state_dict().keys()
    )

    reloaded = DINOv2DefectPredictor.load_checkpoint(ckpt_path, device="cpu")
    assert reloaded.config == predictor.config

    probe_1, _, _ = generate_sample_arrays("tile_surface", "test", 2, 1, seed=42, image_size=256)
    probe_2 = np.random.default_rng(7).integers(0, 256, size=(180, 240, 3), dtype=np.uint8)

    for probe in (probe_1, probe_2):
        expected = predictor.predict(probe)
        actual = reloaded.predict(probe)
        assert actual.image_score == expected.image_score
        assert np.array_equal(actual.anomaly_map, expected.anomaly_map)

    with pytest.raises(FileNotFoundError):
        DINOv2DefectPredictor.load_checkpoint(tmp_path / "missing.pt")

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"unexpected": 1}, bad_ckpt)
    with pytest.raises(ValueError):
        DINOv2DefectPredictor.load_checkpoint(bad_ckpt)

    non_dict_ckpt = tmp_path / "list.pt"
    torch.save([1, 2, 3], non_dict_ckpt)
    with pytest.raises(ValueError, match="mapping"):
        DINOv2DefectPredictor.load_checkpoint(non_dict_ckpt)

    missing_keys_ckpt = tmp_path / "missing_keys.pt"
    torch.save({"format_version": 1, "config_json": 123}, missing_keys_ckpt)
    with pytest.raises(ValueError, match="missing"):
        DINOv2DefectPredictor.load_checkpoint(missing_keys_ckpt)

    def _failing_save(*args: Any, **kwargs: Any) -> None:
        tmp_file = Path(args[1])
        tmp_file.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", _failing_save)
    fail_path = tmp_path / "fail.pt"
    with pytest.raises(OSError, match="disk full"):
        predictor.save_checkpoint(fail_path)
    assert not fail_path.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_device_resolution_auto_and_cuda() -> None:
    """device='auto' succeeds; device='cuda' succeeds if available or raises RuntimeError."""
    auto_pred = DINOv2DefectPredictor(DINOv2Config(image_size=56, device="auto"))
    assert auto_pred.variant == "fp32"

    if torch.cuda.is_available():
        cuda_pred = DINOv2DefectPredictor(DINOv2Config(image_size=56, device="cuda"))
        assert cuda_pred.variant == "fp32"
    else:
        with pytest.raises(RuntimeError, match="CUDA"):
            DINOv2DefectPredictor(DINOv2Config(image_size=56, device="cuda"))
