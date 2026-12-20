"""Tests for defectops.train.smoke and P0 CLI integration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from defectops.train.config import TrainConfig
from defectops.train.smoke import (
    SmokeTrainResult,
    TinyDefectSmokeNet,
    resolve_device,
    run_smoke_train,
)


def test_tiny_defect_smoke_net_shapes() -> None:
    model = TinyDefectSmokeNet()
    x = torch.zeros((2, 3, 64, 64), dtype=torch.float32)
    image_logits, mask_logits = model(x)
    assert image_logits.shape == (2, 1)
    assert mask_logits.shape == (2, 1, 64, 64)


def test_smoke_train_cpu_and_optional_cuda() -> None:
    cfg = TrainConfig(epochs=1, batch_size=4, image_size=64, seed=42, device="cpu")
    res = run_smoke_train(cfg)

    assert isinstance(res, SmokeTrainResult)
    assert res.device == "cpu"
    assert res.seed == 42
    assert res.epochs == 1
    assert res.num_samples == 8
    assert res.input_shape == (4, 3, 64, 64)
    assert res.output_mask_shape == (4, 1, 64, 64)
    assert res.output_score_shape == (4, 1)
    assert res.loss_finite is True
    assert math.isfinite(res.initial_loss)
    assert math.isfinite(res.final_loss)
    assert res.weights_updated is True
    assert res.runtime_sec > 0.0
    assert res.step_time_sec > 0.0
    assert res.colab_l4_projected_10ep_cu >= 0.0
    assert len(res.weights_sha256) == 64

    if torch.cuda.is_available():
        cuda_cfg = TrainConfig(epochs=1, batch_size=4, image_size=64, seed=42, device="cuda")
        cuda_res = run_smoke_train(cuda_cfg)
        assert cuda_res.cuda_available is True
        assert cuda_res.device.startswith("cuda")
        assert cuda_res.loss_finite is True
        assert cuda_res.weights_updated is True


def test_smoke_train_determinism_and_seed_sensitivity() -> None:
    cfg_a = TrainConfig(epochs=1, batch_size=4, image_size=64, seed=42, device="cpu")
    cfg_b = TrainConfig(epochs=1, batch_size=4, image_size=64, seed=42, device="cpu")
    cfg_c = TrainConfig(epochs=1, batch_size=4, image_size=64, seed=99, device="cpu")

    res_a = run_smoke_train(cfg_a)
    res_b = run_smoke_train(cfg_b)
    res_c = run_smoke_train(cfg_c)

    assert res_a.weights_sha256 == res_b.weights_sha256
    assert res_a.final_loss == pytest.approx(res_b.final_loss)
    assert res_a.weights_sha256 != res_c.weights_sha256


def test_smoke_train_with_explicit_samples() -> None:
    rng = np.random.default_rng(7)
    samples = []
    for idx in range(4):
        rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        if idx % 2 == 1:
            mask[16:24, 16:24] = 255
        samples.append((rgb, mask, idx % 2))

    cfg = TrainConfig(epochs=1, batch_size=2, image_size=64, seed=7, device="cpu")
    res = run_smoke_train(cfg, samples=samples)
    assert res.num_samples == 4
    assert res.input_shape == (2, 3, 64, 64)
    assert res.weights_updated is True


def test_resolve_device_cuda_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        resolve_device("cuda")
    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")


def test_cli_integration(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from defectops.cli import main

    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(repo_root)

    assert main(["version"]) == 0
    out_ver = capsys.readouterr().out
    assert "defectops" in out_ver

    assert main(["smoke", "--device", "cpu", "--image-size", "64", "--json"]) == 0
    out_smoke = capsys.readouterr().out
    payload = json.loads(out_smoke)
    parsed = SmokeTrainResult.model_validate(payload)
    assert parsed.device == "cpu"
    assert parsed.loss_finite is True
    assert parsed.weights_updated is True

    assert main(["smoke", "--device", "cpu", "--image-size", "64"]) == 0
    out_smoke_text = capsys.readouterr().out
    assert "smoke ok:" in out_smoke_text
    assert "device=cpu" in out_smoke_text
    assert "sha256=" in out_smoke_text

    assert main(["fixtures", "--verify"]) == 0
    _ = capsys.readouterr()

    out_dir = tmp_path / "generated_fixtures"
    assert main(["fixtures", "--output-dir", str(out_dir), "--image-size", "64"]) == 0
    out_gen = capsys.readouterr().out
    assert "48" in out_gen
    assert main(["fixtures", "--verify", "--manifest", str(out_dir / "manifest.json")]) == 0
    _ = capsys.readouterr()

    makefile_text = (repo_root / "Makefile").read_text(encoding="utf-8")
    assert "docker:\n\tdocker build -t defectops:local ." in makefile_text
    assert "todo('P6', 'docker')" not in makefile_text
    assert "[P6 stub]" not in makefile_text


def test_smoke_train_single_batch_updates_final_loss() -> None:
    cfg = TrainConfig(epochs=1, batch_size=8, image_size=64, seed=42, device="cpu")
    res = run_smoke_train(cfg)
    assert res.final_loss != res.initial_loss
