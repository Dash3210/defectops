"""Tests for the P3 DINOv2 synthetic-anomaly training runner and Colab notebook."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from defectops.models.dinov2_head import DINOv2DefectPredictor
from defectops.train.config import BudgetExceededError, CUBudgetConfig
from defectops.train.runner import (
    DINOv2TrainConfig,
    TrainRunSummary,
    compute_anomaly_loss,
    run_training,
    synthesize_training_anomaly,
)


def test_dinov2_train_config_validation() -> None:
    """DINOv2TrainConfig enforces bounds, divisibility by 14, finiteness, and no bools."""
    cfg = DINOv2TrainConfig()
    assert cfg.category == "pcb_micro"
    assert cfg.seed == 42
    assert cfg.epochs == 2
    assert cfg.batch_size == 4
    assert cfg.image_size == 112
    assert cfg.learning_rate == pytest.approx(1e-3)
    assert cfg.weight_decay == pytest.approx(1e-4)
    assert cfg.backbone_mode == "offline_tiny_vit"
    assert cfg.adapter_channels == 64
    assert cfg.hardware == "local_rtx3080"
    assert cfg.device == "cpu"
    assert cfg.hard_negative_ratio == pytest.approx(0.15)
    assert cfg.focal_gamma == pytest.approx(2.0)
    assert cfg.checkpoint_dir == Path("artifacts/checkpoints")
    assert cfg.preflight_only is False

    with pytest.raises(ValidationError):
        cfg.epochs = 3

    with pytest.raises(ValidationError):
        DINOv2TrainConfig.model_validate({"unknown_field": 1})

    for bad_kwargs in (
        {"category": "   "},
        {"seed": -1},
        {"seed": True},
        {"seed": np.bool_(True)},
        {"epochs": 0},
        {"epochs": True},
        {"batch_size": 0},
        {"batch_size": False},
        {"image_size": 42},
        {"image_size": 100},
        {"image_size": True},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"learning_rate": True},
        {"weight_decay": -0.1},
        {"weight_decay": float("inf")},
        {"adapter_channels": 8},
        {"adapter_channels": True},
        {"hard_negative_ratio": 0.0},
        {"hard_negative_ratio": 1.5},
        {"hard_negative_ratio": True},
        {"focal_gamma": -0.5},
        {"focal_gamma": float("nan")},
        {"focal_gamma": False},
        {"preflight_only": "yes_invalid"},
    ):
        with pytest.raises(ValidationError):
            DINOv2TrainConfig(**bad_kwargs)


def test_synthesize_training_anomaly_determinism_immutability_and_mask() -> None:
    """synthesize_training_anomaly never mutates input, is deterministic, and emits {0, 255}."""
    base = np.full((112, 112, 3), 120, dtype=np.uint8)
    base_copy = base.copy()
    base.setflags(write=False)

    seen_kinds = 0
    for trial in range(12):
        rng_a = np.random.Generator(np.random.PCG64(1000 + trial))
        rng_b = np.random.Generator(np.random.PCG64(1000 + trial))

        aug_a, mask_a = synthesize_training_anomaly(base, rng=rng_a)
        aug_b, mask_b = synthesize_training_anomaly(base, rng=rng_b)

        assert np.array_equal(base, base_copy)
        assert aug_a.shape == (112, 112, 3)
        assert aug_a.dtype == np.uint8
        assert mask_a.shape == (112, 112)
        assert mask_a.dtype == np.uint8
        assert np.array_equal(aug_a, aug_b)
        assert np.array_equal(mask_a, mask_b)

        unique_vals = set(np.unique(mask_a).tolist())
        assert unique_vals.issubset({0, 255})
        assert 255 in unique_vals
        assert int(np.count_nonzero(mask_a)) > 0
        if not np.array_equal(aug_a, base):
            seen_kinds += 1

    assert seen_kinds > 0

    bad_2d: Any = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError):
        synthesize_training_anomaly(
            bad_2d,
            rng=np.random.Generator(np.random.PCG64(1)),
        )
    with pytest.raises(ValueError):
        synthesize_training_anomaly(
            np.zeros((64, 64, 3), dtype=np.float32),
            rng=np.random.Generator(np.random.PCG64(1)),
        )


def test_compute_anomaly_loss_gradients_and_all_zero_normal_batch() -> None:
    """compute_anomaly_loss returns finite scalar with grads and handles all-zero normal batch."""
    image_logits = torch.tensor([[0.4], [-0.8]], dtype=torch.float32, requires_grad=True)
    mask_logits = torch.randn(2, 1, 28, 28, dtype=torch.float32, requires_grad=True)
    image_targets = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    mask_targets = torch.zeros(2, 1, 28, 28, dtype=torch.float32)
    mask_targets[0, 0, 10:14, 10:14] = 1.0

    loss = compute_anomaly_loss(
        image_logits,
        mask_logits,
        image_targets,
        mask_targets,
        hard_negative_ratio=0.15,
        focal_gamma=2.0,
    )
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert image_logits.grad is not None and torch.isfinite(image_logits.grad).all()
    assert mask_logits.grad is not None and torch.isfinite(mask_logits.grad).all()
    assert float(image_logits.grad.abs().sum().item()) > 0.0
    assert float(mask_logits.grad.abs().sum().item()) > 0.0

    # All-zero normal batch must not divide by zero or produce NaN
    zero_img_logits = torch.tensor([[-0.2], [0.5]], dtype=torch.float32, requires_grad=True)
    zero_mask_logits = torch.randn(2, 1, 28, 28, dtype=torch.float32, requires_grad=True)
    zero_img_targets = torch.zeros(2, 1, dtype=torch.float32)
    zero_mask_targets = torch.zeros(2, 1, 28, 28, dtype=torch.float32)

    zero_loss = compute_anomaly_loss(
        zero_img_logits,
        zero_mask_logits,
        zero_img_targets,
        zero_mask_targets,
    )
    assert zero_loss.ndim == 0
    assert torch.isfinite(zero_loss)
    zero_loss.backward()
    assert zero_img_logits.grad is not None and torch.isfinite(zero_img_logits.grad).all()
    assert zero_mask_logits.grad is not None and torch.isfinite(zero_mask_logits.grad).all()

    # All-foreground batch must also avoid NaN or zero-division
    fg_img_logits = torch.tensor([[0.3]], dtype=torch.float32, requires_grad=True)
    fg_mask_logits = torch.randn(1, 1, 14, 14, dtype=torch.float32, requires_grad=True)
    fg_loss = compute_anomaly_loss(
        fg_img_logits,
        fg_mask_logits,
        torch.ones(1, 1, dtype=torch.float32),
        torch.ones(1, 14, 14, dtype=torch.float32),
    )
    assert fg_loss.ndim == 0 and torch.isfinite(fg_loss)

    with pytest.raises(ValueError):
        compute_anomaly_loss(
            fg_img_logits, fg_mask_logits, torch.ones(1, 1), torch.ones(1, 1, 14, 14),
            hard_negative_ratio=0.0,
        )
    with pytest.raises(ValueError):
        compute_anomaly_loss(
            fg_img_logits, fg_mask_logits, torch.ones(1, 1), torch.ones(1, 1, 14, 14),
            focal_gamma=-1.0,
        )
    with pytest.raises(ValueError):
        compute_anomaly_loss(
            fg_img_logits, fg_mask_logits, torch.ones(1, 1), torch.ones(1, 1, 8, 8),
        )


def test_run_training_preflight_only(tmp_path: Path) -> None:
    """preflight_only=True completes Epoch 1 only and emits TrainRunSummary without checkpoint."""
    cfg = DINOv2TrainConfig(
        category="pcb_micro",
        seed=42,
        epochs=5,
        batch_size=4,
        image_size=56,
        adapter_channels=32,
        checkpoint_dir=tmp_path / "ckpts",
        preflight_only=True,
    )
    summary = run_training(cfg)
    assert isinstance(summary, TrainRunSummary)
    assert summary.category == "pcb_micro"
    assert summary.epochs_requested == 5
    assert summary.epochs_completed == 1
    assert len(summary.epoch_losses) == 1
    assert np.isfinite(summary.initial_loss)
    assert np.isfinite(summary.final_loss)
    assert summary.step_time_sec > 0.0
    assert summary.runtime_sec > 0.0
    assert summary.actual_cu_spent == 0.0
    assert summary.checkpoint_path is None
    assert summary.checkpoint_sha256 is None
    assert summary.preflight_only is True


def test_run_training_full_saves_checkpoint_and_updates_only_adapter(tmp_path: Path) -> None:
    """Save checkpoint + summary JSON; keep frozen backbone fixed and update adapter."""
    ckpt_dir = tmp_path / "checkpoints"
    cfg = DINOv2TrainConfig(
        category="metal_nut",
        seed=7,
        epochs=2,
        batch_size=4,
        image_size=56,
        adapter_channels=32,
        checkpoint_dir=ckpt_dir,
        preflight_only=False,
    )

    # Capture initial deterministic weights before training
    baseline_pred = DINOv2DefectPredictor(
        config=DINOv2DefectPredictor().config.model_copy(
            update={
                "backbone_mode": cfg.backbone_mode,
                "image_size": cfg.image_size,
                "adapter_channels": cfg.adapter_channels,
                "seed": cfg.seed,
                "device": "cpu",
            }
        )
    )
    initial_backbone = {
        k: v.detach().cpu().clone() for k, v in baseline_pred.net.backbone.state_dict().items()
    }
    initial_adapter = baseline_pred.net.adapter_state_dict()

    summary = run_training(cfg)
    assert summary.epochs_requested == 2
    assert summary.epochs_completed == 2
    assert len(summary.epoch_losses) == 2
    assert summary.num_train_samples == 4
    assert summary.checkpoint_path is not None
    assert summary.checkpoint_sha256 is not None

    ckpt_path = Path(summary.checkpoint_path)
    assert ckpt_path.is_file()
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest() == summary.checkpoint_sha256

    summary_path = ckpt_dir / "metal_nut_train_summary.json"
    assert summary_path.is_file()
    parsed_summary = TrainRunSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
    assert parsed_summary == summary

    reloaded = DINOv2DefectPredictor.load_checkpoint(ckpt_path, device="cpu")
    reloaded_backbone = reloaded.net.backbone.state_dict()
    reloaded_adapter = reloaded.net.adapter_state_dict()

    for key, orig_tensor in initial_backbone.items():
        assert torch.equal(orig_tensor, reloaded_backbone[key].cpu()), (
            f"Frozen backbone weight {key} changed during training"
        )

    adapter_changed = any(
        not torch.equal(initial_adapter[key], reloaded_adapter[key]) for key in initial_adapter
    )
    assert adapter_changed, "Trainable adapter weights did not update during training"


def test_run_training_cu_preflight_guard_raises_after_epoch_1(tmp_path: Path) -> None:
    """Tight CU budget raises BudgetExceededError immediately after Epoch 1 without Epoch 2."""
    cfg = DINOv2TrainConfig(
        category="tile_surface",
        seed=11,
        epochs=1000,
        batch_size=4,
        image_size=56,
        adapter_channels=16,
        hardware="colab_a100",
        device="cpu",
        checkpoint_dir=tmp_path / "blocked",
        budget=CUBudgetConfig(p3_cap_cu=0.0001, total_cap_cu=350.0),
    )
    with pytest.raises(BudgetExceededError):
        run_training(cfg)
    assert not (tmp_path / "blocked" / "tile_surface_train_summary.json").exists()


def test_run_training_custom_normal_images_and_rng_isolation(tmp_path: Path) -> None:
    """Custom normal_train_images work without mutating inputs or global np/py RNG after seed."""
    rng = np.random.Generator(np.random.PCG64(99))
    custom_imgs = [
        rng.integers(0, 256, size=(80, 90, 3), dtype=np.uint8) for _ in range(2)
    ]
    copies = [img.copy() for img in custom_imgs]
    for img in custom_imgs:
        img.setflags(write=False)

    cfg = DINOv2TrainConfig(
        category="custom_part",
        seed=19,
        epochs=1,
        batch_size=2,
        image_size=56,
        adapter_channels=16,
        checkpoint_dir=tmp_path / "custom",
    )
    summary = run_training(cfg, normal_train_images=custom_imgs)
    assert summary.num_train_samples == 2
    for orig, copied in zip(custom_imgs, copies, strict=True):
        assert np.array_equal(orig, copied)

    with pytest.raises(ValueError):
        run_training(DINOv2TrainConfig(category="unknown_cat", checkpoint_dir=tmp_path / "bad"))
    with pytest.raises(ValueError):
        run_training(cfg, normal_train_images=[])

    # Verify global RNG isolation during synthesize_training_anomaly
    np.random.seed(1234)
    random.seed(1234)
    np_before = np.random.get_state()
    py_before = random.getstate()
    synthesize_training_anomaly(copies[0], rng=np.random.Generator(np.random.PCG64(5)))
    np_after = np.random.get_state()
    py_after = random.getstate()
    assert isinstance(np_before, tuple) and isinstance(np_after, tuple)
    assert np_before[0] == np_after[0]
    assert np.array_equal(np_before[1], np_after[1])
    assert py_before == py_after


def test_colab_notebook_integrity() -> None:
    """Verify notebooks/colab_train_dinov2.ipynb is valid nbformat 4.5 referencing key symbols."""
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_train_dinov2.ipynb"
    assert nb_path.is_file(), f"Missing notebook at {nb_path}"

    payload: dict[str, Any] = json.loads(nb_path.read_text(encoding="utf-8"))
    assert payload.get("nbformat") == 4
    assert payload.get("nbformat_minor", 0) >= 5
    cells = payload.get("cells")
    assert isinstance(cells, list) and len(cells) >= 5

    all_source_parts: list[str] = []
    for idx, cell in enumerate(cells):
        source = cell.get("source", [])
        text = "".join(source) if isinstance(source, list) else str(source)
        assert text.strip(), f"Cell {idx} is empty"
        all_source_parts.append(text)
        if cell.get("cell_type") == "code":
            non_magic_lines = [
                line for line in text.splitlines() if not line.lstrip().startswith(("!", "%"))
            ]
            ast.parse("\n".join(non_magic_lines))

    joined = "\n".join(all_source_parts)
    for required_token in (
        "defectops.train.runner",
        "preflight_only",
        "dinov2_vits14",
        "TiledDefectPredictor",
        "ADR-012",
        "ADR-014",
        "250",
    ):
        assert required_token in joined, f"Notebook missing required reference: {required_token}"


def test_colab_notebook_cell4_executes_live(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Execute Cell 4 (p3-val-comparison) live against a 1-epoch offline_tiny_vit checkpoint."""
    cfg = DINOv2TrainConfig(
        category="pcb_micro",
        seed=42,
        epochs=1,
        batch_size=4,
        image_size=56,
        adapter_channels=16,
        checkpoint_dir=tmp_path / "nb_ckpts",
        preflight_only=False,
    )
    summary = run_training(cfg)

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_train_dinov2.ipynb"
    payload: dict[str, Any] = json.loads(nb_path.read_text(encoding="utf-8"))
    cell4 = payload["cells"][4]
    assert cell4["id"] == "p3-val-comparison"
    source = cell4["source"]
    cell4_code = "".join(source) if isinstance(source, list) else str(source)

    namespace: dict[str, Any] = {
        "summaries": {"pcb_micro": summary},
        "DEVICE": "cpu",
        "IMAGE_SIZE": 56,
        "TILE_SIZE": 56,
    }
    exec(compile(cell4_code, str(nb_path), "exec"), namespace)

    captured = capsys.readouterr().out
    assert "dinov2_patch_adapter" in captured
    assert "dinov2_tiled_sahi" in captured
    assert "ood_s1_compound" in captured
    assert "ood_s2_compound" in captured


def test_colab_notebook_cell3_visa_split_isolation(tmp_path: Path) -> None:
    """Cell 3 load_normal_train_images filters VisA via 1cls.csv and excludes test images."""
    visa_root = tmp_path / "visa"
    normal_dir = visa_root / "pcb1" / "Data" / "Images" / "Normal"
    normal_dir.mkdir(parents=True, exist_ok=True)
    split_csv = visa_root / "split_csv" / "1cls.csv"
    split_csv.parent.mkdir(parents=True, exist_ok=True)

    # Put test images lexicographically BEFORE train images so unfiltered sorting would leak them
    samples = [
        ("pcb1/Data/Images/Normal/0001.png", "test", "normal", (200, 210, 220)),
        ("pcb1/Data/Images/Normal/0002.png", "test", "normal", (230, 240, 250)),
        ("pcb1/Data/Images/Normal/0003.png", "train", "normal", (10, 20, 30)),
        ("pcb1/Data/Images/Normal/0004.png", "train", "normal", (40, 50, 60)),
    ]
    with split_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "split", "label", "image"])
        for relpath, split_name, label_name, color in samples:
            arr = np.full((16, 16, 3), color, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(visa_root / relpath, format="PNG")
            writer.writerow(["pcb1", split_name, label_name, relpath])

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_train_dinov2.ipynb"
    payload: dict[str, Any] = json.loads(nb_path.read_text(encoding="utf-8"))
    cell3 = payload["cells"][3]
    assert cell3["id"] == "p3-train-loop"
    source = cell3["source"]
    cell3_code = "".join(source) if isinstance(source, list) else str(source)

    tree = ast.parse(cell3_code)
    setup_nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.Import | ast.ImportFrom | ast.FunctionDef)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id in {"CATEGORIES_6", "RAW_ROOT", "VISA_CATEGORIES"}
                for t in node.targets
            )
        )
    ]
    module = ast.Module(body=setup_nodes, type_ignores=[])
    ns: dict[str, Any] = {"Path": Path}
    exec(compile(module, str(nb_path), "exec"), ns)
    ns["RAW_ROOT"] = tmp_path

    loaded = ns["load_normal_train_images"]("pcb1", max_images=10)
    assert len(loaded) == 2
    loaded_colors = {tuple(int(v) for v in img[0, 0]) for img in loaded}
    assert loaded_colors == {(10, 20, 30), (40, 50, 60)}

