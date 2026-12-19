"""Tests for P3 CLI subcommand (train), P6 phase gate, and torch-free package exports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from defectops.cli import main
from defectops.models import DINOv2DefectPredictor
from defectops.train import TrainRunSummary


def test_cli_train_preflight_only_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir = tmp_path / "preflight_ckpts"
    rc = main(
        [
            "train",
            "--category",
            "pcb_micro",
            "--epochs",
            "3",
            "--batch-size",
            "4",
            "--image-size",
            "56",
            "--seed",
            "42",
            "--backbone-mode",
            "offline_tiny_vit",
            "--device",
            "cpu",
            "--hardware",
            "local_rtx3080",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--preflight-only",
            "--json",
        ]
    )
    assert rc == 0
    stdout_text = capsys.readouterr().out
    summary = TrainRunSummary.model_validate_json(stdout_text)
    assert summary.category == "pcb_micro"
    assert summary.backbone_mode == "offline_tiny_vit"
    assert summary.device == "cpu"
    assert summary.hardware == "local_rtx3080"
    assert summary.epochs_requested == 3
    assert summary.epochs_completed == 1
    assert summary.preflight_only is True
    assert summary.checkpoint_path is None
    assert summary.checkpoint_sha256 is None
    assert summary.estimated_full_run_cu == 0.0
    assert not ckpt_dir.exists()


def test_cli_train_full_run_text_output_and_checkpoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir = tmp_path / "ckpts"
    rc = main(
        [
            "train",
            "--epochs",
            "2",
            "--image-size",
            "56",
            "--checkpoint-dir",
            str(ckpt_dir),
        ]
    )
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "train ok:" in out_text
    assert "category=pcb_micro" in out_text
    assert "backbone=offline_tiny_vit" in out_text
    assert "epochs=2/2" in out_text
    assert "checkpoint=" in out_text
    assert "sha256=" in out_text

    ckpt_path = ckpt_dir / "pcb_micro_dinov2_adapter.pt"
    summary_path = ckpt_dir / "pcb_micro_train_summary.json"
    assert ckpt_path.is_file()
    assert summary_path.is_file()

    disk_summary = TrainRunSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
    assert disk_summary.epochs_completed == 2
    assert disk_summary.checkpoint_path == str(ckpt_path)
    assert disk_summary.checkpoint_sha256 is not None
    assert len(disk_summary.checkpoint_sha256) == 64

    loaded = DINOv2DefectPredictor.load_checkpoint(ckpt_path, device="cpu")
    assert loaded.config.backbone_mode == "offline_tiny_vit"
    assert loaded.config.image_size == 56


def test_phase_todo_p6_docker_exits_2() -> None:
    from defectops._phase import todo

    with pytest.raises(SystemExit) as exc_info:
        todo("P6", "docker")
    assert exc_info.value.code == 2


def test_models_tiling_and_train_packages_are_torch_free() -> None:
    check_script = (
        "import sys; "
        "import defectops.models as mdl; "
        "import defectops.models.tiling as tiling; "
        "import defectops.train as trn; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'torchvision' not in sys.modules, 'torchvision was imported eagerly'; "
        "expected_models = {"
        "'DefectPredictor', 'PredictionOutput', "
        "'TileBox', 'TilingConfig', 'TiledDefectPredictor', "
        "'compute_tile_grid', 'slice_image_tiles', 'make_feather_weight', 'stitch_tile_maps', "
        "'BackboneMode', 'DINOv2Config', 'OfflineTinyViTBackbone', "
        "'MultiScaleAnomalyAdapter', 'DINOv2AnomalyNet', 'DINOv2DefectPredictor', "
        "'PatchCoreConfig', 'ResNet18PatchCore'"
        "}; "
        "missing_models = expected_models - set(mdl.__all__); "
        "assert not missing_models, f'Missing models exports: {missing_models}'; "
        "assert mdl.TileBox is tiling.TileBox; "
        "assert mdl.TiledDefectPredictor is tiling.TiledDefectPredictor; "
        "expected_train = {"
        "'COLAB_CU_PER_HOUR', 'BudgetExceededError', 'CUBudgetConfig', 'CUBudgetEstimate', "
        "'HardwareTier', 'TrainConfig', 'estimate_cu_budget', 'estimate_from_smoke', "
        "'seed_everything', 'SmokeTrainResult', 'TinyDefectSmokeNet', 'resolve_device', "
        "'run_smoke_train', 'DINOv2TrainConfig', 'TrainRunSummary', "
        "'synthesize_training_anomaly', 'compute_anomaly_loss', 'run_training'"
        "}; "
        "missing_train = expected_train - set(trn.__all__); "
        "assert not missing_train, f'Missing train exports: {missing_train}'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", check_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_lazy_getattr_exports_and_missing_attribute_errors() -> None:
    import defectops.models as mdl
    import defectops.train as trn

    assert mdl.DINOv2Config is not None
    assert mdl.OfflineTinyViTBackbone is not None
    assert mdl.MultiScaleAnomalyAdapter is not None
    assert mdl.DINOv2AnomalyNet is not None
    assert mdl.DINOv2DefectPredictor is not None
    assert mdl.PatchCoreConfig is not None
    assert mdl.ResNet18PatchCore is not None

    assert trn.DINOv2TrainConfig is not None
    assert trn.TrainRunSummary is not None
    assert trn.synthesize_training_anomaly is not None
    assert trn.compute_anomaly_loss is not None
    assert trn.run_training is not None
    assert trn.run_smoke_train is not None

    with pytest.raises(AttributeError):
        _ = mdl.__getattr__("nonexistent_model_symbol")
    with pytest.raises(AttributeError):
        _ = trn.__getattr__("nonexistent_train_symbol")
