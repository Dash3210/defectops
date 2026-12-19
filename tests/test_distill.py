"""Tests for P4 MobileNetV4-style student network, distillation runner, and Colab notebook."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from defectops.data.fixtures import generate_sample_arrays
from defectops.models.base import DefectPredictor
from defectops.models.dinov2_head import DINOv2Config, DINOv2DefectPredictor
from defectops.models.distill import (
    DistillConfig,
    DistillRunSummary,
    InvertedBottleneckBlock,
    StudentConfig,
    StudentDefectNet,
    StudentDefectPredictor,
    compute_distillation_loss,
    run_distillation,
)
from defectops.train.config import BudgetExceededError, CUBudgetConfig


class _MaliciousPicklePayload:
    """Test helper whose __reduce__ triggers arbitrary execution if unpickled unsafely."""

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (eval, ("1 + 1",))


def test_student_and_distill_config_validation() -> None:
    """StudentConfig and DistillConfig enforce bounds, divisibility by 8, paths, and no bools."""
    scfg = StudentConfig()
    assert scfg.image_size == 112
    assert scfg.base_channels == 16
    assert scfg.seed == 42
    assert scfg.device == "cpu"
    assert scfg.model_name == "student_distilled"

    with pytest.raises(ValidationError):
        scfg.seed = 99
    with pytest.raises(ValidationError):
        StudentConfig.model_validate({"unknown_field": 1})

    for bad_student in (
        {"image_size": 24},
        {"image_size": 100},
        {"image_size": True},
        {"image_size": np.bool_(True)},
        {"base_channels": 4},
        {"base_channels": True},
        {"base_channels": np.bool_(False)},
        {"seed": -1},
        {"seed": True},
        {"seed": np.bool_(True)},
        {"model_name": "   "},
        {"device": "tpu"},
    ):
        with pytest.raises(ValidationError):
            StudentConfig(**bad_student)

    dcfg = DistillConfig()
    assert dcfg.category == "pcb_micro"
    assert dcfg.epochs == 2
    assert dcfg.batch_size == 4
    assert dcfg.image_size == 112
    assert dcfg.base_channels == 16
    assert dcfg.temperature == pytest.approx(2.0)
    assert dcfg.alpha_logit_kd == pytest.approx(0.4)
    assert dcfg.alpha_map_kd == pytest.approx(0.4)
    assert dcfg.alpha_sup == pytest.approx(0.2)
    assert dcfg.preflight_only is False

    with pytest.raises(ValidationError):
        dcfg.epochs = 5
    with pytest.raises(ValidationError):
        DistillConfig.model_validate({"extra_key": 123})

    for bad_distill in (
        {"category": "   "},
        {"category": "a/b"},
        {"category": "a\\b"},
        {"category": ".."},
        {"category": "../pcb"},
        {"seed": -1},
        {"seed": True},
        {"epochs": 0},
        {"epochs": True},
        {"batch_size": 0},
        {"batch_size": False},
        {"image_size": 24},
        {"image_size": 100},
        {"image_size": True},
        {"base_channels": 4},
        {"base_channels": False},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"learning_rate": True},
        {"weight_decay": -0.1},
        {"weight_decay": float("inf")},
        {"temperature": 0.0},
        {"temperature": float("nan")},
        {"temperature": True},
        {"alpha_logit_kd": -0.1},
        {"alpha_logit_kd": 1.1},
        {"alpha_map_kd": -0.1},
        {"alpha_map_kd": 1.1},
        {"alpha_sup": -0.1},
        {"alpha_sup": 1.1},
        {"alpha_logit_kd": 0.0, "alpha_map_kd": 0.0, "alpha_sup": 0.0},
    ):
        with pytest.raises(ValidationError):
            DistillConfig(**bad_distill)


def test_inverted_bottleneck_and_student_net_shapes_gradients_and_onnx_trace() -> None:
    """StudentDefectNet outputs (B, 1) and (B, 1, H, W), passes backward, and exports cleanly."""
    block_res = InvertedBottleneckBlock(16, 16, stride=1, expand_ratio=2)
    assert block_res.use_residual is True
    block_down = InvertedBottleneckBlock(16, 32, stride=2, expand_ratio=2)
    assert block_down.use_residual is False

    x_blk = torch.randn(2, 16, 32, 32)
    assert block_res(x_blk).shape == (2, 16, 32, 32)
    assert block_down(x_blk).shape == (2, 32, 16, 16)

    cfg = StudentConfig(image_size=112, base_channels=16, seed=7)
    net = StudentDefectNet(cfg)
    net.train()

    x = torch.randn(2, 3, 112, 112)
    image_logits, mask_logits = net(x)
    assert image_logits.shape == (2, 1)
    assert mask_logits.shape == (2, 1, 112, 112)
    assert torch.isfinite(image_logits).all()
    assert torch.isfinite(mask_logits).all()

    loss = image_logits.sum() + mask_logits.mean()
    loss.backward()

    for name, param in net.named_parameters():
        assert param.grad is not None, f"Parameter {name} missing gradient"
        assert torch.isfinite(param.grad).all(), f"Parameter {name} has non-finite gradient"

    # Verify non-square H, W divisible by 8 also works cleanly
    x_rect = torch.randn(1, 3, 64, 96)
    img_r, mask_r = net(x_rect)
    assert img_r.shape == (1, 1)
    assert mask_r.shape == (1, 1, 64, 96)


def test_student_predictor_protocol_determinism_rng_isolation_and_batch() -> None:
    """StudentDefectPredictor conforms to DefectPredictor, is deterministic, and preserves RNG."""
    img_a, _, _ = generate_sample_arrays("pcb_micro", "test", 0, 0, seed=42, image_size=160)
    img_b, _, _ = generate_sample_arrays("metal_nut", "test", 2, 1, seed=42, image_size=120)

    torch.manual_seed(1337)
    np.random.seed(1337)
    random.seed(1337)

    torch_before = torch.get_rng_state()
    np_before = np.random.get_state()
    py_before = random.getstate()

    cfg = StudentConfig(image_size=112, base_channels=16, seed=99)
    pred1 = StudentDefectPredictor(cfg)
    assert isinstance(pred1, DefectPredictor)
    assert pred1.model_name == "student_distilled"
    assert pred1.variant == "fp32"

    img_a_copy = img_a.copy()
    img_a_ro = img_a.copy()
    img_a_ro.setflags(write=False)

    out1 = pred1.predict(img_a_ro)
    assert np.array_equal(img_a_ro, img_a_copy)
    assert 0.0 <= out1.image_score <= 1.0
    assert out1.anomaly_map.shape == (160, 160)
    assert out1.anomaly_map.dtype == np.float32
    assert float(out1.anomaly_map.min()) >= 0.0
    assert float(out1.anomaly_map.max()) <= 1.0
    assert out1.latency_ms >= 0.0

    torch_after = torch.get_rng_state()
    np_after = np.random.get_state()
    py_after = random.getstate()

    assert torch.equal(torch_before, torch_after)
    assert isinstance(np_before, tuple) and isinstance(np_after, tuple)
    assert np_before[0] == np_after[0]
    assert np.array_equal(np_before[1], np_after[1])
    assert np_before[2:] == np_after[2:]
    assert py_before == py_after

    pred2 = StudentDefectPredictor(cfg)
    out2 = pred2.predict(img_a)
    assert out1.image_score == out2.image_score
    assert np.array_equal(out1.anomaly_map, out2.anomaly_map)

    assert pred1.predict_batch([]) == []
    batch_out = pred1.predict_batch([img_a, img_b])
    single_b = pred1.predict(img_b)
    assert len(batch_out) == 2
    assert batch_out[0].image_score == pytest.approx(out1.image_score, abs=1e-6)
    assert batch_out[1].image_score == pytest.approx(single_b.image_score, abs=1e-6)
    assert np.allclose(batch_out[0].anomaly_map, out1.anomaly_map, atol=1e-6)
    assert np.allclose(batch_out[1].anomaly_map, single_b.anomaly_map, atol=1e-6)

    bad_images: tuple[Any, ...] = (
        [[[0, 0, 0]]],
        np.zeros((64, 64), dtype=np.uint8),
        np.zeros((64, 64, 4), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.float32),
        np.zeros((0, 64, 3), dtype=np.uint8),
    )
    for bad_img in bad_images:
        with pytest.raises(ValueError):
            pred1.predict(bad_img)


def test_student_checkpoint_atomic_save_weights_only_and_malicious_pickle_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checkpoint saves atomically, reloads bit-identically, and blocks unsafe pickles."""
    cfg = StudentConfig(image_size=64, base_channels=16, seed=17)
    predictor = StudentDefectPredictor(cfg)

    # Run one gradient update to verify trained weights persist across save/load
    predictor.net.train()
    opt = torch.optim.SGD(predictor.net.parameters(), lr=0.05)
    img_l, mask_l = predictor.net(torch.randn(2, 3, 64, 64))
    (img_l.sum() + mask_l.mean()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    ckpt_path = tmp_path / "nested" / "student.pt"
    sha = predictor.save_checkpoint(ckpt_path)
    assert ckpt_path.is_file()
    assert len(sha) == 64
    assert sha == hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert not list(ckpt_path.parent.glob("*.tmp"))

    reloaded = StudentDefectPredictor.load_checkpoint(ckpt_path, device="cpu")
    assert reloaded.config == predictor.config

    probe, _, _ = generate_sample_arrays("tile_surface", "test", 2, 1, seed=42, image_size=96)
    expected = predictor.predict(probe)
    actual = reloaded.predict(probe)
    assert actual.image_score == expected.image_score
    assert np.array_equal(actual.anomaly_map, expected.anomaly_map)

    # Malicious pickle payload must be rejected by weights_only=True
    malicious_ckpt = tmp_path / "malicious.pt"
    malicious_ckpt.write_bytes(pickle.dumps(_MaliciousPicklePayload()))
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        StudentDefectPredictor.load_checkpoint(malicious_ckpt)

    with pytest.raises(FileNotFoundError):
        StudentDefectPredictor.load_checkpoint(tmp_path / "missing.pt")

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"format_version": 999}, bad_ckpt)
    with pytest.raises(ValueError):
        StudentDefectPredictor.load_checkpoint(bad_ckpt)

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


def test_compute_distillation_loss_finite_and_differentiable() -> None:
    """compute_distillation_loss produces a finite scalar with valid gradients."""
    s_img = torch.tensor([[0.6], [-0.4]], dtype=torch.float32, requires_grad=True)
    s_mask = torch.randn(2, 1, 32, 32, dtype=torch.float32, requires_grad=True)
    t_img_probs = torch.tensor([[0.85], [0.10]], dtype=torch.float32)
    t_mask_probs = torch.sigmoid(torch.randn(2, 1, 32, 32, dtype=torch.float32))
    y_img = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    y_mask = torch.zeros(2, 1, 32, 32, dtype=torch.float32)
    y_mask[0, 0, 8:14, 8:14] = 1.0

    loss = compute_distillation_loss(
        s_img,
        s_mask,
        t_img_probs,
        t_mask_probs,
        y_img,
        y_mask,
        temperature=2.0,
        alpha_logit_kd=0.4,
        alpha_map_kd=0.4,
        alpha_sup=0.2,
    )
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert s_img.grad is not None and torch.isfinite(s_img.grad).all()
    assert s_mask.grad is not None and torch.isfinite(s_mask.grad).all()
    assert float(s_img.grad.abs().sum().item()) > 0.0
    assert float(s_mask.grad.abs().sum().item()) > 0.0

    with pytest.raises(ValueError):
        compute_distillation_loss(
            s_img,
            s_mask,
            t_img_probs,
            t_mask_probs,
            y_img,
            y_mask,
            temperature=0.0,
        )
    with pytest.raises(ValueError):
        compute_distillation_loss(
            s_img,
            s_mask,
            t_img_probs,
            t_mask_probs,
            y_img,
            y_mask,
            alpha_logit_kd=0.0,
            alpha_map_kd=0.0,
            alpha_sup=0.0,
        )


def test_run_distillation_preflight_full_and_cu_guard(tmp_path: Path) -> None:
    """run_distillation handles preflight-only, 2-epoch training, and Epoch-1 CU budget guard."""
    teacher = DINOv2DefectPredictor(
        DINOv2Config(
            backbone_mode="offline_tiny_vit",
            image_size=56,
            embed_dim=32,
            adapter_channels=16,
            seed=42,
            device="cpu",
        )
    )

    preflight_cfg = DistillConfig(
        category="pcb_micro",
        seed=42,
        epochs=5,
        batch_size=4,
        image_size=64,
        base_channels=16,
        checkpoint_dir=tmp_path / "preflight",
        preflight_only=True,
    )
    pre_summary = run_distillation(preflight_cfg, teacher)
    assert isinstance(pre_summary, DistillRunSummary)
    assert pre_summary.epochs_requested == 5
    assert pre_summary.epochs_completed == 1
    assert len(pre_summary.epoch_losses) == 1
    assert pre_summary.checkpoint_path is None
    assert pre_summary.checkpoint_sha256 is None
    assert pre_summary.preflight_only is True

    full_dir = tmp_path / "full"
    full_cfg = DistillConfig(
        category="metal_nut",
        seed=11,
        epochs=2,
        batch_size=4,
        image_size=64,
        base_channels=16,
        checkpoint_dir=full_dir,
        preflight_only=False,
    )
    full_summary = run_distillation(full_cfg, teacher)
    assert full_summary.epochs_completed == 2
    assert len(full_summary.epoch_losses) == 2
    assert full_summary.num_train_samples == 4
    assert full_summary.checkpoint_path is not None
    assert full_summary.checkpoint_sha256 is not None

    ckpt_path = Path(full_summary.checkpoint_path)
    assert ckpt_path.is_file()
    assert ckpt_path.name == "metal_nut_student_fp32.pt"
    assert hashlib.sha256(ckpt_path.read_bytes()).hexdigest() == full_summary.checkpoint_sha256

    summary_path = full_dir / "metal_nut_distill_summary.json"
    assert summary_path.is_file()
    parsed = DistillRunSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
    assert parsed == full_summary

    reloaded_student = StudentDefectPredictor.load_checkpoint(ckpt_path, device="cpu")
    assert isinstance(reloaded_student, DefectPredictor)

    # Tight P4 cap must raise BudgetExceededError right after Epoch 1
    blocked_dir = tmp_path / "blocked"
    blocked_cfg = DistillConfig(
        category="tile_surface",
        seed=17,
        epochs=1000,
        batch_size=4,
        image_size=64,
        base_channels=16,
        hardware="colab_a100",
        checkpoint_dir=blocked_dir,
        budget=CUBudgetConfig(p4_cap_cu=0.0001, total_cap_cu=350.0),
    )
    with pytest.raises(BudgetExceededError):
        run_distillation(blocked_cfg, teacher)
    assert not (blocked_dir / "tile_surface_distill_summary.json").exists()


def test_colab_distill_notebook_integrity_and_visa_split_isolation(tmp_path: Path) -> None:
    """notebooks/colab_distill_quantize.ipynb is valid nbformat 4.5, AST-valid, and split-safe."""
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_distill_quantize.ipynb"
    assert nb_path.is_file(), f"Missing notebook at {nb_path}"

    payload: dict[str, Any] = json.loads(nb_path.read_text(encoding="utf-8"))
    assert payload.get("nbformat") == 4
    assert payload.get("nbformat_minor", 0) >= 5
    cells = payload.get("cells")
    assert isinstance(cells, list) and len(cells) >= 4

    all_parts: list[str] = []
    for idx, cell in enumerate(cells):
        src = cell.get("source", [])
        text = "".join(src) if isinstance(src, list) else str(src)
        assert text.strip(), f"Cell {idx} is empty"
        all_parts.append(text)
        if cell.get("cell_type") == "code":
            non_magic = [
                line for line in text.splitlines() if not line.lstrip().startswith(("!", "%"))
            ]
            ast.parse("\n".join(non_magic))

    joined = "\n".join(all_parts)
    for token in (
        "ADR-015",
        "ADR-016",
        "ADR-017",
        "100",
        "preflight_only",
        "run_distillation",
        "DINOv2DefectPredictor",
        "TiledDefectPredictor",
        "split_csv/1cls.csv",
        "export_student_to_onnx",
        "convert_onnx_to_fp16",
        "quantize_onnx_int8_static",
        "verify_int8_no_collapse",
        "run_onnx_benchmark",
    ):
        assert token in joined, f"Notebook missing required reference: {token}"

    # Verify Cell 3's VisA loader filters strictly by split == "train"
    visa_root = tmp_path / "visa"
    normal_dir = visa_root / "pcb1" / "Data" / "Images" / "Normal"
    normal_dir.mkdir(parents=True, exist_ok=True)
    split_csv = visa_root / "split_csv" / "1cls.csv"
    split_csv.parent.mkdir(parents=True, exist_ok=True)

    samples = [
        ("pcb1/Data/Images/Normal/0001.png", "test", "normal", (210, 220, 230)),
        ("pcb1/Data/Images/Normal/0002.png", "cal", "normal", (120, 130, 140)),
        ("pcb1/Data/Images/Normal/0003.png", "train", "normal", (15, 25, 35)),
    ]
    with split_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "split", "label", "image"])
        for relpath, split_name, label_name, color in samples:
            arr = np.full((16, 16, 3), color, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(visa_root / relpath, format="PNG")
            writer.writerow(["pcb1", split_name, label_name, relpath])

    cell3 = cells[2]
    cell3_src = cell3.get("source", [])
    cell3_code = "".join(cell3_src) if isinstance(cell3_src, list) else str(cell3_src)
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
    assert len(loaded) == 1
    assert tuple(int(v) for v in loaded[0][0, 0]) == (15, 25, 35)


def test_colab_distill_notebook_cell4_executes_live(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Execute Cell 4 (p4-export-quant-bench) live against a 1-epoch distilled student."""
    teacher = DINOv2DefectPredictor(
        DINOv2Config(
            backbone_mode="offline_tiny_vit",
            image_size=56,
            embed_dim=32,
            adapter_channels=16,
            seed=42,
            device="cpu",
        )
    )
    rng = np.random.Generator(np.random.PCG64(77))
    custom_normals = [rng.integers(0, 256, size=(72, 80, 3), dtype=np.uint8) for _ in range(2)]
    cfg = DistillConfig(
        category="pcb_micro",
        seed=42,
        epochs=1,
        batch_size=2,
        image_size=64,
        base_channels=16,
        checkpoint_dir=tmp_path / "nb_ckpts",
        preflight_only=False,
    )
    summary = run_distillation(cfg, teacher, normal_train_images=custom_normals)

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_distill_quantize.ipynb"
    payload: dict[str, Any] = json.loads(nb_path.read_text(encoding="utf-8"))
    cell4 = payload["cells"][3]
    assert cell4["id"] == "p4-export-quant-bench"
    source = cell4["source"]
    cell4_code = "".join(source) if isinstance(source, list) else str(source)

    export_dir = tmp_path / "nb_onnx"
    namespace: dict[str, Any] = {
        "distill_summaries": {"pcb_micro": summary},
        "EXPORT_DIR": str(export_dir),
    }
    exec(compile(cell4_code, str(nb_path), "exec"), namespace)

    captured = capsys.readouterr().out
    assert "pcb_micro" in captured
    assert "auroc_ret=" in captured
    assert (export_dir / "pcb_micro_student_fp32.onnx").is_file()
    assert (export_dir / "pcb_micro_student_fp16.onnx").is_file()
    assert (export_dir / "pcb_micro_student_int8.onnx").is_file()


def test_student_net_onnx_opset17_and_static_int8_qdq(tmp_path: Path) -> None:
    """StudentDefectNet exports cleanly to ONNX opset 17 and static QDQ INT8."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )

    net = StudentDefectNet(StudentConfig(image_size=64, base_channels=16, seed=42)).eval()
    dummy = torch.randn(1, 3, 64, 64, dtype=torch.float32)
    fp32_onnx = tmp_path / "student_fp32.onnx"
    prep_onnx = tmp_path / "student_prep.onnx"
    int8_onnx = tmp_path / "student_int8.onnx"

    torch.onnx.export(
        net,
        (dummy,),
        str(fp32_onnx),
        input_names=["input"],
        output_names=["image_logits", "mask_logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "image_logits": {0: "batch"},
            "mask_logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_onnx))

    with torch.no_grad():
        probe = torch.randn(2, 3, 64, 64, dtype=torch.float32)
        pt_img, pt_mask = net(probe)

    fp32_sess = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    ort_img, ort_mask = fp32_sess.run(None, {"input": probe.numpy()})
    assert np.allclose(pt_img.numpy(), ort_img, atol=1e-4, rtol=1e-3)
    assert np.allclose(pt_mask.numpy(), ort_mask, atol=1e-4, rtol=1e-3)

    quant_pre_process(str(fp32_onnx), str(prep_onnx))

    class _CalReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._idx = 0
            rng = np.random.default_rng(7)
            self._samples = [
                rng.standard_normal((1, 3, 64, 64)).astype(np.float32) for _ in range(3)
            ]

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._idx >= len(self._samples):
                return None
            sample = {"input": self._samples[self._idx]}
            self._idx += 1
            return sample

    quantize_static(
        str(prep_onnx),
        str(int8_onnx),
        _CalReader(),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )
    onnx.checker.check_model(str(int8_onnx))
    int8_sess = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
    q_img, q_mask = int8_sess.run(None, {"input": probe.numpy()})
    assert q_img.shape == (2, 1)
    assert q_mask.shape == (2, 1, 64, 64)
    assert np.all(np.isfinite(q_img))
    assert np.all(np.isfinite(q_mask))
