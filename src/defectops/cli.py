"""Command-line interface for DefectOps."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from defectops import __version__
from defectops._phase import todo

_DEVICE_CHOICES: tuple[str, ...] = ("auto", "cuda", "cpu")
_HARDWARE_CHOICES: tuple[str, ...] = (
    "local_cpu",
    "local_rtx3080",
    "colab_t4",
    "colab_l4",
    "colab_a100",
)
_PHASE_STUBS: dict[str, str] = {}
_CAL_SPLIT_SCHEDULE: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (2, 1), (3, 1))


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``defectops`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="defectops",
        description="Industrial surface-defect anomaly detection and MLOps pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("version", help="Print the installed defectops version.")

    smoke_parser = subparsers.add_parser(
        "smoke",
        help="Run a synthetic PyTorch smoke training loop.",
    )
    smoke_parser.add_argument("--epochs", type=int, default=1, help="Number of smoke epochs.")
    smoke_parser.add_argument("--batch-size", type=int, default=4, help="Training batch size.")
    smoke_parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Square input image size in pixels.",
    )
    smoke_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    smoke_parser.add_argument(
        "--device",
        choices=_DEVICE_CHOICES,
        default="auto",
        help="Target PyTorch execution device.",
    )
    smoke_parser.add_argument(
        "--hardware",
        choices=_HARDWARE_CHOICES,
        default="local_rtx3080",
        help="Hardware profile for compute-unit accounting.",
    )
    smoke_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit the SmokeTrainResult payload as formatted JSON.",
    )

    fixtures_parser = subparsers.add_parser(
        "fixtures",
        help="Generate procedural defect fixtures or verify an existing manifest.",
    )
    fixtures_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tests/fixtures"),
        help="Directory for generated fixture artifacts.",
    )
    fixtures_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    fixtures_parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Square fixture image size in pixels.",
    )
    fixtures_parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify the fixture manifest instead of generating fixtures.",
    )
    fixtures_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("tests/fixtures/manifest.json"),
        help="Path to the fixture manifest JSON file for --verify.",
    )

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Download, verify SHA-256 checksums, and optionally extract datasets.",
    )
    fetch_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to the dataset manifest JSON file (defaults to packaged manifest).",
    )
    fetch_parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory for downloaded raw archives and extracted datasets.",
    )
    fetch_parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        default=None,
        help="Repeatable dataset name from manifest.",
    )
    fetch_parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download archives even if a verified file already exists locally.",
    )
    fetch_parser.add_argument(
        "--extract",
        action="store_true",
        help="Safely extract verified tar archives into <raw-dir>/<dataset>.",
    )
    fetch_parser.add_argument(
        "--allow-unpinned",
        action="store_true",
        help="Explicitly allow fetching datasets whose manifest sha256 is null.",
    )
    fetch_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit FetchResult entries as formatted JSON.",
    )

    split_parser = subparsers.add_parser(
        "split",
        help="Build deterministic zero-leakage train/cal/val/test dataset splits.",
    )
    split_parser.add_argument(
        "--source",
        choices=("fixtures",),
        default="fixtures",
        help="Input dataset source to split.",
    )
    split_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    split_parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Square image size in pixels when generating fixture splits.",
    )
    split_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/splits.json"),
        help="Destination path for the split manifest JSON file.",
    )
    split_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit the SplitManifest payload as formatted JSON.",
    )

    ood_grid_parser = subparsers.add_parser(
        "ood-grid",
        help="Render a labeled OOD corruption contact-sheet PNG across severities.",
    )
    ood_grid_parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/eval_tmp/ood_grid.png"),
        help="Destination path for the contact-sheet PNG image.",
    )
    ood_grid_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    ood_grid_parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Square tile size in pixels for each contact-sheet cell.",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run zero-leakage PatchCore evaluation across Clean and OOD regimes.",
    )
    eval_parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Evaluation split ('val' or 'test').",
    )
    eval_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    eval_parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Square evaluation image size in pixels.",
    )
    eval_parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use pretrained ImageNet ResNet-18 weights instead of offline deterministic weights.",
    )
    eval_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit the EvalReport payload as formatted JSON.",
    )
    eval_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional destination path to write the EvalReport JSON artifact.",
    )

    gate_neg_parser = subparsers.add_parser(
        "gate-negative",
        help="Run mutation-precondition negative controls to verify gate rejection.",
    )
    gate_neg_parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Evaluation split ('val' or 'test').",
    )
    gate_neg_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    gate_neg_parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Square evaluation image size in pixels.",
    )
    gate_neg_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit the NegativeGateReport payload as formatted JSON.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train the DINOv2 multi-scale anomaly adapter with 1-epoch CU pre-flight guard.",
    )
    train_parser.add_argument(
        "--category",
        type=str,
        default="pcb_micro",
        help="Target defect category to train on.",
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of training epochs.",
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size.",
    )
    train_parser.add_argument(
        "--image-size",
        type=int,
        default=112,
        help="Square input image size in pixels (must be divisible by 14).",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed.",
    )
    train_parser.add_argument(
        "--backbone-mode",
        choices=("offline_tiny_vit", "dinov2_vits14"),
        default="offline_tiny_vit",
        help="Backbone variant ('offline_tiny_vit' for offline CI or 'dinov2_vits14').",
    )
    train_parser.add_argument(
        "--device",
        choices=_DEVICE_CHOICES,
        default="cpu",
        help="Target PyTorch execution device.",
    )
    train_parser.add_argument(
        "--hardware",
        choices=_HARDWARE_CHOICES,
        default="local_rtx3080",
        help="Hardware profile for compute-unit accounting.",
    )
    train_parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("artifacts/checkpoints"),
        help="Directory for adapter checkpoints and training summary JSON.",
    )
    train_parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Stop after Epoch 1 CU pre-flight projection without writing a checkpoint.",
    )
    train_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit the TrainRunSummary payload as formatted JSON.",
    )

    export_parser = subparsers.add_parser(
        "export",
        help="Export StudentDefectNet to parity-verified ONNX FP32 and FP16/INT8 artifacts.",
    )
    export_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/eval_tmp/onnx"),
        help="Destination directory for exported ONNX artifacts.",
    )
    export_parser.add_argument(
        "--image-size",
        type=int,
        default=112,
        help="Square input image size in pixels (divisible by 8).",
    )
    export_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    export_parser.add_argument(
        "--base-channels",
        type=int,
        default=16,
        help="Base channel width for freshly instantiated StudentDefectNet.",
    )
    export_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional student checkpoint (.pt) to export instead of a fresh model.",
    )
    export_parser.add_argument(
        "--skip-quantize",
        action="store_true",
        help="Export only FP32 ONNX without FP16 conversion or static QDQ INT8 PTQ.",
    )
    export_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit exported artifact metadata as formatted JSON.",
    )

    bench_parser = subparsers.add_parser(
        "bench",
        help="Run hardware-tagged ONNX FP32/FP16/INT8 Pareto latency and RSS benchmark.",
    )
    bench_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/eval_tmp/bench"),
        help="Directory for temporary exported ONNX benchmark artifacts.",
    )
    bench_parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Number of unmeasured warmup runs per variant.",
    )
    bench_parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Number of timed inference runs per variant.",
    )
    bench_parser.add_argument(
        "--image-size",
        type=int,
        default=112,
        help="Square input image size in pixels (divisible by 8).",
    )
    bench_parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    bench_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit the ParetoBenchmarkReport payload as formatted JSON.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Run the PyTorch-free FastAPI ONNX Runtime inference service and workbench UI.",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind the Uvicorn server.",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to bind the Uvicorn server.",
    )
    serve_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing serve_manifest.json and exported ONNX artifacts "
            "(defaults to $DEFECTOPS_ARTIFACTS_DIR or artifacts/serve)."
        ),
    )
    serve_parser.add_argument(
        "--default-variant",
        type=str,
        default="student_int8",
        help="Default ONNX model variant used by POST /inspect when omitted.",
    )
    serve_parser.add_argument(
        "--auto-prepare",
        action="store_true",
        help="Export default ONNX artifacts and manifest if missing before starting Uvicorn.",
    )
    serve_parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare default serving artifacts into --artifacts-dir and print manifest path.",
    )

    for cmd, phase in _PHASE_STUBS.items():
        subparsers.add_parser(cmd, help=f"[Phase {phase} stub] Not yet implemented.")

    return parser


def _run_smoke(args: argparse.Namespace) -> int:
    """Execute the ``smoke`` subcommand with lazy PyTorch imports."""
    from defectops.train.config import TrainConfig
    from defectops.train.smoke import run_smoke_train

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        seed=args.seed,
        device=args.device,
        hardware=args.hardware,
    )
    result = run_smoke_train(config)
    if args.as_json:
        print(result.model_dump_json(indent=2))
    else:
        print(
            f"smoke ok: device={result.device} epochs={result.epochs} "
            f"loss={result.initial_loss:.4f}->{result.final_loss:.4f} "
            f"runtime={result.runtime_sec:.2f}s "
            f"l4_10ep_cu={result.colab_l4_projected_10ep_cu:.4f} "
            f"sha256={result.weights_sha256[:12]}"
        )
    return 0


def _run_fixtures(args: argparse.Namespace) -> int:
    """Execute the ``fixtures`` subcommand."""
    from defectops.data.fixtures import generate_fixtures, verify_fixture_manifest

    if args.verify:
        manifest = verify_fixture_manifest(args.manifest)
        print(f"Verified {len(manifest.samples)} fixture samples from {args.manifest}.")
    else:
        manifest = generate_fixtures(
            args.output_dir,
            seed=args.seed,
            image_size=args.image_size,
        )
        print(
            f"Generated {len(manifest.samples)} fixture samples in {args.output_dir} "
            f"(seed={manifest.seed}, image_size={manifest.image_size})."
        )
    return 0


def _run_fetch(args: argparse.Namespace) -> int:
    """Execute the ``fetch`` subcommand."""
    from defectops.data.fetch import DEFAULT_MANIFEST_PATH, fetch_all

    manifest_path = args.manifest if args.manifest is not None else DEFAULT_MANIFEST_PATH
    results = fetch_all(
        manifest_path=manifest_path,
        raw_dir=args.raw_dir,
        datasets=args.datasets,
        force=args.force,
        extract=args.extract,
        allow_unpinned=args.allow_unpinned,
    )
    if args.as_json:
        print(json.dumps([res.model_dump(mode="json") for res in results], indent=2))
    else:
        for res in results:
            status = "skipped" if res.skipped_existing else "fetched"
            extracted = f" extracted={res.extracted_dir}" if res.extracted_dir is not None else ""
            print(
                f"{res.dataset}: {status} path={res.archive_path} "
                f"bytes={res.bytes_downloaded} sha256={res.sha256[:12]}{extracted}"
            )
    return 0


def _run_split(args: argparse.Namespace) -> int:
    """Execute the ``split`` subcommand."""
    from defectops.data.splits import build_splits_from_fixtures, save_split_manifest

    manifest = build_splits_from_fixtures(seed=args.seed, image_size=args.image_size)
    out_path = save_split_manifest(manifest, args.output)
    if args.as_json:
        print(manifest.model_dump_json(indent=2))
    else:
        parts: list[str] = []
        for category, split_map in manifest.category_counts.items():
            split_summary = ",".join(
                f"{split}={counts['total']}" for split, counts in split_map.items()
            )
            parts.append(f"{category}({split_summary})")
        print(
            f"Wrote {len(manifest.assignments)} split assignments to {out_path}: "
            + "; ".join(parts)
        )
    return 0


def _run_ood_grid(args: argparse.Namespace) -> int:
    """Execute the ``ood-grid`` subcommand."""
    from defectops.data.ood import render_ood_grid

    out_path = render_ood_grid(
        args.output,
        seed=args.seed,
        image_size=args.image_size,
    )
    print(str(out_path))
    return 0


def _run_eval(args: argparse.Namespace) -> int:
    """Execute the ``eval`` subcommand."""
    from defectops.eval.run import format_eval_markdown, run_fixture_eval

    report = run_fixture_eval(
        split=args.split,
        seed=args.seed,
        image_size=args.image_size,
        pretrained=args.pretrained,
    )
    report_json = report.model_dump_json(indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n", encoding="utf-8")

    if args.as_json:
        print(report_json)
    else:
        print(format_eval_markdown(report))
    return 0 if report.gate.passed else 1


def _run_gate_negative(args: argparse.Namespace) -> int:
    """Execute the ``gate-negative`` subcommand."""
    from defectops.eval.run import run_negative_gate_controls

    neg_report = run_negative_gate_controls(
        split=args.split,
        seed=args.seed,
        image_size=args.image_size,
    )
    if args.as_json:
        print(neg_report.model_dump_json(indent=2))
    else:
        verdict = "PASSED" if neg_report.passed else "FAILED"
        print(f"gate-negative verdict: {verdict}")
        for ctrl in neg_report.controls:
            failed_str = ",".join(ctrl.failed_checks) if ctrl.failed_checks else "none"
            print(
                f"  - {ctrl.name}: precondition_passed={ctrl.precondition_passed} "
                f"gate_rejected={ctrl.gate_rejected} passed={ctrl.passed} "
                f"failed_checks=[{failed_str}] ({ctrl.precondition_detail})"
            )
    return 0 if neg_report.passed else 1


def _run_train(args: argparse.Namespace) -> int:
    """Execute the ``train`` subcommand with lazy PyTorch imports."""
    from defectops.train.runner import DINOv2TrainConfig, run_training

    config = DINOv2TrainConfig(
        category=args.category,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        seed=args.seed,
        backbone_mode=args.backbone_mode,
        device=args.device,
        hardware=args.hardware,
        checkpoint_dir=args.checkpoint_dir,
        preflight_only=args.preflight_only,
    )
    summary = run_training(config)
    if args.as_json:
        print(summary.model_dump_json(indent=2))
    else:
        ckpt_info = (
            f"checkpoint={summary.checkpoint_path} sha256={summary.checkpoint_sha256[:12]}"
            if summary.checkpoint_path is not None and summary.checkpoint_sha256 is not None
            else "preflight_only=True"
        )
        print(
            f"train ok: category={summary.category} backbone={summary.backbone_mode} "
            f"device={summary.device} epochs={summary.epochs_completed}/{summary.epochs_requested} "
            f"loss={summary.initial_loss:.4f}->{summary.final_loss:.4f} "
            f"est_cu={summary.estimated_full_run_cu:.4f} actual_cu={summary.actual_cu_spent:.4f} "
            f"{ckpt_info}"
        )
    return 0


def _run_export(args: argparse.Namespace) -> int:
    """Execute the ``export`` subcommand with lazy PyTorch/ONNX imports."""
    from defectops.data.fixtures import CATEGORIES, generate_sample_arrays
    from defectops.export import (
        QuantizationCalSample,
        convert_onnx_to_fp16,
        export_model_to_onnx,
        quantize_onnx_int8_static,
    )
    from defectops.models.distill import (
        StudentConfig,
        StudentDefectNet,
        StudentDefectPredictor,
    )

    if args.checkpoint is not None:
        student_net = StudentDefectPredictor.load_checkpoint(args.checkpoint, device="cpu").net
    else:
        student_cfg = StudentConfig(
            image_size=args.image_size,
            base_channels=args.base_channels,
            seed=args.seed,
        )
        student_net = StudentDefectNet(student_cfg)
    student_net.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "student_fp32.onnx"
    fp32_result = export_model_to_onnx(
        student_net,
        fp32_path,
        image_size=args.image_size,
        opset_version=17,
        verify_parity=True,
        seed=args.seed,
    )

    payload: dict[str, object] = {"fp32": fp32_result.model_dump(mode="json")}
    fp16_result = None
    int8_result = None
    if not args.skip_quantize:
        fp16_path = out_dir / "student_fp16.onnx"
        int8_path = out_dir / "student_int8.onnx"
        fp16_result = convert_onnx_to_fp16(fp32_path, fp16_path)

        cal_samples: list[QuantizationCalSample] = []
        for category in CATEGORIES:
            for idx, label in _CAL_SPLIT_SCHEDULE:
                rgb, _, _ = generate_sample_arrays(
                    category=category,
                    split="cal",
                    index=idx,
                    label=label,
                    seed=args.seed,
                    image_size=args.image_size,
                )
                cal_samples.append(
                    QuantizationCalSample(
                        sample_id=f"{category}_cal_{idx:02d}",
                        split="cal",
                        image=rgb,
                    )
                )

        int8_result = quantize_onnx_int8_static(
            fp32_path,
            int8_path,
            cal_samples,
            image_size=args.image_size,
        )
        payload["fp16"] = fp16_result.model_dump(mode="json")
        payload["int8"] = int8_result.model_dump(mode="json")

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        parts = [
            f"fp32={fp32_result.onnx_path} "
            f"(size={fp32_result.model_size_mb:.3f}MB "
            f"sha256={fp32_result.onnx_sha256[:12]} parity={fp32_result.parity_passed})"
        ]
        if fp16_result is not None:
            parts.append(
                f"fp16={fp16_result.output_onnx_path} "
                f"(size={fp16_result.output_size_mb:.3f}MB "
                f"sha256={fp16_result.output_sha256[:12]})"
            )
        if int8_result is not None:
            parts.append(
                f"int8={int8_result.output_onnx_path} "
                f"(size={int8_result.output_size_mb:.3f}MB "
                f"sha256={int8_result.output_sha256[:12]} cal={int8_result.num_cal_samples})"
            )
        print("export ok: " + " | ".join(parts))
    return 0


def _run_bench(args: argparse.Namespace) -> int:
    """Execute the ``bench`` subcommand with lazy benchmark imports."""
    from defectops.eval.benchmark import (
        BenchmarkConfig,
        format_benchmark_markdown,
        run_fixture_pareto_benchmark,
    )

    report = run_fixture_pareto_benchmark(
        output_dir=args.output_dir,
        config=BenchmarkConfig(
            warmup_runs=args.warmup,
            timed_runs=args.runs,
            image_size=args.image_size,
            seed=args.seed,
        ),
    )
    if args.as_json:
        print(report.model_dump_json(indent=2))
    else:
        print(format_benchmark_markdown(report))
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    """Execute the ``serve`` subcommand with lazy serving imports."""
    from defectops.serve import (
        ServeConfig,
        prepare_default_serve_artifacts,
        run_server,
    )

    if args.artifacts_dir is not None:
        artifacts_dir = args.artifacts_dir
    else:
        env_dir = os.environ.get("DEFECTOPS_ARTIFACTS_DIR", "").strip()
        artifacts_dir = Path(env_dir) if env_dir else Path("artifacts/serve")

    config = ServeConfig(
        artifacts_dir=artifacts_dir,
        default_variant=args.default_variant,
    )
    if args.prepare_only:
        manifest_path = prepare_default_serve_artifacts(config.artifacts_dir)
        print(str(manifest_path))
        return 0

    run_server(
        config,
        host=args.host,
        port=args.port,
        auto_prepare=args.auto_prepare,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the DefectOps CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"defectops {__version__}")
        return 0
    if args.command == "smoke":
        return _run_smoke(args)
    if args.command == "fixtures":
        return _run_fixtures(args)
    if args.command == "fetch":
        return _run_fetch(args)
    if args.command == "split":
        return _run_split(args)
    if args.command == "ood-grid":
        return _run_ood_grid(args)
    if args.command == "eval":
        return _run_eval(args)
    if args.command == "gate-negative":
        return _run_gate_negative(args)
    if args.command == "train":
        return _run_train(args)
    if args.command == "export":
        return _run_export(args)
    if args.command == "bench":
        return _run_bench(args)
    if args.command == "serve":
        return _run_serve(args)

    phase = _PHASE_STUBS[args.command]
    todo(phase, args.command)
