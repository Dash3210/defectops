"""Command-line interface for DefectOps."""

from __future__ import annotations

import argparse
import json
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
_PHASE_STUBS: dict[str, str] = {
    "eval": "P2",
    "gate-negative": "P2",
    "train": "P3",
    "export": "P4",
    "bench": "P4",
    "serve": "P5",
}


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

    phase = _PHASE_STUBS[args.command]
    todo(phase, args.command)
