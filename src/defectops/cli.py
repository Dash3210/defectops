"""Command-line interface for DefectOps."""

from __future__ import annotations

import argparse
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
    "fetch": "P1",
    "split": "P1",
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

    phase = _PHASE_STUBS[args.command]
    todo(phase, args.command)
