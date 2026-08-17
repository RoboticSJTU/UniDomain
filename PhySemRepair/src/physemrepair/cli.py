"""Thin command-line entry points for configuration-driven experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from physemrepair.artifacts import canonical_json
from physemrepair.config import load_experiment_config
from physemrepair.workspace import PhySemRepairWorkspace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "experiment"
    / "failure15_gpt41.json"
)


def build_failure15_parser() -> argparse.ArgumentParser:
    """Build the legacy-compatible failure-15 command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Run a composed PhySemRepair experiment on the frozen "
            "failure-15 benchmark."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_EXPERIMENT_CONFIG,
        help="Strict experiment composition JSON.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Override the task manifest selected by the config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override the config output directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override the configured worker count.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the configured OpenAI-compatible model.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help=(
            "Run only the named task. Repeat to select multiple tasks; "
            "manifest order is preserved."
        ),
    )
    parser.add_argument(
        "--fast-downward",
        type=Path,
        default=None,
        help=(
            "Path to fast-downward.py; otherwise use the planner "
            "environment variable named by the config."
        ),
    )
    return parser


def run_failure15(argv: Sequence[str] | None = None) -> int:
    """Load one experiment, build its workspace, and execute it."""

    args = build_failure15_parser().parse_args(argv)
    loaded = load_experiment_config(
        args.config,
        project_root=PROJECT_ROOT,
    )
    workspace = PhySemRepairWorkspace(
        loaded,
        output_directory=args.output,
        benchmark_manifest=args.benchmark,
        fast_downward=args.fast_downward,
        model=args.model,
        workers=args.workers,
        task_ids=args.task_id,
    )
    result = workspace.run()
    print(canonical_json(result.summary), end="")
    return result.exit_code


def main() -> int:
    """Console-script entry point."""

    return run_failure15()


__all__ = [
    "DEFAULT_EXPERIMENT_CONFIG",
    "PROJECT_ROOT",
    "build_failure15_parser",
    "main",
    "run_failure15",
]


if __name__ == "__main__":
    raise SystemExit(main())
