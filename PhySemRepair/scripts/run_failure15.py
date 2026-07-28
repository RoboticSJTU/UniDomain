#!/usr/bin/env python3
"""Compatibility entry point for the failure-15 experiment.

Experiment assembly lives in :mod:`physemrepair.workspace`; this file remains
deliberately thin so existing commands and imports keep working.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from physemrepair.artifacts import (
    artifact_receipt as _receipt,
    canonical_json as _canonical_json,
    next_attempt as _next_attempt,
    read_object as _read_object,
    write_json as _write_json,
)
from physemrepair.cli import (
    PROJECT_ROOT,
    build_failure15_parser,
    run_failure15,
)
from physemrepair.datasets import (
    Benchmark,
    TaskInput,
    load_benchmark as _load_benchmark,
)
from physemrepair.pipeline import run_physem_repair
from physemrepair.runner import NO_VERIFIED_SOLUTION
from physemrepair.workspace import configure_runtime

DEFAULT_BENCHMARK = (
    PROJECT_ROOT / "benchmarks" / "failure15" / "manifest.json"
)

# Compatibility note: the runner still writes method artifacts under
# attempt / "physemrepair"; the Workspace refactor changes no output contract.


def _configure_runtime(*, fast_downward: Path) -> None:
    """Compatibility wrapper for the former script-local helper."""

    configure_runtime(
        project_root=PROJECT_ROOT,
        fast_downward=fast_downward,
    )


def _parse_args() -> argparse.Namespace:
    """Compatibility wrapper around the package-owned parser."""

    return build_failure15_parser().parse_args()


def main() -> int:
    """Run the configured failure-15 workspace."""

    return run_failure15()


__all__ = [
    "Benchmark",
    "DEFAULT_BENCHMARK",
    "NO_VERIFIED_SOLUTION",
    "PROJECT_ROOT",
    "TaskInput",
    "_canonical_json",
    "_configure_runtime",
    "_load_benchmark",
    "_next_attempt",
    "_parse_args",
    "_read_object",
    "_receipt",
    "_write_json",
    "main",
    "run_physem_repair",
]


if __name__ == "__main__":
    raise SystemExit(main())
