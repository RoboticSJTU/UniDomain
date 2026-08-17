"""Strict loader for the self-contained frozen failure benchmark.

All artifact paths in the manifest are resolved relative to the manifest
directory and must stay inside it.  Loading validates the complete frozen
cohort before applying an optional task selection, so selecting one task
cannot hide a malformed artifact belonging to another task.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from physemrepair.artifacts import read_object
from physemrepair.datasets.base_dataset import BaseDataset

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_FAILURE_COHORT_SIZE = 15


@dataclass(frozen=True)
class TaskInput:
    """One immutable task entry from a frozen benchmark manifest."""

    task_id: str
    instruction: str
    image: Path
    first_pass_problem: Path
    baseline_problem: Path
    baseline_plan: Path
    solution_found: bool


@dataclass(frozen=True)
class Benchmark:
    """A validated benchmark and its resolved task artifacts."""

    manifest: Path
    meta_domain: Path
    tasks: tuple[TaskInput, ...]


def _required_string(
    raw: Mapping[str, object],
    key: str,
    *,
    context: str,
) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return value


def _manifest_path(
    raw: Mapping[str, object],
    key: str,
    *,
    context: str,
    base: Path,
) -> Path:
    value = _required_string(raw, key, context=context)
    declared = Path(value)
    if declared.is_absolute():
        raise ValueError(f"{context}.{key} must be relative to the manifest")
    benchmark_root = base.resolve()
    resolved = (benchmark_root / declared).resolve()
    if not resolved.is_relative_to(benchmark_root):
        raise ValueError(
            f"{context}.{key} must stay within the benchmark directory"
        )
    if not resolved.is_file():
        raise FileNotFoundError(
            f"{context}.{key} does not resolve to a file: {resolved}"
        )
    return resolved


@dataclass(frozen=True)
class FrozenManifestDataset(BaseDataset[Benchmark]):
    """Load the fixed 15-task benchmark used by the published experiment."""

    manifest_path: Path

    def load(self, task_ids: Sequence[str] = ()) -> Benchmark:
        """Return a fully validated benchmark in manifest order."""

        manifest = Path(self.manifest_path).expanduser().resolve()
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        raw = read_object(manifest)
        base = manifest.parent
        meta_domain = _manifest_path(
            raw,
            "meta_domain",
            context="benchmark",
            base=base,
        )
        tasks_raw = raw.get("tasks")
        if (
            not isinstance(tasks_raw, list)
            or len(tasks_raw) != _FAILURE_COHORT_SIZE
        ):
            raise ValueError(
                "benchmark.tasks must contain exactly 15 task objects"
            )

        tasks: list[TaskInput] = []
        seen: set[str] = set()
        required_fields = {
            "task_id",
            "instruction",
            "image",
            "first_pass_problem",
            "baseline_problem",
            "baseline_plan",
            "solution_found",
        }
        for index, value in enumerate(tasks_raw):
            context = f"benchmark.tasks[{index}]"
            if not isinstance(value, dict):
                raise ValueError(f"{context} must be an object")
            missing = sorted(required_fields.difference(value))
            if missing:
                raise ValueError(
                    f"{context} is missing fields: {missing}"
                )
            task_id = _required_string(value, "task_id", context=context)
            if not _TASK_ID.fullmatch(task_id):
                raise ValueError(
                    f"{context}.task_id is not path-safe: {task_id!r}"
                )
            if task_id in seen:
                raise ValueError(f"Duplicate task_id: {task_id}")
            seen.add(task_id)
            solution_found = value.get("solution_found")
            if not isinstance(solution_found, bool):
                raise ValueError(
                    f"{context}.solution_found must be a boolean"
                )
            tasks.append(
                TaskInput(
                    task_id=task_id,
                    instruction=_required_string(
                        value,
                        "instruction",
                        context=context,
                    ),
                    image=_manifest_path(
                        value,
                        "image",
                        context=context,
                        base=base,
                    ),
                    first_pass_problem=_manifest_path(
                        value,
                        "first_pass_problem",
                        context=context,
                        base=base,
                    ),
                    baseline_problem=_manifest_path(
                        value,
                        "baseline_problem",
                        context=context,
                        base=base,
                    ),
                    baseline_plan=_manifest_path(
                        value,
                        "baseline_plan",
                        context=context,
                        base=base,
                    ),
                    solution_found=solution_found,
                )
            )

        requested_task_ids = list(dict.fromkeys(task_ids))
        if requested_task_ids:
            unknown = sorted(set(requested_task_ids).difference(seen))
            if unknown:
                raise ValueError(f"Unknown task ID value(s): {unknown}")
            requested = set(requested_task_ids)
            tasks = [
                task for task in tasks if task.task_id in requested
            ]

        return Benchmark(
            manifest=manifest,
            meta_domain=meta_domain,
            tasks=tuple(tasks),
        )


def load_benchmark(
    path: Path,
    *,
    task_ids: Sequence[str] = (),
) -> Benchmark:
    """Compatibility function for callers that do not retain a dataset."""

    return FrozenManifestDataset(path).load(task_ids=task_ids)


__all__ = [
    "Benchmark",
    "FrozenManifestDataset",
    "TaskInput",
    "load_benchmark",
]
