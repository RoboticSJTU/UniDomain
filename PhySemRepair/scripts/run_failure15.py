#!/usr/bin/env python3
"""Run PhySemRepair on the self-contained frozen UniDomain failure-15 set.

The benchmark manifest supplies the two frozen baseline perception artifacts
and baseline plan for each task.  This runner never resamples those baseline
passes; only reviews selected by PhySemRepair may call the configured model.
Completed task attempts are immutable and are reused when a run is resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values
from physemrepair.pipeline import run_physem_repair

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCHMARK = PROJECT_ROOT / "benchmarks" / "failure15" / "manifest.json"
NO_VERIFIED_SOLUTION = "No verified solution found.\n"
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class TaskInput:
    task_id: str
    instruction: str
    image: Path
    first_pass_problem: Path
    baseline_problem: Path
    baseline_plan: Path
    solution_found: bool


@dataclass(frozen=True)
class Benchmark:
    manifest: Path
    meta_domain: Path
    tasks: tuple[TaskInput, ...]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: object) -> str:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(_canonical_json(value), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _receipt(path: Path, *, relative_to: Path | None = None) -> dict[str, object]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    display_path: str
    if relative_to is not None:
        try:
            display_path = resolved.relative_to(relative_to.resolve()).as_posix()
        except ValueError:
            display_path = os.path.relpath(resolved, relative_to.resolve())
    else:
        display_path = str(resolved)
    return {
        "path": display_path,
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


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
        raise ValueError(f"{context}.{key} must stay within the benchmark directory")
    if not resolved.is_file():
        raise FileNotFoundError(f"{context}.{key} does not resolve to a file: {resolved}")
    return resolved


def _load_benchmark(path: Path) -> Benchmark:
    manifest = path.expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    raw = _read_object(manifest)
    base = manifest.parent
    meta_domain = _manifest_path(
        raw,
        "meta_domain",
        context="benchmark",
        base=base,
    )
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) != 15:
        raise ValueError("benchmark.tasks must contain exactly 15 task objects")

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
            raise ValueError(f"{context} is missing fields: {missing}")
        task_id = _required_string(value, "task_id", context=context)
        if not _TASK_ID.fullmatch(task_id):
            raise ValueError(f"{context}.task_id is not path-safe: {task_id!r}")
        if task_id in seen:
            raise ValueError(f"Duplicate task_id: {task_id}")
        seen.add(task_id)
        solution_found = value.get("solution_found")
        if not isinstance(solution_found, bool):
            raise ValueError(f"{context}.solution_found must be a boolean")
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

    return Benchmark(
        manifest=manifest,
        meta_domain=meta_domain,
        tasks=tuple(tasks),
    )


def _configure_runtime(*, fast_downward: Path) -> None:
    dotenv: dict[str, str | None] = {}
    env_candidates = dict.fromkeys(
        (
            (Path.cwd() / ".env").resolve(),
            (PROJECT_ROOT / ".env").resolve(),
        )
    )
    for candidate in env_candidates:
        if candidate.is_file():
            dotenv.update(dotenv_values(candidate))

    api_key = os.environ.get("VVEAI_KEY") or dotenv.get("VVEAI_KEY")
    base_url = os.environ.get("VVEAI_BASE") or dotenv.get("VVEAI_BASE")
    if not api_key or not base_url:
        raise ValueError("Set VVEAI_KEY and VVEAI_BASE in the environment or a local .env")
    planner = fast_downward.expanduser().resolve()
    if not planner.is_file():
        raise FileNotFoundError(planner)

    os.environ["API_KEY"] = str(api_key)
    os.environ["BASE_URL"] = str(base_url)
    os.environ["CLIENT_TYPE"] = "OpenAI"
    os.environ["FAST_DOWNWARD_PATH"] = str(planner)


def _next_attempt(output: Path, task_id: str) -> tuple[int, Path, bool]:
    task_root = output / "tasks" / task_id
    task_root.mkdir(parents=True, exist_ok=True)
    completed: list[tuple[int, Path]] = []
    used: list[int] = []
    for path in task_root.glob("attempt_*"):
        if not path.is_dir():
            continue
        suffix = path.name.removeprefix("attempt_")
        try:
            number = int(suffix)
        except ValueError:
            continue
        used.append(number)
        result_path = path / "runner_result.json"
        if result_path.is_file():
            result = _read_object(result_path)
            if result.get("state") == "completed":
                completed.append((number, path))
    if completed:
        number, path = max(completed)
        return number, path, True
    number = max(used, default=0) + 1
    return number, task_root / f"attempt_{number:03d}", False


def _build_agent(*, model: str, save_dir: Path) -> object:
    from unidomain.configs.llm import LLMAgentConfig
    from unidomain.services.llm_agent import LLMAgent

    return LLMAgent(
        LLMAgentConfig(
            model=model,
            kwargs={"temperature": 0.0},
        ),
        save_dir,
    )


def _run_task(
    *,
    benchmark: Benchmark,
    task: TaskInput,
    model: str,
    attempt_number: int,
    attempt: Path,
) -> dict[str, Any]:
    attempt.mkdir(parents=True, exist_ok=False)
    started = _now()
    benchmark_root = benchmark.manifest.parent
    _write_json(
        attempt / "runner_invocation.json",
        {
            "schema_version": "physemrepair-failure15-invocation-v1",
            "method": "PhySemRepair",
            "task_id": task.task_id,
            "attempt": attempt_number,
            "execution_mode": "frozen_baseline_selective_physical_repair",
            "model": model,
            "temperature": 0.0,
            "source_artifacts": {
                "image": _receipt(task.image, relative_to=benchmark_root),
                "first_pass_problem": _receipt(
                    task.first_pass_problem,
                    relative_to=benchmark_root,
                ),
                "baseline_problem": _receipt(
                    task.baseline_problem,
                    relative_to=benchmark_root,
                ),
                "baseline_plan": _receipt(
                    task.baseline_plan,
                    relative_to=benchmark_root,
                ),
            },
            "solution_found": task.solution_found,
            "started_at_utc": started,
        },
    )
    agent = _build_agent(model=model, save_dir=attempt)
    try:
        outcome = run_physem_repair(
            instruction=task.instruction,
            image_path=task.image,
            meta_domain_path=benchmark.meta_domain,
            problem_path=task.baseline_problem,
            source_plan_path=(task.baseline_plan if task.solution_found else None),
            first_pass_problem_path=task.first_pass_problem,
            llm_agent=agent,
            output_directory=attempt / "physemrepair",
            enable_visual_review=True,
            review_max_attempts=3,
            review_min_confidence=0.80,
            require_visual_grounding=True,
            visual_grounding_max_attempts=3,
        )
        agent.write_record(attempt / "usage_summary.json")
        solution_path = attempt / "solution.txt"
        if outcome.accepted_plan_path is None:
            solution_path.write_text(
                NO_VERIFIED_SOLUTION,
                encoding="utf-8",
            )
        else:
            shutil.copyfile(outcome.accepted_plan_path, solution_path)
        stage_result_path = attempt / "physemrepair" / "result.json"
        stage_result = _read_object(stage_result_path)
        result = {
            "schema_version": "physemrepair-failure15-task-result-v1",
            "method": "PhySemRepair",
            "task_id": task.task_id,
            "attempt": attempt_number,
            "state": "completed",
            "accepted": outcome.accepted,
            "solution_found": outcome.accepted,
            "disposition": outcome.disposition,
            "repair_route": outcome.gate.route,
            "release_mode": stage_result.get("release_mode"),
            "call_accounting": stage_result.get("call_accounting", {}),
            "published_solution": _receipt(
                solution_path,
                relative_to=attempt,
            ),
            "stage_result": _receipt(
                stage_result_path,
                relative_to=attempt,
            ),
            "started_at_utc": started,
            "finished_at_utc": _now(),
        }
    except Exception as error:
        try:
            agent.write_record(attempt / "usage_summary.json")
        except Exception:
            pass
        (attempt / "runner_traceback.txt").write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )
        result = {
            "schema_version": "physemrepair-failure15-task-result-v1",
            "method": "PhySemRepair",
            "task_id": task.task_id,
            "attempt": attempt_number,
            "state": "error",
            "accepted": False,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "started_at_utc": started,
            "finished_at_utc": _now(),
        }
    _write_json(attempt / "runner_result.json", result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PhySemRepair on the frozen failure-15 benchmark.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help=(
            "Run only the named benchmark task. Repeat the option to select "
            "multiple tasks; by default all 15 tasks are run."
        ),
    )
    parser.add_argument(
        "--fast-downward",
        type=Path,
        default=(Path(os.environ["FAST_DOWNWARD_PATH"]) if os.environ.get("FAST_DOWNWARD_PATH") else None),
        help="Path to fast-downward.py; defaults to FAST_DOWNWARD_PATH.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if not isinstance(args.model, str) or not args.model.strip():
        raise ValueError("--model must be a non-empty string")
    if args.fast_downward is None:
        raise ValueError("--fast-downward is required unless FAST_DOWNWARD_PATH is set")

    benchmark = _load_benchmark(args.benchmark)
    requested_task_ids = list(dict.fromkeys(args.task_id))
    if requested_task_ids:
        available = {task.task_id for task in benchmark.tasks}
        unknown = sorted(set(requested_task_ids).difference(available))
        if unknown:
            raise ValueError(f"Unknown --task-id value(s): {unknown}")
        requested = set(requested_task_ids)
        benchmark = Benchmark(
            manifest=benchmark.manifest,
            meta_domain=benchmark.meta_domain,
            tasks=tuple(
                task
                for task in benchmark.tasks
                if task.task_id in requested
            ),
        )
    output = args.output.expanduser().resolve()
    if output == Path(output.anchor):
        raise ValueError("--output cannot be a filesystem root")
    output.mkdir(parents=True, exist_ok=True)
    _configure_runtime(fast_downward=args.fast_downward)
    _write_json(
        output / "run_manifest.json",
        {
            "schema_version": "physemrepair-failure15-run-v1",
            "method": "PhySemRepair",
            "model": args.model,
            "temperature": 0.0,
            "benchmark": _receipt(
                benchmark.manifest,
                relative_to=benchmark.manifest.parent,
            ),
            "meta_domain": _receipt(
                benchmark.meta_domain,
                relative_to=benchmark.manifest.parent,
            ),
            "fast_downward": _receipt(args.fast_downward),
            "task_ids": [task.task_id for task in benchmark.tasks],
        },
    )

    completed_rows: dict[str, dict[str, Any]] = {}
    scheduled: list[tuple[TaskInput, int, Path]] = []
    for task in benchmark.tasks:
        number, attempt, completed = _next_attempt(output, task.task_id)
        if completed:
            completed_rows[task.task_id] = _read_object(attempt / "runner_result.json")
        else:
            scheduled.append((task, number, attempt))

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _run_task,
                benchmark=benchmark,
                task=task,
                model=args.model,
                attempt_number=number,
                attempt=attempt,
            ): task.task_id
            for task, number, attempt in scheduled
        }
        for future in as_completed(futures):
            task_id = futures[future]
            completed_rows[task_id] = future.result()
            row = completed_rows[task_id]
            print(
                f"{task_id}: {row.get('state')} accepted={row.get('accepted')}",
                flush=True,
            )

    rows = [completed_rows[task.task_id] for task in benchmark.tasks]
    completed_count = sum(row.get("state") == "completed" for row in rows)
    error_count = sum(row.get("state") == "error" for row in rows)
    accepted_count = sum(row.get("accepted") is True for row in rows)
    extra_calls = sum(
        int(row.get("call_accounting", {}).get("total_extra_vlm_calls", 0))
        for row in rows
        if isinstance(row.get("call_accounting"), dict)
    )
    summary = {
        "schema_version": "physemrepair-failure15-summary-v1",
        "method": "PhySemRepair",
        "task_count": len(rows),
        "completed_count": completed_count,
        "error_count": error_count,
        "accepted_count": accepted_count,
        "accepted_rate": accepted_count / len(rows),
        "total_extra_vlm_calls": extra_calls,
        "rows": rows,
        "finished_at_utc": _now(),
    }
    _write_json(output / "batch_summary.json", summary)
    print(_canonical_json(summary), end="")
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
