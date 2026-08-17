"""Concurrent, resumable runner for the frozen failure-15 benchmark."""

from __future__ import annotations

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
from urllib.parse import urlsplit, urlunsplit

from physemrepair.artifacts import (
    artifact_receipt,
    canonical_json,
    output_lock,
    read_object,
    reserve_next_attempt,
    write_json,
)
from physemrepair.datasets import Benchmark, TaskInput
from physemrepair.method import (
    BaseMethod,
    MethodInvocation,
    PhySemRepairMethod,
)
from physemrepair.runner.base_runner import (
    BaseRunner,
    BatchRunResult,
    TaskRunResult,
)

NO_VERIFIED_SOLUTION = "No verified solution found.\n"
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SENSITIVE_ENVIRONMENT_NAME = re.compile(
    r"(?i)(?:api.?key|authorization|base.?url|(?:^|_)base$|"
    r"credential|password|secret|token)"
)
_AUTHORIZATION_FIELD = re.compile(
    r"(?i)\b(authorization|proxy-authorization)\b"
    r"([\"']?\s*[:=]\s*[\"']?)([^\r\n,;}]+)"
)
_AUTH_FIELD = re.compile(
    r"(?i)\b("
    r"api[_-]?key|access[_-]?token|password|secret"
    r")\b([\"']?\s*[:=]\s*[\"']?)([^\s,;}]+)"
)
_BEARER_VALUE = re.compile(
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"
)
_URL = re.compile(r"https?://[^\s<>\"']+")
_REDACTED_URL_TAIL = re.compile(
    r"(\[REDACTED\])(?:[/?:#][^\s<>\"',;}]+)+"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_copy(
    value: Mapping[str, object] | None,
) -> dict[str, object] | None:
    if value is None:
        return None
    copied = json.loads(canonical_json(dict(value)))
    if not isinstance(copied, dict):
        raise TypeError("run_metadata must serialize to a JSON object")
    return copied


def _semantic_sha256(value: object) -> str:
    return hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()


def _redact_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in ").,;":
        trailing = raw[-1] + trailing
        raw = raw[:-1]
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return "[REDACTED_URL]" + trailing
    netloc = parsed.netloc
    if "@" in netloc:
        netloc = "[REDACTED]@" + netloc.rsplit("@", 1)[1]
    query = "[REDACTED]" if parsed.query else ""
    fragment = "[REDACTED]" if parsed.fragment else ""
    return (
        urlunsplit(
            (
                parsed.scheme,
                netloc,
                parsed.path,
                query,
                fragment,
            )
        )
        + trailing
    )


def _redact_sensitive_text(value: str) -> str:
    """Remove configured secrets, auth fields, and signed URL components."""

    sensitive_values = {
        environment_value
        for environment_name, environment_value in os.environ.items()
        if (
            _SENSITIVE_ENVIRONMENT_NAME.search(environment_name)
            and environment_value
            and len(environment_value) >= 4
        )
    }
    redacted = value
    for sensitive in sorted(
        sensitive_values,
        key=len,
        reverse=True,
    ):
        redacted = redacted.replace(sensitive, "[REDACTED]")
    redacted = _URL.sub(_redact_url, redacted)
    redacted = _REDACTED_URL_TAIL.sub(r"\1", redacted)
    redacted = _AUTHORIZATION_FIELD.sub(
        lambda match: (
            f"{match.group(1)}{match.group(2)}[REDACTED]"
        ),
        redacted,
    )
    redacted = _AUTH_FIELD.sub(
        lambda match: (
            f"{match.group(1)}{match.group(2)}[REDACTED]"
        ),
        redacted,
    )
    redacted = _BEARER_VALUE.sub("Bearer [REDACTED]", redacted)
    return redacted


@dataclass(frozen=True)
class _ReservedAttempt:
    task: TaskInput
    number: int
    path: Path
    binding: Mapping[str, object]
    fingerprint: str


class Failure15Runner(BaseRunner):
    """Own attempts and artifacts while delegating method execution."""

    def __init__(
        self,
        method: BaseMethod | None = None,
        *,
        model: str = "gpt-4.1",
        temperature: float = 0.0,
        strategy_config: object | None = None,
        planner_path: Path | None = None,
        resume: str = "reuse_completed",
    ) -> None:
        if method is not None and strategy_config is not None:
            raise ValueError(
                "strategy_config configures the default method; do not "
                "supply it together with method"
            )
        self.method = (
            PhySemRepairMethod(
                model=model,
                temperature=temperature,
                strategy_config=strategy_config,
            )
            if method is None
            else method
        )
        if resume not in {"reuse_completed", "new_attempt"}:
            raise ValueError(
                "resume must be 'reuse_completed' or 'new_attempt'"
            )
        self.resume = resume
        self.planner_path = (
            None
            if planner_path is None
            else Path(planner_path).expanduser().resolve()
        )

    def _planner_receipt(self) -> dict[str, object] | None:
        planner = self.planner_path
        if planner is None:
            configured = os.environ.get("FAST_DOWNWARD_PATH")
            if configured:
                planner = Path(configured).expanduser().resolve()
        if planner is None:
            return None
        return artifact_receipt(planner)

    @staticmethod
    def _validate_benchmark(benchmark: Benchmark) -> None:
        if not benchmark.tasks:
            raise ValueError("benchmark must contain at least one task")
        seen: set[str] = set()
        for task in benchmark.tasks:
            if not _TASK_ID.fullmatch(task.task_id):
                raise ValueError(
                    f"task_id is not path-safe: {task.task_id!r}"
                )
            if task.task_id in seen:
                raise ValueError(
                    f"benchmark contains duplicate task_id: {task.task_id}"
                )
            seen.add(task.task_id)

    def _common_binding(
        self,
        *,
        benchmark: Benchmark,
        run_metadata: Mapping[str, object] | None,
    ) -> dict[str, object]:
        benchmark_root = benchmark.manifest.parent
        return {
            "schema_version": (
                "physemrepair-failure15-common-binding-v1"
            ),
            "method": dict(self.method.invocation_binding()),
            "planner": self._planner_receipt(),
            "benchmark": artifact_receipt(
                benchmark.manifest,
                relative_to=benchmark_root,
            ),
            "meta_domain": artifact_receipt(
                benchmark.meta_domain,
                relative_to=benchmark_root,
            ),
            "run_metadata": _json_copy(run_metadata),
        }

    @staticmethod
    def _source_artifacts(
        *,
        task: TaskInput,
        benchmark_root: Path,
    ) -> dict[str, object]:
        return {
            "image": artifact_receipt(
                task.image,
                relative_to=benchmark_root,
            ),
            "first_pass_problem": artifact_receipt(
                task.first_pass_problem,
                relative_to=benchmark_root,
            ),
            "baseline_problem": artifact_receipt(
                task.baseline_problem,
                relative_to=benchmark_root,
            ),
            "baseline_plan": artifact_receipt(
                task.baseline_plan,
                relative_to=benchmark_root,
            ),
        }

    def _task_binding(
        self,
        *,
        benchmark: Benchmark,
        task: TaskInput,
        common_binding: Mapping[str, object],
    ) -> dict[str, object]:
        return {
            "schema_version": (
                "physemrepair-failure15-invocation-binding-v1"
            ),
            "common": dict(common_binding),
            "task": {
                "task_id": task.task_id,
                "instruction": task.instruction,
                "solution_found": task.solution_found,
                "source_artifacts": self._source_artifacts(
                    task=task,
                    benchmark_root=benchmark.manifest.parent,
                ),
            },
        }

    @staticmethod
    def _attempt_number(path: Path) -> int | None:
        suffix = path.name.removeprefix("attempt_")
        try:
            return int(suffix)
        except ValueError:
            return None

    @classmethod
    def _latest_completed_attempt(
        cls,
        *,
        output: Path,
        task_id: str,
    ) -> tuple[int, Path] | None:
        task_root = output / "tasks" / task_id
        task_root.mkdir(parents=True, exist_ok=True)
        completed: list[tuple[int, Path]] = []
        for attempt in task_root.glob("attempt_*"):
            if not attempt.is_dir():
                continue
            number = cls._attempt_number(attempt)
            if number is None:
                continue
            try:
                result = read_object(
                    attempt / "runner_result.json"
                )
            except (OSError, ValueError):
                continue
            if result.get("state") == "completed":
                completed.append((number, attempt))
        return max(completed) if completed else None

    @staticmethod
    def _receipt_matches(
        *,
        root: Path,
        receipt: object,
    ) -> bool:
        if not isinstance(receipt, Mapping):
            return False
        value = receipt.get("path")
        if not isinstance(value, str):
            return False
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            return False
        target = (root / relative).resolve()
        if (
            not target.is_relative_to(root.resolve())
            or not target.is_file()
        ):
            return False
        return dict(receipt) == artifact_receipt(
            target,
            relative_to=root,
        )

    def _matching_completed_result(
        self,
        *,
        task: TaskInput,
        attempt_number: int,
        attempt: Path,
        expected_binding: Mapping[str, object],
        expected_fingerprint: str,
    ) -> TaskRunResult | None:
        try:
            payload = read_object(
                attempt / "runner_result.json"
            )
            invocation = read_object(
                attempt / "runner_invocation.json"
            )
        except (OSError, ValueError):
            return None
        stored_binding = invocation.get("invocation_binding")
        stored_fingerprint = invocation.get(
            "invocation_fingerprint"
        )
        if (
            payload.get("state") != "completed"
            or payload.get("task_id") != task.task_id
            or payload.get("attempt") != attempt_number
            or payload.get("invocation_fingerprint")
            != expected_fingerprint
            or stored_fingerprint != expected_fingerprint
            or not isinstance(stored_binding, Mapping)
            or dict(stored_binding) != dict(expected_binding)
            or _semantic_sha256(stored_binding)
            != expected_fingerprint
            or not self._receipt_matches(
                root=attempt,
                receipt=payload.get("published_solution"),
            )
            or not self._receipt_matches(
                root=attempt,
                receipt=payload.get("stage_result"),
            )
            or not self._receipt_matches(
                root=attempt,
                receipt=payload.get("invocation"),
            )
        ):
            return None
        return TaskRunResult(
            task_id=task.task_id,
            attempt=attempt_number,
            attempt_directory=attempt,
            payload=payload,
            reused=True,
        )

    def _select_attempt(
        self,
        *,
        benchmark: Benchmark,
        task: TaskInput,
        output: Path,
        common_binding: Mapping[str, object],
    ) -> TaskRunResult | _ReservedAttempt:
        binding = self._task_binding(
            benchmark=benchmark,
            task=task,
            common_binding=common_binding,
        )
        fingerprint = _semantic_sha256(binding)
        if self.resume == "reuse_completed":
            completed = self._latest_completed_attempt(
                output=output,
                task_id=task.task_id,
            )
            if completed is not None:
                number, attempt = completed
                reusable = self._matching_completed_result(
                    task=task,
                    attempt_number=number,
                    attempt=attempt,
                    expected_binding=binding,
                    expected_fingerprint=fingerprint,
                )
                if reusable is not None:
                    return reusable
        number, attempt = reserve_next_attempt(
            output,
            task.task_id,
        )
        return _ReservedAttempt(
            task=task,
            number=number,
            path=attempt,
            binding=binding,
            fingerprint=fingerprint,
        )

    def _invocation_payload(
        self,
        *,
        benchmark: Benchmark,
        reserved: _ReservedAttempt,
        started: str,
    ) -> dict[str, object]:
        task_binding = reserved.binding["task"]
        assert isinstance(task_binding, Mapping)
        common_binding = reserved.binding["common"]
        assert isinstance(common_binding, Mapping)
        method_binding = common_binding["method"]
        assert isinstance(method_binding, Mapping)
        return {
            "schema_version": (
                "physemrepair-failure15-invocation-v1"
            ),
            "method": self.method.name,
            "task_id": reserved.task.task_id,
            "attempt": reserved.number,
            "execution_mode": (
                "frozen_baseline_selective_physical_repair"
            ),
            "model": self.method.model,
            "temperature": self.method.temperature,
            "source_artifacts": task_binding[
                "source_artifacts"
            ],
            "solution_found": reserved.task.solution_found,
            "instruction": reserved.task.instruction,
            "benchmark": common_binding["benchmark"],
            "meta_domain": common_binding["meta_domain"],
            "planner": common_binding["planner"],
            "method_options": method_binding["method_options"],
            "pipeline_source": method_binding["pipeline_source"],
            "run_metadata": common_binding["run_metadata"],
            "invocation_binding": dict(reserved.binding),
            "invocation_fingerprint": reserved.fingerprint,
            "started_at_utc": started,
        }

    def _binding_still_matches(
        self,
        *,
        benchmark: Benchmark,
        reserved: _ReservedAttempt,
        run_metadata: Mapping[str, object] | None,
    ) -> bool:
        common = self._common_binding(
            benchmark=benchmark,
            run_metadata=run_metadata,
        )
        current = self._task_binding(
            benchmark=benchmark,
            task=reserved.task,
            common_binding=common,
        )
        return _semantic_sha256(current) == reserved.fingerprint

    def _run_reserved_attempt(
        self,
        *,
        benchmark: Benchmark,
        reserved: _ReservedAttempt,
        run_metadata: Mapping[str, object] | None,
    ) -> TaskRunResult:
        attempt = reserved.path
        task = reserved.task
        started = _now()
        try:
            if not attempt.is_dir():
                raise FileNotFoundError(
                    f"Reserved attempt directory is absent: {attempt}"
                )
            invocation_path = attempt / "runner_invocation.json"
            write_json(
                invocation_path,
                self._invocation_payload(
                    benchmark=benchmark,
                    reserved=reserved,
                    started=started,
                ),
            )
            outcome = self.method.run(
                MethodInvocation(
                    task_id=task.task_id,
                    instruction=task.instruction,
                    image_path=task.image,
                    meta_domain_path=benchmark.meta_domain,
                    problem_path=task.baseline_problem,
                    source_plan_path=(
                        task.baseline_plan
                        if task.solution_found
                        else None
                    ),
                    first_pass_problem_path=(
                        task.first_pass_problem
                    ),
                    attempt_directory=attempt,
                    output_directory=attempt / "physemrepair",
                )
            )
            if not self._binding_still_matches(
                benchmark=benchmark,
                reserved=reserved,
                run_metadata=run_metadata,
            ):
                raise RuntimeError(
                    "Invocation inputs changed during task execution"
                )
            solution_path = attempt / "solution.txt"
            if outcome.accepted_plan_path is None:
                solution_path.write_text(
                    NO_VERIFIED_SOLUTION,
                    encoding="utf-8",
                )
            else:
                shutil.copyfile(
                    outcome.accepted_plan_path,
                    solution_path,
                )
            stage_result_path = (
                attempt / "physemrepair" / "result.json"
            )
            stage_result = read_object(stage_result_path)
            payload: dict[str, Any] = {
                "schema_version": (
                    "physemrepair-failure15-task-result-v1"
                ),
                "method": self.method.name,
                "task_id": task.task_id,
                "attempt": reserved.number,
                "state": "completed",
                "accepted": outcome.accepted,
                "solution_found": outcome.accepted,
                "disposition": outcome.disposition,
                "repair_route": outcome.gate.route,
                "release_mode": stage_result.get("release_mode"),
                "call_accounting": stage_result.get(
                    "call_accounting",
                    {},
                ),
                "published_solution": artifact_receipt(
                    solution_path,
                    relative_to=attempt,
                ),
                "stage_result": artifact_receipt(
                    stage_result_path,
                    relative_to=attempt,
                ),
                "invocation": artifact_receipt(
                    invocation_path,
                    relative_to=attempt,
                ),
                "invocation_fingerprint": reserved.fingerprint,
                "started_at_utc": started,
                "finished_at_utc": _now(),
            }
        except Exception as error:
            traceback_text = _redact_sensitive_text(
                traceback.format_exc()
            )
            (attempt / "runner_traceback.txt").write_text(
                traceback_text,
                encoding="utf-8",
            )
            payload = {
                "schema_version": (
                    "physemrepair-failure15-task-result-v1"
                ),
                "method": self.method.name,
                "task_id": task.task_id,
                "attempt": reserved.number,
                "state": "error",
                "accepted": False,
                "error_type": type(error).__name__,
                "error_message": _redact_sensitive_text(str(error)),
                "invocation_fingerprint": reserved.fingerprint,
                "started_at_utc": started,
                "finished_at_utc": _now(),
            }
        write_json(attempt / "runner_result.json", payload)
        return TaskRunResult(
            task_id=task.task_id,
            attempt=reserved.number,
            attempt_directory=attempt,
            payload=payload,
        )

    def _run_manifest(
        self,
        *,
        benchmark: Benchmark,
        common_binding: Mapping[str, object],
        task_fingerprints: Mapping[str, str],
        run_metadata: Mapping[str, object] | None,
    ) -> dict[str, object]:
        manifest: dict[str, object] = {
            "schema_version": "physemrepair-failure15-run-v1",
            "method": self.method.name,
            "model": self.method.model,
            "temperature": self.method.temperature,
            "benchmark": common_binding["benchmark"],
            "meta_domain": common_binding["meta_domain"],
            "task_ids": [
                task.task_id for task in benchmark.tasks
            ],
            "method_binding": common_binding["method"],
            "task_invocation_fingerprints": dict(
                task_fingerprints
            ),
        }
        planner_receipt = common_binding["planner"]
        if planner_receipt is not None:
            manifest["fast_downward"] = planner_receipt
        metadata = _json_copy(run_metadata)
        if metadata is not None:
            manifest["experiment"] = metadata
        manifest["run_fingerprint"] = _semantic_sha256(
            {
                "common": dict(common_binding),
                "task_invocation_fingerprints": dict(
                    task_fingerprints
                ),
            }
        )
        return manifest

    def run_task(
        self,
        benchmark: Benchmark,
        task: TaskInput,
        output: Path,
        *,
        run_metadata: Mapping[str, object] | None = None,
    ) -> TaskRunResult:
        """Run or reuse one task attempt under the output lock."""

        self._validate_benchmark(benchmark)
        canonical_task = next(
            (
                item
                for item in benchmark.tasks
                if item.task_id == task.task_id
            ),
            None,
        )
        if canonical_task is None:
            raise ValueError(
                f"Task {task.task_id!r} is absent from the benchmark"
            )
        if task != canonical_task:
            raise ValueError(
                "run_task task must exactly match its benchmark entry"
            )
        output_path = Path(output).expanduser().resolve()
        if output_path == Path(output_path.anchor):
            raise ValueError("output cannot be a filesystem root")
        metadata = _json_copy(run_metadata)
        with output_lock(output_path):
            common = self._common_binding(
                benchmark=benchmark,
                run_metadata=metadata,
            )
            bindings = {
                item.task_id: self._task_binding(
                    benchmark=benchmark,
                    task=item,
                    common_binding=common,
                )
                for item in benchmark.tasks
            }
            fingerprints = {
                task_id: _semantic_sha256(binding)
                for task_id, binding in bindings.items()
            }
            write_json(
                output_path / "run_manifest.json",
                self._run_manifest(
                    benchmark=benchmark,
                    common_binding=common,
                    task_fingerprints=fingerprints,
                    run_metadata=metadata,
                ),
            )
            selected = self._select_attempt(
                benchmark=benchmark,
                task=task,
                output=output_path,
                common_binding=common,
            )
            if isinstance(selected, TaskRunResult):
                return selected
            return self._run_reserved_attempt(
                benchmark=benchmark,
                reserved=selected,
                run_metadata=metadata,
            )

    def run(
        self,
        benchmark: Benchmark,
        output: Path,
        workers: int = 2,
        *,
        run_metadata: Mapping[str, object] | None = None,
    ) -> BatchRunResult:
        """Execute missing tasks concurrently and preserve manifest order."""

        if isinstance(workers, bool) or not isinstance(workers, int):
            raise TypeError("workers must be an integer")
        if workers < 1:
            raise ValueError("workers must be positive")
        self._validate_benchmark(benchmark)

        output_path = Path(output).expanduser().resolve()
        if output_path == Path(output_path.anchor):
            raise ValueError("output cannot be a filesystem root")
        metadata = _json_copy(run_metadata)
        with output_lock(output_path):
            common = self._common_binding(
                benchmark=benchmark,
                run_metadata=metadata,
            )
            task_bindings = {
                task.task_id: self._task_binding(
                    benchmark=benchmark,
                    task=task,
                    common_binding=common,
                )
                for task in benchmark.tasks
            }
            task_fingerprints = {
                task_id: _semantic_sha256(binding)
                for task_id, binding in task_bindings.items()
            }
            write_json(
                output_path / "run_manifest.json",
                self._run_manifest(
                    benchmark=benchmark,
                    common_binding=common,
                    task_fingerprints=task_fingerprints,
                    run_metadata=metadata,
                ),
            )

            results: dict[str, TaskRunResult] = {}
            scheduled: list[_ReservedAttempt] = []
            for task in benchmark.tasks:
                selected = self._select_attempt(
                    benchmark=benchmark,
                    task=task,
                    output=output_path,
                    common_binding=common,
                )
                if isinstance(selected, TaskRunResult):
                    results[task.task_id] = selected
                else:
                    scheduled.append(selected)

            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        self._run_reserved_attempt,
                        benchmark=benchmark,
                        reserved=reserved,
                        run_metadata=metadata,
                    ): reserved.task.task_id
                    for reserved in scheduled
                }
                for future in as_completed(futures):
                    task_id = futures[future]
                    results[task_id] = future.result()

            rows = tuple(
                dict(results[task.task_id].payload)
                for task in benchmark.tasks
            )
            completed_count = sum(
                row.get("state") == "completed" for row in rows
            )
            error_count = sum(
                row.get("state") == "error" for row in rows
            )
            accepted_count = sum(
                row.get("accepted") is True for row in rows
            )
            total_extra_vlm_calls = sum(
                int(
                    call_accounting.get(
                        "total_extra_vlm_calls",
                        0,
                    )
                )
                for row in rows
                for call_accounting in [
                    row.get("call_accounting", {})
                ]
                if isinstance(call_accounting, Mapping)
            )
            accepted_rate = accepted_count / len(rows)
            summary: dict[str, Any] = {
                "schema_version": (
                    "physemrepair-failure15-summary-v1"
                ),
                "method": self.method.name,
                "task_count": len(rows),
                "completed_count": completed_count,
                "error_count": error_count,
                "accepted_count": accepted_count,
                "accepted_rate": accepted_rate,
                "total_extra_vlm_calls": total_extra_vlm_calls,
                "rows": list(rows),
                "run_fingerprint": read_object(
                    output_path / "run_manifest.json"
                )["run_fingerprint"],
                "finished_at_utc": _now(),
            }
            write_json(output_path / "batch_summary.json", summary)
            result = BatchRunResult(
                output_directory=output_path,
                rows=rows,
                task_count=len(rows),
                completed_count=completed_count,
                error_count=error_count,
                accepted_count=accepted_count,
                accepted_rate=accepted_rate,
                total_extra_vlm_calls=total_extra_vlm_calls,
                summary=summary,
            )
        return result


__all__ = [
    "Failure15Runner",
    "NO_VERIFIED_SOLUTION",
]
