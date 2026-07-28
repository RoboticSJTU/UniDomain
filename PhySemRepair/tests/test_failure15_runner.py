from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from physemrepair.artifacts import read_object, write_json
from physemrepair.config import MethodConfig
from physemrepair.datasets import Benchmark, TaskInput
from physemrepair.method import (
    BaseMethod,
    MethodInvocation,
    PhySemRepairMethod,
)
from physemrepair.runner import (
    NO_VERIFIED_SOLUTION,
    Failure15Runner,
)


class _RecordingAgent:
    model = "fake-model"
    kwargs = {"temperature": 0.0}

    def __init__(self, marker: int):
        self.marker = marker

    def call(self, *args, **kwargs):
        del args, kwargs
        raise AssertionError("the fake pipeline must not call the agent")

    def write_record(self, save_path: Path) -> None:
        write_json(save_path, {"agent_marker": self.marker})


def _touch(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _method_invocation(
    root: Path,
    *,
    task_id: str,
) -> MethodInvocation:
    inputs = root / "inputs"
    return MethodInvocation(
        task_id=task_id,
        instruction="Move the object.",
        image_path=_touch(inputs / "image.jpg", "image"),
        meta_domain_path=_touch(inputs / "domain.json", "{}"),
        problem_path=_touch(inputs / "problem.json", "{}"),
        source_plan_path=_touch(inputs / "plan.txt", "(noop)\n"),
        first_pass_problem_path=_touch(
            inputs / "first_problem.json",
            "{}",
        ),
        attempt_directory=root / task_id,
        output_directory=root / task_id / "physemrepair",
    )


def test_method_creates_an_independent_agent_for_each_invocation(
    tmp_path,
):
    agents: list[_RecordingAgent] = []
    pipeline_calls: list[dict[str, object]] = []

    def agent_factory(*, model, temperature, save_dir):
        assert model == "test-model"
        assert temperature == 0.25
        assert save_dir.name in {"Task-1", "Task-2"}
        agent = _RecordingAgent(len(agents) + 1)
        agents.append(agent)
        return agent

    def fake_pipeline(**kwargs):
        pipeline_calls.append(kwargs)
        output = Path(kwargs["output_directory"])
        output.mkdir(parents=True, exist_ok=False)
        return SimpleNamespace(accepted=False)

    strategy_config = MethodConfig.model_validate(
        {
            "schema_version": "physemrepair-method-config-v1",
            "_target_": "physemrepair.method.PhySemRepairMethod",
            "review_max_attempts": 2,
            "require_visual_grounding": False,
        }
    )
    method = PhySemRepairMethod(
        model="test-model",
        temperature=0.25,
        strategy_config=strategy_config,
        agent_factory=agent_factory,
        pipeline_callable=fake_pipeline,
    )
    first = _method_invocation(tmp_path, task_id="Task-1")
    second = _method_invocation(tmp_path, task_id="Task-2")

    method.run(first)
    method.run(second)

    assert len(agents) == 2
    assert agents[0] is not agents[1]
    assert pipeline_calls[0]["llm_agent"] is agents[0]
    assert pipeline_calls[1]["llm_agent"] is agents[1]
    assert pipeline_calls[0]["review_max_attempts"] == 2
    assert pipeline_calls[0]["require_visual_grounding"] is False
    assert read_object(
        first.attempt_directory / "usage_summary.json"
    ) == {"agent_marker": 1}
    assert read_object(
        second.attempt_directory / "usage_summary.json"
    ) == {"agent_marker": 2}


@dataclass(frozen=True)
class _FakeGate:
    route: str = "targeted_physical_review"


@dataclass(frozen=True)
class _FakeOutcome:
    accepted_plan_path: Path | None
    disposition: str
    gate: _FakeGate = _FakeGate()

    @property
    def accepted(self) -> bool:
        return self.accepted_plan_path is not None


class _FakeMethod(BaseMethod):
    def __init__(
        self,
        *,
        rejected: set[str] | None = None,
        errors: set[str] | None = None,
        error_messages: dict[str, str] | None = None,
        method_name: str = "PhySemRepair",
        model: str = "fake-gpt",
        temperature: float = 0.0,
        options: dict[str, object] | None = None,
        pipeline_marker: str = "fake-pipeline-v1",
        delay_seconds: float = 0.0,
        expected_run_metadata: dict[str, object] | None = None,
    ):
        self.invocations: list[MethodInvocation] = []
        self.rejected = set() if rejected is None else rejected
        self.errors = set() if errors is None else errors
        self.error_messages = (
            {} if error_messages is None else dict(error_messages)
        )
        self._method_name = method_name
        self._model = model
        self._temperature = temperature
        self._options = {} if options is None else dict(options)
        self.pipeline_marker = pipeline_marker
        self.delay_seconds = delay_seconds
        self.expected_run_metadata = expected_run_metadata

    @property
    def name(self) -> str:
        return self._method_name

    @property
    def model(self) -> str:
        return self._model

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def method_options(self):
        return self._options

    def invocation_binding(self):
        binding = dict(super().invocation_binding())
        binding["pipeline_source"] = {
            "test_marker": self.pipeline_marker,
        }
        return binding

    def run(self, invocation: MethodInvocation):
        self.invocations.append(invocation)
        if self.expected_run_metadata is not None:
            manifest = read_object(
                invocation.attempt_directory.parents[2]
                / "run_manifest.json"
            )
            assert manifest["experiment"] == (
                self.expected_run_metadata
            )
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if invocation.task_id in self.errors:
            raise RuntimeError(
                self.error_messages.get(
                    invocation.task_id,
                    f"boom: {invocation.task_id}",
                )
            )

        invocation.output_directory.mkdir(
            parents=True,
            exist_ok=False,
        )
        write_json(
            invocation.output_directory / "result.json",
            {
                "release_mode": "four_certificate",
                "call_accounting": {
                    "semantic_review_vlm_calls": 1,
                    "visual_grounding_vlm_calls": 2,
                    "total_extra_vlm_calls": 3,
                },
            },
        )
        if invocation.task_id in self.rejected:
            return _FakeOutcome(
                accepted_plan_path=None,
                disposition="visual_grounding_rejected",
            )
        plan = _touch(
            invocation.attempt_directory / "generated_plan.txt",
            f"(solve {invocation.task_id})\n",
        )
        return _FakeOutcome(
            accepted_plan_path=plan,
            disposition="verified_guarded_replan",
        )


def _benchmark(tmp_path: Path, task_ids: tuple[str, ...]) -> Benchmark:
    root = tmp_path / "benchmark"
    manifest = _touch(root / "manifest.json", "{}")
    meta_domain = _touch(root / "meta_domain.json", "{}")
    tasks = []
    for task_id in task_ids:
        task_root = root / task_id
        tasks.append(
            TaskInput(
                task_id=task_id,
                instruction=f"Solve {task_id}.",
                image=_touch(task_root / "image.jpg", "image"),
                first_pass_problem=_touch(
                    task_root / "first_problem.json",
                    "{}",
                ),
                baseline_problem=_touch(
                    task_root / "problem.json",
                    "{}",
                ),
                baseline_plan=_touch(
                    task_root / "plan.txt",
                    "(baseline)\n",
                ),
                solution_found=True,
            )
        )
    return Benchmark(
        manifest=manifest,
        meta_domain=meta_domain,
        tasks=tuple(tasks),
    )


def test_runner_publishes_solutions_aggregates_and_resumes(tmp_path):
    benchmark = _benchmark(
        tmp_path,
        ("Task-A", "Task-B"),
    )
    planner = _touch(tmp_path / "fast-downward.py", "# planner\n")
    method = _FakeMethod(rejected={"Task-B"})
    runner = Failure15Runner(
        method,
        planner_path=planner,
    )
    output = tmp_path / "run"

    result = runner.run(benchmark, output, workers=2)

    assert result.successful is True
    assert result.task_count == 2
    assert result.completed_count == 2
    assert result.error_count == 0
    assert result.accepted_count == 1
    assert result.accepted_rate == 0.5
    assert result.total_extra_vlm_calls == 6
    assert [row["task_id"] for row in result.rows] == [
        "Task-A",
        "Task-B",
    ]
    assert len(method.invocations) == 2

    first_attempt = output / "tasks" / "Task-A" / "attempt_001"
    second_attempt = output / "tasks" / "Task-B" / "attempt_001"
    assert (first_attempt / "solution.txt").read_text(
        encoding="utf-8"
    ) == "(solve Task-A)\n"
    assert (second_attempt / "solution.txt").read_text(
        encoding="utf-8"
    ) == NO_VERIFIED_SOLUTION

    invocation = read_object(
        first_attempt / "runner_invocation.json"
    )
    assert invocation["schema_version"] == (
        "physemrepair-failure15-invocation-v1"
    )
    assert invocation["source_artifacts"]["image"]["sha256"]
    task_result = read_object(
        first_attempt / "runner_result.json"
    )
    assert task_result["state"] == "completed"
    assert task_result["published_solution"]["path"] == "solution.txt"
    assert task_result["stage_result"]["path"] == (
        "physemrepair/result.json"
    )
    assert read_object(output / "run_manifest.json")[
        "fast_downward"
    ]["sha256"]
    assert read_object(output / "batch_summary.json")[
        "accepted_count"
    ] == 1

    resumed = runner.run(benchmark, output, workers=2)

    assert len(method.invocations) == 2
    assert resumed.rows == result.rows


@pytest.mark.parametrize(
    "changed_dimension",
    [
        "method",
        "model",
        "temperature",
        "method_options",
        "pipeline_source",
        "planner",
        "benchmark_manifest",
        "meta_domain",
        "image",
        "first_pass_problem",
        "baseline_problem",
        "baseline_plan",
        "instruction",
        "solution_found",
        "run_metadata",
    ],
)
def test_resume_reuse_requires_exact_invocation_fingerprint(
    tmp_path,
    changed_dimension,
):
    benchmark = _benchmark(tmp_path, ("Task-A",))
    planner = _touch(tmp_path / "fast-downward.py", "# planner v1\n")
    output = tmp_path / "run"
    initial_metadata = {"experiment": "baseline"}
    first_method = _FakeMethod()

    Failure15Runner(
        first_method,
        planner_path=planner,
    ).run(
        benchmark,
        output,
        workers=1,
        run_metadata=initial_metadata,
    )
    first_invocation = read_object(
        output
        / "tasks"
        / "Task-A"
        / "attempt_001"
        / "runner_invocation.json"
    )

    second_method = _FakeMethod()
    second_planner = planner
    second_benchmark = benchmark
    second_metadata = initial_metadata
    task = benchmark.tasks[0]
    if changed_dimension == "method":
        second_method = _FakeMethod(method_name="OtherMethod")
    elif changed_dimension == "model":
        second_method = _FakeMethod(model="fake-gpt-v2")
    elif changed_dimension == "temperature":
        second_method = _FakeMethod(temperature=0.25)
    elif changed_dimension == "method_options":
        second_method = _FakeMethod(options={"review_attempts": 4})
    elif changed_dimension == "pipeline_source":
        second_method = _FakeMethod(
            pipeline_marker="fake-pipeline-v2"
        )
    elif changed_dimension == "planner":
        second_planner = _touch(
            tmp_path / "fast-downward-v2.py",
            "# planner v2\n",
        )
    elif changed_dimension == "benchmark_manifest":
        benchmark.manifest.write_text(
            '{"version": 2}\n',
            encoding="utf-8",
        )
    elif changed_dimension == "meta_domain":
        benchmark.meta_domain.write_text(
            '{"domain": 2}\n',
            encoding="utf-8",
        )
    elif changed_dimension in {
        "image",
        "first_pass_problem",
        "baseline_problem",
        "baseline_plan",
    }:
        changed_path = getattr(task, changed_dimension)
        changed_path.write_text(
            f"changed {changed_dimension}\n",
            encoding="utf-8",
        )
    elif changed_dimension == "instruction":
        second_benchmark = replace(
            benchmark,
            tasks=(
                replace(
                    task,
                    instruction="Use the revised instruction.",
                ),
            ),
        )
    elif changed_dimension == "solution_found":
        second_benchmark = replace(
            benchmark,
            tasks=(replace(task, solution_found=False),),
        )
    elif changed_dimension == "run_metadata":
        second_metadata = {"experiment": "revised"}

    Failure15Runner(
        second_method,
        planner_path=second_planner,
    ).run(
        second_benchmark,
        output,
        workers=1,
        run_metadata=second_metadata,
    )

    second_invocation = read_object(
        output
        / "tasks"
        / "Task-A"
        / "attempt_002"
        / "runner_invocation.json"
    )
    assert len(first_method.invocations) == 1
    assert len(second_method.invocations) == 1
    assert first_invocation["invocation_fingerprint"] != (
        second_invocation["invocation_fingerprint"]
    )


def test_run_manifest_metadata_is_published_before_task_execution(
    tmp_path,
):
    benchmark = _benchmark(tmp_path, ("Task-A",))
    metadata = {
        "name": "audit-run",
        "resolved_config": {
            "path": "config_resolved.json",
            "sha256": "abc123",
            "size_bytes": 42,
        },
    }
    method = _FakeMethod(expected_run_metadata=metadata)
    output = tmp_path / "run"

    Failure15Runner(method).run(
        benchmark,
        output,
        workers=1,
        run_metadata=metadata,
    )

    manifest = read_object(output / "run_manifest.json")
    invocation = read_object(
        output
        / "tasks"
        / "Task-A"
        / "attempt_001"
        / "runner_invocation.json"
    )
    assert manifest["experiment"] == metadata
    assert invocation["run_metadata"] == metadata
    assert invocation["invocation_binding"]["common"][
        "run_metadata"
    ] == metadata


def test_same_output_concurrent_runs_execute_one_exact_invocation(
    tmp_path,
):
    benchmark = _benchmark(tmp_path, ("Task-A",))
    output = tmp_path / "run"
    methods = [
        _FakeMethod(delay_seconds=0.1),
        _FakeMethod(delay_seconds=0.1),
    ]
    runners = [Failure15Runner(method) for method in methods]

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda runner: runner.run(
                    benchmark,
                    output,
                    workers=1,
                ),
                runners,
            )
        )

    assert sum(len(method.invocations) for method in methods) == 1
    assert all(result.accepted_count == 1 for result in results)
    assert (
        output
        / "tasks"
        / "Task-A"
        / "attempt_002"
    ).exists() is False


def test_runner_redacts_secrets_auth_and_url_components(
    tmp_path,
    monkeypatch,
):
    api_key = "sk-live-super-secret"
    vveai_base = "https://gateway.example/vveai/secret-tenant"
    base_url = "https://gateway.example/openai/secret-tenant"
    monkeypatch.setenv("API_KEY", api_key)
    monkeypatch.setenv("VVEAI_BASE", vveai_base)
    monkeypatch.setenv("BASE_URL", base_url)
    message = (
        f"API_KEY={api_key}; "
        "Authorization: Bearer bearer-private-value; "
        f"vveai={vveai_base}?token=query-private; "
        f"base={base_url}?signature=signed-private; "
        "remote=https://user:pass@example.invalid/path"
        "?token=url-private#fragment-private"
    )
    benchmark = _benchmark(tmp_path, ("Task-Error",))
    method = _FakeMethod(
        errors={"Task-Error"},
        error_messages={"Task-Error": message},
    )
    output = tmp_path / "run"

    Failure15Runner(method).run(
        benchmark,
        output,
        workers=1,
    )

    attempt = (
        output
        / "tasks"
        / "Task-Error"
        / "attempt_001"
    )
    payload = read_object(attempt / "runner_result.json")
    persisted = (
        payload["error_message"]
        + "\n"
        + (attempt / "runner_traceback.txt").read_text(
            encoding="utf-8"
        )
    )
    for secret in (
        api_key,
        vveai_base,
        base_url,
        "bearer-private-value",
        "query-private",
        "signed-private",
        "user:pass",
        "url-private",
        "fragment-private",
    ):
        assert secret not in persisted
    assert "[REDACTED]" in persisted


def test_runner_normalizes_method_errors_and_new_attempt_mode(
    tmp_path,
):
    benchmark = _benchmark(tmp_path, ("Task-Error",))
    failing_method = _FakeMethod(errors={"Task-Error"})
    output = tmp_path / "run"
    first_runner = Failure15Runner(failing_method)

    failed = first_runner.run(benchmark, output, workers=1)

    assert failed.successful is False
    assert failed.exit_code == 1
    assert failed.error_count == 1
    first = output / "tasks" / "Task-Error" / "attempt_001"
    payload = read_object(first / "runner_result.json")
    assert payload["state"] == "error"
    assert payload["error_type"] == "RuntimeError"
    assert "boom: Task-Error" in payload["error_message"]
    assert "RuntimeError" in (
        first / "runner_traceback.txt"
    ).read_text(encoding="utf-8")

    succeeding_method = _FakeMethod()
    second_runner = Failure15Runner(
        succeeding_method,
        resume="new_attempt",
    )
    completed = second_runner.run(benchmark, output, workers=1)

    assert completed.successful is True
    assert completed.accepted_count == 1
    assert (
        output / "tasks" / "Task-Error" / "attempt_002"
        / "runner_result.json"
    ).is_file()


def test_runner_rejects_ambiguous_or_unsafe_configuration(tmp_path):
    method = _FakeMethod()
    with pytest.raises(
        ValueError,
        match="strategy_config configures the default method",
    ):
        Failure15Runner(method, strategy_config={})
    with pytest.raises(ValueError, match="resume must"):
        Failure15Runner(method, resume="sometimes")

    unsafe = _benchmark(tmp_path, ("Safe",))
    unsafe = Benchmark(
        manifest=unsafe.manifest,
        meta_domain=unsafe.meta_domain,
        tasks=(
            TaskInput(
                task_id="../escape",
                instruction=unsafe.tasks[0].instruction,
                image=unsafe.tasks[0].image,
                first_pass_problem=(
                    unsafe.tasks[0].first_pass_problem
                ),
                baseline_problem=unsafe.tasks[0].baseline_problem,
                baseline_plan=unsafe.tasks[0].baseline_plan,
                solution_found=True,
            ),
        ),
    )
    with pytest.raises(ValueError, match="not path-safe"):
        Failure15Runner(method).run(
            unsafe,
            tmp_path / "unsafe-output",
            workers=1,
        )


def test_method_rejects_output_outside_attempt(tmp_path):
    invocation = _method_invocation(tmp_path, task_id="Task")
    escaped = MethodInvocation(
        **{
            **invocation.__dict__,
            "output_directory": tmp_path / "elsewhere",
        }
    )
    method = PhySemRepairMethod(
        agent_factory=lambda **kwargs: _RecordingAgent(1),
        pipeline_callable=lambda **kwargs: SimpleNamespace(
            accepted=False
        ),
    )

    with pytest.raises(
        ValueError,
        match="must stay inside attempt_directory",
    ):
        method.run(escaped)


def test_summary_is_json_serializable(tmp_path):
    benchmark = _benchmark(tmp_path, ("Task-A",))
    result = Failure15Runner(_FakeMethod()).run(
        benchmark,
        tmp_path / "run",
        workers=1,
    )

    assert json.loads(json.dumps(result.summary))["task_count"] == 1
