"""Configuration-driven workspace for the frozen online-repair benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from physemrepair.artifacts import (
    artifact_receipt,
    write_json,
)
from physemrepair.config import LoadedExperimentConfig
from physemrepair.datasets import Benchmark, FrozenManifestDataset
from physemrepair.method import BaseMethod, PhySemRepairMethod
from physemrepair.runner import (
    BaseRunner,
    BatchRunResult,
    Failure15Runner,
)
from physemrepair.workspace.base_workspace import BaseWorkspace
from physemrepair.workspace.runtime import (
    RuntimeEnvironment,
    runtime_session,
)
from physemrepair.workspace.source_identity import build_source_manifest


class PhySemRepairWorkspace(BaseWorkspace[BatchRunResult]):
    """Assemble one dataset, method, and runner from a strict config."""

    def __init__(
        self,
        config: LoadedExperimentConfig,
        *,
        output_directory: Path | None = None,
        benchmark_manifest: Path | None = None,
        fast_downward: Path | None = None,
        model: str | None = None,
        workers: int | None = None,
        task_ids: Sequence[str] = (),
        method: BaseMethod | None = None,
        runner: BaseRunner | None = None,
        runtime_environment: RuntimeEnvironment | None = None,
        configure_environment: bool = True,
    ) -> None:
        output = (
            config.paths.output_directory
            if output_directory is None
            else Path(output_directory)
        )
        super().__init__(output_directory=output)
        if self.output_directory == Path(self.output_directory.anchor):
            raise ValueError("output_directory cannot be a filesystem root")
        if method is not None and runner is not None:
            raise ValueError(
                "inject either method or runner, not both"
            )
        if model is not None and (
            method is not None or runner is not None
        ):
            raise ValueError(
                "model override is ambiguous with an injected method or "
                "runner"
            )

        self.config = config
        self.benchmark_manifest = (
            config.paths.manifest
            if benchmark_manifest is None
            else Path(benchmark_manifest).expanduser().resolve()
        )
        self.fast_downward = (
            None
            if fast_downward is None
            else Path(fast_downward).expanduser().resolve()
        )
        if model is not None and (
            not isinstance(model, str) or not model.strip()
        ):
            raise ValueError("model must be a non-empty string")
        if workers is not None and (
            isinstance(workers, bool)
            or not isinstance(workers, int)
            or workers < 1
        ):
            raise ValueError("workers must be a positive integer")
        self.model = None if model is None else model.strip()
        self.workers = workers
        self.task_ids = tuple(dict.fromkeys(task_ids))
        self._method = method
        self._runner = runner
        self._runtime_environment = runtime_environment
        self._configure_environment = configure_environment

    def _load_benchmark(self) -> Benchmark:
        dataset = FrozenManifestDataset(self.benchmark_manifest)
        full_benchmark = dataset.load()
        expected = self.config.task.expected_task_count
        if (
            expected is not None
            and len(full_benchmark.tasks) != expected
        ):
            raise ValueError(
                "Loaded benchmark task count "
                f"{len(full_benchmark.tasks)} does not match configured "
                f"expected_task_count={expected}"
            )

        selected_ids = (
            self.task_ids
            if self.task_ids
            else self.config.task.task_ids
        )
        if not selected_ids:
            return full_benchmark
        return dataset.load(task_ids=selected_ids)

    def _build_method(self) -> BaseMethod:
        if self._method is not None:
            return self._method
        options = self.config.method.model_dump(
            mode="python",
            by_alias=False,
            exclude_none=True,
        )
        options.pop("schema_version")
        options.pop("target")
        options["contract_path"] = self.config.paths.contract
        options["visual_grounding_policy_path"] = (
            self.config.paths.visual_grounding_policy
        )
        llm = self.config.experiment.llm
        return PhySemRepairMethod(
            model=llm.model if self.model is None else self.model,
            temperature=llm.temperature,
            strategy_config=options,
        )

    def _build_runner(
        self,
        *,
        runtime: RuntimeEnvironment | None,
    ) -> BaseRunner:
        if self._runner is not None:
            return self._runner
        planner_path = (
            self.fast_downward
            if runtime is None
            else runtime.fast_downward
        )
        return Failure15Runner(
            method=self._build_method(),
            planner_path=planner_path,
            resume=self.config.experiment.runner.resume,
        )

    def _write_config_snapshot(
        self,
        *,
        benchmark: Benchmark,
        runtime: RuntimeEnvironment | None,
    ) -> Path:
        root = self.config.paths.project_root
        source_configs = {
            "experiment": artifact_receipt(
                self.config.paths.experiment_config,
                relative_to=root,
            ),
            "method": artifact_receipt(
                self.config.paths.method_config,
                relative_to=root,
            ),
            "task": artifact_receipt(
                self.config.paths.task_config,
                relative_to=root,
            ),
        }
        source_manifest_path = (
            self.output_directory / "source_manifest.json"
        )
        source_manifest = build_source_manifest(root)
        write_json(source_manifest_path, source_manifest)
        snapshot = {
            "schema_version": (
                "physemrepair-resolved-experiment-config-v1"
            ),
            "name": self.config.experiment.name,
            "experiment": self.config.experiment.model_dump(
                mode="json",
                by_alias=True,
            ),
            "method": self.config.method.model_dump(
                mode="json",
                by_alias=True,
            ),
            "task": self.config.task.model_dump(
                mode="json",
                by_alias=True,
            ),
            "selected_task_ids": [
                task.task_id for task in benchmark.tasks
            ],
            "effective_overrides": {
                "benchmark_manifest": (
                    None
                    if self.benchmark_manifest
                    == self.config.paths.manifest
                    else artifact_receipt(
                        self.benchmark_manifest,
                        relative_to=root,
                    )
                ),
                "model": self.model,
                "workers": self.workers,
            },
            "source_configs": source_configs,
            "implementation": {
                "tree_sha256": source_manifest["tree_sha256"],
                "source_manifest": artifact_receipt(
                    source_manifest_path,
                    relative_to=self.output_directory,
                ),
            },
            "runtime": {
                "planner_kind": (
                    self.config.experiment.planner.kind
                ),
                "planner_executable": (
                    None
                    if runtime is None
                    else artifact_receipt(runtime.fast_downward)
                ),
                "api_key_environment": (
                    self.config.experiment.llm.api_key_env
                ),
                "base_url_environment": (
                    self.config.experiment.llm.base_url_env
                ),
            },
        }
        destination = self.output_directory / "config_resolved.json"
        write_json(destination, snapshot)
        return destination

    def _run_with_runtime(
        self,
        runtime: RuntimeEnvironment | None,
    ) -> BatchRunResult:
        benchmark = self._load_benchmark()
        self.output_directory.mkdir(parents=True, exist_ok=True)
        snapshot_path = self._write_config_snapshot(
            benchmark=benchmark,
            runtime=runtime,
        )
        run_metadata = {
            "name": self.config.experiment.name,
            "workspace_target": self.config.experiment.target,
            "runner_target": self.config.experiment.runner.target,
            "resolved_config": artifact_receipt(
                snapshot_path,
                relative_to=self.output_directory,
            ),
        }
        runner = self._build_runner(runtime=runtime)
        result = runner.run(
            benchmark,
            self.output_directory,
            workers=(
                self.config.experiment.runner.workers
                if self.workers is None
                else self.workers
            ),
            run_metadata=run_metadata,
        )
        return result

    def run(self) -> BatchRunResult:
        """Run the experiment inside one isolated runtime session."""

        if self._runtime_environment is not None:
            return self._run_with_runtime(self._runtime_environment)
        if not self._configure_environment:
            return self._run_with_runtime(None)

        llm = self.config.experiment.llm
        planner = self.config.experiment.planner
        with runtime_session(
            project_root=self.config.paths.project_root,
            fast_downward=self.fast_downward,
            planner_environment=planner.executable_env,
            api_key_environment=llm.api_key_env,
            base_url_environment=llm.base_url_env,
        ) as runtime:
            return self._run_with_runtime(runtime)


__all__ = ["PhySemRepairWorkspace"]
