from __future__ import annotations

import os
from pathlib import Path

import pytest
from physemrepair.artifacts import read_object, write_json
from physemrepair.cli import build_failure15_parser
from physemrepair.config import load_experiment_config
from physemrepair.runner import BatchRunResult
from physemrepair.workspace import (
    PhySemRepairWorkspace,
    configure_runtime,
    runtime_session,
)
from physemrepair.workspace.source_identity import build_source_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "experiment"
    / "failure15_gpt41.json"
)


class _RecordingRunner:
    def __init__(self) -> None:
        self.task_ids: tuple[str, ...] = ()
        self.workers: int | None = None
        self.run_metadata = None

    def run(
        self,
        benchmark,
        output,
        workers=2,
        *,
        run_metadata=None,
    ):
        output = Path(output)
        self.task_ids = tuple(task.task_id for task in benchmark.tasks)
        self.workers = workers
        self.run_metadata = run_metadata
        write_json(
            output / "run_manifest.json",
            {
                "schema_version": "physemrepair-failure15-run-v1",
                "method": "fake",
                "task_ids": list(self.task_ids),
                "experiment": run_metadata,
            },
        )
        summary = {
            "schema_version": "physemrepair-failure15-summary-v1",
            "method": "fake",
            "task_count": len(self.task_ids),
            "completed_count": len(self.task_ids),
            "error_count": 0,
            "accepted_count": len(self.task_ids),
            "accepted_rate": 1.0,
            "total_extra_vlm_calls": 0,
            "rows": [],
        }
        write_json(output / "batch_summary.json", summary)
        return BatchRunResult(
            output_directory=output,
            rows=(),
            task_count=len(self.task_ids),
            completed_count=len(self.task_ids),
            error_count=0,
            accepted_count=len(self.task_ids),
            accepted_rate=1.0,
            total_extra_vlm_calls=0,
            summary=summary,
        )


def test_workspace_composes_dataset_runner_and_auditable_config(tmp_path):
    loaded = load_experiment_config(EXPERIMENT_CONFIG)
    runner = _RecordingRunner()
    output = tmp_path / "experiment"
    workspace = PhySemRepairWorkspace(
        loaded,
        output_directory=output,
        workers=4,
        task_ids=["Combination-38"],
        runner=runner,
        configure_environment=False,
    )

    result = workspace.run()

    assert result.successful is True
    assert runner.task_ids == ("Combination-38",)
    assert runner.workers == 4
    assert runner.run_metadata["name"] == "failure15_gpt41"
    snapshot = read_object(output / "config_resolved.json")
    assert snapshot["selected_task_ids"] == ["Combination-38"]
    assert snapshot["experiment"]["_target_"] == (
        "physemrepair.workspace.PhySemRepairWorkspace"
    )
    source_manifest = read_object(output / "source_manifest.json")
    assert snapshot["implementation"]["tree_sha256"] == (
        source_manifest["tree_sha256"]
    )
    assert source_manifest["file_count"] > 20
    assert all(
        not item["path"].startswith("tests/")
        for item in source_manifest["files"]
    )
    serialized = (output / "config_resolved.json").read_text(
        encoding="utf-8"
    )
    assert "VVEAI_KEY" in serialized
    assert "API_KEY" not in snapshot
    manifest = read_object(output / "run_manifest.json")
    assert manifest["experiment"]["name"] == "failure15_gpt41"
    assert manifest["experiment"]["resolved_config"]["sha256"]


def test_runtime_uses_named_environment_variables_without_returning_secrets(
    tmp_path,
    monkeypatch,
):
    planner = tmp_path / "fast-downward.py"
    planner.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    monkeypatch.setenv("TEST_REPAIR_KEY", "secret-key")
    monkeypatch.setenv("TEST_REPAIR_BASE", "https://example.invalid")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("BASE_URL", raising=False)

    runtime = configure_runtime(
        project_root=tmp_path,
        fast_downward=planner,
        api_key_environment="TEST_REPAIR_KEY",
        base_url_environment="TEST_REPAIR_BASE",
    )

    assert runtime.fast_downward == planner.resolve()
    assert runtime.api_key_environment == "TEST_REPAIR_KEY"
    assert runtime.base_url_environment == "TEST_REPAIR_BASE"
    assert "secret" not in repr(runtime)


def test_runtime_session_restores_canonical_environment(
    tmp_path,
    monkeypatch,
):
    planner = tmp_path / "fast-downward.py"
    planner.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    monkeypatch.setenv("TEST_REPAIR_KEY", "temporary-secret")
    monkeypatch.setenv("TEST_REPAIR_BASE", "https://temporary.invalid")
    monkeypatch.setenv("API_KEY", "previous-key")
    monkeypatch.setenv("BASE_URL", "https://previous.invalid")
    monkeypatch.setenv("CLIENT_TYPE", "previous-client")
    monkeypatch.setenv("FAST_DOWNWARD_PATH", "/previous/planner")

    with runtime_session(
        project_root=tmp_path,
        fast_downward=planner,
        api_key_environment="TEST_REPAIR_KEY",
        base_url_environment="TEST_REPAIR_BASE",
    ):
        assert os.environ["API_KEY"] == "temporary-secret"
        assert os.environ["FAST_DOWNWARD_PATH"] == str(
            planner.resolve()
        )

    assert os.environ["API_KEY"] == "previous-key"
    assert os.environ["BASE_URL"] == (
        "https://previous.invalid"
    )
    assert os.environ["CLIENT_TYPE"] == "previous-client"
    assert os.environ["FAST_DOWNWARD_PATH"] == (
        "/previous/planner"
    )


def test_source_manifest_rejects_symlinks_outside_project_root(
    tmp_path,
):
    project = tmp_path / "project"
    (project / "src/physemrepair").mkdir(parents=True)
    (project / "src/unidomain").mkdir(parents=True)
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 'outside'\n", encoding="utf-8")
    (project / "src/physemrepair/escape.py").symlink_to(outside)

    with pytest.raises(
        ValueError,
        match="resolves outside project_root",
    ):
        build_source_manifest(project)


def test_failure15_parser_keeps_legacy_overrides_and_config_default():
    parser = build_failure15_parser()
    args = parser.parse_args(
        [
            "--benchmark",
            "benchmark.json",
            "--output",
            "outputs/test",
            "--workers",
            "3",
            "--model",
            "gpt-4.1",
            "--task-id",
            "Combination-38",
            "--fast-downward",
            "fast-downward.py",
        ]
    )

    assert args.config == EXPERIMENT_CONFIG
    assert args.benchmark == Path("benchmark.json")
    assert args.output == Path("outputs/test")
    assert args.workers == 3
    assert args.model == "gpt-4.1"
    assert args.task_id == ["Combination-38"]
