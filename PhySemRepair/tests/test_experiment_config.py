from __future__ import annotations

import json
from pathlib import Path

import pytest
from physemrepair.config import (
    METHOD_TARGET,
    RUNNER_TARGET,
    TASK_TARGET,
    WORKSPACE_TARGET,
    MethodConfig,
    load_experiment_config,
)
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "experiment"
    / "failure15_gpt41.json"
)


def test_bundled_experiment_is_strictly_composed_and_root_bound():
    loaded = load_experiment_config(EXPERIMENT_CONFIG)

    assert loaded.experiment.target == WORKSPACE_TARGET
    assert loaded.method.target == METHOD_TARGET
    assert loaded.task.target == TASK_TARGET
    assert loaded.experiment.runner.target == RUNNER_TARGET
    assert loaded.experiment.llm.model == "gpt-4.1"
    assert loaded.method.require_visual_grounding is True
    assert loaded.task.expected_task_count == 15
    assert loaded.paths.project_root == PROJECT_ROOT.resolve()
    assert loaded.paths.manifest == (
        PROJECT_ROOT / "benchmarks/failure15/manifest.json"
    ).resolve()
    assert loaded.paths.output_directory == (
        PROJECT_ROOT / "outputs/failure15_gpt41"
    ).resolve()
    assert loaded.paths.contract is not None
    assert loaded.paths.contract.is_file()
    assert loaded.paths.visual_grounding_policy is not None
    assert loaded.paths.visual_grounding_policy.is_file()


def test_config_models_are_frozen_and_serialize_target_alias():
    loaded = load_experiment_config(EXPERIMENT_CONFIG)

    with pytest.raises(ValidationError, match="frozen"):
        loaded.method.review_max_attempts = 4

    dumped = loaded.method.model_dump(mode="json")
    assert dumped["_target_"] == METHOD_TARGET
    assert "target" not in dumped


def test_unknown_fields_and_unlisted_targets_are_rejected():
    method = json.loads(
        (
            PROJECT_ROOT
            / "configs/method/physemrepair_strict.json"
        ).read_text(encoding="utf-8")
    )
    method["debug"] = True
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MethodConfig.model_validate(method)

    method.pop("debug")
    method["_target_"] = "malicious.module.DynamicTarget"
    with pytest.raises(ValidationError, match="Input should be"):
        MethodConfig.model_validate(method)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("review_max_attempts", 0),
        ("review_min_confidence", 1.01),
        ("visual_grounding_max_attempts", 0),
    ],
)
def test_method_bounds_are_enforced(field, value):
    method = json.loads(
        (
            PROJECT_ROOT
            / "configs/method/physemrepair_strict.json"
        ).read_text(encoding="utf-8")
    )
    method[field] = value

    with pytest.raises(ValidationError):
        MethodConfig.model_validate(method)


def test_declared_project_paths_reject_absolute_and_parent_traversal():
    method = json.loads(
        (
            PROJECT_ROOT
            / "configs/method/physemrepair_strict.json"
        ).read_text(encoding="utf-8")
    )
    method["contract_path"] = "../outside.json"
    with pytest.raises(ValidationError, match="cannot contain"):
        MethodConfig.model_validate(method)

    method["contract_path"] = "/tmp/outside.json"
    with pytest.raises(ValidationError, match="must be relative"):
        MethodConfig.model_validate(method)


def test_loader_rejects_config_outside_bound_project_root(tmp_path):
    outside = tmp_path / "experiment.json"
    outside.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="within project_root"):
        load_experiment_config(
            outside,
            project_root=PROJECT_ROOT,
        )


def test_loader_rejects_interpolation_and_eval_syntax(tmp_path):
    project = tmp_path / "project"
    experiment_dir = project / "configs/experiment"
    experiment_dir.mkdir(parents=True)
    experiment = json.loads(EXPERIMENT_CONFIG.read_text(encoding="utf-8"))
    experiment["name"] = "${eval:__import__('os').getcwd()}"
    path = experiment_dir / "unsafe.json"
    path.write_text(json.dumps(experiment), encoding="utf-8")

    with pytest.raises(ValueError, match="forbidden executable syntax"):
        load_experiment_config(path, project_root=project)


def test_config_never_contains_credential_values(monkeypatch):
    monkeypatch.setenv("VVEAI_KEY", "private-key-value")
    monkeypatch.setenv("VVEAI_BASE", "https://private.invalid")

    loaded = load_experiment_config(EXPERIMENT_CONFIG)
    serialized = loaded.model_dump_json()

    assert "private-key-value" not in serialized
    assert "https://private.invalid" not in serialized
    assert '"api_key_env":"VVEAI_KEY"' in serialized
