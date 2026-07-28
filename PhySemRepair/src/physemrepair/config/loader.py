"""Safe JSON composition for PhySemRepair experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar, Union

from pydantic import BaseModel, ValidationError

from physemrepair.config.models import (
    ExperimentConfig,
    LoadedExperimentConfig,
    MethodConfig,
    ResolvedExperimentPaths,
    TaskConfig,
)

ConfigModel = TypeVar("ConfigModel", bound=BaseModel)
PathLike = Union[str, Path]

_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_FORBIDDEN_EXPRESSION_MARKERS = (
    "${",
    "__import__",
    "eval(",
    "exec(",
)


def _resolve_project_root(project_root: PathLike | None) -> Path:
    root = (
        _DEFAULT_PROJECT_ROOT
        if project_root is None
        else Path(project_root).expanduser()
    ).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    return root


def _confine_path(
    *,
    project_root: Path,
    value: PathLike,
    context: str,
    require_file: bool,
) -> Path:
    declared = Path(value).expanduser()
    candidate = declared if declared.is_absolute() else project_root / declared
    resolved = candidate.resolve()
    if not resolved.is_relative_to(project_root):
        raise ValueError(f"{context} must stay within project_root")
    if require_file and not resolved.is_file():
        raise FileNotFoundError(f"{context} does not resolve to a file: {resolved}")
    return resolved


def _reject_executable_syntax(value: object, *, context: str) -> None:
    """Reject interpolation/evaluation syntax rather than treating it as data."""

    if isinstance(value, str):
        if any(marker in value for marker in _FORBIDDEN_EXPRESSION_MARKERS):
            raise ValueError(f"{context} contains forbidden executable syntax")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _reject_executable_syntax(
                child,
                context=f"{context}[{index}]",
            )
        return
    if isinstance(value, dict):
        for key, child in value.items():
            _reject_executable_syntax(
                child,
                context=f"{context}.{key}",
            )


def _load_json_model(
    path: Path,
    model: type[ConfigModel],
) -> ConfigModel:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        raise
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    _reject_executable_syntax(raw, context=path.name)
    try:
        # JSON-mode validation preserves strict scalar types while accepting
        # JSON arrays for immutable tuple fields.
        return model.model_validate_json(text)
    except ValidationError as error:
        raise ValueError(f"Invalid {model.__name__} in {path}: {error}") from error


def load_experiment_config(
    path: PathLike,
    *,
    project_root: PathLike | None = None,
) -> LoadedExperimentConfig:
    """Load one explicit method/task composition under ``project_root``.

    Configured targets are validated as closed literals.  This function does
    not dynamically import a target, interpolate values, or evaluate code.
    """

    root = _resolve_project_root(project_root)
    experiment_path = _confine_path(
        project_root=root,
        value=path,
        context="experiment config",
        require_file=True,
    )
    experiment = _load_json_model(
        experiment_path,
        ExperimentConfig,
    )
    method_path = _confine_path(
        project_root=root,
        value=experiment.method_config,
        context="method_config",
        require_file=True,
    )
    task_path = _confine_path(
        project_root=root,
        value=experiment.task_config,
        context="task_config",
        require_file=True,
    )
    method = _load_json_model(method_path, MethodConfig)
    task = _load_json_model(task_path, TaskConfig)

    manifest_path = _confine_path(
        project_root=root,
        value=task.manifest,
        context="task.manifest",
        require_file=True,
    )
    output_directory = _confine_path(
        project_root=root,
        value=experiment.runner.output,
        context="runner.output",
        require_file=False,
    )
    contract_path = (
        None
        if method.contract_path is None
        else _confine_path(
            project_root=root,
            value=method.contract_path,
            context="method.contract_path",
            require_file=True,
        )
    )
    visual_policy_path = (
        None
        if method.visual_grounding_policy_path is None
        else _confine_path(
            project_root=root,
            value=method.visual_grounding_policy_path,
            context="method.visual_grounding_policy_path",
            require_file=True,
        )
    )

    paths = ResolvedExperimentPaths(
        project_root=root,
        experiment_config=experiment_path,
        method_config=method_path,
        task_config=task_path,
        manifest=manifest_path,
        output_directory=output_directory,
        contract=contract_path,
        visual_grounding_policy=visual_policy_path,
    )
    return LoadedExperimentConfig(
        experiment=experiment,
        method=method,
        task=task,
        paths=paths,
    )


__all__ = ["load_experiment_config"]
