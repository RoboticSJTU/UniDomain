"""Strict schemas for composing PhySemRepair experiments.

The ``_target_`` values intentionally resemble Diffusion Policy/Hydra
configuration, but they are closed ``Literal`` discriminators.  They are never
passed to ``importlib`` or evaluated as Python.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

METHOD_TARGET = "physemrepair.method.PhySemRepairMethod"
TASK_TARGET = (
    "physemrepair.datasets.frozen_manifest.FrozenManifestDataset"
)
RUNNER_TARGET = "physemrepair.runner.Failure15Runner"
WORKSPACE_TARGET = "physemrepair.workspace.PhySemRepairWorkspace"

_ENVIRONMENT_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_EXPERIMENT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _safe_project_path(value: str) -> str:
    """Normalize one repository-relative POSIX path without resolving it."""

    if not value or value != value.strip():
        raise ValueError("project paths must be non-empty and have no surrounding whitespace")
    if "\\" in value:
        raise ValueError("project paths must use POSIX '/' separators")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("project paths must be relative and cannot contain '..'")
    normalized = path.as_posix()
    if normalized in {"", "."}:
        raise ValueError("project paths cannot name the project root")
    return normalized


ProjectPath = Annotated[str, AfterValidator(_safe_project_path)]


class FrozenConfigModel(BaseModel):
    """Base class that rejects coercion, mutation, and unknown fields."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        serialize_by_alias=True,
        strict=True,
        validate_default=True,
    )


class MethodConfig(FrozenConfigModel):
    """Configuration for the task-independent repair method."""

    schema_version: Literal["physemrepair-method-config-v1"]
    target: Literal[
        "physemrepair.method.PhySemRepairMethod"
    ] = Field(alias="_target_")
    contract_path: Optional[ProjectPath] = None
    enable_visual_review: bool = True
    review_max_attempts: int = Field(default=3, ge=1)
    review_min_confidence: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    require_visual_grounding: bool = True
    visual_grounding_policy_path: Optional[ProjectPath] = None
    visual_grounding_max_attempts: int = Field(default=3, ge=1)


class TaskConfig(FrozenConfigModel):
    """Configuration for a frozen task manifest."""

    schema_version: Literal["physemrepair-task-config-v1"]
    target: Literal[
        "physemrepair.datasets.frozen_manifest.FrozenManifestDataset"
    ] = Field(alias="_target_")
    manifest: ProjectPath
    expected_task_count: Optional[int] = Field(default=None, ge=1)
    task_ids: tuple[str, ...] = ()

    @field_validator("task_ids")
    @classmethod
    def validate_task_ids(
        cls,
        value: tuple[str, ...],
    ) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("task_ids must be unique")
        invalid = [task_id for task_id in value if not _TASK_ID.fullmatch(task_id)]
        if invalid:
            raise ValueError(f"task_ids must be path-safe: {invalid}")
        return value


class LLMConfig(FrozenConfigModel):
    """Non-secret configuration for an OpenAI-compatible review agent."""

    provider: Literal["openai_compatible"] = "openai_compatible"
    model: str = "gpt-4.1"
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
    )
    api_key_env: str = "VVEAI_KEY"
    base_url_env: str = "VVEAI_BASE"

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if not value or value != value.strip():
            raise ValueError("model must be a non-empty trimmed string")
        return value

    @field_validator("api_key_env", "base_url_env")
    @classmethod
    def validate_environment_name(cls, value: str) -> str:
        if not _ENVIRONMENT_NAME.fullmatch(value):
            raise ValueError("credential fields must name uppercase environment variables")
        return value


class PlannerConfig(FrozenConfigModel):
    """Planner selection without embedding a machine-local executable path."""

    kind: Literal["fast_downward"] = "fast_downward"
    executable_env: str = "FAST_DOWNWARD_PATH"

    @field_validator("executable_env")
    @classmethod
    def validate_environment_name(cls, value: str) -> str:
        if not _ENVIRONMENT_NAME.fullmatch(value):
            raise ValueError("executable_env must name an uppercase environment variable")
        return value


class RunnerConfig(FrozenConfigModel):
    """Batch evaluation and immutable-attempt policy."""

    target: Literal[
        "physemrepair.runner.Failure15Runner"
    ] = Field(alias="_target_")
    output: ProjectPath
    workers: int = Field(default=2, ge=1)
    resume: Literal["reuse_completed", "new_attempt"] = "reuse_completed"


class ExperimentConfig(FrozenConfigModel):
    """One explicit composition of method, task, services, and runner."""

    schema_version: Literal["physemrepair-experiment-config-v1"]
    target: Literal[
        "physemrepair.workspace.PhySemRepairWorkspace"
    ] = Field(alias="_target_")
    name: str
    method_config: ProjectPath
    task_config: ProjectPath
    llm: LLMConfig
    planner: PlannerConfig
    runner: RunnerConfig

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not _EXPERIMENT_NAME.fullmatch(value):
            raise ValueError("name must be path-safe")
        return value


class ResolvedExperimentPaths(FrozenConfigModel):
    """Absolute paths resolved and confined by the configuration loader."""

    project_root: Path
    experiment_config: Path
    method_config: Path
    task_config: Path
    manifest: Path
    output_directory: Path
    contract: Optional[Path] = None
    visual_grounding_policy: Optional[Path] = None

    @model_validator(mode="after")
    def validate_root_confinement(self) -> "ResolvedExperimentPaths":
        root = self.project_root
        for field_name in (
            "experiment_config",
            "method_config",
            "task_config",
            "manifest",
            "output_directory",
            "contract",
            "visual_grounding_policy",
        ):
            value = getattr(self, field_name)
            if value is not None and not value.is_relative_to(root):
                raise ValueError(f"{field_name} escapes project_root")
        if self.output_directory == root:
            raise ValueError("output_directory cannot be the project root")
        return self


class LoadedExperimentConfig(FrozenConfigModel):
    """Validated composition plus its non-serialized path binding."""

    experiment: ExperimentConfig
    method: MethodConfig
    task: TaskConfig
    paths: ResolvedExperimentPaths


__all__ = [
    "ExperimentConfig",
    "FrozenConfigModel",
    "LLMConfig",
    "LoadedExperimentConfig",
    "METHOD_TARGET",
    "MethodConfig",
    "PlannerConfig",
    "ProjectPath",
    "ResolvedExperimentPaths",
    "RUNNER_TARGET",
    "RunnerConfig",
    "TASK_TARGET",
    "TaskConfig",
    "WORKSPACE_TARGET",
]
