"""Frozen runtime-environment contract for formal Week-3 planning runs."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import List, Literal, Union

from dotenv import dotenv_values
from pydantic import field_validator

from unidomain.phygraph.schemas import IDENTIFIER_PATTERN, StrictModel


class EnvironmentLock(StrictModel):
    kind: Literal[
        "conda_explicit_linux_64",
        "pip_freeze_all",
        "project_metadata",
    ]
    path: str
    sha256: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError("Environment-lock path must be safe and relative")
        return path.as_posix()

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("Environment-lock sha256 must be lowercase hexadecimal")
        return value


class PythonRuntime(StrictModel):
    implementation: Literal["CPython"]
    version: str
    executable: str


class FastDownwardRuntime(StrictModel):
    version: str
    entrypoint: str
    entrypoint_sha256: str
    repository: str
    git_commit: str
    git_worktree_clean: Literal[True]
    planner_binary: str
    planner_binary_sha256: str
    search: Literal["astar(lmcut())"]

    @field_validator("entrypoint", "repository", "planner_binary")
    @classmethod
    def validate_absolute_path(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("Fast Downward paths must be absolute")
        return str(Path(value))

    @field_validator("entrypoint_sha256", "planner_binary_sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("Fast Downward sha256 must be lowercase hexadecimal")
        return value

    @field_validator("git_commit")
    @classmethod
    def validate_git_commit(cls, value: str) -> str:
        if len(value) != 40 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("Fast Downward commit must be a full hash")
        return value


class RuntimeEnvironment(StrictModel):
    schema_version: Literal["week3-runtime-environment-v1"]
    environment_id: str
    platform: str
    python: PythonRuntime
    locks: List[EnvironmentLock]
    fast_downward: FastDownwardRuntime

    @field_validator("environment_id")
    @classmethod
    def validate_environment_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError("environment_id must be PDDL-compatible")
        return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_output(command: List[str], label: str) -> str:
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return completed.stdout.strip()


def load_runtime_environment(
    path: Union[str, Path],
) -> RuntimeEnvironment:
    resolved = Path(path).expanduser().resolve()
    return RuntimeEnvironment.model_validate_json(
        resolved.read_text(encoding="utf-8")
    )


def verify_runtime_environment(
    environment: RuntimeEnvironment,
    root: Union[str, Path],
) -> dict:
    repository_root = Path(root).expanduser().resolve()
    if platform.platform() != environment.platform:
        raise ValueError("Runtime platform disagrees with the frozen environment")
    current_python = platform.python_version()
    if sys.implementation.name != "cpython" or (
        current_python != environment.python.version
    ):
        raise ValueError("Python runtime disagrees with the frozen environment")
    if Path(sys.executable).resolve() != Path(environment.python.executable).resolve():
        raise ValueError("Python executable disagrees with the frozen environment")

    verified_locks = []
    for lock in environment.locks:
        path = (repository_root / lock.path).resolve()
        if not path.is_relative_to(repository_root) or not path.is_file():
            raise FileNotFoundError(path)
        actual = _sha256_file(path)
        if actual != lock.sha256:
            raise ValueError(f"Environment lock changed: {lock.path}")
        verified_locks.append(
            {"kind": lock.kind, "path": lock.path, "sha256": actual}
        )

    planner = environment.fast_downward
    entrypoint = Path(planner.entrypoint).expanduser().resolve()
    repository = Path(planner.repository).expanduser().resolve()
    binary = Path(planner.planner_binary).expanduser().resolve()
    for path, expected, label in (
        (entrypoint, planner.entrypoint_sha256, "Fast Downward entrypoint"),
        (binary, planner.planner_binary_sha256, "Fast Downward binary"),
    ):
        if not path.is_file() or _sha256_file(path) != expected:
            raise ValueError(f"{label} disagrees with the frozen environment")

    configured = os.environ.get("FAST_DOWNWARD_PATH")
    if not configured:
        configured = dotenv_values(repository_root / ".env").get(
            "FAST_DOWNWARD_PATH"
        )
    if not configured or Path(configured).expanduser().resolve() != entrypoint:
        raise ValueError("Configured Fast Downward path is not the frozen entrypoint")
    version = _checked_output(
        [sys.executable, str(entrypoint), "--version"],
        "Fast Downward version",
    )
    if version != planner.version:
        raise ValueError("Fast Downward version disagrees with the frozen environment")
    commit = _checked_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        "Fast Downward commit",
    )
    if commit != planner.git_commit:
        raise ValueError("Fast Downward commit disagrees with the frozen environment")
    status = _checked_output(
        ["git", "-C", str(repository), "status", "--porcelain"],
        "Fast Downward worktree",
    )
    if status:
        raise ValueError("Fast Downward worktree is not clean")

    return {
        "environment_id": environment.environment_id,
        "platform": environment.platform,
        "python_version": current_python,
        "python_executable": str(Path(sys.executable).resolve()),
        "locks": verified_locks,
        "fast_downward_version": version,
        "fast_downward_entrypoint": str(entrypoint),
        "fast_downward_entrypoint_sha256": planner.entrypoint_sha256,
        "fast_downward_binary": str(binary),
        "fast_downward_binary_sha256": planner.planner_binary_sha256,
        "fast_downward_git_commit": commit,
        "fast_downward_search": planner.search,
    }


__all__ = [
    "RuntimeEnvironment",
    "load_runtime_environment",
    "verify_runtime_environment",
]
