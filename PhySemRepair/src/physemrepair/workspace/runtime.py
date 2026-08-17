"""Runtime environment wiring for online experiments."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from dotenv import dotenv_values


@dataclass(frozen=True)
class RuntimeEnvironment:
    """Resolved non-secret runtime inputs used by a workspace."""

    fast_downward: Path
    api_key_environment: str
    base_url_environment: str


@dataclass(frozen=True)
class _RuntimeValues:
    environment: RuntimeEnvironment
    api_key: str
    base_url: str


_RUNTIME_LOCK = threading.RLock()
_CANONICAL_RUNTIME_KEYS = (
    "API_KEY",
    "BASE_URL",
    "CLIENT_TYPE",
    "FAST_DOWNWARD_PATH",
)


def _resolve_runtime(
    *,
    project_root: Path,
    fast_downward: Path | None,
    planner_environment: str = "FAST_DOWNWARD_PATH",
    api_key_environment: str = "VVEAI_KEY",
    base_url_environment: str = "VVEAI_BASE",
) -> _RuntimeValues:
    """Resolve runtime values while keeping credentials process-local."""

    dotenv: dict[str, str | None] = {}
    env_candidates = dict.fromkeys(
        (
            (Path.cwd() / ".env").resolve(),
            (Path(project_root) / ".env").resolve(),
        )
    )
    for candidate in env_candidates:
        if candidate.is_file():
            dotenv.update(dotenv_values(candidate))

    api_key = os.environ.get(api_key_environment) or dotenv.get(
        api_key_environment
    )
    base_url = os.environ.get(base_url_environment) or dotenv.get(
        base_url_environment
    )
    if not api_key or not base_url:
        raise ValueError(
            f"Set {api_key_environment} and {base_url_environment} in the "
            "environment or a local .env"
        )

    planner_value: str | Path | None = fast_downward
    if planner_value is None:
        planner_value = os.environ.get(planner_environment) or dotenv.get(
            planner_environment
        )
    if planner_value is None:
        raise ValueError(
            "Fast Downward is required; pass its path or set "
            f"{planner_environment}"
        )
    planner = Path(planner_value).expanduser().resolve()
    if not planner.is_file():
        raise FileNotFoundError(planner)

    return _RuntimeValues(
        environment=RuntimeEnvironment(
            fast_downward=planner,
            api_key_environment=api_key_environment,
            base_url_environment=base_url_environment,
        ),
        api_key=str(api_key),
        base_url=str(base_url),
    )


def _activate(values: _RuntimeValues) -> None:
    """Populate the canonical names consumed by the UniDomain adapter."""

    os.environ["API_KEY"] = values.api_key
    os.environ["BASE_URL"] = values.base_url
    os.environ["CLIENT_TYPE"] = "OpenAI"
    os.environ["FAST_DOWNWARD_PATH"] = str(
        values.environment.fast_downward
    )


def configure_runtime(
    *,
    project_root: Path,
    fast_downward: Path | None,
    planner_environment: str = "FAST_DOWNWARD_PATH",
    api_key_environment: str = "VVEAI_KEY",
    base_url_environment: str = "VVEAI_BASE",
) -> RuntimeEnvironment:
    """Legacy one-shot activation used by the compatibility script.

    Library callers should use :func:`runtime_session`, which serializes
    process-wide activation and restores the previous environment.
    """

    values = _resolve_runtime(
        project_root=project_root,
        fast_downward=fast_downward,
        planner_environment=planner_environment,
        api_key_environment=api_key_environment,
        base_url_environment=base_url_environment,
    )
    with _RUNTIME_LOCK:
        _activate(values)
    return values.environment


@contextmanager
def runtime_session(
    *,
    project_root: Path,
    fast_downward: Path | None,
    planner_environment: str = "FAST_DOWNWARD_PATH",
    api_key_environment: str = "VVEAI_KEY",
    base_url_environment: str = "VVEAI_BASE",
) -> Iterator[RuntimeEnvironment]:
    """Activate one runtime exclusively and restore process state afterward."""

    values = _resolve_runtime(
        project_root=project_root,
        fast_downward=fast_downward,
        planner_environment=planner_environment,
        api_key_environment=api_key_environment,
        base_url_environment=base_url_environment,
    )
    with _RUNTIME_LOCK:
        previous = {
            key: os.environ.get(key)
            for key in _CANONICAL_RUNTIME_KEYS
        }
        _activate(values)
        try:
            yield values.environment
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


__all__ = [
    "RuntimeEnvironment",
    "configure_runtime",
    "runtime_session",
]
