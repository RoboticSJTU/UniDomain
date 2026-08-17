"""Method-layer contracts for one independently isolated task invocation."""

from __future__ import annotations

import hashlib
import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

from physemrepair.artifacts import artifact_receipt
from physemrepair.pipeline import PhySemRepairOutcome
from physemrepair.structured_review import StructuredReviewAgent


class RecordingReviewAgent(StructuredReviewAgent, Protocol):
    """A review agent that can publish per-invocation usage accounting."""

    def write_record(self, save_path: Path) -> None:
        """Persist accumulated usage for this agent instance."""


class AgentFactory(Protocol):
    """Construct a fresh review agent for one task attempt."""

    def __call__(
        self,
        *,
        model: str,
        temperature: float,
        save_dir: Path,
    ) -> RecordingReviewAgent:
        """Return an agent whose mutable accounting is invocation-local."""


@dataclass(frozen=True)
class MethodInvocation:
    """Typed, path-resolved input to one method execution."""

    task_id: str
    instruction: str
    image_path: Path
    meta_domain_path: Path
    problem_path: Path
    source_plan_path: Path | None
    first_pass_problem_path: Path | None
    attempt_directory: Path
    output_directory: Path


def callable_source_binding(target: object) -> dict[str, object]:
    """Bind a callable or class to its module, name, and source bytes."""

    module = getattr(target, "__module__", type(target).__module__)
    qualname = getattr(
        target,
        "__qualname__",
        type(target).__qualname__,
    )
    try:
        source_file = inspect.getsourcefile(target)
    except (TypeError, OSError):
        source_file = None
    if source_file is None and not inspect.isclass(target):
        try:
            source_file = inspect.getsourcefile(type(target))
        except (TypeError, OSError):
            source_file = None
    if source_file is not None:
        source_path = Path(source_file).expanduser().resolve()
        if source_path.is_file():
            return {
                "module": module,
                "qualname": qualname,
                "source": artifact_receipt(source_path),
            }
    try:
        source_text = inspect.getsource(target)
    except (TypeError, OSError):
        source_text = None
    return {
        "module": module,
        "qualname": qualname,
        "source": (
            None
            if source_text is None
            else {
                "sha256": hashlib.sha256(
                    source_text.encode("utf-8")
                ).hexdigest(),
                "size_bytes": len(source_text.encode("utf-8")),
            }
        ),
    }


class BaseMethod(ABC):
    """Execute one planning method without owning batch orchestration."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable method name written into experiment artifacts."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier used for independent review agents."""

    @property
    @abstractmethod
    def temperature(self) -> float:
        """Sampling temperature recorded in invocation metadata."""

    @property
    def method_options(self) -> Mapping[str, object]:
        """Effective method options that can change method behavior."""

        return {}

    def invocation_binding(self) -> Mapping[str, object]:
        """Return the immutable method implementation/configuration binding."""

        method_class = type(self)
        return {
            "schema_version": "physemrepair-method-binding-v1",
            "method": self.name,
            "method_class": (
                f"{method_class.__module__}.{method_class.__qualname__}"
            ),
            "model": self.model,
            "temperature": self.temperature,
            "method_options": dict(self.method_options),
            "method_source": callable_source_binding(method_class),
            "pipeline_source": callable_source_binding(self.run),
        }

    @abstractmethod
    def run(
        self,
        invocation: MethodInvocation,
    ) -> PhySemRepairOutcome:
        """Run one isolated method invocation."""


__all__ = [
    "AgentFactory",
    "BaseMethod",
    "MethodInvocation",
    "RecordingReviewAgent",
    "callable_source_binding",
]
