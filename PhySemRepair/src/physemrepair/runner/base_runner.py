"""Typed contracts shared by experiment runners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from physemrepair.datasets import Benchmark


@dataclass(frozen=True)
class TaskRunResult:
    """One persisted task-attempt result."""

    task_id: str
    attempt: int
    attempt_directory: Path
    payload: Mapping[str, Any]
    reused: bool = False

    @property
    def state(self) -> object:
        return self.payload.get("state")

    @property
    def accepted(self) -> bool:
        return self.payload.get("accepted") is True


@dataclass(frozen=True)
class BatchRunResult:
    """Typed aggregate plus the exact JSON payload persisted by a runner."""

    output_directory: Path
    rows: tuple[Mapping[str, Any], ...]
    task_count: int
    completed_count: int
    error_count: int
    accepted_count: int
    accepted_rate: float
    total_extra_vlm_calls: int
    summary: Mapping[str, Any]

    @property
    def successful(self) -> bool:
        return self.error_count == 0

    @property
    def exit_code(self) -> int:
        return 0 if self.successful else 1


class BaseRunner(ABC):
    """Run one validated benchmark and return a typed aggregate."""

    @abstractmethod
    def run(
        self,
        benchmark: Benchmark,
        output: Path,
        workers: int = 2,
        *,
        run_metadata: Mapping[str, object] | None = None,
    ) -> BatchRunResult:
        """Execute or resume all selected benchmark tasks."""


__all__ = [
    "BaseRunner",
    "BatchRunResult",
    "TaskRunResult",
]
