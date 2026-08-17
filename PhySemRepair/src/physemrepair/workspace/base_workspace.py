"""Experiment lifecycle interface.

The workspace is the only layer allowed to assemble a dataset, a method, and
an evaluation runner.  Algorithmic decisions stay in the method/pipeline;
command-line parsing stays outside the workspace.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generic, TypeVar


WorkspaceResult = TypeVar("WorkspaceResult")


class BaseWorkspace(ABC, Generic[WorkspaceResult]):
    """Own one reproducible experiment run and its output directory."""

    def __init__(self, *, output_directory: Path) -> None:
        self.output_directory = Path(output_directory).expanduser().resolve()

    @abstractmethod
    def run(self) -> WorkspaceResult:
        """Execute the experiment and return its persisted summary."""


__all__ = ["BaseWorkspace", "WorkspaceResult"]
