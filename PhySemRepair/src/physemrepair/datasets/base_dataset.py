"""Small dataset protocol used by experiment workspaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Sequence, TypeVar

DatasetT = TypeVar("DatasetT")


class BaseDataset(ABC, Generic[DatasetT]):
    """Load an immutable experiment dataset, optionally selecting task IDs."""

    @abstractmethod
    def load(self, task_ids: Sequence[str] = ()) -> DatasetT:
        """Validate and materialize the dataset."""


__all__ = ["BaseDataset"]
