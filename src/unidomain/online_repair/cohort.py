"""Load and verify the offline failure-cohort manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple, Union

from unidomain.online_repair.schemas import (
    ArtifactReceipt,
    FailureCohortManifest,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_receipt_bytes(
    root: Path,
    receipt: ArtifactReceipt,
) -> bytes:
    """Read and verify the exact bytes that a consumer will parse."""

    path = (root / receipt.path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(path)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != receipt.sha256:
        raise ValueError(f"Artifact hash mismatch: {receipt.path}")
    return content


def resolve_receipt(
    root: Path,
    receipt: ArtifactReceipt,
) -> Path:
    path = (root / receipt.path).resolve()
    read_receipt_bytes(root, receipt)
    return path


def load_and_verify_cohort(
    manifest_path: Union[str, Path],
    repository_root: Union[str, Path],
) -> Tuple[FailureCohortManifest, Dict[str, Dict[str, str]], set[str]]:
    root = Path(repository_root).expanduser().resolve()
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_relative_to(root):
        raise ValueError("Cohort manifest must be inside the repository")
    manifest = FailureCohortManifest.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    verified = {
        receipt.path: read_receipt_bytes(root, receipt)
        for receipt in (
            manifest.tasks_manifest,
            manifest.meta_domain,
            manifest.group_predicates,
            manifest.selection_source,
        )
    }
    task_data = json.loads(
        verified[manifest.tasks_manifest.path].decode("utf-8")
    )
    if not isinstance(task_data, dict):
        raise ValueError("Task manifest must contain an object")
    if len(task_data) != manifest.paper_reported_total_tasks:
        raise ValueError("Task-manifest size disagrees with cohort")
    if len(manifest.task_ids) != manifest.expected_failure_count:
        raise ValueError("Failure-cohort size disagrees with manifest")
    unknown = sorted(set(manifest.task_ids) - set(task_data))
    if unknown:
        raise ValueError(f"Unknown cohort tasks: {unknown}")
    regression = set(task_data) - set(manifest.task_ids)
    if len(regression) != manifest.expected_regression_count:
        raise ValueError("Regression-complement size disagrees with manifest")
    return manifest, task_data, regression


__all__ = [
    "load_and_verify_cohort",
    "read_receipt_bytes",
    "resolve_receipt",
    "sha256_file",
]
