"""Filesystem store for immutable, auditable experiment artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import fcntl


def canonical_json(value: object) -> str:
    """Serialize JSON deterministically and terminate it with one newline."""

    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def write_json(path: Path, value: object) -> None:
    """Atomically write one canonical JSON artifact."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(canonical_json(value), encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def read_object(path: Path) -> dict[str, Any]:
    """Read a JSON object while rejecting other JSON root types."""

    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {source}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {source}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_receipt(
    path: Path,
    *,
    relative_to: Path | None = None,
) -> dict[str, object]:
    """Bind a file's display path, byte length, and SHA-256 digest."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    if relative_to is None:
        display_path = str(resolved)
    else:
        relative_root = Path(relative_to).expanduser().resolve()
        try:
            display_path = resolved.relative_to(
                relative_root
            ).as_posix()
        except ValueError:
            display_path = os.path.relpath(resolved, relative_root)
    return {
        "path": display_path,
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def next_attempt(
    output: Path,
    task_id: str,
) -> tuple[int, Path, bool]:
    """Reuse the latest completed attempt or allocate the next number."""

    task_root = Path(output) / "tasks" / task_id
    task_root.mkdir(parents=True, exist_ok=True)
    completed: list[tuple[int, Path]] = []
    used: list[int] = []
    for path in task_root.glob("attempt_*"):
        if not path.is_dir():
            continue
        suffix = path.name.removeprefix("attempt_")
        try:
            number = int(suffix)
        except ValueError:
            continue
        used.append(number)
        result_path = path / "runner_result.json"
        if result_path.is_file():
            result = read_object(result_path)
            if result.get("state") == "completed":
                completed.append((number, path))
    if completed:
        number, path = max(completed)
        return number, path, True
    number = max(used, default=0) + 1
    return number, task_root / f"attempt_{number:03d}", False


@contextmanager
def output_lock(output: Path) -> Iterator[Path]:
    """Hold an exclusive process-safe lock for one output directory."""

    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".physemrepair.lock"
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(lock_path, flags, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield root
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def reserve_next_attempt(
    output: Path,
    task_id: str,
) -> tuple[int, Path]:
    """Atomically create and return the next numbered attempt directory."""

    task_root = Path(output) / "tasks" / task_id
    task_root.mkdir(parents=True, exist_ok=True)
    used: list[int] = []
    for path in task_root.glob("attempt_*"):
        if not path.is_dir():
            continue
        try:
            used.append(int(path.name.removeprefix("attempt_")))
        except ValueError:
            continue
    number = max(used, default=0) + 1
    while True:
        attempt = task_root / f"attempt_{number:03d}"
        try:
            attempt.mkdir(parents=False, exist_ok=False)
        except FileExistsError:
            number += 1
            continue
        return number, attempt


__all__ = [
    "artifact_receipt",
    "canonical_json",
    "next_attempt",
    "output_lock",
    "read_object",
    "reserve_next_attempt",
    "write_json",
]
