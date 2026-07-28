"""Contracts for canonical and resumable artifact storage."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from physemrepair.artifacts import (
    artifact_receipt,
    canonical_json,
    next_attempt,
    output_lock,
    read_object,
    reserve_next_attempt,
    write_json,
)


def test_canonical_json_write_read_and_receipt(tmp_path):
    payload = {"z": "中文", "a": [2, 1]}
    path = tmp_path / "nested/result.json"

    write_json(path, payload)

    assert path.read_text(encoding="utf-8") == canonical_json(payload)
    assert read_object(path) == payload
    receipt = artifact_receipt(path, relative_to=tmp_path)
    assert receipt == {
        "path": "nested/result.json",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }
    assert not list(path.parent.glob(f".{path.name}.*.tmp"))


def test_read_object_rejects_invalid_json_and_non_object(tmp_path):
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_object(invalid)

    array = tmp_path / "array.json"
    array.write_text(json.dumps([]), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a JSON object"):
        read_object(array)


def test_next_attempt_reuses_only_latest_completed_attempt(tmp_path):
    output = tmp_path / "run"

    number, attempt, completed = next_attempt(output, "Desktop-16")
    assert (number, attempt.name, completed) == (1, "attempt_001", False)
    attempt.mkdir()
    write_json(
        attempt / "runner_result.json",
        {"state": "error", "accepted": False},
    )

    number, attempt, completed = next_attempt(output, "Desktop-16")
    assert (number, attempt.name, completed) == (2, "attempt_002", False)
    attempt.mkdir()
    write_json(
        attempt / "runner_result.json",
        {"state": "completed", "accepted": True},
    )

    number, attempt, completed = next_attempt(output, "Desktop-16")
    assert (number, attempt.name, completed) == (2, "attempt_002", True)


def test_parallel_json_writes_use_independent_temporary_files(tmp_path):
    destination = tmp_path / "shared.json"
    worker_count = 12
    start = threading.Barrier(worker_count)

    def publish(worker: int) -> None:
        start.wait()
        write_json(
            destination,
            {
                "worker": worker,
                "payload": "x" * 20_000,
            },
        )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        list(executor.map(publish, range(worker_count)))

    payload = read_object(destination)
    assert payload["worker"] in range(worker_count)
    assert payload["payload"] == "x" * 20_000
    assert not list(tmp_path.glob(".shared.json.*.tmp"))


def test_attempt_reservations_are_atomic_under_concurrency(tmp_path):
    output = tmp_path / "run"
    worker_count = 12
    start = threading.Barrier(worker_count)

    def reserve(_: int) -> tuple[int, object]:
        start.wait()
        return reserve_next_attempt(output, "Task-A")

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        reservations = list(
            executor.map(reserve, range(worker_count))
        )

    assert sorted(number for number, _ in reservations) == list(
        range(1, worker_count + 1)
    )
    assert len({path for _, path in reservations}) == worker_count
    assert all(path.is_dir() for _, path in reservations)


def test_output_lock_serializes_same_output_directory(tmp_path):
    output = tmp_path / "run"
    start = threading.Barrier(2)
    state_lock = threading.Lock()
    state = {"active": 0, "maximum": 0}

    def critical_section(_: int) -> None:
        start.wait()
        with output_lock(output):
            with state_lock:
                state["active"] += 1
                state["maximum"] = max(
                    state["maximum"],
                    state["active"],
                )
            time.sleep(0.05)
            with state_lock:
                state["active"] -= 1

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(critical_section, range(2)))

    assert state == {"active": 0, "maximum": 1}
