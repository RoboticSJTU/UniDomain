"""Contracts for the reusable frozen-manifest dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from physemrepair.datasets import (
    FrozenManifestDataset,
    load_benchmark,
)

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "benchmarks/failure15/manifest.json"


def test_loads_complete_frozen_benchmark():
    benchmark = FrozenManifestDataset(MANIFEST).load()

    assert benchmark.manifest == MANIFEST.resolve()
    assert benchmark.meta_domain.is_file()
    assert len(benchmark.tasks) == 15
    assert len({task.task_id for task in benchmark.tasks}) == 15
    assert all(task.image.is_file() for task in benchmark.tasks)
    assert all(task.first_pass_problem.is_file() for task in benchmark.tasks)
    assert all(task.baseline_problem.is_file() for task in benchmark.tasks)
    assert all(task.baseline_plan.is_file() for task in benchmark.tasks)


def test_task_selection_preserves_manifest_order_and_rejects_unknown():
    all_tasks = load_benchmark(MANIFEST).tasks
    selected_ids = (all_tasks[4].task_id, all_tasks[1].task_id)

    selected = FrozenManifestDataset(MANIFEST).load(selected_ids)

    assert [task.task_id for task in selected.tasks] == [
        all_tasks[1].task_id,
        all_tasks[4].task_id,
    ]
    with pytest.raises(ValueError, match="Unknown task ID"):
        FrozenManifestDataset(MANIFEST).load(("not-a-task",))


def test_rejects_absolute_and_parent_traversal_paths(tmp_path):
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))

    absolute = dict(source)
    absolute["meta_domain"] = str(
        (MANIFEST.parent / "meta_domain.json").resolve()
    )
    absolute_path = tmp_path / "absolute.json"
    absolute_path.write_text(json.dumps(absolute), encoding="utf-8")
    with pytest.raises(ValueError, match="relative to the manifest"):
        load_benchmark(absolute_path)

    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    nested = tmp_path / "benchmark"
    nested.mkdir()
    traversal = dict(source)
    traversal["meta_domain"] = "../outside.json"
    traversal_path = nested / "manifest.json"
    traversal_path.write_text(json.dumps(traversal), encoding="utf-8")
    with pytest.raises(ValueError, match="within the benchmark directory"):
        load_benchmark(traversal_path)
