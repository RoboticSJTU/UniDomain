import importlib.util
import json
import sys
from pathlib import Path

import pytest

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = BUNDLE_ROOT / "scripts"


def _load_script(module_name, filename):
    spec = importlib.util.spec_from_file_location(
        module_name,
        SCRIPTS / filename,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_failure15_manifest_is_strict_and_self_contained():
    runner = _load_script(
        "_physemrepair_failure15_runner",
        "run_failure15.py",
    )
    benchmark = runner._load_benchmark(BUNDLE_ROOT / "benchmarks" / "failure15" / "manifest.json")

    assert len(benchmark.tasks) == 15
    assert len({task.task_id for task in benchmark.tasks}) == 15
    assert benchmark.meta_domain.is_file()
    assert all(task.image.is_file() for task in benchmark.tasks)
    assert all(task.first_pass_problem.is_file() for task in benchmark.tasks)
    assert all(task.baseline_problem.is_file() for task in benchmark.tasks)
    assert all(task.baseline_plan.is_file() for task in benchmark.tasks)


def test_failure15_manifest_rejects_absolute_artifact_paths(tmp_path):
    runner = _load_script(
        "_physemrepair_failure15_runner_absolute",
        "run_failure15.py",
    )
    source = BUNDLE_ROOT / "benchmarks" / "failure15" / "manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    manifest["meta_domain"] = str((BUNDLE_ROOT / "benchmarks" / "failure15" / "meta_domain.json").resolve())
    invalid = tmp_path / "manifest.json"
    invalid.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="relative to the manifest"):
        runner._load_benchmark(invalid)


def test_failure15_manifest_rejects_parent_traversal(tmp_path):
    runner = _load_script(
        "_physemrepair_failure15_runner_traversal",
        "run_failure15.py",
    )
    source = BUNDLE_ROOT / "benchmarks" / "failure15" / "manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    nested = tmp_path / "benchmark"
    nested.mkdir()
    manifest["meta_domain"] = "../outside.json"
    invalid = nested / "manifest.json"
    invalid.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="within the benchmark directory"):
        runner._load_benchmark(invalid)


def test_failure15_resume_reuses_only_completed_attempt(tmp_path):
    runner = _load_script(
        "_physemrepair_failure15_runner_resume",
        "run_failure15.py",
    )
    output = tmp_path / "run"

    number, attempt, completed = runner._next_attempt(output, "Desktop-16")
    assert (number, attempt.name, completed) == (1, "attempt_001", False)
    attempt.mkdir()
    runner._write_json(
        attempt / "runner_result.json",
        {"state": "error", "accepted": False},
    )

    number, attempt, completed = runner._next_attempt(output, "Desktop-16")
    assert (number, attempt.name, completed) == (2, "attempt_002", False)
    attempt.mkdir()
    runner._write_json(
        attempt / "runner_result.json",
        {"state": "completed", "accepted": True},
    )

    number, attempt, completed = runner._next_attempt(output, "Desktop-16")
    assert (number, attempt.name, completed) == (2, "attempt_002", True)


def test_selected_development_results_pass_offline_audit():
    auditor = _load_script(
        "_physemrepair_selected_results_auditor",
        "audit_selected_results.py",
    )
    report = auditor.audit(BUNDLE_ROOT / "results" / "failure15_selected_development")

    assert report["status"] == "PASS"
    assert report["task_count"] == 15
    assert report["accepted_count"] == 14
    assert report["unaccepted_tasks"] == ["Desktop-20"]
    assert report["total_extra_vlm_calls"] == 26


def test_experiment_entry_point_has_no_historical_runtime_dependency():
    source = (SCRIPTS / "run_failure15.py").read_text(encoding="utf-8")

    assert len(source.splitlines()) < 100
    assert "ThreadPoolExecutor" not in source
    assert "dotenv_values" not in source
    assert "run_state.json" not in source
    assert "scripts.week" not in source
    assert "/cluster/" not in source
    assert 'attempt / "physemrepair"' in source
    assert "run_physem_repair" in source
