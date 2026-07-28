#!/usr/bin/env python3
"""Offline integrity audit for the curated failure-15 development results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "failure15_selected_development"

AUTHORITATIVE_ATTEMPTS = {
    "Desktop-16": 1,
    "Desktop-17": 1,
    "Desktop-18": 1,
    "Desktop-19": 1,
    "Desktop-20": 1,
    "Kitchen-12": 1,
    "Kitchen-13": 1,
    "Combination-8": 1,
    "Combination-16": 1,
    "Combination-18": 1,
    "Combination-19": 1,
    "Combination-36": 1,
    "Combination-38": 3,
    "Combination-39": 1,
    "Combination-40": 1,
}
EXPECTED_UNACCEPTED = {"Desktop-20"}
EXPECTED_ACCEPTED_COUNT = 14
EXPECTED_EXTRA_VLM_CALLS = 26


class AuditError(RuntimeError):
    """A curated result or its raw evidence violates the frozen selection."""


def _read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise AuditError(f"Missing file: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise AuditError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise AuditError(f"Expected JSON object: {path}")
    return value


def _require_int(value: object, *, context: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise AuditError(f"{context} must be an integer")
    return value


def _raw_extra_calls(attempt: Path, *, accepted: bool) -> int:
    runner = _read_object(attempt / "runner_result.json")
    raw_accepted = runner.get("accepted")
    if raw_accepted is not accepted:
        raise AuditError(f"{attempt}: runner accepted={raw_accepted!r}, selected row accepted={accepted!r}")
    accounting = runner.get("call_accounting")
    if isinstance(accounting, dict):
        return _require_int(
            accounting.get("total_extra_vlm_calls"),
            context=f"{attempt}/runner_result.json call count",
        )

    # The sole abstained task exhausted structured validation before a normal
    # stage result could be emitted.  Its immutable model usage record is the
    # authoritative source for those three calls.
    usage_path = attempt / "summary.json"
    if not usage_path.is_file():
        usage_path = attempt / "usage_summary.json"
    usage = _read_object(usage_path)
    return _require_int(
        usage.get("nums_llm_call"),
        context=f"{usage_path} nums_llm_call",
    )


def audit(results: Path) -> dict[str, object]:
    root = results.expanduser().resolve()
    summary = _read_object(root / "selected_results.json")
    if summary.get("aggregation_type") != "selected_development_attempts":
        raise AuditError("selected_results.json must declare aggregation_type=selected_development_attempts")
    if summary.get("clean_run") is not False:
        raise AuditError("selected development evidence must explicitly set clean_run=false")
    selected = summary.get("physemrepair_selected_development_results")
    if not isinstance(selected, dict):
        raise AuditError("Missing physemrepair_selected_development_results object")
    rows = selected.get("tasks")
    if not isinstance(rows, list) or len(rows) != 15:
        raise AuditError("Selected result must contain exactly 15 task rows")

    by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise AuditError(f"tasks[{index}] must be an object")
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or task_id not in AUTHORITATIVE_ATTEMPTS:
            raise AuditError(f"tasks[{index}] has unexpected task_id={task_id!r}")
        if task_id in by_id:
            raise AuditError(f"Duplicate selected task: {task_id}")
        by_id[task_id] = row
    if set(by_id) != set(AUTHORITATIVE_ATTEMPTS):
        missing = sorted(set(AUTHORITATIVE_ATTEMPTS).difference(by_id))
        extra = sorted(set(by_id).difference(AUTHORITATIVE_ATTEMPTS))
        raise AuditError(f"Task set mismatch; missing={missing}, extra={extra}")

    evidence_root = root / "raw_evidence"
    if not evidence_root.is_dir():
        raise AuditError(f"Missing evidence directory: {evidence_root}")
    evidence_tasks = {path.name for path in evidence_root.iterdir() if path.is_dir()}
    if evidence_tasks != set(AUTHORITATIVE_ATTEMPTS):
        raise AuditError("raw_evidence task set differs from the authoritative selection")

    accepted_ids: set[str] = set()
    total_calls = 0
    audited_rows: list[dict[str, object]] = []
    for task_id, expected_attempt in AUTHORITATIVE_ATTEMPTS.items():
        row = by_id[task_id]
        attempt_number = _require_int(
            row.get("attempt"),
            context=f"{task_id}.attempt",
        )
        if attempt_number != expected_attempt:
            raise AuditError(f"{task_id}: selected attempt {attempt_number}, expected {expected_attempt}")
        accepted = row.get("accepted")
        if not isinstance(accepted, bool):
            raise AuditError(f"{task_id}.accepted must be a boolean")
        if accepted:
            accepted_ids.add(task_id)
        selected_calls = _require_int(
            row.get("extra_vlm_calls"),
            context=f"{task_id}.extra_vlm_calls",
        )

        task_root = evidence_root / task_id
        attempts = sorted(path.name for path in task_root.glob("attempt_*") if path.is_dir())
        expected_name = f"attempt_{expected_attempt:03d}"
        if attempts != [expected_name]:
            raise AuditError(f"{task_id}: raw attempts {attempts}, expected [{expected_name!r}]")
        attempt = task_root / expected_name
        raw_calls = _raw_extra_calls(attempt, accepted=accepted)
        if raw_calls != selected_calls:
            raise AuditError(f"{task_id}: selected call count {selected_calls}, raw evidence count {raw_calls}")
        total_calls += selected_calls
        audited_rows.append(
            {
                "task_id": task_id,
                "attempt": attempt_number,
                "accepted": accepted,
                "extra_vlm_calls": selected_calls,
            }
        )

    unaccepted_ids = set(AUTHORITATIVE_ATTEMPTS).difference(accepted_ids)
    if len(accepted_ids) != EXPECTED_ACCEPTED_COUNT:
        raise AuditError(f"Accepted count {len(accepted_ids)}, expected {EXPECTED_ACCEPTED_COUNT}")
    if unaccepted_ids != EXPECTED_UNACCEPTED:
        raise AuditError(f"Unaccepted tasks {sorted(unaccepted_ids)}, expected {sorted(EXPECTED_UNACCEPTED)}")
    if total_calls != EXPECTED_EXTRA_VLM_CALLS:
        raise AuditError(f"Extra VLM calls {total_calls}, expected {EXPECTED_EXTRA_VLM_CALLS}")

    declared_count = selected.get("accepted_count")
    if declared_count is not None and declared_count != len(accepted_ids):
        raise AuditError("Declared accepted_count disagrees with task rows")
    declared_calls = selected.get("total_extra_vlm_calls")
    if declared_calls is not None and declared_calls != total_calls:
        raise AuditError("Declared total_extra_vlm_calls disagrees with task rows")

    return {
        "schema_version": "physemrepair-selected-results-audit-v1",
        "status": "PASS",
        "aggregation_type": "selected_development_attempts",
        "clean_run": False,
        "task_count": len(audited_rows),
        "accepted_count": len(accepted_ids),
        "unaccepted_tasks": sorted(unaccepted_ids),
        "total_extra_vlm_calls": total_calls,
        "tasks": audited_rows,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit curated PhySemRepair results without network calls.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        report = audit(args.results)
    except (AuditError, OSError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
