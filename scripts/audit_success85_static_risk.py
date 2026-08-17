"""Derive a static regression-risk audit for the reported success-85 cohort.

This script is deliberately independent of the online-repair runtime.  It
subtracts the frozen 15-task failure cohort from an existing all-100
selective-gate audit and reports which of the remaining 85 tasks would not
take the byte-exact passthrough route.

No planner, evaluator, robot, or VLM is run here.  A review route is therefore
an unresolved regression risk, not evidence that the task failed or passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

PASSTHROUGH_ROUTE = "passthrough"
REVIEW_ROUTES = frozenset(
    {
        "targeted_goal_review",
        "targeted_joint_review",
        "targeted_physical_review",
    }
)
REPLAN_OR_REPAIR_ROUTES = frozenset(
    {
        "deterministic_goal_repair",
        "replan_only",
    }
)
KNOWN_ROUTES = (
    {PASSTHROUGH_ROUTE} | REVIEW_ROUTES | REPLAN_OR_REPAIR_ROUTES
)


def _read_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(value: object) -> str:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _inside_repository(
    repository_root: Path,
    value: Path,
    *,
    must_exist: bool,
) -> Path:
    path = value.expanduser()
    if not path.is_absolute():
        path = repository_root / path
    path = path.resolve()
    if not path.is_relative_to(repository_root):
        raise ValueError(f"path must be inside repository: {path}")
    if must_exist and not path.is_file():
        raise FileNotFoundError(path)
    return path


def _receipt(repository_root: Path, path: Path) -> dict[str, str]:
    return {
        "path": path.relative_to(repository_root).as_posix(),
        "sha256": _sha256(path),
    }


def _require_unique_task_ids(
    task_ids: list[object],
    *,
    label: str,
) -> list[str]:
    if any(not isinstance(task_id, str) or not task_id for task_id in task_ids):
        raise ValueError(f"{label} task IDs must be non-empty strings")
    values = [str(task_id) for task_id in task_ids]
    if len(values) != len(set(values)):
        raise ValueError(f"{label} task IDs must be unique")
    return values


def _route_group(route: str) -> str:
    if route == PASSTHROUGH_ROUTE:
        return "passthrough"
    if route in REVIEW_ROUTES:
        return "review"
    if route in REPLAN_OR_REPAIR_ROUTES:
        return "replan_or_repair"
    raise ValueError(f"unsupported gate route: {route}")


def _risk_reasons(row: dict[str, Any]) -> list[dict[str, str]]:
    route = str(row["route"])
    stages = [str(stage) for stage in row["extra_vlm_stages"]]
    locked = {str(component) for component in row["locked_components"]}
    reasons = [
        {
            "code": "non_passthrough_route",
            "detail": (
                f"The static gate selected {route}, so byte-exact "
                "passthrough is not established."
            ),
        }
    ]
    if stages:
        reasons.append(
            {
                "code": "required_vlm_review_not_executed",
                "detail": (
                    "The static route requires "
                    f"{', '.join(stages)}, but this audit made no VLM call."
                ),
            }
        )
    if "released_plan" not in locked:
        reasons.append(
            {
                "code": "released_plan_not_locked",
                "detail": (
                    "The gate decision does not lock the released plan for "
                    "byte-exact passthrough."
                ),
            }
        )
    graph_status = str(row["graph_status"])
    if graph_status != "PASS":
        reasons.append(
            {
                "code": "source_graph_not_pass",
                "detail": (
                    "The static source-graph status is "
                    f"{graph_status}, not PASS."
                ),
            }
        )
    instruction_status = str(row["instruction_goal_status"])
    if instruction_status not in {"PASS", "NOT_APPLICABLE"}:
        reasons.append(
            {
                "code": "instruction_goal_not_pass",
                "detail": (
                    "The static instruction-goal status is "
                    f"{instruction_status}, not PASS."
                ),
            }
        )
    perception_status = str(row["perception_agreement_status"])
    if perception_status != "PASS":
        reasons.append(
            {
                "code": "perception_agreement_not_pass",
                "detail": (
                    "Perception agreement is "
                    f"{perception_status}; no fresh visual execution was "
                    "performed by this audit."
                ),
            }
        )
    return reasons


def _validate_all100_audit(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    if payload.get("schema_version") != (
        "unidomain-selective-gate-audit-v1"
    ):
        raise ValueError("unexpected all-100 gate-audit schema")
    rows = payload.get("tasks")
    if not isinstance(rows, list):
        raise ValueError("all-100 gate audit must contain a tasks list")
    if payload.get("task_count") != len(rows) or len(rows) != 100:
        raise ValueError("all-100 gate audit must contain exactly 100 tasks")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("all-100 gate rows must be JSON objects")
    task_ids = _require_unique_task_ids(
        [row.get("task_id") for row in rows],
        label="all-100 gate audit",
    )
    for row in rows:
        route = row.get("route")
        if route not in KNOWN_ROUTES:
            raise ValueError(f"unsupported route for {row.get('task_id')}")
        stages = row.get("extra_vlm_stages")
        locked = row.get("locked_components")
        call_count = row.get("extra_vlm_call_count")
        if not isinstance(stages, list) or not isinstance(locked, list):
            raise ValueError(
                f"invalid route evidence for {row.get('task_id')}"
            )
        if not isinstance(call_count, int) or call_count < 0:
            raise ValueError(
                f"invalid nominal call count for {row.get('task_id')}"
            )
        if call_count != len(stages):
            raise ValueError(
                f"stage/call mismatch for {row.get('task_id')}"
            )
        if route == PASSTHROUGH_ROUTE and (stages or call_count):
            raise ValueError(
                f"passthrough cannot request VLM calls: {row.get('task_id')}"
            )
    return rows, task_ids


def _validate_failure_cohort(
    payload: dict[str, Any],
    *,
    all_task_ids: set[str],
) -> tuple[list[str], int]:
    raw_failure_ids = payload.get("task_ids")
    if not isinstance(raw_failure_ids, list):
        raise ValueError("failure cohort must contain a task_ids list")
    failure_ids = _require_unique_task_ids(
        raw_failure_ids,
        label="failure cohort",
    )
    expected_failure_count = payload.get("expected_failure_count")
    expected_success_count = payload.get("expected_regression_count")
    if expected_failure_count != len(failure_ids) or len(failure_ids) != 15:
        raise ValueError("failure cohort must contain exactly 15 task IDs")
    if not isinstance(expected_success_count, int):
        raise ValueError("missing expected regression-task count")
    unknown = set(failure_ids).difference(all_task_ids)
    if unknown:
        raise ValueError(
            f"failure cohort contains unknown tasks: {sorted(unknown)}"
        )
    if len(all_task_ids) - len(failure_ids) != expected_success_count:
        raise ValueError("failure/success cohort cardinalities do not match")
    paper_successes = payload.get("paper_reported_successes")
    if paper_successes != expected_success_count:
        raise ValueError("paper-reported and expected success counts differ")
    return failure_ids, expected_success_count


def build_success85_static_risk_audit(
    *,
    repository_root: Path,
    all100_audit_path: Path,
    failure_cohort_path: Path,
) -> dict[str, Any]:
    """Build the static report without executing any external component."""

    root = repository_root.expanduser().resolve()
    all100_path = _inside_repository(
        root,
        all100_audit_path,
        must_exist=True,
    )
    cohort_path = _inside_repository(
        root,
        failure_cohort_path,
        must_exist=True,
    )
    all100 = _read_object(all100_path)
    cohort = _read_object(cohort_path)
    all_rows, all_task_ids = _validate_all100_audit(all100)
    failure_ids, expected_success_count = _validate_failure_cohort(
        cohort,
        all_task_ids=set(all_task_ids),
    )
    failure_id_set = set(failure_ids)
    success_rows = [
        row for row in all_rows if row["task_id"] not in failure_id_set
    ]
    if len(success_rows) != expected_success_count or len(success_rows) != 85:
        raise ValueError("derived reported-success cohort is not 85 tasks")

    success_ids = [str(row["task_id"]) for row in success_rows]
    if set(success_ids).intersection(failure_id_set):
        raise ValueError("success and failure cohorts overlap")
    if set(success_ids) | failure_id_set != set(all_task_ids):
        raise ValueError("success and failure cohorts do not partition all100")

    route_counts = Counter(str(row["route"]) for row in success_rows)
    graph_counts = Counter(str(row["graph_status"]) for row in success_rows)
    route_group_counts = Counter(
        _route_group(str(row["route"])) for row in success_rows
    )
    non_passthrough = [
        row for row in success_rows if row["route"] != PASSTHROUGH_ROUTE
    ]
    risk_rows = []
    for row in non_passthrough:
        nominal_calls = int(row["extra_vlm_call_count"])
        route_group = _route_group(str(row["route"]))
        static_status = (
            "REVIEW_REQUIRED_UNTESTED"
            if route_group == "review"
            else "REPLAN_OR_REPAIR_REQUIRED_UNTESTED"
        )
        risk_rows.append(
            {
                "task_id": row["task_id"],
                "route": row["route"],
                "route_group": route_group,
                "static_status": static_status,
                "regression_risk_status": "UNRESOLVED_STATIC_RISK",
                "risk_reasons": _risk_reasons(row),
                "source_status": {
                    "graph_status": row["graph_status"],
                    "ordered_goal_status": row["ordered_goal_status"],
                    "instruction_goal_status": (
                        row["instruction_goal_status"]
                    ),
                    "perception_agreement_status": (
                        row["perception_agreement_status"]
                    ),
                },
                "physical_subjects": list(row["physical_subjects"]),
                "locked_components": list(row["locked_components"]),
                "extra_vlm": {
                    "stages": list(row["extra_vlm_stages"]),
                    "nominal_call_count_if_executed": nominal_calls,
                    "executed_by_this_audit": False,
                    "actual_call_count": None,
                    "execution_status": "NOT_RUN_STATIC_ONLY",
                    "outcome_unmeasured": bool(nominal_calls),
                },
                "released_artifacts": {
                    "problem_sha256": row["released_problem_sha256"],
                    "plan_sha256": row["released_plan_sha256"],
                },
                "task_execution_repeated": False,
                "execution_success_verified": False,
            }
        )

    nominal_review_calls = sum(
        int(row["extra_vlm_call_count"]) for row in non_passthrough
    )
    passthrough_ids = [
        str(row["task_id"])
        for row in success_rows
        if row["route"] == PASSTHROUGH_ROUTE
    ]
    return {
        "schema_version": (
            "unidomain-success85-static-regression-risk-audit-v1"
        ),
        "claim_boundary": {
            "cohort_label": (
                "paper-reported success cohort derived as all100 minus "
                "the author-followup failure15"
            ),
            "static_gate_analysis_only": True,
            "vlm_calls_executed_by_audit": 0,
            "planner_runs_executed_by_audit": 0,
            "task_executions_performed": 0,
            "execution_success_verified": False,
            "interpretation": (
                "A passthrough row means no static gate trigger. A review "
                "or replan row is an unresolved regression risk until the "
                "full route and task execution are measured."
            ),
        },
        "source_receipts": {
            "all100_gate_audit": _receipt(root, all100_path),
            "failure15_cohort": _receipt(root, cohort_path),
        },
        "derivation": {
            "set_expression": "all100_task_ids - failure15_task_ids",
            "all100_task_count": len(all_task_ids),
            "excluded_failure_task_count": len(failure_ids),
            "derived_reported_success_task_count": len(success_ids),
            "expected_reported_success_task_count": expected_success_count,
            "partition_verified": True,
            "failure_task_ids": failure_ids,
            "reported_success_task_ids": success_ids,
        },
        "summary": {
            "task_count": len(success_rows),
            "route_counts": dict(sorted(route_counts.items())),
            "route_group_counts": dict(sorted(route_group_counts.items())),
            "graph_status_counts": dict(sorted(graph_counts.items())),
            "passthrough_task_count": len(passthrough_ids),
            "non_passthrough_task_count": len(risk_rows),
            "review_task_count": route_group_counts.get("review", 0),
            "replan_or_repair_task_count": route_group_counts.get(
                "replan_or_repair",
                0,
            ),
            "tasks_with_nominal_extra_vlm": sum(
                bool(row["extra_vlm_stages"]) for row in non_passthrough
            ),
            "nominal_extra_vlm_calls_if_executed": nominal_review_calls,
            "actual_extra_vlm_calls_executed_by_audit": 0,
            "task_execution_success_count": None,
        },
        "passthrough_task_ids": passthrough_ids,
        "non_passthrough_tasks": risk_rows,
    }


def write_audit(output_path: Path, payload: dict[str, Any]) -> str:
    """Write once, or verify that an existing artifact is byte-identical."""

    content = _canonical_json(payload)
    if output_path.exists():
        if output_path.read_text(encoding="utf-8") != content:
            raise FileExistsError(
                f"refusing to replace different audit: {output_path}"
            )
        return "verified_existing"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Derive the reported success-85 static regression-risk audit."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--all100-audit",
        type=Path,
        default=Path(
            "outputs/online_repair/week5_v1/gate_audit_all100_v4.json"
        ),
    )
    parser.add_argument(
        "--failure-cohort",
        type=Path,
        default=Path("data/online_repair/week4_failure15_v1.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = _inside_repository(root, args.output, must_exist=False)
    payload = build_success85_static_risk_audit(
        repository_root=root,
        all100_audit_path=args.all100_audit,
        failure_cohort_path=args.failure_cohort,
    )
    disposition = write_audit(output, payload)
    summary = payload["summary"]
    print(
        json.dumps(
            {
                "disposition": disposition,
                "output": output.relative_to(root).as_posix(),
                "task_count": summary["task_count"],
                "passthrough_task_count": (
                    summary["passthrough_task_count"]
                ),
                "non_passthrough_task_count": (
                    summary["non_passthrough_task_count"]
                ),
                "actual_vlm_calls": 0,
                "execution_success_verified": False,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
