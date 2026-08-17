"""Read-only audits for the selective-repair gate on released tasks."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

from unidomain.online_repair.cohort import sha256_file
from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.selective_gate import decide_selective_repair
from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_json_text,
    parse_problem_text,
)


def audit_released_gate(
    *,
    repository_root: Union[str, Path],
    tasks_manifest_path: Union[str, Path],
    released_result_root: Union[str, Path],
    physical_contract_path: Union[str, Path],
    task_ids: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Evaluate deterministic routes without changing or calling any model."""

    root = Path(repository_root).expanduser().resolve()

    def inside(value: Union[str, Path], *, directory: bool = False) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError("Audit inputs must be inside the repository")
        if directory and not path.is_dir():
            raise FileNotFoundError(path)
        if not directory and not path.is_file():
            raise FileNotFoundError(path)
        return path

    tasks_path = inside(tasks_manifest_path)
    results_root = inside(released_result_root, directory=True)
    contract_path = inside(physical_contract_path)
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    if not isinstance(tasks, dict):
        raise ValueError("Task manifest must contain an object")
    selected = list(tasks) if task_ids is None else list(task_ids)
    if len(selected) != len(set(selected)):
        raise ValueError("Audit task IDs must be unique")
    unknown = set(selected).difference(tasks)
    if unknown:
        raise ValueError(f"Unknown audit tasks: {sorted(unknown)}")

    contract = load_physical_contract(contract_path)
    rows = []
    for task_id in selected:
        task_root = results_root / task_id
        problem_path = task_root / "problem.pddl"
        plan_path = task_root / "results.txt"
        problem = parse_problem_text(
            problem_path.read_text(encoding="utf-8")
        )
        plan = parse_plan_text(plan_path.read_text(encoding="utf-8"))
        first_pass_path = (
            task_root / "perception_passes" / "filter_00.json"
        )
        first_pass_problem = None
        if first_pass_path.is_file():
            first_pass_problem = parse_problem_json_text(
                first_pass_path.read_text(encoding="utf-8")
            )
        decision = decide_selective_repair(
            instruction=str(tasks[task_id]["instruction"]),
            problem=problem,
            plan=plan,
            contract=contract,
            first_pass_problem=first_pass_problem,
        )
        rows.append(
            {
                "task_id": task_id,
                "route": decision.route,
                "extra_vlm_stages": list(decision.extra_vlm_stages),
                "extra_vlm_call_count": decision.extra_vlm_call_count,
                "physical_subjects": list(decision.physical_subjects),
                "locked_components": list(decision.locked_components),
                "graph_status": decision.graph_certificate.status,
                "ordered_goal_status": (
                    f"{decision.ordered_goal_certificate.parse_status}/"
                    f"{decision.ordered_goal_certificate.verdict}"
                ),
                "instruction_goal_status": (
                    decision.instruction_goal_certificate.status
                ),
                "perception_agreement_status": (
                    decision.perception_agreement.status
                ),
                "released_problem_sha256": sha256_file(problem_path),
                "released_plan_sha256": sha256_file(plan_path),
            }
        )

    route_counts = Counter(str(row["route"]) for row in rows)
    graph_counts = Counter(str(row["graph_status"]) for row in rows)
    return {
        "schema_version": "unidomain-selective-gate-audit-v1",
        "method": (
            "task-id-free directed graph, ordered-goal, and evidence gate"
        ),
        "task_count": len(rows),
        "summary": {
            "route_counts": dict(sorted(route_counts.items())),
            "graph_status_counts": dict(sorted(graph_counts.items())),
            "tasks_with_extra_vlm": sum(
                bool(row["extra_vlm_stages"]) for row in rows
            ),
            "nominal_extra_vlm_calls": sum(
                int(row["extra_vlm_call_count"]) for row in rows
            ),
            "maximum_extra_vlm_calls_per_task": max(
                (
                    int(row["extra_vlm_call_count"])
                    for row in rows
                ),
                default=0,
            ),
            "zero_call_passthrough_count": route_counts.get(
                "passthrough",
                0,
            ),
        },
        "tasks": rows,
    }


__all__ = ["audit_released_gate"]
