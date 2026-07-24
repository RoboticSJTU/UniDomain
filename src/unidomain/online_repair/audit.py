"""Create a hash-bound diagnosis audit for the released 15 failures."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Dict, Union

from unidomain.online_repair.cohort import (
    load_and_verify_cohort,
    sha256_file,
)
from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.diagnosis import diagnose_problem
from unidomain.online_repair.schemas import (
    ArtifactReceipt,
    CohortAuditSummary,
    ReleasedCohortAudit,
    TaskArtifactAudit,
)
from unidomain.online_repair.sexpr import parse_plan_text, parse_problem_text


def _receipt(root: Path, path: Path) -> ArtifactReceipt:
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(resolved)
    return ArtifactReceipt(
        path=resolved.relative_to(root).as_posix(),
        sha256=sha256_file(resolved),
    )


def _read_artifact(root: Path, path: Path):
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(resolved)
    content = resolved.read_bytes()
    return content, ArtifactReceipt(
        path=resolved.relative_to(root).as_posix(),
        sha256=hashlib.sha256(content).hexdigest(),
    )


def audit_released_failure_cohort(
    *,
    repository_root: Union[str, Path],
    cohort_manifest_path: Union[str, Path],
    physical_contract_path: Union[str, Path],
) -> ReleasedCohortAudit:
    root = Path(repository_root).expanduser().resolve()
    cohort_path = Path(cohort_manifest_path).expanduser().resolve()
    contract_path = Path(physical_contract_path).expanduser().resolve()
    cohort, tasks, regression = load_and_verify_cohort(cohort_path, root)
    contract_bytes, contract_receipt = _read_artifact(root, contract_path)
    contract = PhysicalSemanticContract.model_validate_json(contract_bytes)

    rows = []
    issue_counts: Counter[str] = Counter()
    tasks_with_issues = 0
    tasks_with_blockers = 0
    nonempty_plans = 0
    goal_reviews = 0
    result_root = (root / cohort.released_result_root).resolve()
    if not result_root.is_relative_to(root) or not result_root.is_dir():
        raise FileNotFoundError(result_root)

    for task_id in cohort.task_ids:
        task = tasks[task_id]
        if not isinstance(task, dict):
            raise ValueError(f"Malformed task record: {task_id}")
        image = (root / cohort.tasks_manifest.path).parent / str(task["path"])
        task_result = result_root / task_id
        image_bytes, image_receipt = _read_artifact(root, image)
        del image_bytes
        problem_bytes, problem_receipt = _read_artifact(
            root,
            task_result / "problem.pddl",
        )
        plan_bytes, plan_receipt = _read_artifact(
            root,
            task_result / "results.txt",
        )
        domain_bytes, domain_receipt = _read_artifact(
            root,
            task_result / "domain.pddl",
        )
        metrics_bytes, metrics_receipt = _read_artifact(
            root,
            task_result / "metrics.json",
        )
        del domain_bytes, metrics_bytes
        artifacts: Dict[str, ArtifactReceipt] = {
            "image": image_receipt,
            "released_problem": problem_receipt,
            "released_plan": plan_receipt,
            "released_domain": domain_receipt,
            "released_metrics": metrics_receipt,
        }
        problem = parse_problem_text(problem_bytes.decode("utf-8"))
        plan = parse_plan_text(plan_bytes.decode("utf-8"))
        diagnosis = diagnose_problem(
            problem=problem,
            plan=plan,
            contract=contract,
            include_goal_review=True,
        )
        nonempty_plans += bool(plan)
        tasks_with_issues += bool(diagnosis.issues)
        tasks_with_blockers += bool(diagnosis.blocking_issue_count)
        goal_reviews += sum(
            query.kind == "goal_instruction_review"
            for query in diagnosis.queries
        )
        issue_counts.update(issue.code for issue in diagnosis.issues)
        rows.append(
            TaskArtifactAudit(
                task_id=task_id,
                instruction=str(task["instruction"]),
                artifacts=artifacts,
                released_plan_steps=len(plan),
                diagnosis=diagnosis,
            )
        )

    return ReleasedCohortAudit(
        schema_version="unidomain-released-failure-audit-v1",
        cohort_id=cohort.cohort_id,
        cohort_manifest=_receipt(root, cohort_path),
        physical_contract=contract_receipt,
        code_receipts=[
            _receipt(root, root / f"src/unidomain/online_repair/{name}.py")
            for name in (
                "audit",
                "cohort",
                "contract",
                "diagnosis",
                "schemas",
                "sexpr",
            )
        ],
        summary=CohortAuditSummary(
            task_count=len(rows),
            regression_task_count=len(regression),
            released_nonempty_plan_count=nonempty_plans,
            tasks_with_symbolic_issues=tasks_with_issues,
            tasks_with_blocking_issues=tasks_with_blockers,
            goal_review_query_count=goal_reviews,
            issue_counts=dict(sorted(issue_counts.items())),
        ),
        tasks=rows,
    )


__all__ = ["audit_released_failure_cohort"]
