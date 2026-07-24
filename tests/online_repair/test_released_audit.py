from pathlib import Path

import pytest

from unidomain.online_repair.affordance_guard import infer_stackable_objects
from unidomain.online_repair.audit import audit_released_failure_cohort
from unidomain.online_repair.cohort import load_and_verify_cohort
from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.diagnosis import diagnose_problem
from unidomain.online_repair.sexpr import parse_plan_text, parse_problem_text

pytestmark = pytest.mark.dataset

ROOT = Path(__file__).resolve().parents[2]


def test_released_failure_audit_has_15_nonempty_plans_and_no_oracle_input():
    report = audit_released_failure_cohort(
        repository_root=ROOT,
        cohort_manifest_path=(
            ROOT / "data/online_repair/week4_failure15_v1.json"
        ),
        physical_contract_path=(
            ROOT / "data/online_repair/physical_semantic_contract_v1.json"
        ),
    )

    assert report.summary.task_count == 15
    assert report.summary.regression_task_count == 85
    assert report.summary.released_nonempty_plan_count == 15
    assert report.summary.goal_review_query_count == 15
    assert all("oracle" not in receipt.path.lower() for task in report.tasks for receipt in task.artifacts.values())


def test_released_regression85_has_zero_symbolic_blockers():
    cohort_path = ROOT / "data/online_repair/week4_failure15_v1.json"
    _, _, regression = load_and_verify_cohort(cohort_path, ROOT)
    contract = load_physical_contract(
        ROOT / "data/online_repair/physical_semantic_contract_v1.json"
    )

    blocked = {}
    for task_id in sorted(regression):
        result_dir = ROOT / "data/results/Unidomain" / task_id
        diagnosis = diagnose_problem(
            problem=parse_problem_text(
                (result_dir / "problem.pddl").read_text(encoding="utf-8")
            ),
            plan=parse_plan_text(
                (result_dir / "results.txt").read_text(encoding="utf-8")
            ),
            contract=contract,
        )
        if diagnosis.blocking_issue_count:
            blocked[task_id] = [
                issue.code
                for issue in diagnosis.issues
                if issue.severity == "blocking"
            ]

    assert blocked == {}


def test_regression85_released_stack_steps_pass_affordance_guard():
    cohort_path = ROOT / "data/online_repair/week4_failure15_v1.json"
    _, _, regression = load_and_verify_cohort(cohort_path, ROOT)
    contract = load_physical_contract(
        ROOT / "data/online_repair/physical_semantic_contract_v1.json"
    )

    violations = []
    guarded_step_count = 0
    guarded_actions = set(
        contract.stack_action_names + contract.unstack_action_names
    )
    for task_id in sorted(regression):
        result_dir = ROOT / "data/results/Unidomain" / task_id
        problem = parse_problem_text(
            (result_dir / "problem.pddl").read_text(encoding="utf-8")
        )
        stackable = infer_stackable_objects(
            problem=problem,
            contract=contract,
        )
        plan = parse_plan_text(
            (result_dir / "results.txt").read_text(encoding="utf-8")
        )
        for step in plan:
            if step.action not in guarded_actions:
                continue
            guarded_step_count += 1
            if (
                len(step.arguments) < 3
                or step.arguments[1] not in stackable
                or step.arguments[2] not in stackable
            ):
                violations.append((task_id, step.canonical()))

    assert guarded_step_count == 414
    assert violations == []
