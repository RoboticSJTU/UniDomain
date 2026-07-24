import json
from pathlib import Path

import pytest

from unidomain.online_repair.affordance_guard import (
    compile_stack_affordance_guard,
)
from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.schemas import ProblemView
from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_text,
)
from unidomain.online_repair.symbolic_validation import (
    validate_symbolic_plan,
)

pytestmark = pytest.mark.dataset

ROOT = Path(__file__).resolve().parents[2]
META_DOMAIN = json.loads(
    (ROOT / "data/meta_domain/meta_domain.json").read_text(encoding="utf-8")
)
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)


def _problem(*, init: str, goal: str) -> ProblemView:
    return parse_problem_text(
        f"""
        (define (problem symbolic-validation)
          (:domain domain_name)
          (:objects robot book1 cloth1 table1)
          (:init {init})
          (:goal {goal})
        )
        """
    )


def test_missing_clear_and_hand_free_rejects_pickup():
    problem = _problem(
        init="(table table1) (on_table book1 table1)",
        goal="(holding robot book1)",
    )
    result = validate_symbolic_plan(
        meta_domain=META_DOMAIN,
        problem=problem,
        plan=parse_plan_text(
            "(pick_from_table robot book1 table1)"
        ),
    )

    assert not result.valid
    assert result.executed_step_count == 0
    assert result.issues[0].code == "unsatisfied_positive_precondition"
    assert set(result.issues[0].literals) == {
        "(hand_free robot)",
        "(clear book1)",
    }


def test_extra_action_argument_is_rejected_before_replay():
    problem = _problem(
        init=(
            "(hand_free robot) (table table1) "
            "(on_table book1 table1) (clear book1)"
        ),
        goal="(holding robot book1)",
    )
    result = validate_symbolic_plan(
        meta_domain=META_DOMAIN,
        problem=problem,
        plan=parse_plan_text(
            "(pick_from_table robot book1 table1 cloth1)"
        ),
    )

    assert not result.valid
    assert result.issues[0].code == "action_arity_mismatch"
    assert result.executed_step_count == 0


def test_missing_guarded_stackable_fact_is_rejected():
    base_problem = parse_problem_text(
        """
        (define (problem guarded-stack)
          (:domain domain_name)
          (:objects robot block1 block2 table1)
          (:init
            (table table1)
            (holding robot block1)
            (clear block2)
            (on_table block2 table1)
          )
          (:goal (on block1 block2))
        )
        """
    )
    guarded_domain, guarded_problem, _ = compile_stack_affordance_guard(
        meta_domain=META_DOMAIN,
        problem=base_problem,
        contract=CONTRACT,
    )
    missing_subject_guard = ProblemView(
        objects=list(guarded_problem.objects),
        init=[
            atom
            for atom in guarded_problem.init
            if atom.canonical() != "(stackable block1)"
        ],
        goal=list(guarded_problem.goal),
    )

    result = validate_symbolic_plan(
        meta_domain=guarded_domain,
        problem=missing_subject_guard,
        plan=parse_plan_text("(stack robot block1 block2)"),
    )

    assert not result.valid
    assert result.issues[0].code == "unsatisfied_positive_precondition"
    assert result.issues[0].literals == ["(stackable block1)"]


def test_empty_plan_cannot_claim_unmet_nonphysical_wiped_goal():
    problem = _problem(
        init=(
            "(holding robot cloth1) (can_wipe_table cloth1) "
            "(table table1)"
        ),
        goal="(wiped table1)",
    )
    result = validate_symbolic_plan(
        meta_domain=META_DOMAIN,
        problem=problem,
        plan=[],
    )

    assert not result.valid
    assert result.executed_step_count == 0
    assert result.goal_checked
    assert result.issues[0].code == "unsatisfied_goal"
    assert result.issues[0].literals == ["(wiped table1)"]


def test_effect_replay_satisfies_nonphysical_goal_and_negative_precondition():
    problem = _problem(
        init=(
            "(holding robot cloth1) (can_wipe_table cloth1) "
            "(table table1)"
        ),
        goal="(wiped table1)",
    )
    result = validate_symbolic_plan(
        meta_domain=META_DOMAIN,
        problem=problem,
        plan=parse_plan_text("(wipe_table robot cloth1 table1)"),
    )

    assert result.valid
    assert result.executed_step_count == 1
    assert result.goal_checked


def test_second_wipe_fails_exact_negative_precondition():
    problem = _problem(
        init=(
            "(holding robot cloth1) (can_wipe_table cloth1) "
            "(table table1)"
        ),
        goal="(wiped table1)",
    )
    result = validate_symbolic_plan(
        meta_domain=META_DOMAIN,
        problem=problem,
        plan=parse_plan_text(
            "(wipe_table robot cloth1 table1)\n"
            "(wipe_table robot cloth1 table1)"
        ),
    )

    assert not result.valid
    assert result.executed_step_count == 1
    assert result.issues[0].code == "unsatisfied_negative_precondition"
    assert result.issues[0].literals == ["(not (wiped table1))"]


def test_delete_and_add_effects_satisfy_positive_and_negative_goals():
    problem = _problem(
        init="(holding robot book1) (table table1)",
        goal=(
            "(and (on_table book1 table1) "
            "(hand_free robot) "
            "(not (holding robot book1)))"
        ),
    )
    result = validate_symbolic_plan(
        meta_domain=META_DOMAIN,
        problem=problem,
        plan=parse_plan_text(
            "(place_on_table robot book1 table1)"
        ),
    )

    assert result.valid
    assert result.executed_step_count == 1


def test_released_blockworld_twenty_have_no_exact_validation_regression():
    for task_index in range(1, 21):
        task_dir = (
            ROOT
            / "data/results/Unidomain"
            / f"BlockWorld-{task_index}"
        )
        result = validate_symbolic_plan(
            meta_domain=META_DOMAIN,
            problem=parse_problem_text(
                (task_dir / "problem.pddl").read_text(encoding="utf-8")
            ),
            plan=parse_plan_text(
                (task_dir / "results.txt").read_text(encoding="utf-8")
            ),
        )
        assert result.valid, (
            f"BlockWorld-{task_index}: "
            f"{[issue.model_dump() for issue in result.issues]}"
        )
