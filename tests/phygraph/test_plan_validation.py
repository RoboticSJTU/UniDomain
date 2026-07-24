import json
from copy import deepcopy
from pathlib import Path

import pytest

from unidomain.phygraph.plan_validation import (
    GroundAtom,
    PlanValidationError,
    UnsupportedPDDLConstructError,
    replay_fast_downward_plan,
    validate_fast_downward_plan,
)

ROOT = Path(__file__).resolve().parents[2]
WEEK1_ROOT = ROOT / "outputs" / "phygraph_week1"


@pytest.mark.parametrize(
    ("scene_id", "expected_steps", "expected_goal_atoms"),
    [
        (
            "combination_16",
            6,
            {
                GroundAtom("on_plate", ("egg1", "plate_red")),
                GroundAtom("on_rack", ("book_yellow", "rack_left")),
            },
        ),
        (
            "kitchen_12",
            8,
            {
                GroundAtom("on_plate", ("jujube1", "red_plate")),
                GroundAtom("on_plate", ("walnut1", "orange_plate")),
            },
        ),
        (
            "desktop_16",
            7,
            {
                GroundAtom("on_table", ("tissue1", "table1")),
                GroundAtom("on", ("book_white", "book_pink")),
            },
        ),
    ],
)
def test_existing_week1_plan_replays_to_goal(
    scene_id,
    expected_steps,
    expected_goal_atoms,
):
    run_dir = WEEK1_ROOT / scene_id

    result = validate_fast_downward_plan(
        run_dir / "solution.txt",
        run_dir / "compiled_problem.json",
        run_dir / "observation_domain.json",
    )

    assert result.applicable is True
    assert result.failed_step is None
    assert result.failed_action is None
    assert result.failure_reason is None
    assert result.executed_steps == expected_steps
    assert len(result.steps) == expected_steps
    assert all(step.applicable for step in result.steps)
    assert result.goal_satisfied is True
    assert result.unsatisfied_goal_literals == ()
    assert expected_goal_atoms <= result.final_state


def test_desktop_replay_applies_generated_conditional_stack_certificate():
    run_dir = WEEK1_ROOT / "desktop_16"

    result = validate_fast_downward_plan(
        run_dir / "solution.txt",
        run_dir / "compiled_problem.json",
        run_dir / "observation_domain.json",
    )

    assert GroundAtom("valid_stack_context", ("book_pink",)) in result.final_state
    assert GroundAtom("valid_stack_context", ("book_white",)) in result.final_state
    stack_step = result.steps[-1]
    assert stack_step.action == "(stack robot1 book_white book_pink)"
    assert "(valid_stack_context book_white)" in stack_step.added_atoms


def test_inapplicable_plan_reports_first_failed_step_and_goal_state():
    run_dir = WEEK1_ROOT / "combination_16"
    problem = json.loads(
        (run_dir / "compiled_problem.json").read_text(encoding="utf-8")
    )
    domain = json.loads(
        (run_dir / "observation_domain.json").read_text(encoding="utf-8")
    )
    invalid_plan = "(place_on_table robot1 plate_red table1)\n"

    result = replay_fast_downward_plan(invalid_plan, problem, domain)

    assert result.applicable is False
    assert result.failed_step == 1
    assert result.failed_action == "(place_on_table robot1 plate_red table1)"
    assert result.failure_reason == "precondition not satisfied"
    assert result.executed_steps == 0
    assert result.steps[0].failed_preconditions == ("(holding robot1 plate_red)",)
    assert result.goal_satisfied is False
    assert set(result.unsatisfied_goal_literals) == {
        "(on_plate egg1 plate_red)",
        "(on_rack book_yellow rack_left)",
    }


def test_applicable_prefix_is_distinct_from_goal_satisfaction():
    run_dir = WEEK1_ROOT / "combination_16"
    problem = json.loads(
        (run_dir / "compiled_problem.json").read_text(encoding="utf-8")
    )
    domain = json.loads(
        (run_dir / "observation_domain.json").read_text(encoding="utf-8")
    )

    result = replay_fast_downward_plan(
        "(pick_from_rack robot1 plate_red rack_right)\n",
        problem,
        domain,
    )

    assert result.applicable is True
    assert result.executed_steps == 1
    assert result.failed_step is None
    assert result.goal_satisfied is False


def test_quantified_effect_is_rejected_instead_of_ignored():
    run_dir = WEEK1_ROOT / "desktop_16"
    problem = json.loads(
        (run_dir / "compiled_problem.json").read_text(encoding="utf-8")
    )
    domain = json.loads(
        (run_dir / "observation_domain.json").read_text(encoding="utf-8")
    )
    unsupported = deepcopy(domain)
    unsupported["operators"]["open_drawer"] = (
        "(:action open_drawer :parameters (?r ?x) "
        ":precondition (and (hand_free ?r) (drawer ?x)) "
        ":effect (forall (?item) (clear ?item)))"
    )

    with pytest.raises(UnsupportedPDDLConstructError, match="forall"):
        replay_fast_downward_plan(
            "(open_drawer robot1 drawer_yellow)\n",
            problem,
            unsupported,
        )


def test_conditional_precondition_is_rejected_instead_of_treated_as_atom():
    run_dir = WEEK1_ROOT / "desktop_16"
    problem = json.loads(
        (run_dir / "compiled_problem.json").read_text(encoding="utf-8")
    )
    domain = json.loads(
        (run_dir / "observation_domain.json").read_text(encoding="utf-8")
    )
    unsupported = deepcopy(domain)
    unsupported["operators"]["open_drawer"] = (
        "(:action open_drawer :parameters (?r ?x) "
        ":precondition (when (hand_free ?r) (drawer ?x)) "
        ":effect (is_open ?x))"
    )

    with pytest.raises(UnsupportedPDDLConstructError, match="when"):
        replay_fast_downward_plan(
            "(open_drawer robot1 drawer_yellow)\n",
            problem,
            unsupported,
        )


def test_incomplete_observation_sidecar_cannot_be_collapsed_to_false():
    run_dir = WEEK1_ROOT / "combination_16"
    problem = json.loads(
        (run_dir / "compiled_problem.json").read_text(encoding="utf-8")
    )
    domain = json.loads(
        (run_dir / "observation_domain.json").read_text(encoding="utf-8")
    )
    problem["unknown"] = ["direct_support(egg1, plate_red)"]

    with pytest.raises(PlanValidationError, match="complete true state"):
        replay_fast_downward_plan("", problem, domain)
