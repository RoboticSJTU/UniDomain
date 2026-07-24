import json
from pathlib import Path

import pytest

from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.ordered_goal import (
    compile_ordered_goal,
    verify_ordered_goal,
)
from unidomain.online_repair.schemas import Atom, ProblemView
from unidomain.online_repair.sexpr import parse_problem_text

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.dataset
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)
if not (ROOT / "data/tasks/tasks.json").is_file():
    pytest.skip("requires `unidomain download tasks`", allow_module_level=True)
TASKS = json.loads(
    (ROOT / "data/tasks/tasks.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("task_number", range(1, 21))
def test_released_blockworld_goals_pass_order_certificate(task_number):
    task_id = f"BlockWorld-{task_number}"
    problem = parse_problem_text(
        (
            ROOT
            / "data/results/Unidomain"
            / task_id
            / "problem.pddl"
        ).read_text(encoding="utf-8")
    )

    result = verify_ordered_goal(
        TASKS[task_id]["instruction"],
        problem,
        CONTRACT,
    )

    assert result.parse_status == "parsed"
    assert result.verdict == "PASS"
    assert result.failure_kind is None
    assert not result.missing_goal_edges
    assert not result.conflicting_goal_edges


def test_combination_8_reversed_goal_is_a_deterministic_failure():
    task_id = "Combination-8"
    problem = parse_problem_text(
        (
            ROOT
            / "data/results/Unidomain"
            / task_id
            / "problem.pddl"
        ).read_text(encoding="utf-8")
    )

    result = verify_ordered_goal(
        TASKS[task_id]["instruction"],
        problem,
        CONTRACT,
    )

    assert result.parse_status == "parsed"
    assert result.verdict == "FAIL"
    assert result.failure_kind == "reversed"
    assert result.reversed_stack_labels == ["stack_1"]
    assert [atom.canonical() for atom in result.expected_goal_edges] == [
        "(on block1 block2)",
        "(on block2 block3)",
        "(on block3 block4)",
        "(on block4 block5)",
        "(on block5 block6)",
        "(on block6 block7)",
        "(on block7 block8)",
        "(on_table block8 table)",
    ]


def test_top_to_bottom_without_from_is_compiled_child_to_parent():
    problem = ProblemView(
        objects=["robot", "table1", "purple", "orange", "blue"],
        init=[
            Atom(predicate="table", arguments=["table1"]),
            Atom(predicate="hand_free", arguments=["robot"]),
        ],
        goal=[],
    )

    result = compile_ordered_goal(
        "Arrange all blocks in a single stack (top to bottom): "
        "purple, orange, blue.",
        problem,
        CONTRACT,
    )

    assert result.parse_status == "parsed"
    assert [atom.canonical() for atom in result.expected_goal_edges] == [
        "(on purple orange)",
        "(on orange blue)",
        "(on_table blue table1)",
    ]


def test_first_and_second_inline_stacks_are_kept_separate():
    problem = ProblemView(
        objects=[
            "robot",
            "table1",
            "block1",
            "block2",
            "block3",
            "block4",
        ],
        init=[
            Atom(predicate="table", arguments=["table1"]),
            Atom(predicate="hand_free", arguments=["robot"]),
        ],
        goal=[
            Atom(predicate="on", arguments=["block1", "block3"]),
            Atom(predicate="on_table", arguments=["block3", "table1"]),
            Atom(predicate="on", arguments=["block2", "block4"]),
            Atom(predicate="on_table", arguments=["block4", "table1"]),
        ],
    )
    instruction = (
        "Arrange all blocks into two separate stacks on the table. "
        "The first stack should have blocks 1 and 3 in order from "
        "top to bottom. The second stack should have blocks 2 and 4 "
        "in order from top to bottom."
    )

    result = verify_ordered_goal(instruction, problem, CONTRACT)

    assert result.verdict == "PASS"
    assert [stack.label for stack in result.stacks] == ["first", "second"]
    assert [stack.object_ids for stack in result.stacks] == [
        ["block1", "block3"],
        ["block2", "block4"],
    ]


def test_ambiguous_color_grounding_returns_unknown_not_pass():
    problem = ProblemView(
        objects=["robot", "table1", "block_red", "bowl_red", "bowl_blue"],
        init=[
            Atom(predicate="table", arguments=["table1"]),
            Atom(predicate="bowl", arguments=["bowl_red"]),
            Atom(predicate="bowl", arguments=["bowl_blue"]),
            Atom(predicate="hand_free", arguments=["robot"]),
        ],
        goal=[],
    )

    result = verify_ordered_goal(
        "Stack all objects (from top to bottom): red, blue.",
        problem,
        CONTRACT,
    )

    assert result.parse_status == "ambiguous"
    assert result.verdict == "UNKNOWN"


def test_category_disambiguates_same_colored_blocks_and_bowls():
    problem = ProblemView(
        objects=[
            "robot",
            "table1",
            "block_red",
            "block_blue",
            "bowl_red",
            "bowl_blue",
        ],
        init=[
            Atom(predicate="table", arguments=["table1"]),
            Atom(predicate="bowl", arguments=["bowl_red"]),
            Atom(predicate="bowl", arguments=["bowl_blue"]),
            Atom(predicate="hand_free", arguments=["robot"]),
        ],
        goal=[
            Atom(predicate="on", arguments=["bowl_red", "bowl_blue"]),
            Atom(predicate="on_table", arguments=["bowl_blue", "table1"]),
        ],
    )

    result = verify_ordered_goal(
        "Stack all bowls on the table (from top to bottom): red, blue.",
        problem,
        CONTRACT,
    )

    assert result.verdict == "PASS"
    assert result.stacks[0].object_ids == ["bowl_red", "bowl_blue"]


def test_explicit_category_never_falls_back_to_different_object_type():
    problem = ProblemView(
        objects=["robot", "table1", "book_red", "block_blue"],
        init=[
            Atom(predicate="table", arguments=["table1"]),
            Atom(predicate="book", arguments=["book_red"]),
            Atom(predicate="block", arguments=["block_blue"]),
            Atom(predicate="hand_free", arguments=["robot"]),
        ],
        goal=[],
    )

    result = compile_ordered_goal(
        "Stack all blocks on the table (from top to bottom): red, blue.",
        problem,
        CONTRACT,
    )

    assert result.parse_status == "ambiguous"
    assert not result.expected_goal_edges
    assert any("red" in reason for reason in result.reasons)
