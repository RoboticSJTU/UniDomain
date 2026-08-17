from pathlib import Path

from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.instruction_goal import verify_instruction_goal
from unidomain.online_repair.sexpr import parse_problem_text

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)


def _problem(goal: str):
    return parse_problem_text(
        f"""
        (define (problem p)
          (:domain d)
          (:objects robot table1 bowl1 egg1)
          (:init
            (table table1)
            (bowl bowl1)
            (hand_free robot)
            (in_bowl egg1 bowl1))
          (:goal (and {goal}))
        )
        """
    )


def test_ordinary_instruction_goal_mismatch_cannot_passthrough():
    result = verify_instruction_goal(
        instruction="Put the egg in the bowl.",
        problem=_problem("(on_table egg1 table1)"),
        contract=CONTRACT,
    )

    assert result.status == "FAIL"
    assert [atom.canonical() for atom in result.missing_location_goal] == [
        "(in_bowl egg1 bowl1)"
    ]


def test_ordinary_instruction_goal_match_is_certified():
    result = verify_instruction_goal(
        instruction="Put the egg in the bowl.",
        problem=_problem("(in_bowl egg1 bowl1)"),
        contract=CONTRACT,
    )

    assert result.status == "PASS"
    assert not result.missing_location_goal


def test_only_last_sequential_location_is_a_final_requirement():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 drawer_green drawer_yellow block1)
          (:init
            (table table1)
            (drawer drawer_green)
            (drawer drawer_yellow)
            (hand_free robot)
            (in_drawer block1 drawer_green))
          (:goal (and (in_drawer block1 drawer_yellow)))
        )
        """
    )

    result = verify_instruction_goal(
        instruction=(
            "There is a block in the green drawer. Put it on the table, "
            "push it and put it in the yellow drawer."
        ),
        problem=problem,
        contract=CONTRACT,
    )

    assert result.status == "PASS"
    assert [atom.canonical() for atom in result.expected_location_goal] == [
        "(in_drawer block1 drawer_yellow)"
    ]


def test_ambiguous_visual_identity_returns_unknown():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 book_a book_b)
          (:init (table table1) (hand_free robot))
          (:goal (and (on_table book_a table1)))
        )
        """
    )

    result = verify_instruction_goal(
        instruction="Put the white book on the table.",
        problem=problem,
        contract=CONTRACT,
    )

    assert result.status == "UNKNOWN"


def test_scrunch_state_can_encode_surface_operation_without_redundant_goal():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 tissue1)
          (:init (table table1) (hand_free robot))
          (:goal (and (scrunched tissue1)))
        )
        """
    )

    result = verify_instruction_goal(
        instruction="Scrunch the tissue on the table.",
        problem=problem,
        contract=CONTRACT,
    )

    assert result.status == "PASS"
    assert result.expected_location_goal == []
