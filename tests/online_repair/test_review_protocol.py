from pathlib import Path

import pytest

from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.review_protocol import (
    build_goal_review_input,
    build_physical_review_input,
    render_goal_review_prompt,
    render_physical_review_prompt,
)
from unidomain.online_repair.sexpr import parse_problem_text
from unidomain.pddl.io import load_domain

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)
DOMAIN_PREDICATES, _ = load_domain(
    ROOT / "data/meta_domain/meta_domain.json"
)


def test_goal_prompt_never_contains_previous_goal_or_initial_locations():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 book_white book_pink)
          (:init
            (table table1)
            (rack rack1)
            (hand_free robot)
            (on_rack book_white rack1)
            (on_rack book_pink rack1))
          (:goal (and (on book_pink book_white)))
        )
        """
    )

    review_input = build_goal_review_input(
        problem=problem,
        instruction="Put the white book on the pink book.",
        contract=CONTRACT,
        domain_predicates=DOMAIN_PREDICATES,
    )
    prompt = render_goal_review_prompt(review_input)

    assert "(on book_pink book_white)" not in prompt
    assert "(on_rack book_white rack1)" not in prompt
    assert "Put the white book on the pink book." in prompt


def test_physical_prompt_contains_no_instruction_goal_or_old_location_edges():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 plate1 food1)
          (:init
            (table table1)
            (rack rack1)
            (plate plate1)
            (hand_free robot)
            (on_table plate1 table1)
            (in_bowl food1 plate1))
          (:goal (and (on_plate food1 plate1)))
        )
        """
    )

    review_input = build_physical_review_input(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        domain_predicates=DOMAIN_PREDICATES,
    )
    prompt = render_physical_review_prompt(review_input)

    assert "(on_table plate1 table1)" not in prompt
    assert "(on_plate food1 plate1)" not in prompt
    assert "instruction" not in review_input.model_dump_json()
    assert "plate1" in review_input.subjects_to_review


def test_physical_input_only_allows_fixture_types_missing_from_roster():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 book1)
          (:init
            (table table1)
            (rack rack1)
            (hand_free robot)
            (on_rack book1 rack1))
          (:goal (and (on_table book1 table1)))
        )
        """
    )

    review_input = build_physical_review_input(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        domain_predicates=DOMAIN_PREDICATES,
    )

    assert review_input.allowed_new_fixture_types == ["drawer"]


def test_physical_input_can_be_limited_to_a_gate_selected_slice():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 plate1 food1)
          (:init
            (table table1)
            (rack rack1)
            (plate plate1)
            (hand_free robot)
            (on_table plate1 table1)
            (on_plate food1 plate1))
          (:goal (and (on_rack plate1 rack1)))
        )
        """
    )

    review_input = build_physical_review_input(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        domain_predicates=DOMAIN_PREDICATES,
        subjects_to_review=["plate1", "plate1"],
    )

    assert review_input.subjects_to_review == ["plate1"]
    assert {entry.object_id for entry in review_input.entity_roster} == {
        "robot",
        "table1",
        "rack1",
        "plate1",
        "food1",
    }


@pytest.mark.parametrize("subject", ["missing", "robot", "table1", "rack1"])
def test_physical_input_rejects_invalid_gate_selected_subject(subject):
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 plate1)
          (:init
            (table table1)
            (rack rack1)
            (plate plate1)
            (hand_free robot)
            (on_table plate1 table1))
          (:goal (and (on_rack plate1 rack1)))
        )
        """
    )

    with pytest.raises(ValueError):
        build_physical_review_input(
            problem=problem,
            plan=[],
            contract=CONTRACT,
            domain_predicates=DOMAIN_PREDICATES,
            subjects_to_review=[subject],
        )
