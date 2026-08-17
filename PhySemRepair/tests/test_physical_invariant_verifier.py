"""Tests for PhySemRepair physical plan invariants."""

from pathlib import Path

from physemrepair.pddl_parsing import parse_plan_text, parse_problem_text
from physemrepair.physical_contract import load_physical_contract
from physemrepair.physical_invariant_verifier import (
    validate_plan_physical_invariants,
)

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")


def _stack_problem():
    return parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 drawer1 top bottom)
          (:init
            (table table1)
            (drawer drawer1)
            (hand_free robot)
            (on top bottom)
            (on_floor bottom)
            (clear top))
          (:goal
            (and
              (in_drawer top drawer1)
              (in_drawer bottom drawer1)))
        )
        """
    )


def test_plan_cannot_pick_up_support_while_child_remains_on_it():
    validation = validate_plan_physical_invariants(
        problem=_stack_problem(),
        plan=parse_plan_text(
            """
            (pick_from_floor robot bottom)
            (place_in_drawer robot bottom drawer1)
            (unstack robot top bottom)
            """
        ),
        contract=CONTRACT,
    )

    assert not validation.valid
    assert validation.issues[0].code == "move_support_with_direct_child"
    assert validation.issues[0].step_index == 0


def test_unstack_before_moving_support_passes_invariant_check():
    validation = validate_plan_physical_invariants(
        problem=_stack_problem(),
        plan=parse_plan_text(
            """
            (unstack robot top bottom)
            (place_in_drawer robot top drawer1)
            (pick_from_floor robot bottom)
            (place_in_drawer robot bottom drawer1)
            """
        ),
        contract=CONTRACT,
    )

    assert validation.valid
    assert validation.checked_step_count == 4
    assert validation.issues == []
