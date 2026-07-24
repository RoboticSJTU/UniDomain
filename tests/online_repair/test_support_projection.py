from pathlib import Path

import pytest

from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.graph_certificate import certify_graph_plan
from unidomain.online_repair.sexpr import parse_plan_text, parse_problem_text
from unidomain.online_repair.support_projection import (
    project_immediate_supports,
)

pytestmark = pytest.mark.dataset

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)


@pytest.mark.parametrize("task_id", ["Combination-38", "Combination-39"])
def test_projection_recovers_unique_immediate_block_chains(task_id):
    task_root = ROOT / "data/results/Unidomain" / task_id
    problem = parse_problem_text(
        (task_root / "problem.pddl").read_text(encoding="utf-8")
    )
    plan = parse_plan_text(
        (task_root / "results.txt").read_text(encoding="utf-8")
    )

    assert certify_graph_plan(
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    ).initial.status == "FAIL"

    projected, changes = project_immediate_supports(
        problem=problem,
        contract=CONTRACT,
    )
    init = {atom.canonical() for atom in projected.init}

    assert "(on block_yellow block_purple)" in init
    assert "(on block_purple block_green)" in init
    assert "(on block_red block_orange)" in init
    assert "(on block_orange block_blue)" in init
    assert "(on_table block_yellow table1)" not in init
    assert "(on_table block_red table1)" not in init
    assert "(on_table block_blue table1)" in init
    assert "(on_table block_green table1)" in init
    assert changes
    assert certify_graph_plan(
        problem=projected,
        plan=plan,
        contract=CONTRACT,
    ).initial.status == "PASS"


def test_projection_preserves_incomparable_parent_ambiguity():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 rack2 book1)
          (:init
            (table table1)
            (rack rack1)
            (rack rack2)
            (hand_free robot)
            (on_rack book1 rack1)
            (on_rack book1 rack2)
            (on_table rack1 table1)
            (on_table rack2 table1))
          (:goal (and (on_table book1 table1)))
        )
        """
    )

    projected, changes = project_immediate_supports(
        problem=problem,
        contract=CONTRACT,
    )

    assert projected == problem
    assert changes == []


def test_projection_resolves_rack_and_macro_table_description():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 book1)
          (:init
            (table table1)
            (rack rack1)
            (hand_free robot)
            (on rack1 table1)
            (on book1 rack1)
            (on_table book1 table1))
          (:goal (and (on_table book1 table1)))
        )
        """
    )

    projected, changes = project_immediate_supports(
        problem=problem,
        contract=CONTRACT,
    )
    init = {atom.canonical() for atom in projected.init}

    assert "(on_table rack1 table1)" in init
    assert "(on_rack book1 rack1)" in init
    assert "(on_table book1 table1)" not in init
    assert changes
