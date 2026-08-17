"""Tests for the PhySemRepair directed physical-graph verifier."""

import json
from pathlib import Path

import pytest
from physemrepair.graph_verifier import (
    FLOOR_ROOT,
    build_typed_physical_graph,
    certify_graph_plan,
)
from physemrepair.pddl_parsing import parse_plan_text, parse_problem_text
from physemrepair.physical_contract import load_physical_contract

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")


def _problem(init: str, goal: str, objects: str = "robot table a b c rack"):
    return parse_problem_text(
        f"""
        (define (problem graph-certificate)
          (:domain d)
          (:objects {objects})
          (:init
            (table table)
            (rack rack)
            (hand_free robot)
            {init})
          (:goal (and {goal}))
        )
        """
    )


def _codes(certificate, phase: str):
    return {issue.code for issue in getattr(certificate, phase).issues}


def test_builds_child_to_parent_typed_edges_including_floor_root():
    problem = _problem(
        "(on_floor a) (on_rack b rack)",
        "(on_rack b rack)",
    )

    graph = build_typed_physical_graph(problem, CONTRACT)

    edges = {(edge.child, edge.parent, edge.predicate, edge.mode) for edge in graph.edges}
    assert ("a", FLOOR_ROOT, "on_floor", "direct_support") in edges
    assert ("b", "rack", "on_rack", "direct_support") in edges


def test_complete_replay_and_goal_subgraph_produce_pass_certificate():
    problem = _problem(
        "(on a b) (on_table b table)",
        "(on b a) (on_table a table)",
    )
    plan = parse_plan_text(
        """
        (unstack robot a b)
        (place_on_table robot a table)
        (pick_from_table robot b table)
        (stack robot b a)
        """
    )

    certificate = certify_graph_plan(
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert certificate.status == "PASS"
    assert certificate.initial.status == "PASS"
    assert certificate.replay.status == "PASS"
    assert certificate.goal.status == "PASS"
    assert certificate.checked_step_count == 4
    final_edges = {(edge.child, edge.parent, edge.predicate) for edge in certificate.final_graph.edges}
    assert ("b", "a", "on") in final_edges
    assert ("a", "table", "on_table") in final_edges
    json.loads(certificate.model_dump_json())
    json.dumps(certificate.model_dump(mode="json"))


def test_multiple_initial_parents_are_a_structural_failure():
    certificate = certify_graph_plan(
        problem=_problem(
            "(on a b) (on_table a table) (on_table b table)",
            "(on a b)",
        ),
        plan=[],
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert "multiple_physical_parents" in _codes(certificate, "initial")


def test_target_type_mismatch_is_failure_but_missing_type_is_unknown():
    mismatch = certify_graph_plan(
        problem=_problem("(on_rack a table)", "(on_rack a table)"),
        plan=[],
        contract=CONTRACT,
    )
    no_type = certify_graph_plan(
        problem=_problem(
            "(on_rack a c)",
            "(on_rack a c)",
            objects="robot table a c",
        ),
        plan=[],
        contract=CONTRACT,
    )

    assert mismatch.status == "FAIL"
    assert "physical_parent_type_mismatch" in _codes(mismatch, "initial")
    assert no_type.status == "UNKNOWN"
    assert "physical_parent_type_unknown" in _codes(no_type, "initial")


def test_cycle_and_stack_capacity_are_initial_graph_failures():
    cycle = certify_graph_plan(
        problem=_problem("(on a b) (on b a)", "(on a b)"),
        plan=[],
        contract=CONTRACT,
    )
    capacity = certify_graph_plan(
        problem=_problem(
            "(on a b) (on c b) (on_table b table)",
            "(on a b)",
        ),
        plan=[],
        contract=CONTRACT,
    )

    assert cycle.status == "FAIL"
    assert "physical_parent_cycle" in _codes(cycle, "initial")
    assert capacity.status == "FAIL"
    assert "stack_support_capacity_exceeded" in _codes(capacity, "initial")


def test_support_chain_without_legal_root_is_unknown():
    certificate = certify_graph_plan(
        problem=_problem("(on a b)", "(on a b)"),
        plan=[],
        contract=CONTRACT,
    )

    assert certificate.status == "UNKNOWN"
    assert "unverified_physical_root" in _codes(certificate, "initial")


def test_pickup_source_mismatch_is_replay_failure():
    certificate = certify_graph_plan(
        problem=_problem("(on_table a table)", "(on_table a table)"),
        plan=parse_plan_text("(pick_from_rack robot a rack)"),
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert "pickup_source_mismatch" in _codes(certificate, "replay")


def test_generic_unstack_cannot_treat_a_typed_fixture_as_stack_parent():
    certificate = certify_graph_plan(
        problem=_problem(
            "(on a rack)",
            "(on_table a table)",
        ),
        plan=parse_plan_text("(unstack robot a rack)\n(place_on_table robot a table)"),
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert "forbidden_unstack_parent_type" in _codes(
        certificate,
        "replay",
    )


def test_generic_unstack_allows_observed_root_without_typed_support_action():
    certificate = certify_graph_plan(
        problem=_problem(
            "(drawer drawer) (on a drawer)",
            "(on_table a table)",
            objects="robot table a b c rack drawer",
        ),
        plan=parse_plan_text("(unstack robot a drawer)\n(place_on_table robot a table)"),
        contract=CONTRACT,
    )

    assert certificate.status == "PASS"
    assert "forbidden_unstack_parent_type" not in _codes(
        certificate,
        "replay",
    )


def test_stable_root_cannot_be_picked_up_as_a_stack_subject():
    pickup = certify_graph_plan(
        problem=_problem(
            "(on_table rack table)",
            "(on_table rack table)",
        ),
        plan=parse_plan_text("(pick_from_table robot rack table)"),
        contract=CONTRACT,
    )
    stack = certify_graph_plan(
        problem=_problem(
            "(holding robot rack) (on_table a table)",
            "(on rack a)",
        ),
        plan=parse_plan_text("(stack robot rack a)"),
        contract=CONTRACT,
    )

    assert pickup.status == "FAIL"
    assert "move_stable_root" in _codes(pickup, "replay")
    assert stack.status == "FAIL"
    assert "forbidden_stack_subject_type" in _codes(stack, "replay")


def test_placement_target_type_is_checked_during_replay():
    certificate = certify_graph_plan(
        problem=_problem("(holding robot a)", "(on_rack a table)"),
        plan=parse_plan_text("(place_on_rack robot a table)"),
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert "placement_target_type_mismatch" in _codes(
        certificate,
        "replay",
    )


def test_plan_cannot_move_an_object_that_still_carries_a_child():
    certificate = certify_graph_plan(
        problem=_problem(
            "(on a b) (on_table b table)",
            "(on_table b table)",
        ),
        plan=parse_plan_text("(pick_from_table robot b table)"),
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert "move_parent_with_physical_children" in _codes(
        certificate,
        "replay",
    )


def test_plan_cannot_stack_onto_an_occupied_support():
    certificate = certify_graph_plan(
        problem=_problem(
            "(holding robot a) (on c b) (on_table b table)",
            "(on a b)",
        ),
        plan=parse_plan_text("(stack robot a b)"),
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert "stack_onto_occupied_support" in _codes(
        certificate,
        "replay",
    )


def test_stack_target_support_chain_must_reach_on_table_root():
    outside = certify_graph_plan(
        problem=_problem(
            "(holding robot a) (on_rack b rack)",
            "(on a b)",
        ),
        plan=parse_plan_text("(stack robot a b)"),
        contract=CONTRACT,
    )
    unknown = certify_graph_plan(
        problem=_problem(
            "(holding robot a) (on b c)",
            "(on a b)",
        ),
        plan=parse_plan_text("(stack robot a b)"),
        contract=CONTRACT,
    )

    assert outside.status == "FAIL"
    assert "stack_target_outside_stack_context" in _codes(
        outside,
        "replay",
    )
    assert unknown.status == "UNKNOWN"
    assert "stack_target_context_unknown" in _codes(unknown, "replay")


@pytest.mark.parametrize("task_number", range(16, 20))
def test_released_desktop_stack_on_rack_fails_replay(task_number):
    task = ROOT / f"data/results/Unidomain/Desktop-{task_number}"
    certificate = certify_graph_plan(
        problem=parse_problem_text((task / "problem.pddl").read_text(encoding="utf-8")),
        plan=parse_plan_text((task / "results.txt").read_text(encoding="utf-8")),
        contract=CONTRACT,
    )

    assert certificate.replay.status == "FAIL"
    assert "stack_target_outside_stack_context" in _codes(
        certificate,
        "replay",
    )


def test_released_blockworld_plans_preserve_twenty_passes():
    statuses = []
    for task_number in range(1, 21):
        task = ROOT / f"data/results/Unidomain/BlockWorld-{task_number}"
        certificate = certify_graph_plan(
            problem=parse_problem_text((task / "problem.pddl").read_text(encoding="utf-8")),
            plan=parse_plan_text((task / "results.txt").read_text(encoding="utf-8")),
            contract=CONTRACT,
        )
        statuses.append(certificate.status)

    assert statuses == ["PASS"] * 20


def test_replayed_final_graph_must_contain_goal_subgraph():
    certificate = certify_graph_plan(
        problem=_problem(
            "(on_table a table) (on_table b table)",
            "(on a b)",
        ),
        plan=[],
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert certificate.goal.status == "FAIL"
    assert "final_goal_edge_mismatch" in _codes(certificate, "goal")


def test_unprojectable_physical_action_returns_unknown_not_pass():
    certificate = certify_graph_plan(
        problem=_problem("(on_bed a b)", "(on_bed a b)"),
        plan=parse_plan_text("(pull_from_bed robot a b)"),
        contract=CONTRACT,
    )

    assert certificate.status == "UNKNOWN"
    assert "unsupported_physical_action" in _codes(
        certificate,
        "replay",
    )
    assert certificate.goal.status == "UNKNOWN"


def test_remove_lid_deletes_only_the_verified_on_edge_without_holding():
    certificate = certify_graph_plan(
        problem=_problem(
            "(pot pot) (on_table pot table) (on lid pot)",
            "(is_open pot)",
            objects="robot table lid pot",
        ),
        plan=parse_plan_text("(remove_lid robot lid pot)"),
        contract=CONTRACT,
    )

    assert certificate.status == "PASS"
    assert certificate.replay.status == "PASS"
    final_edges = {(edge.child, edge.parent, edge.predicate, edge.mode) for edge in certificate.final_graph.edges}
    assert not any(edge[0] == "lid" for edge in final_edges)
    assert ("lid", "robot", "holding", "held") not in final_edges
    assert ("pot", "table", "on_table", "direct_support") in final_edges


def test_remove_lid_rejects_a_different_pot_and_preserves_the_edge():
    certificate = certify_graph_plan(
        problem=_problem(
            ("(pot pot_a) (pot pot_b) (on_table pot_a table) (on_table pot_b table) (on lid pot_a)"),
            "(is_open pot_b)",
            objects="robot table lid pot_a pot_b",
        ),
        plan=parse_plan_text("(remove_lid robot lid pot_b)"),
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    assert "remove_lid_source_mismatch" in _codes(
        certificate,
        "replay",
    )
    assert any(
        edge.child == "lid" and edge.parent == "pot_a" and edge.predicate == "on" for edge in certificate.final_graph.edges
    )


@pytest.mark.parametrize(
    "action",
    [
        "(remove_lid robot lid)",
        "(remove_lid robot lid pot extra)",
    ],
)
def test_remove_lid_malformed_arguments_are_auditable(action):
    certificate = certify_graph_plan(
        problem=_problem(
            "(pot pot) (on_table pot table) (on lid pot)",
            "(is_open pot)",
            objects="robot table lid pot extra",
        ),
        plan=parse_plan_text(action),
        contract=CONTRACT,
    )

    assert certificate.status == "FAIL"
    issues = [issue for issue in certificate.replay.issues if issue.code == "malformed_remove_lid_action"]
    assert len(issues) == 1
    assert "expected_arity=3" in issues[0].evidence


def test_remove_lid_missing_location_is_reported_as_unknown():
    certificate = certify_graph_plan(
        problem=_problem(
            "(pot pot) (on_table pot table)",
            "(is_open pot)",
            objects="robot table lid pot",
        ),
        plan=parse_plan_text("(remove_lid robot lid pot)"),
        contract=CONTRACT,
    )

    assert certificate.status == "UNKNOWN"
    assert "missing_relevant_location" in _codes(
        certificate,
        "initial",
    )
    assert "remove_lid_source_unknown" in _codes(
        certificate,
        "replay",
    )


@pytest.mark.parametrize("task_number", range(1, 6))
def test_released_kitchen_remove_lid_plans_now_pass(task_number):
    task = ROOT / f"data/results/Unidomain/Kitchen-{task_number}"
    certificate = certify_graph_plan(
        problem=parse_problem_text((task / "problem.pddl").read_text(encoding="utf-8")),
        plan=parse_plan_text((task / "results.txt").read_text(encoding="utf-8")),
        contract=CONTRACT,
    )

    assert certificate.status == "PASS"
