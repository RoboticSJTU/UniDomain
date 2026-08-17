import inspect
import json
from pathlib import Path

import pytest

from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.graph_certificate import certify_graph_plan
from unidomain.online_repair.plan_validation import (
    validate_plan_physical_invariants,
)
from unidomain.online_repair.runner import (
    _all_plan_certificates_pass,
    run_prepared_failure_task,
)
from unidomain.online_repair.sexpr import parse_problem_text
from unidomain.online_repair.symbolic_validation import (
    validate_symbolic_plan,
)
from unidomain.task_planner.week5 import run_verification_gated_repair

ROOT = Path(__file__).resolve().parents[2]


def test_public_release_entry_points_default_to_four_certificates():
    week5_default = inspect.signature(
        run_verification_gated_repair
    ).parameters["require_visual_grounding"].default
    prepared_default = inspect.signature(
        run_prepared_failure_task
    ).parameters["require_visual_grounding"].default

    assert week5_default is True
    assert prepared_default is True


def test_runner_accepts_repair_only_when_all_four_certificates_pass():
    assert _all_plan_certificates_pass(
        exact_pddl_valid=True,
        physical_invariant_valid=True,
        graph_plan_status="PASS",
        visual_grounding_status="PASS",
        gate_route="replan_only",
        problem_preserved_byte_for_byte=False,
        plan_preserved_byte_for_byte=False,
    )


@pytest.mark.parametrize(
    (
        "exact_pddl_valid",
        "physical_invariant_valid",
        "graph_plan_status",
        "visual_grounding_status",
    ),
    [
        (False, True, "PASS", "PASS"),
        (True, False, "PASS", "PASS"),
        (True, True, "FAIL", "PASS"),
        (True, True, "UNKNOWN", "PASS"),
        (None, True, "PASS", "PASS"),
        (True, True, "PASS", "FAIL"),
        (True, True, "PASS", "UNKNOWN"),
        (True, True, "PASS", "NOT_APPLICABLE"),
        (True, True, "PASS", None),
    ],
)
def test_runner_rejects_when_any_certificate_does_not_pass(
    exact_pddl_valid,
    physical_invariant_valid,
    graph_plan_status,
    visual_grounding_status,
):
    assert not _all_plan_certificates_pass(
        exact_pddl_valid=exact_pddl_valid,
        physical_invariant_valid=physical_invariant_valid,
        graph_plan_status=graph_plan_status,
        visual_grounding_status=visual_grounding_status,
        gate_route="replan_only",
        problem_preserved_byte_for_byte=False,
        plan_preserved_byte_for_byte=False,
    )


def test_runner_accepts_visual_exemption_only_for_exact_passthrough():
    common = {
        "exact_pddl_valid": True,
        "physical_invariant_valid": True,
        "graph_plan_status": "PASS",
        "visual_grounding_status": "NOT_APPLICABLE",
        "gate_route": "passthrough",
    }
    assert _all_plan_certificates_pass(
        **common,
        problem_preserved_byte_for_byte=True,
        plan_preserved_byte_for_byte=True,
    )
    assert not _all_plan_certificates_pass(
        **common,
        problem_preserved_byte_for_byte=False,
        plan_preserved_byte_for_byte=True,
    )


def test_runner_exact_certificate_blocks_empty_plan_with_unmet_wiped_goal():
    problem = parse_problem_text(
        """
        (define (problem runner-exact-gate)
          (:domain domain_name)
          (:objects robot cloth1 table1)
          (:init
            (holding robot cloth1)
            (can_wipe_table cloth1)
            (table table1)
          )
          (:goal (wiped table1))
        )
        """
    )
    contract = load_physical_contract(
        ROOT / "data/online_repair/physical_semantic_contract_v1.json"
    )
    graph = certify_graph_plan(
        problem=problem,
        plan=[],
        contract=contract,
    )
    invariant = validate_plan_physical_invariants(
        problem=problem,
        plan=[],
        contract=contract,
    )
    exact = validate_symbolic_plan(
        meta_domain=json.loads(
            (ROOT / "data/meta_domain/meta_domain.json").read_text(
                encoding="utf-8"
            )
        ),
        problem=problem,
        plan=[],
    )

    assert graph.status == "PASS"
    assert invariant.valid
    assert not exact.valid
    assert not _all_plan_certificates_pass(
        exact_pddl_valid=exact.valid,
        physical_invariant_valid=invariant.valid,
        graph_plan_status=graph.status,
        visual_grounding_status="PASS",
        gate_route="replan_only",
        problem_preserved_byte_for_byte=False,
        plan_preserved_byte_for_byte=False,
    )
