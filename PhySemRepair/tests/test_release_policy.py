"""Truth table for the PhySemRepair four-certificate release policy."""

import pytest
from physemrepair.release_policy import (
    all_acceptance_certificates_pass,
)


@pytest.mark.parametrize(
    (
        "exact",
        "invariant",
        "graph",
        "visual",
        "route",
        "problem_exact",
        "plan_exact",
        "expected",
    ),
    [
        (
            True,
            True,
            "PASS",
            "PASS",
            "replan_only",
            False,
            False,
            True,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "replan_only",
            False,
            False,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "passthrough",
            True,
            True,
            True,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "passthrough",
            False,
            True,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "passthrough",
            True,
            False,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "passthrough_unverified",
            True,
            True,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "PASS",
            "blocked_invalid_artifact",
            False,
            False,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "PASS",
            "future_unknown_route",
            False,
            False,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "UNKNOWN",
            "replan_only",
            False,
            False,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "FAIL",
            "replan_only",
            False,
            False,
            False,
        ),
        (
            True,
            True,
            "PASS",
            None,
            "replan_only",
            False,
            False,
            False,
        ),
        (
            False,
            True,
            "PASS",
            "PASS",
            "replan_only",
            False,
            False,
            False,
        ),
        (
            True,
            False,
            "PASS",
            "PASS",
            "replan_only",
            False,
            False,
            False,
        ),
        (
            True,
            True,
            "FAIL",
            "PASS",
            "replan_only",
            False,
            False,
            False,
        ),
        (
            True,
            True,
            "UNKNOWN",
            "PASS",
            "replan_only",
            False,
            False,
            False,
        ),
    ],
)
def test_four_certificate_truth_table(
    exact,
    invariant,
    graph,
    visual,
    route,
    problem_exact,
    plan_exact,
    expected,
):
    assert (
        all_acceptance_certificates_pass(
            exact_pddl_valid=exact,
            physical_invariant_valid=invariant,
            graph_plan_status=graph,
            visual_grounding_status=visual,
            repair_route=route,
            problem_preserved_byte_for_byte=problem_exact,
            plan_preserved_byte_for_byte=plan_exact,
        )
        is expected
    )


@pytest.mark.parametrize(
    (
        "exact",
        "invariant",
        "graph",
        "visual",
        "route",
        "proof",
        "expected",
    ),
    [
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "replan_only",
            True,
            True,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "replan_only",
            False,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "UNKNOWN",
            "replan_only",
            True,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "FAIL",
            "replan_only",
            True,
            False,
        ),
        (
            True,
            True,
            "PASS",
            None,
            "replan_only",
            True,
            False,
        ),
        (
            False,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "replan_only",
            True,
            False,
        ),
        (
            True,
            False,
            "PASS",
            "NOT_APPLICABLE",
            "replan_only",
            True,
            False,
        ),
        (
            True,
            True,
            "FAIL",
            "NOT_APPLICABLE",
            "replan_only",
            True,
            False,
        ),
        (
            True,
            True,
            "UNKNOWN",
            "NOT_APPLICABLE",
            "replan_only",
            True,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "targeted_physical_review",
            True,
            False,
        ),
        (
            True,
            True,
            "PASS",
            "NOT_APPLICABLE",
            "deterministic_goal_repair",
            True,
            False,
        ),
    ],
)
def test_plan_only_replan_visual_exemption(
    exact,
    invariant,
    graph,
    visual,
    route,
    proof,
    expected,
):
    assert (
        all_acceptance_certificates_pass(
            exact_pddl_valid=exact,
            physical_invariant_valid=invariant,
            graph_plan_status=graph,
            visual_grounding_status=visual,
            repair_route=route,
            problem_preserved_byte_for_byte=False,
            plan_preserved_byte_for_byte=False,
            plan_only_replan_visual_exemption_proven=proof,
        )
        is expected
    )


def test_coverage_only_unknown_can_preserve_only_a_byte_exact_passthrough():
    common = {
        "exact_pddl_valid": True,
        "physical_invariant_valid": True,
        "graph_plan_status": "UNKNOWN",
        "visual_grounding_status": "NOT_APPLICABLE",
        "repair_route": "passthrough_unverified",
        "plan_preserved_byte_for_byte": True,
        "coverage_only_passthrough_exemption_proven": True,
    }

    assert all_acceptance_certificates_pass(
        **common,
        problem_preserved_byte_for_byte=True,
    )
    assert not all_acceptance_certificates_pass(
        **common,
        problem_preserved_byte_for_byte=False,
    )
    assert not all_acceptance_certificates_pass(
        **{
            **common,
            "coverage_only_passthrough_exemption_proven": False,
        },
        problem_preserved_byte_for_byte=True,
    )


@pytest.mark.parametrize(
    ("route", "visual", "expected"),
    [
        ("targeted_physical_review", "PASS", True),
        ("targeted_physical_review", "UNKNOWN", False),
        ("targeted_physical_review", "FAIL", False),
        ("targeted_physical_review", None, False),
        ("targeted_joint_review", "PASS", True),
        ("targeted_joint_review", "UNKNOWN", False),
        ("targeted_joint_review", "FAIL", False),
        ("targeted_joint_review", None, False),
    ],
)
def test_physical_state_repairs_require_visual_pass(
    route,
    visual,
    expected,
):
    assert (
        all_acceptance_certificates_pass(
            exact_pddl_valid=True,
            physical_invariant_valid=True,
            graph_plan_status="PASS",
            visual_grounding_status=visual,
            repair_route=route,
            problem_preserved_byte_for_byte=False,
            plan_preserved_byte_for_byte=False,
        )
        is expected
    )
