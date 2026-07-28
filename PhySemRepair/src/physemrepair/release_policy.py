"""One explicit acceptance rule shared by online repair entry points."""

from __future__ import annotations

from typing import Optional

from physemrepair.visual_grounding_verifier import VisualCertificateStatus

_VISUALLY_VERIFIED_REPAIR_ROUTES = frozenset(
    {
        "deterministic_goal_repair",
        "replan_only",
        "targeted_physical_review",
        "targeted_goal_review",
        "targeted_joint_review",
    }
)


def all_acceptance_certificates_pass(
    *,
    exact_pddl_valid: Optional[bool],
    physical_invariant_valid: Optional[bool],
    graph_plan_status: Optional[str],
    visual_grounding_status: Optional[VisualCertificateStatus],
    repair_route: Optional[str],
    problem_preserved_byte_for_byte: bool,
    plan_preserved_byte_for_byte: bool,
    plan_only_replan_visual_exemption_proven: bool = False,
    coverage_only_passthrough_exemption_proven: bool = False,
    physical_review_visual_abstention_proven: bool = False,
) -> bool:
    """Require four certificates or a bound byte-exact passthrough exemption.

    ``NOT_APPLICABLE`` is not independently sufficient evidence.  It is valid
    for byte-exact passthrough, including an explicit proof that the only graph
    uncertainty is missing verifier coverage, or for a strictly plan-only
    ``replan_only`` route carrying an explicit exemption proof.  The caller may set
    ``plan_only_replan_visual_exemption_proven`` only after proving that the
    initial state and goal are locked, the initial physical graph passes, and
    the two perception passes agree on the complete causal slice used by the
    replan.  The default is fail-closed.  ``UNKNOWN`` and ``FAIL`` visual
    certificates remain rejecting for that plan-only proof.  A separate
    physical-review proof may calibrate only ``UNKNOWN`` to non-blocking after
    every mutable subject has a validated structured image review; ``FAIL``
    remains rejecting.  All other repaired or newly introduced routes still
    require an actual visual ``PASS``.
    """

    if repair_route == "passthrough_unverified":
        return (
            exact_pddl_valid is True
            and physical_invariant_valid is True
            and graph_plan_status == "UNKNOWN"
            and visual_grounding_status == "NOT_APPLICABLE"
            and problem_preserved_byte_for_byte is True
            and plan_preserved_byte_for_byte is True
            and coverage_only_passthrough_exemption_proven is True
        )

    symbolic_certificates_pass = exact_pddl_valid is True and physical_invariant_valid is True and graph_plan_status == "PASS"
    if not symbolic_certificates_pass:
        return False
    if repair_route == "passthrough":
        return (
            problem_preserved_byte_for_byte is True
            and plan_preserved_byte_for_byte is True
            and visual_grounding_status in {"PASS", "NOT_APPLICABLE"}
        )
    if (
        repair_route == "replan_only"
        and plan_only_replan_visual_exemption_proven is True
        and visual_grounding_status == "NOT_APPLICABLE"
    ):
        return True
    if (
        repair_route == "targeted_physical_review"
        and physical_review_visual_abstention_proven is True
        and visual_grounding_status == "UNKNOWN"
    ):
        # The structured physical review already supplies positive, roster-
        # bound image evidence for every mutable subject.  A later independent
        # geometry stage may abstain when occlusion or 2-D depth prevents a
        # proof, but it may not override the review without a contradiction.
        # Visual FAIL remains rejecting.
        return True
    if repair_route in _VISUALLY_VERIFIED_REPAIR_ROUTES:
        return visual_grounding_status == "PASS"
    return False


__all__ = ["all_acceptance_certificates_pass"]
