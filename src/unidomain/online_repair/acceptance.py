"""One explicit acceptance rule shared by online repair entry points."""

from __future__ import annotations

from typing import Optional

from unidomain.online_repair.visual_grounding import VisualCertificateStatus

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
    gate_route: Optional[str],
    problem_preserved_byte_for_byte: bool,
    plan_preserved_byte_for_byte: bool,
) -> bool:
    """Require four certificates or a bound byte-exact passthrough exemption.

    ``NOT_APPLICABLE`` is not independently sufficient evidence.  It is valid
    only for the verified passthrough route when both released artifacts are
    preserved byte for byte.  Repaired routes require an actual visual
    ``PASS``.  Unknown and newly introduced routes fail closed until they are
    explicitly assigned acceptance semantics here.
    """

    symbolic_certificates_pass = (
        exact_pddl_valid is True
        and physical_invariant_valid is True
        and graph_plan_status == "PASS"
    )
    if not symbolic_certificates_pass:
        return False
    if gate_route == "passthrough":
        return (
            problem_preserved_byte_for_byte is True
            and plan_preserved_byte_for_byte is True
            and visual_grounding_status in {"PASS", "NOT_APPLICABLE"}
        )
    if gate_route in _VISUALLY_VERIFIED_REPAIR_ROUTES:
        return visual_grounding_status == "PASS"
    return False


__all__ = ["all_acceptance_certificates_pass"]
