"""Failure-triggered online repair for UniDomain task planning."""

from unidomain.online_repair.audit import audit_released_failure_cohort
from unidomain.online_repair.contract import (
    PhysicalSemanticContract,
    load_physical_contract,
)
from unidomain.online_repair.diagnosis import diagnose_problem
from unidomain.online_repair.gate_audit import audit_released_gate
from unidomain.online_repair.graph_certificate import certify_graph_plan
from unidomain.online_repair.instruction_goal import verify_instruction_goal
from unidomain.online_repair.ordered_goal import verify_ordered_goal
from unidomain.online_repair.selective_gate import decide_selective_repair
from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_json_text,
    parse_problem_text,
)
from unidomain.online_repair.symbolic_validation import (
    validate_symbolic_plan,
)

__all__ = [
    "PhysicalSemanticContract",
    "audit_released_failure_cohort",
    "audit_released_gate",
    "certify_graph_plan",
    "decide_selective_repair",
    "diagnose_problem",
    "load_physical_contract",
    "parse_plan_text",
    "parse_problem_json_text",
    "parse_problem_text",
    "validate_symbolic_plan",
    "verify_ordered_goal",
    "verify_instruction_goal",
]
