"""Independent physical-invariant checks for generated symbolic plans."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Set

from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.schemas import (
    PlanInvariantIssue,
    PlanInvariantValidation,
    PlanStep,
    ProblemView,
)


def _types_by_object(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = defaultdict(set)
    for atom in problem.init:
        if (
            not atom.negated
            and atom.predicate in contract.known_type_predicates
            and len(atom.arguments) == 1
        ):
            result[atom.arguments[0]].add(atom.predicate)
    return result


def validate_plan_physical_invariants(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> PlanInvariantValidation:
    """Reject plans that exploit missing stack-capacity action constraints."""

    object_types = _types_by_object(problem, contract)
    excluded_targets = set(contract.generic_stack_excluded_target_types)
    parent_by_subject: Dict[str, str] = {}
    children_by_target: Dict[str, Set[str]] = defaultdict(set)
    for atom in problem.init:
        if (
            atom.negated
            or atom.predicate != contract.stack_bridge_predicate
            or len(atom.arguments) != 2
        ):
            continue
        subject, target = atom.arguments
        if object_types.get(target, set()).intersection(excluded_targets):
            continue
        parent_by_subject[subject] = target
        children_by_target[target].add(subject)

    issues: List[PlanInvariantIssue] = []

    def report(step_index: int, step: PlanStep, moved: str) -> None:
        children = sorted(children_by_target.get(moved, set()))
        if not children:
            return
        issues.append(
            PlanInvariantIssue(
                code="move_support_with_direct_child",
                step_index=step_index,
                action=step.canonical(),
                subjects=[moved, *children],
                explanation=(
                    f"{moved} still directly supports {children}; moving it "
                    "would move or strand an attached stack child."
                ),
            )
        )

    for step_index, step in enumerate(plan):
        if (
            step.action in contract.unstack_action_names
            and len(step.arguments) >= 3
        ):
            subject, target = step.arguments[1], step.arguments[2]
            report(step_index, step, subject)
            children_by_target[target].discard(subject)
            parent_by_subject.pop(subject, None)
            continue

        is_pickup = (
            step.action.startswith("pick_from_")
            or step.action == "grasp_from_bed"
        )
        if is_pickup and len(step.arguments) >= 2:
            subject = step.arguments[1]
            report(step_index, step, subject)
            parent = parent_by_subject.pop(subject, None)
            if parent is not None:
                children_by_target[parent].discard(subject)
            continue

        if (
            step.action in contract.stack_action_names
            and len(step.arguments) >= 3
        ):
            subject, target = step.arguments[1], step.arguments[2]
            report(step_index, step, subject)
            existing = sorted(children_by_target.get(target, set()))
            if existing:
                issues.append(
                    PlanInvariantIssue(
                        code="stack_onto_occupied_support",
                        step_index=step_index,
                        action=step.canonical(),
                        subjects=[target, *existing],
                        explanation=(
                            f"{target} already directly supports {existing}."
                        ),
                    )
                )
            old_parent = parent_by_subject.get(subject)
            if old_parent is not None:
                children_by_target[old_parent].discard(subject)
            parent_by_subject[subject] = target
            children_by_target[target].add(subject)

    return PlanInvariantValidation(
        schema_version="unidomain-plan-invariant-validation-v1",
        valid=not issues,
        checked_step_count=len(plan),
        issues=issues,
    )


__all__ = ["validate_plan_physical_invariants"]
