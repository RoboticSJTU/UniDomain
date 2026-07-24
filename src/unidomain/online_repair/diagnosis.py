"""Goal-safe, task-ID-independent physical diagnosis of a grounded problem."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from unidomain.online_repair.contract import (
    LocationRule,
    PhysicalSemanticContract,
)
from unidomain.online_repair.schemas import (
    Atom,
    DiagnosticIssue,
    PlanStep,
    ProblemDiagnosis,
    ProblemView,
    RepairQuery,
)

Location = Tuple[str, Optional[str], Atom]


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


def _location(
    atom: Atom,
    rule: LocationRule,
) -> Optional[Tuple[str, Optional[str]]]:
    if atom.negated or len(atom.arguments) != rule.arity:
        return None
    subject = atom.arguments[rule.subject_argument]
    target = None
    if rule.target_argument is not None:
        if rule.target_argument >= len(atom.arguments):
            return None
        target = atom.arguments[rule.target_argument]
    return subject, target


def _deduplicate_issues(issues: Iterable[DiagnosticIssue]) -> List[DiagnosticIssue]:
    unique: Dict[Tuple[object, ...], DiagnosticIssue] = {}
    for issue in issues:
        key = (
            issue.code,
            issue.severity,
            tuple(issue.subjects),
            tuple(issue.evidence),
        )
        unique[key] = issue
    return sorted(
        unique.values(),
        key=lambda issue: (
            issue.severity != "blocking",
            issue.code,
            issue.subjects,
        ),
    )


def _deduplicate_queries(queries: Iterable[RepairQuery]) -> List[RepairQuery]:
    unique: Dict[Tuple[str, Tuple[str, ...]], RepairQuery] = {}
    for query in queries:
        key = (query.kind, tuple(query.subjects))
        unique[key] = query
    return sorted(unique.values(), key=lambda query: (query.kind, query.subjects))


def _goal_objects(problem: ProblemView) -> Set[str]:
    return {
        argument
        for atom in problem.goal
        for argument in atom.arguments
    }


def _positive_stack_targets(
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> Set[str]:
    targets = {
        atom.arguments[1]
        for atom in problem.goal
        if (
            not atom.negated
            and atom.predicate == contract.stack_bridge_predicate
            and len(atom.arguments) == 2
        )
    }
    for step in plan:
        if step.action in contract.stack_action_names and step.arguments:
            targets.add(step.arguments[-1])
    return targets


def _find_parent_cycles(
    locations: Dict[str, List[Location]],
    contract: PhysicalSemanticContract,
) -> List[List[str]]:
    parent = {}
    for subject, options in locations.items():
        physical = [
            target
            for predicate, target, _ in options
            if (
                contract.location_predicates[predicate].mode
                in {"direct_support", "inside"}
                and target is not None
            )
        ]
        if len(set(physical)) == 1:
            parent[subject] = physical[0]
    cycles: List[List[str]] = []
    visited: Set[str] = set()
    for start in parent:
        if start in visited:
            continue
        path: List[str] = []
        positions: Dict[str, int] = {}
        current = start
        while current in parent and current not in visited:
            if current in positions:
                cycles.append(path[positions[current] :] + [current])
                break
            positions[current] = len(path)
            path.append(current)
            current = parent[current]
        visited.update(path)
    return cycles


def _initial_active_locations(
    locations: Dict[str, List[Location]],
) -> Dict[str, Tuple[str, Optional[str]]]:
    active: Dict[str, Tuple[str, Optional[str]]] = {}
    for subject, options in locations.items():
        distinct = {(predicate, target) for predicate, target, _ in options}
        if len(distinct) == 1:
            active[subject] = next(iter(distinct))
    return active


def _reaches_stack_context(
    subject: str,
    active: Dict[str, Tuple[str, Optional[str]]],
    contract: PhysicalSemanticContract,
    path: Optional[Set[str]] = None,
) -> bool:
    visited = set() if path is None else set(path)
    if subject in visited:
        return False
    visited.add(subject)
    relation = active.get(subject)
    if relation is None:
        return False
    predicate, target = relation
    if predicate == contract.stack_root_predicate:
        return True
    if predicate != contract.stack_bridge_predicate or target is None:
        return False
    return _reaches_stack_context(target, active, contract, visited)


def _simulate_stack_checks(
    *,
    plan: Sequence[PlanStep],
    active: Dict[str, Tuple[str, Optional[str]]],
    clear_subjects: Set[str],
    contract: PhysicalSemanticContract,
) -> List[DiagnosticIssue]:
    """Check stack targets at the action time, not only in the initial state."""

    active = dict(active)
    clear_subjects = set(clear_subjects)
    issues: List[DiagnosticIssue] = []
    pickup_actions = {
        "grasp_from_bed",
        "pick_from_board",
        "pick_from_bowl",
        "pick_from_box",
        "pick_from_chair_seat",
        "pick_from_couch",
        "pick_from_counter",
        "pick_from_cup",
        "pick_from_drawer",
        "pick_from_floor",
        "pick_from_holder_on_sink",
        "pick_from_pack",
        "pick_from_plate",
        "pick_from_pot",
        "pick_from_rack",
        "pick_from_sink",
        "pick_from_stove",
        "pick_from_table",
    }
    placements = {
        "place_on_table": contract.stack_root_predicate,
        "place_on_rack": "on_rack",
        "place_in_drawer": "in_drawer",
        "put_in_bowl": "in_bowl",
        "put_on_plate": "on_plate",
    }
    for step_index, step in enumerate(plan):
        if step.action in pickup_actions and len(step.arguments) >= 2:
            subject = step.arguments[1]
            active.pop(subject, None)
            clear_subjects.discard(subject)
            continue
        if (
            step.action in contract.unstack_action_names
            and len(step.arguments) >= 3
        ):
            subject, parent = step.arguments[1], step.arguments[2]
            active.pop(subject, None)
            clear_subjects.discard(subject)
            clear_subjects.add(parent)
            continue
        if step.action in placements and len(step.arguments) >= 3:
            subject, target = step.arguments[1], step.arguments[2]
            active[subject] = (placements[step.action], target)
            clear_subjects.add(subject)
            continue
        if step.action not in contract.stack_action_names or len(step.arguments) < 3:
            continue

        subject, target = step.arguments[1], step.arguments[2]
        current = active.get(target)
        if target in clear_subjects and not _reaches_stack_context(
            target,
            active,
            contract,
        ):
            evidence = [
                f"({contract.clear_predicate} {target})",
                step.canonical(),
            ]
            if current is not None:
                predicate, parent = current
                evidence.append(
                    f"({predicate} {target}"
                    + (f" {parent})" if parent is not None else ")")
                )
            issues.append(
                DiagnosticIssue(
                    code="clear_outside_stack_context",
                    severity="blocking",
                    subjects=[target],
                    evidence=evidence,
                    explanation=(
                        "At the stack action, the target is marked clear but its "
                        "current support chain does not reach the domain's stack root."
                    ),
                )
            )

        direct_children = sorted(
            child
            for child, relation in active.items()
            if relation == (contract.stack_bridge_predicate, target)
        )
        if target in clear_subjects and direct_children:
            issues.append(
                DiagnosticIssue(
                    code="clear_contradicts_direct_child",
                    severity="blocking",
                    subjects=[target],
                    evidence=[
                        f"({contract.clear_predicate} {target})",
                        *[
                            f"({contract.stack_bridge_predicate} {child} {target})"
                            for child in direct_children
                        ],
                        f"plan_step:{step_index}:{step.canonical()}",
                    ],
                    explanation=(
                        "At the stack action, the target is marked clear while it "
                        "already has a direct stack child."
                    ),
                )
            )
        active[subject] = (contract.stack_bridge_predicate, target)
        clear_subjects.add(subject)
        clear_subjects.discard(target)
    return issues


def diagnose_problem(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
    include_goal_review: bool = True,
) -> ProblemDiagnosis:
    """Diagnose a generated problem without task IDs, Oracle facts, or gold plans."""

    types = _types_by_object(problem, contract)
    locations: Dict[str, List[Location]] = defaultdict(list)
    issues: List[DiagnosticIssue] = []
    queries: List[RepairQuery] = []

    for atom in problem.init:
        rule = contract.location_predicates.get(atom.predicate)
        if rule is None:
            continue
        if atom.negated:
            continue
        parsed = _location(atom, rule)
        if parsed is None:
            issues.append(
                DiagnosticIssue(
                    code="malformed_location_atom",
                    severity="blocking",
                    subjects=list(atom.arguments[:1]),
                    evidence=[atom.canonical()],
                    explanation="Location predicate arity disagrees with the physical contract.",
                )
            )
            continue
        subject, target = parsed
        locations[subject].append((atom.predicate, target, atom))
        if target == subject:
            issues.append(
                DiagnosticIssue(
                    code="self_location",
                    severity="blocking",
                    subjects=[subject],
                    evidence=[atom.canonical()],
                    explanation="An entity cannot be its own direct physical parent.",
                )
            )
        if (
            target is not None
            and rule.allowed_target_types
            and types.get(target)
            and not set(rule.allowed_target_types).intersection(types[target])
        ):
            issues.append(
                DiagnosticIssue(
                    code="location_target_type_mismatch",
                    severity="blocking",
                    subjects=[subject, target],
                    evidence=[atom.canonical()],
                    explanation=(
                        "The target's declared physical type is incompatible with "
                        "the location predicate."
                    ),
                )
            )

    for subject, options in locations.items():
        distinct_targets = {target for _, target, _ in options}
        distinct_modes = {predicate for predicate, _, _ in options}
        if len(distinct_targets) > 1:
            issues.append(
                DiagnosticIssue(
                    code="multiple_operational_locations",
                    severity="blocking",
                    subjects=[subject],
                    evidence=[atom.canonical() for _, _, atom in options],
                    explanation=(
                        "The generated problem assigns more than one direct parent "
                        "to the same entity."
                    ),
                )
            )
        elif len(distinct_modes) > 1:
            issues.append(
                DiagnosticIssue(
                    code="same_anchor_multiple_modes",
                    severity="review",
                    subjects=[subject],
                    evidence=[atom.canonical() for _, _, atom in options],
                    explanation=(
                        "Multiple relation modes share one anchor; they may be "
                        "physically compatible but need an operational projection."
                    ),
                )
            )

    for cycle in _find_parent_cycles(locations, contract):
        issues.append(
            DiagnosticIssue(
                code="support_cycle",
                severity="blocking",
                subjects=cycle,
                evidence=[],
                explanation="Direct-support parent relations form a cycle.",
            )
        )

    clear_subjects = {
        atom.arguments[0]
        for atom in problem.init
        if (
            not atom.negated
            and atom.predicate == contract.clear_predicate
            and len(atom.arguments) == 1
        )
    }
    issues.extend(
        _simulate_stack_checks(
            plan=plan,
            active=_initial_active_locations(locations),
            clear_subjects=clear_subjects,
            contract=contract,
        )
    )

    held_by_robot: Dict[str, List[str]] = defaultdict(list)
    for subject, options in locations.items():
        for predicate, target, atom in options:
            if (
                contract.location_predicates[predicate].mode == "held"
                and target is not None
            ):
                held_by_robot[target].append(subject)
                if any(
                    not fact.negated
                    and fact.predicate == "hand_free"
                    and fact.arguments == [target]
                    for fact in problem.init
                ):
                    issues.append(
                        DiagnosticIssue(
                            code="hand_free_while_holding",
                            severity="blocking",
                            subjects=[target, subject],
                            evidence=[
                                atom.canonical(),
                                f"(hand_free {target})",
                            ],
                            explanation=(
                                "A robot cannot be hand-free while holding an object."
                            ),
                        )
                    )
    for robot, subjects in held_by_robot.items():
        if len(set(subjects)) > 1:
            issues.append(
                DiagnosticIssue(
                    code="multiple_held_objects",
                    severity="blocking",
                    subjects=[robot, *sorted(set(subjects))],
                    evidence=[],
                    explanation=(
                        "The single-gripper domain assigns multiple held objects "
                        "to one robot."
                    ),
                )
            )

    for subject, options in locations.items():
        for predicate, target, atom in options:
            if (
                predicate != contract.stack_bridge_predicate
                or target is None
            ):
                continue
            if types.get(target, set()).intersection(
                contract.stable_root_type_predicates
            ):
                issues.append(
                    DiagnosticIssue(
                        code="generic_on_used_for_stable_fixture",
                        severity="blocking",
                        subjects=[subject, target],
                        evidence=[atom.canonical()],
                        explanation=(
                            "A generic stacking relation is used with a stable fixture; "
                            "the domain requires a fixture-specific location relation."
                        ),
                    )
                )

    issues = _deduplicate_issues(issues)
    fixture_objects = {
        object_id
        for object_id, object_types in types.items()
        if object_types.intersection(contract.stable_root_type_predicates)
    }
    physical_subjects = sorted(
        {
            subject
            for issue in issues
            for subject in issue.subjects
            if subject not in fixture_objects
        }
    )
    if physical_subjects:
        queries.append(
            RepairQuery(
                kind="direct_physical_relation_review",
                subjects=physical_subjects,
                question=(
                    "For each listed entity, identify the directly contacted or "
                    "containing parent. Distinguish direct support from a macro "
                    "ancestor and report visible evidence plus alternatives."
                ),
                required_evidence=[
                    "direct contact or containment cue",
                    "intermediate support entity if present",
                    "alternative parent and confidence",
                ],
            )
        )
    if include_goal_review:
        queries.append(
            RepairQuery(
                kind="goal_instruction_review",
                subjects=sorted(_goal_objects(problem)),
                question=(
                    "Compare the complete symbolic goal with the instruction, "
                    "including order, identity, direction, and every requested effect. "
                    "Do not inspect or alter the initial-state diagnosis."
                ),
                required_evidence=[
                    "instruction phrase for each goal literal",
                    "entity-reference mapping",
                    "ordered relation direction",
                ],
            )
        )

    issues = _deduplicate_issues(issues)
    return ProblemDiagnosis(
        schema_version="unidomain-problem-diagnosis-v1",
        physical_issue_count=len(issues),
        blocking_issue_count=sum(
            issue.severity == "blocking" for issue in issues
        ),
        issues=issues,
        queries=_deduplicate_queries(queries),
    )


__all__ = ["diagnose_problem"]
