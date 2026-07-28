"""Directed physical-graph certificates for selective online repair.

The graph convention is always ``child -> direct physical parent``.  The
certificate is deliberately three-valued: a contradiction is ``FAIL``, missing
evidence is ``UNKNOWN``, and ``PASS`` is reserved for a complete proof over the
physical graph represented by the contract.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import Field, model_validator

from physemrepair.models import (
    Atom,
    PlanStep,
    ProblemView,
    StrictModel,
)
from physemrepair.physical_contract import (
    LocationRule,
    PhysicalSemanticContract,
)

CertificateStatus = Literal["PASS", "FAIL", "UNKNOWN"]
IssueVerdict = Literal["FAIL", "UNKNOWN"]
CertificatePhaseName = Literal["initial_graph", "plan_replay", "goal_subgraph"]
FLOOR_ROOT = "__physical_floor__"


class PhysicalGraphEdge(StrictModel):
    """One typed child-to-parent edge."""

    child: str
    parent: str
    predicate: str
    mode: Literal["direct_support", "inside", "held"]

    def canonical(self) -> str:
        if self.parent == FLOOR_ROOT:
            return f"({self.predicate} {self.child})"
        rule_arguments = [self.child, self.parent]
        if self.mode == "held":
            rule_arguments.reverse()
        return f"({self.predicate} {' '.join(rule_arguments)})"


class PhysicalGraphSnapshot(StrictModel):
    """JSON-safe snapshot of the directed physical graph."""

    objects: List[str]
    object_types: Dict[str, List[str]]
    edges: List[PhysicalGraphEdge]
    unknown_locations: List[str] = Field(default_factory=list)
    malformed_location_atoms: List[str] = Field(default_factory=list)


class GraphCertificateIssue(StrictModel):
    code: str
    verdict: IssueVerdict
    phase: CertificatePhaseName
    explanation: str
    subjects: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    step_index: Optional[int] = Field(default=None, ge=0)
    action: Optional[str] = None


class GraphCertificatePhase(StrictModel):
    status: CertificateStatus
    issues: List[GraphCertificateIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status(self) -> "GraphCertificatePhase":
        expected = _status(self.issues)
        if self.status != expected:
            raise ValueError(f"Phase status must be {expected} for its issues")
        return self


class GraphPlanCertificate(StrictModel):
    """Complete initial-state, replay, and final-goal physical certificate."""

    schema_version: Literal["unidomain-graph-plan-certificate-v1"]
    status: CertificateStatus
    initial_graph: PhysicalGraphSnapshot
    final_graph: PhysicalGraphSnapshot
    initial: GraphCertificatePhase
    replay: GraphCertificatePhase
    goal: GraphCertificatePhase
    checked_step_count: int = Field(ge=0)
    checked_goal_edge_count: int = Field(ge=0)
    ignored_nonphysical_goal_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_status(self) -> "GraphPlanCertificate":
        statuses = [self.initial.status, self.replay.status, self.goal.status]
        expected: CertificateStatus = "PASS"
        if "FAIL" in statuses:
            expected = "FAIL"
        elif "UNKNOWN" in statuses:
            expected = "UNKNOWN"
        if self.status != expected:
            raise ValueError(f"Certificate status must be {expected}")
        return self


def _edge_from_atom(
    atom: Atom,
    rule: LocationRule,
) -> Optional[PhysicalGraphEdge]:
    if len(atom.arguments) != rule.arity:
        return None
    child = atom.arguments[rule.subject_argument]
    parent = FLOOR_ROOT
    if rule.target_argument is not None:
        parent = atom.arguments[rule.target_argument]
    return PhysicalGraphEdge(
        child=child,
        parent=parent,
        predicate=atom.predicate,
        mode=rule.mode,
    )


def build_typed_physical_graph(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> PhysicalGraphSnapshot:
    """Project a problem init into a typed child-to-parent physical graph."""

    object_types: Dict[str, Set[str]] = {object_id: set() for object_id in problem.objects}
    for atom in problem.init:
        if (
            not atom.negated
            and len(atom.arguments) == 1
            and atom.arguments[0] in object_types
            and atom.predicate in contract.known_type_predicates
        ):
            object_types[atom.arguments[0]].add(atom.predicate)

    edges: List[PhysicalGraphEdge] = []
    malformed: List[str] = []
    for atom in problem.init:
        if atom.negated or atom.predicate not in contract.location_predicates:
            continue
        edge = _edge_from_atom(atom, contract.location_predicates[atom.predicate])
        if edge is None:
            malformed.append(atom.canonical())
        else:
            edges.append(edge)
    return PhysicalGraphSnapshot(
        objects=list(problem.objects),
        object_types={object_id: sorted(types) for object_id, types in object_types.items()},
        edges=edges,
        malformed_location_atoms=malformed,
    )


def _issue(
    *,
    code: str,
    verdict: IssueVerdict,
    phase: CertificatePhaseName,
    explanation: str,
    subjects: Iterable[str] = (),
    evidence: Iterable[str] = (),
    step_index: Optional[int] = None,
    action: Optional[str] = None,
) -> GraphCertificateIssue:
    return GraphCertificateIssue(
        code=code,
        verdict=verdict,
        phase=phase,
        explanation=explanation,
        subjects=list(subjects),
        evidence=list(evidence),
        step_index=step_index,
        action=action,
    )


def _status(issues: Sequence[GraphCertificateIssue]) -> CertificateStatus:
    if any(issue.verdict == "FAIL" for issue in issues):
        return "FAIL"
    if issues:
        return "UNKNOWN"
    return "PASS"


def _edges_by_child(
    edges: Sequence[PhysicalGraphEdge],
) -> Dict[str, List[PhysicalGraphEdge]]:
    result: Dict[str, List[PhysicalGraphEdge]] = defaultdict(list)
    for edge in edges:
        if edge not in result[edge.child]:
            result[edge.child].append(edge)
    return result


def _children_by_parent(
    edges: Iterable[PhysicalGraphEdge],
) -> Dict[str, List[PhysicalGraphEdge]]:
    result: Dict[str, List[PhysicalGraphEdge]] = defaultdict(list)
    for edge in edges:
        result[edge.parent].append(edge)
    return result


def _find_cycles(
    edges: Dict[str, PhysicalGraphEdge],
) -> List[List[str]]:
    cycles: List[List[str]] = []
    visited: Set[str] = set()
    for start in edges:
        if start in visited:
            continue
        path: List[str] = []
        positions: Dict[str, int] = {}
        current = start
        while current in edges and current not in visited:
            if current in positions:
                cycles.append(path[positions[current] :] + [current])
                break
            positions[current] = len(path)
            path.append(current)
            current = edges[current].parent
        visited.update(path)
    return cycles


def _initial_graph_issues(
    *,
    snapshot: PhysicalGraphSnapshot,
    contract: PhysicalSemanticContract,
    required_subjects: Set[str],
) -> Tuple[List[GraphCertificateIssue], Set[str]]:
    phase: CertificatePhaseName = "initial_graph"
    issues: List[GraphCertificateIssue] = []
    unknown_locations: Set[str] = set()
    objects = set(snapshot.objects)
    types = {key: set(value) for key, value in snapshot.object_types.items()}

    for atom in snapshot.malformed_location_atoms:
        issues.append(
            _issue(
                code="malformed_location_atom",
                verdict="FAIL",
                phase=phase,
                explanation="A contracted location predicate has the wrong arity.",
                evidence=[atom],
            )
        )

    grouped = _edges_by_child(snapshot.edges)
    for child, options in grouped.items():
        if child not in objects:
            issues.append(
                _issue(
                    code="unknown_location_subject",
                    verdict="FAIL",
                    phase=phase,
                    explanation="A physical edge names a subject outside the object roster.",
                    subjects=[child],
                    evidence=[edge.canonical() for edge in options],
                )
            )
        if len(options) > 1:
            unknown_locations.add(child)
            issues.append(
                _issue(
                    code="multiple_physical_parents",
                    verdict="FAIL",
                    phase=phase,
                    explanation="One child has more than one distinct direct physical parent.",
                    subjects=[child, *sorted({edge.parent for edge in options})],
                    evidence=[edge.canonical() for edge in options],
                )
            )

    for edge in snapshot.edges:
        if edge.parent != FLOOR_ROOT and edge.parent not in objects:
            issues.append(
                _issue(
                    code="unknown_physical_parent",
                    verdict="FAIL",
                    phase=phase,
                    explanation="A physical edge names a parent outside the object roster.",
                    subjects=[edge.child, edge.parent],
                    evidence=[edge.canonical()],
                )
            )
            continue
        rule = contract.location_predicates[edge.predicate]
        allowed = set(rule.allowed_target_types)
        if edge.parent == FLOOR_ROOT or not allowed:
            continue
        observed = types.get(edge.parent, set())
        if observed.intersection(allowed):
            continue
        verdict: IssueVerdict = "FAIL" if observed else "UNKNOWN"
        issues.append(
            _issue(
                code=("physical_parent_type_mismatch" if verdict == "FAIL" else "physical_parent_type_unknown"),
                verdict=verdict,
                phase=phase,
                explanation=(
                    f"{edge.predicate} requires parent type in {sorted(allowed)}, but observed types are {sorted(observed)}."
                ),
                subjects=[edge.child, edge.parent],
                evidence=[edge.canonical()],
            )
        )

    unique = {child: options[0] for child, options in grouped.items() if len(options) == 1}
    for cycle in _find_cycles(unique):
        issues.append(
            _issue(
                code="physical_parent_cycle",
                verdict="FAIL",
                phase=phase,
                explanation="Child-to-parent edges form a directed cycle.",
                subjects=cycle,
            )
        )

    children = _children_by_parent(unique.values())
    excluded = set(contract.generic_stack_excluded_target_types)
    for parent, incoming in children.items():
        stack_children = [
            edge
            for edge in incoming
            if (edge.predicate == contract.stack_bridge_predicate and not types.get(parent, set()).intersection(excluded))
        ]
        if len(stack_children) > 1:
            issues.append(
                _issue(
                    code="stack_support_capacity_exceeded",
                    verdict="FAIL",
                    phase=phase,
                    explanation="A stackable support has more than one direct stack child.",
                    subjects=[parent, *sorted(edge.child for edge in stack_children)],
                    evidence=[edge.canonical() for edge in stack_children],
                )
            )
        held_children = [edge for edge in incoming if edge.mode == "held"]
        if len(held_children) > 1:
            issues.append(
                _issue(
                    code="hand_capacity_exceeded",
                    verdict="FAIL",
                    phase=phase,
                    explanation="One robot hand holds more than one object.",
                    subjects=[parent, *sorted(edge.child for edge in held_children)],
                    evidence=[edge.canonical() for edge in held_children],
                )
            )

    stable_types = set(contract.stable_root_type_predicates)
    cycle_nodes = {node for cycle in _find_cycles(unique) for node in cycle}
    for child in unique:
        if child in cycle_nodes:
            continue
        current = child
        seen: Set[str] = set()
        legal_root = False
        while current in unique and current not in seen:
            seen.add(current)
            edge = unique[current]
            if edge.parent == FLOOR_ROOT or edge.mode == "held":
                legal_root = True
                break
            current = edge.parent
        if legal_root or current in cycle_nodes:
            continue
        if types.get(current, set()).intersection(stable_types):
            continue
        issues.append(
            _issue(
                code="unverified_physical_root",
                verdict="UNKNOWN",
                phase=phase,
                explanation="The support chain does not reach a floor, hand, or stable root.",
                subjects=[child, current],
            )
        )

    for subject in sorted(required_subjects.difference(grouped)):
        if types.get(subject, set()).intersection(stable_types):
            continue
        unknown_locations.add(subject)
        issues.append(
            _issue(
                code="missing_relevant_location",
                verdict="UNKNOWN",
                phase=phase,
                explanation="A plan- or goal-relevant object has no physical parent edge.",
                subjects=[subject],
            )
        )
    return issues, unknown_locations


class _ReplayState:
    def __init__(
        self,
        *,
        snapshot: PhysicalGraphSnapshot,
        unknown_locations: Set[str],
    ) -> None:
        grouped = _edges_by_child(snapshot.edges)
        self.edges = {child: options[0] for child, options in grouped.items() if len(options) == 1}
        self.unknown_locations = set(unknown_locations)
        self.objects = set(snapshot.objects)
        self.object_types = {key: set(value) for key, value in snapshot.object_types.items()}

    def children(self, parent: str) -> List[PhysicalGraphEdge]:
        return [edge for edge in self.edges.values() if edge.parent == parent]

    def snapshot(self, template: PhysicalGraphSnapshot) -> PhysicalGraphSnapshot:
        return PhysicalGraphSnapshot(
            objects=list(template.objects),
            object_types=dict(template.object_types),
            edges=sorted(
                self.edges.values(),
                key=lambda edge: (edge.child, edge.predicate, edge.parent),
            ),
            unknown_locations=sorted(self.unknown_locations),
        )


def _source_relation(
    action: str,
    contract: PhysicalSemanticContract,
) -> Optional[str]:
    if action in contract.unstack_action_names:
        return contract.stack_bridge_predicate
    if action == "grasp_from_bed":
        return "on_bed"
    if not action.startswith("pick_from_"):
        return None
    suffix = action.removeprefix("pick_from_")
    if suffix == "holder_on_sink":
        suffix = "holder"
    candidates = [f"on_{suffix}", f"in_{suffix}"]
    if suffix == "floor":
        candidates.insert(0, "on_floor")
    return next(
        (candidate for candidate in candidates if candidate in contract.location_predicates),
        None,
    )


def _destination_relation(
    action: str,
    target: str,
    state: _ReplayState,
    contract: PhysicalSemanticContract,
) -> Optional[str]:
    if action in contract.stack_action_names:
        return contract.stack_bridge_predicate
    special = {
        "drop_to_bed": "on_bed",
        "fold_on_table": "on_table",
        "scrunch_on_table": "on_table",
        "spread_on_couch": "on_couch",
        "put_in_storage_box": "in_box",
    }
    if action in special:
        return special[action]
    for prefix, relation_prefix in (
        ("place_on_", "on_"),
        ("put_on_", "on_"),
        ("place_in_", "in_"),
        ("put_in_", "in_"),
    ):
        if not action.startswith(prefix):
            continue
        suffix = action.removeprefix(prefix)
        candidate = f"{relation_prefix}{suffix}"
        if candidate in contract.location_predicates:
            return candidate
        target_types = state.object_types.get(target, set())
        compatible = [
            predicate
            for predicate, rule in contract.location_predicates.items()
            if (predicate.startswith(relation_prefix) and target_types.intersection(rule.allowed_target_types))
        ]
        if len(compatible) == 1:
            return compatible[0]
    return None


def _looks_physical(action: str, contract: PhysicalSemanticContract) -> bool:
    prefixes = (
        "pick_from_",
        "grasp_from_",
        "place_",
        "put_",
        "drop_",
        "fold_on_",
        "scrunch_on_",
        "spread_on_",
        "pull_from_",
        "remove_",
    )
    return action in contract.stack_action_names or action in contract.unstack_action_names or action.startswith(prefixes)


def _plan_relevant_objects(
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> Set[str]:
    result: Set[str] = set()
    for step in plan:
        if not _looks_physical(step.action, contract):
            continue
        if len(step.arguments) >= 2:
            result.add(step.arguments[1])
        if len(step.arguments) >= 3:
            result.add(step.arguments[2])
    return result


def _goal_subjects(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Set[str]:
    result = set()
    for atom in problem.goal:
        rule = contract.location_predicates.get(atom.predicate)
        if rule is not None and len(atom.arguments) == rule.arity:
            result.add(atom.arguments[rule.subject_argument])
            if rule.mode != "held" and rule.target_argument is not None:
                result.add(atom.arguments[rule.target_argument])
    return result


def _step_issue(
    *,
    code: str,
    verdict: IssueVerdict,
    explanation: str,
    step_index: int,
    step: PlanStep,
    subjects: Iterable[str] = (),
    evidence: Iterable[str] = (),
) -> GraphCertificateIssue:
    return _issue(
        code=code,
        verdict=verdict,
        phase="plan_replay",
        explanation=explanation,
        subjects=subjects,
        evidence=evidence,
        step_index=step_index,
        action=step.canonical(),
    )


def _stack_context_issue(
    *,
    target: str,
    step_index: int,
    step: PlanStep,
    state: _ReplayState,
    contract: PhysicalSemanticContract,
) -> Optional[GraphCertificateIssue]:
    """Prove that a generic stack target reaches the contracted table root."""

    allowed = set(contract.stackable_context_predicates)
    excluded_types = set(contract.generic_stack_excluded_target_types)
    current = target
    visited: Set[str] = set()
    evidence: List[str] = []
    while True:
        if current in visited:
            return _step_issue(
                code="stack_target_outside_stack_context",
                verdict="FAIL",
                explanation="The stack target's support chain is cyclic.",
                step_index=step_index,
                step=step,
                subjects=[target, current],
                evidence=evidence,
            )
        visited.add(current)
        if current in state.unknown_locations:
            return _step_issue(
                code="stack_target_context_unknown",
                verdict="UNKNOWN",
                explanation="The stack target's current support chain is unknown.",
                step_index=step_index,
                step=step,
                subjects=[target, current],
                evidence=evidence,
            )
        edge = state.edges.get(current)
        if edge is None:
            return _step_issue(
                code="stack_target_context_unknown",
                verdict="UNKNOWN",
                explanation=("The stack target's support chain does not have a known table-root edge."),
                step_index=step_index,
                step=step,
                subjects=[target, current],
                evidence=evidence,
            )
        evidence.append(edge.canonical())
        if edge.predicate == contract.stack_root_predicate:
            return None
        if edge.predicate not in allowed:
            return _step_issue(
                code="stack_target_outside_stack_context",
                verdict="FAIL",
                explanation=(f"The stack target is in {edge.predicate}, outside the contracted stack context."),
                step_index=step_index,
                step=step,
                subjects=[target, current, edge.parent],
                evidence=evidence,
            )
        parent_types = state.object_types.get(edge.parent, set())
        if parent_types.intersection(excluded_types):
            return _step_issue(
                code="stack_target_outside_stack_context",
                verdict="FAIL",
                explanation=("A generic stack bridge points to a fixture that is excluded as a stack support."),
                step_index=step_index,
                step=step,
                subjects=[target, current, edge.parent],
                evidence=evidence,
            )
        current = edge.parent


def _pickup(
    *,
    step_index: int,
    step: PlanStep,
    state: _ReplayState,
    contract: PhysicalSemanticContract,
) -> List[GraphCertificateIssue]:
    issues: List[GraphCertificateIssue] = []
    if len(step.arguments) < 2:
        return [
            _step_issue(
                code="malformed_physical_action",
                verdict="FAIL",
                explanation="A pickup action does not identify its robot and subject.",
                step_index=step_index,
                step=step,
            )
        ]
    robot, subject = step.arguments[:2]
    stable_types = set(contract.stable_root_type_predicates)
    subject_types = state.object_types.get(subject, set())
    if subject_types.intersection(stable_types):
        return [
            _step_issue(
                code="move_stable_root",
                verdict="FAIL",
                explanation=("The plan attempts to pick up an object typed as a stable physical root."),
                step_index=step_index,
                step=step,
                subjects=[subject],
                evidence=[f"subject_types={sorted(subject_types)}"],
            )
        ]
    relation = _source_relation(step.action, contract)
    if relation is None:
        state.unknown_locations.add(subject)
        return [
            _step_issue(
                code="unsupported_physical_action",
                verdict="UNKNOWN",
                explanation="The contract cannot project this physical action.",
                step_index=step_index,
                step=step,
                subjects=[subject],
            )
        ]
    rule = contract.location_predicates[relation]
    expected_parent = FLOOR_ROOT
    if rule.target_argument is not None:
        if len(step.arguments) < 3:
            return [
                _step_issue(
                    code="malformed_physical_action",
                    verdict="FAIL",
                    explanation="A pickup action omits its expected source parent.",
                    step_index=step_index,
                    step=step,
                    subjects=[subject],
                )
            ]
        expected_parent = step.arguments[2]

    if step.action in contract.unstack_action_names:
        excluded = set(contract.generic_stack_excluded_target_types)
        parent_types = state.object_types.get(expected_parent, set())
        forbidden_parent_types = parent_types.intersection(excluded)
        if forbidden_parent_types and not forbidden_parent_types.issubset(contract.generic_support_fallback_types):
            issues.append(
                _step_issue(
                    code="forbidden_unstack_parent_type",
                    verdict="FAIL",
                    explanation=(
                        "The generic unstack action uses a typed fixture even "
                        "though the domain provides a fixture-specific direct-"
                        "support relation."
                    ),
                    step_index=step_index,
                    step=step,
                    subjects=[subject, expected_parent],
                    evidence=[
                        f"parent_types={sorted(parent_types)}",
                    ],
                )
            )

    children = [edge for edge in state.children(subject) if edge.mode in {"direct_support", "inside"}]
    if children:
        issues.append(
            _step_issue(
                code="move_parent_with_physical_children",
                verdict="FAIL",
                explanation="The plan moves an object while it still has physical children.",
                step_index=step_index,
                step=step,
                subjects=[subject, *sorted(edge.child for edge in children)],
                evidence=[edge.canonical() for edge in children],
            )
        )

    actual = state.edges.get(subject)
    if subject in state.unknown_locations:
        issues.append(
            _step_issue(
                code="pickup_source_unknown",
                verdict="UNKNOWN",
                explanation="The pickup source cannot be checked because location evidence is incomplete.",
                step_index=step_index,
                step=step,
                subjects=[subject, expected_parent],
            )
        )
        return issues
    if actual is None or (actual.predicate != relation or actual.parent != expected_parent):
        issues.append(
            _step_issue(
                code="pickup_source_mismatch",
                verdict="FAIL",
                explanation="The action source disagrees with the current directed edge.",
                step_index=step_index,
                step=step,
                subjects=[subject, expected_parent],
                evidence=[] if actual is None else [actual.canonical()],
            )
        )
        return issues

    held = [edge for edge in state.children(robot) if edge.mode == "held" and edge.child != subject]
    if held:
        issues.append(
            _step_issue(
                code="hand_capacity_exceeded",
                verdict="FAIL",
                explanation="The pickup uses a hand that already holds another object.",
                step_index=step_index,
                step=step,
                subjects=[robot, *sorted(edge.child for edge in held)],
                evidence=[edge.canonical() for edge in held],
            )
        )
        return issues
    del state.edges[subject]
    state.edges[subject] = PhysicalGraphEdge(
        child=subject,
        parent=robot,
        predicate="holding",
        mode="held",
    )
    return issues


def _placement(
    *,
    step_index: int,
    step: PlanStep,
    state: _ReplayState,
    contract: PhysicalSemanticContract,
) -> List[GraphCertificateIssue]:
    if len(step.arguments) < 3:
        return [
            _step_issue(
                code="malformed_physical_action",
                verdict="FAIL",
                explanation="A placement action omits its robot, subject, or target.",
                step_index=step_index,
                step=step,
            )
        ]
    robot, subject, target = step.arguments[:3]
    relation = _destination_relation(step.action, target, state, contract)
    if relation is None:
        state.edges.pop(subject, None)
        state.unknown_locations.add(subject)
        return [
            _step_issue(
                code="unsupported_physical_action",
                verdict="UNKNOWN",
                explanation="The contract cannot project this placement action.",
                step_index=step_index,
                step=step,
                subjects=[subject, target],
            )
        ]
    if target not in state.objects:
        return [
            _step_issue(
                code="unknown_action_target",
                verdict="FAIL",
                explanation="The placement target is outside the object roster.",
                step_index=step_index,
                step=step,
                subjects=[subject, target],
            )
        ]
    rule = contract.location_predicates[relation]
    allowed = set(rule.allowed_target_types)
    observed = state.object_types.get(target, set())
    type_issue: Optional[GraphCertificateIssue] = None
    if allowed and not observed.intersection(allowed):
        verdict: IssueVerdict = "FAIL" if observed else "UNKNOWN"
        type_issue = _step_issue(
            code=("placement_target_type_mismatch" if verdict == "FAIL" else "placement_target_type_unknown"),
            verdict=verdict,
            explanation=(f"{relation} requires target type in {sorted(allowed)}, but observed types are {sorted(observed)}."),
            step_index=step_index,
            step=step,
            subjects=[subject, target],
        )
    actual = state.edges.get(subject)
    if subject in state.unknown_locations:
        source_issue = [
            _step_issue(
                code="placement_source_unknown",
                verdict="UNKNOWN",
                explanation="Whether the robot holds the placed object is unknown.",
                step_index=step_index,
                step=step,
                subjects=[robot, subject],
            )
        ]
        return ([type_issue] if type_issue is not None else []) + source_issue
    if actual is None or actual.mode != "held" or actual.parent != robot:
        source_issue = [
            _step_issue(
                code="placement_source_mismatch",
                verdict="FAIL",
                explanation="The placement source is not the robot's hand.",
                step_index=step_index,
                step=step,
                subjects=[robot, subject],
                evidence=[] if actual is None else [actual.canonical()],
            )
        ]
        return ([type_issue] if type_issue is not None else []) + source_issue

    issues: List[GraphCertificateIssue] = [type_issue] if type_issue is not None else []
    if step.action in contract.stack_action_names:
        context_issue = _stack_context_issue(
            target=target,
            step_index=step_index,
            step=step,
            state=state,
            contract=contract,
        )
        if context_issue is not None:
            issues.append(context_issue)
        excluded = set(contract.generic_stack_excluded_target_types)
        subject_types = state.object_types.get(subject, set())
        target_types = state.object_types.get(target, set())
        if subject_types.intersection(excluded):
            issues.append(
                _step_issue(
                    code="forbidden_stack_subject_type",
                    verdict="FAIL",
                    explanation=("The generic stack action moves an excluded fixture type as its stack subject."),
                    step_index=step_index,
                    step=step,
                    subjects=[subject, target],
                    evidence=[f"subject_types={sorted(subject_types)}"],
                )
            )
        if target_types.intersection(excluded):
            issues.append(
                _step_issue(
                    code="forbidden_stack_target_type",
                    verdict="FAIL",
                    explanation="The generic stack action targets an excluded fixture type.",
                    step_index=step_index,
                    step=step,
                    subjects=[subject, target],
                )
            )
        occupying = [edge for edge in state.children(target) if edge.mode == "direct_support"]
        if occupying:
            issues.append(
                _step_issue(
                    code="stack_onto_occupied_support",
                    verdict="FAIL",
                    explanation="The stack target already directly supports another object.",
                    step_index=step_index,
                    step=step,
                    subjects=[target, *sorted(edge.child for edge in occupying)],
                    evidence=[edge.canonical() for edge in occupying],
                )
            )

    del state.edges[subject]
    state.edges[subject] = PhysicalGraphEdge(
        child=subject,
        parent=target,
        predicate=relation,
        mode=contract.location_predicates[relation].mode,
    )
    cycle = next(
        (cycle for cycle in _find_cycles(state.edges) if subject in cycle),
        None,
    )
    if cycle is not None:
        issues.append(
            _step_issue(
                code="plan_creates_physical_cycle",
                verdict="FAIL",
                explanation="The placement creates a child-to-parent cycle.",
                step_index=step_index,
                step=step,
                subjects=cycle,
            )
        )
    return issues


def _remove_lid(
    *,
    step_index: int,
    step: PlanStep,
    state: _ReplayState,
    contract: PhysicalSemanticContract,
) -> List[GraphCertificateIssue]:
    """Replay ``remove_lid`` as a checked, non-holding edge deletion.

    The domain action removes ``(on lid pot)`` but does not establish a new
    location or a ``holding`` fact for the lid.  Keeping that distinction here
    avoids inventing a hand state that is absent from the symbolic action.
    """

    expected_arity = 3
    if len(step.arguments) != expected_arity:
        return [
            _step_issue(
                code="malformed_remove_lid_action",
                verdict="FAIL",
                explanation=("remove_lid must identify exactly one robot, lid, and pot."),
                step_index=step_index,
                step=step,
                subjects=list(step.arguments),
                evidence=[
                    f"expected_arity={expected_arity}",
                    f"actual_arity={len(step.arguments)}",
                ],
            )
        ]

    robot, lid, pot = step.arguments
    unknown_objects = [object_id for object_id in (robot, lid, pot) if object_id not in state.objects]
    if unknown_objects:
        return [
            _step_issue(
                code="unknown_remove_lid_object",
                verdict="FAIL",
                explanation=("remove_lid names an object outside the problem roster."),
                step_index=step_index,
                step=step,
                subjects=unknown_objects,
            )
        ]

    expected_relation = contract.stack_bridge_predicate
    expected_edge = f"({expected_relation} {lid} {pot})"
    if lid in state.unknown_locations:
        return [
            _step_issue(
                code="remove_lid_source_unknown",
                verdict="UNKNOWN",
                explanation=(
                    "The lid's direct physical parent is missing or ambiguous, so the requested pot cannot be verified."
                ),
                step_index=step_index,
                step=step,
                subjects=[lid, pot],
                evidence=[expected_edge],
            )
        ]

    actual = state.edges.get(lid)
    if actual is None or actual.predicate != expected_relation or actual.parent != pot or actual.mode != "direct_support":
        return [
            _step_issue(
                code="remove_lid_source_mismatch",
                verdict="FAIL",
                explanation=("remove_lid requires the lid to be directly on the specified pot."),
                step_index=step_index,
                step=step,
                subjects=[lid, pot],
                evidence=[
                    expected_edge,
                    "<no current edge>" if actual is None else actual.canonical(),
                ],
            )
        ]

    del state.edges[lid]
    return []


def _replay_plan(
    *,
    plan: Sequence[PlanStep],
    state: _ReplayState,
    contract: PhysicalSemanticContract,
) -> List[GraphCertificateIssue]:
    issues: List[GraphCertificateIssue] = []
    for step_index, step in enumerate(plan):
        if step.action == "remove_lid":
            issues.extend(
                _remove_lid(
                    step_index=step_index,
                    step=step,
                    state=state,
                    contract=contract,
                )
            )
            continue
        source = _source_relation(step.action, contract)
        if source is not None or step.action.startswith(("pick_from_", "grasp_from_")):
            issues.extend(
                _pickup(
                    step_index=step_index,
                    step=step,
                    state=state,
                    contract=contract,
                )
            )
            continue
        target = step.arguments[2] if len(step.arguments) >= 3 else ""
        destination = _destination_relation(step.action, target, state, contract)
        if destination is not None or step.action.startswith(
            (
                "place_",
                "put_",
                "drop_",
                "fold_on_",
                "scrunch_on_",
                "spread_on_",
            )
        ):
            issues.extend(
                _placement(
                    step_index=step_index,
                    step=step,
                    state=state,
                    contract=contract,
                )
            )
            continue
        if _looks_physical(step.action, contract):
            subject = step.arguments[1] if len(step.arguments) >= 2 else None
            if subject is not None:
                state.edges.pop(subject, None)
                state.unknown_locations.add(subject)
            issues.append(
                _step_issue(
                    code="unsupported_physical_action",
                    verdict="UNKNOWN",
                    explanation="The action may alter a physical edge but has no graph projection.",
                    step_index=step_index,
                    step=step,
                    subjects=[] if subject is None else [subject],
                )
            )
    return issues


def _goal_certificate(
    *,
    problem: ProblemView,
    state: _ReplayState,
    contract: PhysicalSemanticContract,
) -> Tuple[List[GraphCertificateIssue], int, int]:
    issues: List[GraphCertificateIssue] = []
    checked = 0
    ignored = 0
    for atom in problem.goal:
        rule = contract.location_predicates.get(atom.predicate)
        if rule is None:
            ignored += 1
            continue
        checked += 1
        expected = _edge_from_atom(atom, rule)
        if expected is None:
            issues.append(
                _issue(
                    code="malformed_physical_goal",
                    verdict="FAIL",
                    phase="goal_subgraph",
                    explanation="A physical goal atom has the wrong arity.",
                    evidence=[atom.canonical()],
                )
            )
            continue
        if expected.child in state.unknown_locations:
            issues.append(
                _issue(
                    code="goal_edge_unknown",
                    verdict="UNKNOWN",
                    phase="goal_subgraph",
                    explanation="The final parent of a goal object is not known.",
                    subjects=[expected.child, expected.parent],
                    evidence=[atom.canonical()],
                )
            )
            continue
        actual = state.edges.get(expected.child)
        matches = actual == expected
        satisfied = not matches if atom.negated else matches
        if satisfied:
            continue
        issues.append(
            _issue(
                code="final_goal_edge_mismatch",
                verdict="FAIL",
                phase="goal_subgraph",
                explanation="The replayed final graph does not contain the required goal edge.",
                subjects=[expected.child, expected.parent],
                evidence=[
                    atom.canonical(),
                    "<no final edge>" if actual is None else actual.canonical(),
                ],
            )
        )
    return issues, checked, ignored


def certify_graph_plan(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> GraphPlanCertificate:
    """Build and verify a three-valued physical graph/plan certificate."""

    initial_graph = build_typed_physical_graph(problem, contract)
    required = _plan_relevant_objects(plan, contract).union(_goal_subjects(problem, contract))
    initial_issues, unknown_locations = _initial_graph_issues(
        snapshot=initial_graph,
        contract=contract,
        required_subjects=required,
    )
    initial_graph = initial_graph.model_copy(update={"unknown_locations": sorted(unknown_locations)})
    state = _ReplayState(
        snapshot=initial_graph,
        unknown_locations=unknown_locations,
    )
    replay_issues = _replay_plan(
        plan=plan,
        state=state,
        contract=contract,
    )
    goal_issues, checked_goals, ignored_goals = _goal_certificate(
        problem=problem,
        state=state,
        contract=contract,
    )
    initial_phase = GraphCertificatePhase(
        status=_status(initial_issues),
        issues=initial_issues,
    )
    replay_phase = GraphCertificatePhase(
        status=_status(replay_issues),
        issues=replay_issues,
    )
    goal_phase = GraphCertificatePhase(
        status=_status(goal_issues),
        issues=goal_issues,
    )
    phase_statuses = [
        initial_phase.status,
        replay_phase.status,
        goal_phase.status,
    ]
    overall: CertificateStatus = "PASS"
    if "FAIL" in phase_statuses:
        overall = "FAIL"
    elif "UNKNOWN" in phase_statuses:
        overall = "UNKNOWN"
    return GraphPlanCertificate(
        schema_version="unidomain-graph-plan-certificate-v1",
        status=overall,
        initial_graph=initial_graph,
        final_graph=state.snapshot(initial_graph),
        initial=initial_phase,
        replay=replay_phase,
        goal=goal_phase,
        checked_step_count=len(plan),
        checked_goal_edge_count=checked_goals,
        ignored_nonphysical_goal_count=ignored_goals,
    )


__all__ = [
    "FLOOR_ROOT",
    "GraphCertificateIssue",
    "GraphCertificatePhase",
    "GraphPlanCertificate",
    "PhysicalGraphEdge",
    "PhysicalGraphSnapshot",
    "build_typed_physical_graph",
    "certify_graph_plan",
]
