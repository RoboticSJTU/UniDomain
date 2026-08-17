"""Verification-gated routing for selective online-plan repair.

The gate never uses task IDs or gold states.  It combines three independent
signals:

* a directed physical-graph and plan-replay certificate;
* a deterministic certificate for explicitly ordered stack instructions; and
* agreement between the two UniDomain perception passes when the first pass is
  retained by the online pipeline.

Only the component that fails a certificate is opened for repair.  A passing
component is locked, and a visual reviewer receives only the connected physical
slice that contains the disputed entities.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import Field, model_validator

from physemrepair.graph_verifier import (
    GraphPlanCertificate,
    PhysicalGraphEdge,
    build_typed_physical_graph,
    certify_graph_plan,
)
from physemrepair.instruction_goal_verifier import (
    InstructionGoalVerification,
    verify_instruction_goal,
)
from physemrepair.models import Atom, PlanStep, ProblemView, StrictModel
from physemrepair.ordered_goal_verifier import (
    OrderedGoalVerification,
    verify_ordered_goal,
)
from physemrepair.physical_contract import PhysicalSemanticContract
from physemrepair.support_projection import (
    project_immediate_supports,
)

GateRoute = Literal[
    "passthrough",
    "passthrough_unverified",
    "deterministic_goal_repair",
    "replan_only",
    "targeted_physical_review",
    "targeted_goal_review",
    "targeted_joint_review",
    "blocked_invalid_artifact",
]
PerceptionAgreementStatus = Literal[
    "AGREE",
    "DISAGREE",
    "UNKNOWN",
    "NOT_PROVIDED",
    "NOT_APPLICABLE",
]

_VISUAL_ATTRIBUTES = {
    "black",
    "blue",
    "brown",
    "darkgreen",
    "gold",
    "gray",
    "green",
    "grey",
    "left",
    "orange",
    "pink",
    "purple",
    "red",
    "right",
    "silver",
    "teal",
    "white",
    "yellow",
}
_VISUAL_CATEGORIES = {
    "block",
    "book",
    "bowl",
    "box",
    "cup",
    "drawer",
    "plate",
    "rack",
}
_VISUAL_REFERENCE = re.compile(
    r"\b(?P<attribute>"
    + "|".join(sorted(_VISUAL_ATTRIBUTES))
    + r")\s+(?P<category>"
    + "|".join(sorted(_VISUAL_CATEGORIES))
    + r")s?\b",
    flags=re.IGNORECASE,
)


class PerceptionAgreement(StrictModel):
    """Agreement certificate over task-critical child-to-parent edges."""

    status: PerceptionAgreementStatus
    critical_subjects: List[str] = Field(default_factory=list)
    agreed_subjects: List[str] = Field(default_factory=list)
    disagreement_subjects: List[str] = Field(default_factory=list)
    missing_subjects: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class SelectiveRepairDecision(StrictModel):
    """Auditable gate decision made before any extra model call."""

    schema_version: Literal["unidomain-selective-repair-gate-v1"]
    route: GateRoute
    graph_certificate: GraphPlanCertificate
    ordered_goal_certificate: OrderedGoalVerification
    instruction_goal_certificate: InstructionGoalVerification
    perception_agreement: PerceptionAgreement
    projected_graph_certificate: Optional[GraphPlanCertificate] = None
    physical_subjects: List[str] = Field(default_factory=list)
    extra_vlm_stages: List[Literal["goal_review", "physical_review"]] = Field(default_factory=list)
    deterministic_initial: Optional[List[Atom]] = None
    deterministic_goal: Optional[List[Atom]] = None
    support_projection_changes: List[str] = Field(default_factory=list)
    locked_components: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_route_contract(self) -> "SelectiveRepairDecision":
        expected_stages = {
            "passthrough": [],
            "passthrough_unverified": [],
            "deterministic_goal_repair": [],
            "replan_only": [],
            "targeted_physical_review": ["physical_review"],
            "targeted_goal_review": ["goal_review"],
            "targeted_joint_review": ["goal_review", "physical_review"],
            "blocked_invalid_artifact": [],
        }[self.route]
        if self.extra_vlm_stages != expected_stages:
            raise ValueError(f"Route {self.route!r} requires extra_vlm_stages {expected_stages!r}")

        physical_route = self.route in {
            "targeted_physical_review",
            "targeted_joint_review",
        }
        if physical_route != bool(self.physical_subjects):
            raise ValueError("Physical review routes require a non-empty subject slice, and all other routes forbid one")
        if self.physical_subjects != sorted(set(self.physical_subjects)):
            raise ValueError("physical_subjects must be unique and canonically sorted")

        projection_fields = (
            self.deterministic_initial is not None,
            self.projected_graph_certificate is not None,
            bool(self.support_projection_changes),
        )
        if len(set(projection_fields)) != 1:
            raise ValueError(
                "deterministic_initial, projected_graph_certificate, and support_projection_changes must be present together"
            )
        if self.projected_graph_certificate is not None:
            if self.projected_graph_certificate.initial.status != "PASS":
                raise ValueError("A deterministic support projection must repair the initial graph completely")
            if self.route in {
                "passthrough",
                "passthrough_unverified",
                "blocked_invalid_artifact",
            }:
                raise ValueError(f"Route {self.route!r} cannot carry a deterministic initial")

        if self.route == "deterministic_goal_repair":
            if self.deterministic_goal is None:
                raise ValueError("Deterministic goal repair needs a compiled goal")
        elif (
            self.route
            in {
                "passthrough",
                "passthrough_unverified",
                "replan_only",
            }
            and self.deterministic_goal is not None
        ):
            raise ValueError(f"Route {self.route!r} cannot carry a deterministic goal")

        if self.route in {"passthrough", "passthrough_unverified"}:
            expected_locks = [
                "initial_state",
                "goal_state",
                "released_plan",
            ]
        elif self.route == "replan_only":
            expected_locks = ["initial_state", "goal_state"]
        elif self.route in {
            "deterministic_goal_repair",
            "targeted_goal_review",
        }:
            expected_locks = ["initial_state"]
        elif self.route == "targeted_physical_review":
            expected_locks = ["unreviewed_initial_state"]
            if self.deterministic_goal is None:
                expected_locks.append("goal_state")
        elif self.route == "targeted_joint_review":
            expected_locks = ["unreviewed_initial_state"]
        else:
            expected_locks = ["goal_state", "released_plan"]
        if self.locked_components != expected_locks:
            raise ValueError(f"Route {self.route!r} requires locked_components {expected_locks!r}")

        if self.route == "passthrough" and self.graph_certificate.status != "PASS":
            raise ValueError("passthrough requires a PASS graph certificate")
        if self.route == "passthrough_unverified" and self.graph_certificate.status != "UNKNOWN":
            raise ValueError("passthrough_unverified requires an UNKNOWN graph certificate")
        if self.route == "blocked_invalid_artifact" and self.graph_certificate.status == "PASS":
            raise ValueError("blocked_invalid_artifact cannot carry a PASS graph certificate")
        return self

    @property
    def extra_vlm_call_count(self) -> int:
        return len(self.extra_vlm_stages)

    @property
    def plan_only_visual_exemption_proven(self) -> bool:
        """Whether this route introduces no new visual state assertion.

        A replanned action sequence does not need a second visual veto when the
        initial state and goal are locked, the initial physical graph is valid,
        and both ordinary perception passes agree on the complete causal
        subject set.  Deterministic state projection is deliberately excluded:
        even a certified projection changes the released visual state.
        """

        return (
            self.route == "replan_only"
            and self.locked_components == ["initial_state", "goal_state"]
            and self.deterministic_initial is None
            and self.deterministic_goal is None
            and self.graph_certificate.initial.status == "PASS"
            and self.perception_agreement.status == "AGREE"
        )

    @property
    def coverage_only_passthrough_exemption_proven(self) -> bool:
        """Whether UNKNOWN is solely an auxiliary-verifier coverage gap."""

        return (
            self.route == "passthrough_unverified"
            and self.locked_components == ["initial_state", "goal_state", "released_plan"]
            and self.graph_certificate.status == "UNKNOWN"
            and _only_verifier_coverage_unknown(self.graph_certificate)
        )


def _is_physical_action(
    step: PlanStep,
    contract: PhysicalSemanticContract,
) -> bool:
    return (
        step.action in contract.stack_action_names
        or step.action in contract.unstack_action_names
        or step.action.startswith(
            (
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
        )
    )


def _critical_subjects(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> Set[str]:
    """Return objects whose direct parent can change plan executability."""

    subjects = {step.arguments[1] for step in plan if len(step.arguments) >= 2 and _is_physical_action(step, contract)}
    for atom in problem.goal:
        rule = contract.location_predicates.get(atom.predicate)
        if rule is not None and not atom.negated and len(atom.arguments) == rule.arity:
            subjects.add(atom.arguments[rule.subject_argument])
    subjects.update(_stationary_support_anchors(plan))
    if not plan:
        # With no released plan there are no action arguments from which to
        # recover passive supports.  A movable goal parent can nevertheless be
        # an achiever-action precondition: for ``on_plate(egg, plate)`` the
        # plate's own direct parent determines which put action is executable.
        # Include only parents that themselves have a physical location.  This
        # excludes fixed fixtures such as tables/racks while remaining generic
        # across plates, bowls, cups, blocks, and other movable containers.
        subjects.update(
            _movable_goal_support_anchors(
                problem=problem,
                contract=contract,
            )
        )
    return subjects


def _movable_goal_support_anchors(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Set[str]:
    """Return located, non-root parents of positive physical goals.

    These objects are not necessarily moved by the eventual plan, but their
    own location selects an action schema (for example ``put_on_plate`` from a
    table versus a rack).  Requiring an observed location edge prevents fixed
    goal fixtures from being opened as mutable review subjects.
    """

    snapshot = build_typed_physical_graph(problem, contract)
    located = {edge.child for edge in snapshot.edges}
    stable_types = set(contract.stable_root_type_predicates)
    stable_roots = {
        object_id for object_id, object_types in snapshot.object_types.items() if set(object_types).intersection(stable_types)
    }
    anchors: Set[str] = set()
    for atom in problem.goal:
        rule = contract.location_predicates.get(atom.predicate)
        if (
            rule is None
            or atom.negated
            or rule.mode == "held"
            or rule.target_argument is None
            or len(atom.arguments) != rule.arity
        ):
            continue
        subject = atom.arguments[rule.subject_argument]
        target = atom.arguments[rule.target_argument]
        if target != subject and target in located and target not in stable_roots:
            anchors.add(target)
    return anchors


def _stationary_support_anchors(plan: Sequence[PlanStep]) -> Set[str]:
    """Find movable supports whose own location is an action precondition.

    UniDomain actions such as ``put_on_plate(r, x, plate, table)`` and
    ``put_in_bowl(r, x, bowl, table)`` rely on the third argument being directly
    on the fourth argument.  The supported object is not moved first, so a
    macro-vs-direct support perception error can otherwise remain internally
    self-consistent.  This semantic rule is action-shaped and contains no task
    names or object identities.
    """

    anchors: Set[str] = set()
    moved: Set[str] = set()
    for step in plan:
        if len(step.arguments) >= 2 and (
            step.action.startswith(("pick_from_", "grasp_from_")) or step.action.startswith(("place_", "put_", "drop_"))
        ):
            subject = step.arguments[1]
        else:
            subject = None
        if len(step.arguments) >= 4 and step.action.startswith(("put_on_", "put_in_", "pour_into_")):
            anchor = step.arguments[2]
            if anchor not in moved:
                anchors.add(anchor)
        if subject is not None:
            moved.add(subject)
    return anchors


def _unique_edges(
    edges: Iterable[PhysicalGraphEdge],
    object_aliases: Optional[Dict[str, str]] = None,
) -> Dict[str, Optional[Tuple[str, str, str]]]:
    aliases = {} if object_aliases is None else object_aliases
    grouped: Dict[str, Set[Tuple[str, str, str]]] = defaultdict(set)
    for edge in edges:
        child = aliases.get(edge.child, edge.child)
        parent = aliases.get(edge.parent, edge.parent)
        grouped[child].add((edge.predicate, parent, edge.mode))
    return {child: next(iter(options)) if len(options) == 1 else None for child, options in grouped.items()}


def _object_alias_descriptor(
    *,
    object_id: str,
    object_types: Set[str],
    include_numbers: bool,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Build an order-insensitive object descriptor for transparent aliases."""

    identifier_tokens = re.findall(r"[a-z]+|\d+", object_id.casefold())
    type_tokens = {token for type_name in object_types for token in re.findall(r"[a-z]+|\d+", type_name.casefold())}
    semantic_tokens = sorted(
        {token for token in identifier_tokens if not token.isdigit()} | {token for token in type_tokens if not token.isdigit()}
    )
    numbers = tuple(token for token in identifier_tokens if token.isdigit()) if include_numbers else ()
    return tuple(semantic_tokens), numbers


def _align_first_pass_objects(
    *,
    first_problem: ProblemView,
    final_problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, str]:
    """Return a conservative one-to-one first-pass to final-pass ID map.

    Exact IDs are bound first.  Remaining IDs may match only through a unique
    order-insensitive semantic signature, first preserving numeric suffixes
    and then relaxing them.  The latter covers transparent aliases such as
    ``spoon1``/``spoon`` while refusing to guess between multiple bowls.
    """

    first_types = _types_by_object(first_problem, contract)
    final_types = _types_by_object(final_problem, contract)
    first_remaining = set(first_problem.objects)
    final_remaining = set(final_problem.objects)
    mapping: Dict[str, str] = {}

    for object_id in sorted(first_remaining & final_remaining):
        mapping[object_id] = object_id
    first_remaining.difference_update(mapping)
    final_remaining.difference_update(mapping.values())

    # BlockWorld commonly alternates between ``1`` and ``block1``.  A numeric
    # identity is safe only when it forms a unique one-to-one match among the
    # remaining roster entries.
    first_numbers: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    final_numbers: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    for object_id in sorted(first_remaining):
        numbers = tuple(re.findall(r"\d+", object_id.casefold()))
        if numbers:
            first_numbers[numbers].append(object_id)
    for object_id in sorted(final_remaining):
        numbers = tuple(re.findall(r"\d+", object_id.casefold()))
        if numbers:
            final_numbers[numbers].append(object_id)
    numeric_matches = {
        first_ids[0]: final_numbers[numbers][0]
        for numbers, first_ids in first_numbers.items()
        if (len(first_ids) == 1 and len(final_numbers.get(numbers, [])) == 1)
    }
    mapping.update(numeric_matches)
    first_remaining.difference_update(numeric_matches)
    final_remaining.difference_update(numeric_matches.values())

    for include_numbers in (True, False):
        first_groups: Dict[
            Tuple[Tuple[str, ...], Tuple[str, ...]],
            List[str],
        ] = defaultdict(list)
        final_groups: Dict[
            Tuple[Tuple[str, ...], Tuple[str, ...]],
            List[str],
        ] = defaultdict(list)
        for object_id in sorted(first_remaining):
            descriptor = _object_alias_descriptor(
                object_id=object_id,
                object_types=first_types.get(object_id, set()),
                include_numbers=include_numbers,
            )
            first_groups[descriptor].append(object_id)
        for object_id in sorted(final_remaining):
            descriptor = _object_alias_descriptor(
                object_id=object_id,
                object_types=final_types.get(object_id, set()),
                include_numbers=include_numbers,
            )
            final_groups[descriptor].append(object_id)

        new_matches = {
            first_ids[0]: final_groups[descriptor][0]
            for descriptor, first_ids in first_groups.items()
            if (descriptor[0] and len(first_ids) == 1 and len(final_groups.get(descriptor, [])) == 1)
        }
        mapping.update(new_matches)
        first_remaining.difference_update(new_matches)
        final_remaining.difference_update(new_matches.values())

    return mapping


def compare_perception_passes(
    *,
    final_problem: ProblemView,
    first_pass_problem: Optional[ProblemView],
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> PerceptionAgreement:
    """Compare the two normal UniDomain VLM passes on task-critical edges."""

    critical = sorted(
        _critical_subjects(
            problem=final_problem,
            plan=plan,
            contract=contract,
        )
    )
    if not critical:
        return PerceptionAgreement(
            status="NOT_APPLICABLE",
            reasons=["the task has no contracted physical subject"],
        )
    if first_pass_problem is None:
        return PerceptionAgreement(
            status="NOT_PROVIDED",
            critical_subjects=critical,
            reasons=["the released artifact does not retain the first UniDomain filter-pass problem"],
        )

    aliases = _align_first_pass_objects(
        first_problem=first_pass_problem,
        final_problem=final_problem,
        contract=contract,
    )
    first = _unique_edges(
        build_typed_physical_graph(first_pass_problem, contract).edges,
        object_aliases=aliases,
    )
    final = _unique_edges(build_typed_physical_graph(final_problem, contract).edges)
    agreed: List[str] = []
    disagreed: List[str] = []
    missing: List[str] = []
    for subject in critical:
        if subject not in first or subject not in final:
            missing.append(subject)
        elif first[subject] is None or final[subject] is None:
            disagreed.append(subject)
        elif first[subject] == final[subject]:
            agreed.append(subject)
        else:
            disagreed.append(subject)

    if disagreed:
        status: PerceptionAgreementStatus = "DISAGREE"
    elif missing:
        status = "UNKNOWN"
    else:
        status = "AGREE"
    reasons = []
    renamed = sorted(f"{source} -> {target}" for source, target in aliases.items() if source != target)
    if renamed:
        reasons.append("uniquely aligned transparent object aliases: " + ", ".join(renamed))
    if disagreed:
        reasons.append("the two normal UniDomain passes disagree on direct parents: " + ", ".join(disagreed))
    if missing:
        reasons.append("a critical edge is absent from at least one perception pass: " + ", ".join(missing))
    if status == "AGREE":
        reasons.append("both normal UniDomain passes agree on every critical edge")
    return PerceptionAgreement(
        status=status,
        critical_subjects=critical,
        agreed_subjects=agreed,
        disagreement_subjects=disagreed,
        missing_subjects=missing,
        reasons=reasons,
    )


def _types_by_object(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    result = {object_id: set() for object_id in problem.objects}
    for atom in problem.init:
        if (
            not atom.negated
            and len(atom.arguments) == 1
            and atom.arguments[0] in result
            and atom.predicate in contract.known_type_predicates
        ):
            result[atom.arguments[0]].add(atom.predicate)
    return result


def _identity_grounding_uncertainties(
    *,
    instruction: str,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> List[str]:
    """Find visual references that cannot be uniquely grounded symbolically."""

    types = _types_by_object(problem, contract)
    reasons: List[str] = []
    for match in _VISUAL_REFERENCE.finditer(instruction):
        attribute = match.group("attribute").casefold()
        category = match.group("category").casefold()
        candidates = []
        exact = []
        for object_id in problem.objects:
            identifier_tokens = {
                token
                for token in re.split(
                    r"[^a-z0-9]+",
                    object_id.casefold(),
                )
                if token
            }
            category_match = (
                category in types.get(object_id, set())
                or category in identifier_tokens
                or object_id.casefold().startswith(category)
            )
            if not category_match:
                continue
            candidates.append(object_id)
            if attribute in identifier_tokens:
                exact.append(object_id)
        # A single category object is uniquely grounded even when its symbolic
        # ID omits the visible attribute.  With several candidates, exactly one
        # symbolic attribute match is required to avoid another visual query.
        if len(candidates) == 1 or len(exact) == 1:
            continue
        reasons.append(
            f"visual reference {match.group(0)!r} is not uniquely grounded: "
            f"candidates={sorted(candidates)}, symbolic_matches={sorted(exact)}"
        )
    return reasons


def _expand_physical_slice(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    seeds: Iterable[str],
) -> List[str]:
    """Expand disputed nodes only through generic movable stack edges.

    A bowl/cup/plate parent is read-only context for a disputed child; opening
    it as another mutable review subject can overwrite an already correct
    container location.  Generic ``on`` stacks are the exception because one
    reversed or missing edge changes the orientation of the connected stack.
    """

    snapshot = build_typed_physical_graph(problem, contract)
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for edge in snapshot.edges:
        if edge.parent not in problem.objects or edge.predicate != contract.stack_bridge_predicate:
            continue
        adjacency[edge.child].add(edge.parent)
        adjacency[edge.parent].add(edge.child)

    types = _types_by_object(problem, contract)
    stable_roots = {
        object_id
        for object_id, object_types in types.items()
        if object_types.intersection(contract.stable_root_type_predicates)
    }
    robots = {
        atom.arguments[0]
        for atom in problem.init
        if (not atom.negated and atom.predicate == "hand_free" and len(atom.arguments) == 1)
    }
    permitted = set(problem.objects).difference(stable_roots | robots)
    queue = deque(sorted(set(seeds).intersection(permitted)))
    selected = set(queue)
    while queue:
        current = queue.popleft()
        for neighbor in sorted(adjacency.get(current, set())):
            if neighbor not in permitted or neighbor in selected:
                continue
            selected.add(neighbor)
            queue.append(neighbor)
    return sorted(selected)


def _physical_issue_seeds(certificate: GraphPlanCertificate) -> Set[str]:
    seeds: Set[str] = set()
    for issue in certificate.initial.issues:
        if not issue.subjects:
            continue
        # Initial graph issue contracts always place the disputed child first;
        # parents are context and must not automatically become rewrite targets.
        seeds.add(issue.subjects[0])
    replay_perception_codes = {
        "forbidden_unstack_parent_type",
        "pickup_source_mismatch",
        "pickup_source_unknown",
    }
    for issue in certificate.replay.issues:
        if issue.code in replay_perception_codes and issue.subjects:
            seeds.add(issue.subjects[0])
    return seeds


def _has_visual_unknown(certificate: GraphPlanCertificate) -> bool:
    visual_codes = {
        "missing_relevant_location",
        "multiple_physical_parents",
        "physical_parent_type_mismatch",
        "physical_parent_type_unknown",
        "physical_parent_cycle",
        "unknown_location_subject",
        "unknown_physical_parent",
        "unverified_physical_root",
    }
    return any(
        issue.code in visual_codes
        for phase in (certificate.initial, certificate.replay, certificate.goal)
        for issue in phase.issues
    )


def _only_verifier_coverage_unknown(certificate: GraphPlanCertificate) -> bool:
    issues = [issue for phase in (certificate.initial, certificate.replay, certificate.goal) for issue in phase.issues]
    return bool(issues) and all(issue.verdict == "UNKNOWN" and issue.code == "unsupported_physical_action" for issue in issues)


def apply_deterministic_ordered_goal(
    *,
    problem: ProblemView,
    verification: OrderedGoalVerification,
    contract: PhysicalSemanticContract,
) -> ProblemView:
    """Replace only an explicitly certified stack-goal slice."""

    if verification.parse_status != "parsed" or verification.verdict != "FAIL" or not verification.expected_goal_edges:
        raise ValueError("No failed, fully compiled ordered goal is available")

    ordered_subjects = {object_id for stack in verification.stacks for object_id in stack.object_ids}
    stack_predicates = {
        contract.stack_bridge_predicate,
        contract.stack_root_predicate,
    }
    had_clear_goal = any(
        not atom.negated
        and atom.predicate == contract.clear_predicate
        and atom.arguments
        and atom.arguments[0] in ordered_subjects
        for atom in problem.goal
    )
    preserved = []
    for atom in problem.goal:
        is_stack_slice = atom.predicate in stack_predicates and atom.arguments and atom.arguments[0] in ordered_subjects
        is_clear_slice = (
            atom.predicate == contract.clear_predicate and atom.arguments and atom.arguments[0] in ordered_subjects
        )
        if not is_stack_slice and not is_clear_slice:
            preserved.append(atom)

    replacement = list(verification.expected_goal_edges)
    if had_clear_goal:
        replacement.extend(
            Atom(
                predicate=contract.clear_predicate,
                arguments=[stack.object_ids[0]],
            )
            for stack in verification.stacks
        )
    return ProblemView(
        objects=list(problem.objects),
        init=list(problem.init),
        goal=[*preserved, *replacement],
    )


def decide_selective_repair(
    *,
    instruction: str,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
    first_pass_problem: Optional[ProblemView] = None,
) -> SelectiveRepairDecision:
    """Issue a frozen repair route before any optional VLM call."""

    source_graph = certify_graph_plan(
        problem=problem,
        plan=plan,
        contract=contract,
    )
    projected_problem, projection_changes = project_immediate_supports(
        problem=problem,
        contract=contract,
    )
    projected_graph: Optional[GraphPlanCertificate] = None
    effective_problem = problem
    graph = source_graph
    if projection_changes and source_graph.status == "FAIL":
        projection_certificate = certify_graph_plan(
            problem=projected_problem,
            plan=plan,
            contract=contract,
        )
        if projection_certificate.initial.status == "PASS":
            projected_graph = projection_certificate
            effective_problem = projected_problem
            graph = projection_certificate
        else:
            projection_changes = []

    ordered = verify_ordered_goal(instruction, problem, contract)
    ordered_subjects = {object_id for stack in ordered.stacks for object_id in stack.object_ids}
    instruction_goal = verify_instruction_goal(
        instruction=instruction,
        problem=problem,
        contract=contract,
        ignored_location_subjects=ordered_subjects,
    )
    agreement = compare_perception_passes(
        final_problem=effective_problem,
        first_pass_problem=first_pass_problem,
        plan=plan,
        contract=contract,
    )

    deterministic_problem: Optional[ProblemView] = None
    goal_review = False
    identity_uncertainties = _identity_grounding_uncertainties(
        instruction=instruction,
        problem=problem,
        contract=contract,
    )
    if ordered.parse_status == "parsed" and ordered.verdict == "FAIL":
        deterministic_problem = apply_deterministic_ordered_goal(
            problem=problem,
            verification=ordered,
            contract=contract,
        )
    if ordered.parse_status == "ambiguous":
        goal_review = True
    if instruction_goal.status in {"FAIL", "UNKNOWN"}:
        goal_review = True
    # The identity scan is a conservative fallback for language patterns that
    # the semantic instruction-goal verifier could not settle.  It must not
    # override a complete PASS merely because an unrelated scene-description
    # phrase (for example "a pink book is visible") cannot be grounded to an
    # object ID.
    if identity_uncertainties and instruction_goal.status != "PASS":
        goal_review = True

    # Once the initial graph has been repaired by a fully deterministic
    # projection, pickup mismatches in the released plan describe a stale plan,
    # not unresolved pixels.  They therefore require replanning, not another
    # visual rewrite of the now-certified support chain.
    physical_seeds = set() if projected_graph is not None else _physical_issue_seeds(graph)
    if agreement.status == "DISAGREE":
        physical_seeds.update(agreement.disagreement_subjects)
    elif agreement.status == "UNKNOWN":
        physical_seeds.update(agreement.missing_subjects)

    stationary_anchors = _stationary_support_anchors(plan)
    if projected_graph is not None and projected_graph.status == "PASS":
        # The typed/transitive projection has already selected an immediate
        # support for every disputed anchor and the resulting graph replays.
        # Reopening those edges would let an extra VLM overwrite stronger
        # deterministic evidence.
        pass
    elif agreement.status in {"NOT_PROVIDED", "NOT_APPLICABLE"}:
        # The graph can be internally consistent while a passive plate/bowl is
        # visually on a different fixture.  Review only those action-critical
        # anchors when the normal two-pass agreement evidence was not retained.
        physical_seeds.update(stationary_anchors)
    elif agreement.status in {"DISAGREE", "UNKNOWN"}:
        physical_seeds.update(stationary_anchors.difference(agreement.agreed_subjects))

    if projected_graph is None and _has_visual_unknown(graph) and not physical_seeds:
        physical_seeds.update(_physical_issue_seeds(graph))
    physical_subjects = _expand_physical_slice(
        problem=effective_problem,
        contract=contract,
        seeds=physical_seeds,
    )
    physical_review = bool(physical_subjects)

    replay_or_goal_failure = graph.replay.status == "FAIL" or graph.goal.status == "FAIL"
    coverage_only = _only_verifier_coverage_unknown(graph)

    unresolved_graph = graph.status != "PASS" and not physical_review and not replay_or_goal_failure and not coverage_only
    if unresolved_graph:
        route: GateRoute = "blocked_invalid_artifact"
        stages: List[Literal["goal_review", "physical_review"]] = []
    elif goal_review and physical_review:
        route: GateRoute = "targeted_joint_review"
        stages = ["goal_review", "physical_review"]
    elif goal_review:
        route = "targeted_goal_review"
        stages = ["goal_review"]
    elif physical_review:
        route = "targeted_physical_review"
        stages = ["physical_review"]
    elif deterministic_problem is not None:
        route = "deterministic_goal_repair"
        stages = []
    elif projected_graph is not None:
        route = "replan_only"
        stages = []
    elif replay_or_goal_failure or not plan:
        route = "replan_only"
        stages = []
    elif coverage_only:
        route = "passthrough_unverified"
        stages = []
    else:
        route = "passthrough"
        stages = []

    if route == "passthrough":
        locks = ["initial_state", "goal_state", "released_plan"]
    elif route == "passthrough_unverified":
        locks = ["initial_state", "goal_state", "released_plan"]
    elif route == "replan_only":
        locks = ["initial_state", "goal_state"]
    elif route == "deterministic_goal_repair":
        locks = ["initial_state"]
    elif route == "targeted_physical_review":
        locks = ["unreviewed_initial_state"]
        if deterministic_problem is None:
            locks.append("goal_state")
    elif route == "targeted_goal_review":
        locks = ["initial_state"]
    elif route == "blocked_invalid_artifact":
        locks = ["goal_state", "released_plan"]
    else:
        locks = ["unreviewed_initial_state"]

    reasons = [
        f"source graph certificate: {source_graph.status}",
        (f"ordered goal certificate: {ordered.parse_status}/{ordered.verdict}"),
        f"instruction-goal certificate: {instruction_goal.status}",
        f"perception agreement: {agreement.status}",
    ]
    if deterministic_problem is not None:
        reasons.append("explicit order mismatch has a deterministic compilation")
    if projected_graph is not None:
        reasons.append("deterministic support projection removed only typed or transitively redundant macro-parent facts")
        reasons.extend(projection_changes)
    reasons.extend(identity_uncertainties)
    if physical_subjects:
        reasons.append("physical review is limited to: " + ", ".join(physical_subjects))
    if replay_or_goal_failure and not physical_review:
        reasons.append("locked state is retained and only a new plan is required")
    if coverage_only:
        reasons.append("extra perception cannot resolve missing verifier action semantics")
    if unresolved_graph:
        reasons.append(
            "graph evidence is invalid or incomplete, but no roster-bound "
            "physical review slice can be formed; the task is blocked"
        )

    return SelectiveRepairDecision(
        schema_version="unidomain-selective-repair-gate-v1",
        route=route,
        graph_certificate=source_graph,
        ordered_goal_certificate=ordered,
        instruction_goal_certificate=instruction_goal,
        perception_agreement=agreement,
        projected_graph_certificate=projected_graph,
        physical_subjects=physical_subjects,
        extra_vlm_stages=stages,
        deterministic_initial=(None if projected_graph is None else list(effective_problem.init)),
        deterministic_goal=(None if deterministic_problem is None else list(deterministic_problem.goal)),
        support_projection_changes=(projection_changes if projected_graph is not None else []),
        locked_components=locks,
        reasons=reasons,
    )


__all__ = [
    "GateRoute",
    "PerceptionAgreement",
    "PerceptionAgreementStatus",
    "SelectiveRepairDecision",
    "apply_deterministic_ordered_goal",
    "compare_perception_passes",
    "decide_selective_repair",
]
