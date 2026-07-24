"""Validated full-state reconstruction from independent reviewer outputs."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from unidomain.online_repair.contract import (
    LocationRule,
    PhysicalSemanticContract,
)
from unidomain.online_repair.diagnosis import diagnose_problem
from unidomain.online_repair.schemas import (
    Atom,
    GoalReviewInput,
    GoalStateReview,
    PhysicalReviewInput,
    PhysicalStateReview,
    PlanStep,
    PredicateDescriptor,
    ProblemView,
    ReconstructionResult,
)

_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]*$")
_EXPLICIT_STACK_ORDER = re.compile(
    r"\(\s*from\s+(top|bottom)\s+to\s+(bottom|top)\s*\)"
    r"\s*:\s*([^.;]+)",
    flags=re.IGNORECASE,
)


def _predicate_map(
    descriptors: Sequence[PredicateDescriptor],
) -> Dict[str, PredicateDescriptor]:
    result = {descriptor.name: descriptor for descriptor in descriptors}
    if len(result) != len(descriptors):
        raise ValueError("Predicate descriptors must have unique names")
    return result


def _types_by_object(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {
        object_id: set() for object_id in problem.objects
    }
    for atom in problem.init:
        if (
            not atom.negated
            and atom.predicate in contract.known_type_predicates
            and len(atom.arguments) == 1
            and atom.arguments[0] in result
        ):
            result[atom.arguments[0]].add(atom.predicate)
    return result


def _validate_atom(
    *,
    atom: Atom,
    objects: Set[str],
    predicates: Mapping[str, PredicateDescriptor],
) -> Optional[str]:
    descriptor = predicates.get(atom.predicate)
    if descriptor is None:
        return f"undefined predicate in reconstructed atom: {atom.predicate}"
    if len(atom.arguments) != descriptor.arity:
        return (
            f"arity mismatch for {atom.predicate}: "
            f"{len(atom.arguments)} != {descriptor.arity}"
        )
    unknown = set(atom.arguments).difference(objects)
    if unknown:
        return f"unknown object(s) in {atom.canonical()}: {sorted(unknown)}"
    return None


def _reference_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().casefold().strip(" \t\n,.:;"))


def _object_aliases(object_id: str) -> Set[str]:
    canonical = _reference_key(object_id)
    aliases = {canonical}
    parts = [part for part in re.split(r"[_-]+", canonical) if part]
    if parts:
        aliases.add(parts[-1])
    numeric_suffix = re.search(r"([0-9]+)$", canonical)
    if numeric_suffix is not None:
        aliases.add(numeric_suffix.group(1))
    return aliases


def _compile_explicit_stack_orders(
    *,
    review_input: GoalReviewInput,
    review: GoalStateReview,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Tuple[List[Atom], List[str], bool]:
    """Compile explicit ordered lists instead of trusting relation direction."""

    matches = list(_EXPLICIT_STACK_ORDER.finditer(review_input.instruction))
    if not matches:
        return list(review.goal), [], False

    object_types = _types_by_object(problem, contract)
    remove_indexes: Set[int] = set()
    compiled: List[Atom] = []
    blockers: List[str] = []
    for match in matches:
        first_direction, second_direction, raw_items = match.groups()
        if first_direction == second_direction:
            blockers.append("invalid explicit stack direction")
            continue
        tokens = [
            _reference_key(item)
            for item in raw_items.split(",")
            if _reference_key(item)
        ]
        if len(tokens) < 2:
            blockers.append("explicit stack order needs at least two objects")
            continue

        direction_text = (
            f"from {first_direction.casefold()} "
            f"to {second_direction.casefold()}"
        )
        relevant_indexes = {
            index
            for index, evidence in enumerate(review.evidence)
            if direction_text in evidence.instruction_span.casefold()
        }
        if not relevant_indexes:
            blockers.append(
                "explicit stack order has no aligned reviewer evidence"
            )
            continue

        grounded_aliases: Dict[str, Set[str]] = defaultdict(set)
        for index in relevant_indexes:
            for grounding in review.evidence[index].argument_groundings:
                grounded_aliases[
                    _reference_key(grounding.referring_expression)
                ].add(grounding.object_id)

        ordered_objects: List[str] = []
        for token in tokens:
            candidates = set(grounded_aliases.get(token, set()))
            if not candidates:
                candidates = {
                    object_id
                    for object_id in problem.objects
                    if token in _object_aliases(object_id)
                }
            if len(candidates) != 1:
                blockers.append(
                    "explicit stack item grounding is not unique: "
                    f"{token!r} -> {sorted(candidates)}"
                )
                continue
            ordered_objects.append(next(iter(candidates)))
        if len(ordered_objects) != len(tokens):
            continue
        if first_direction.casefold() == "bottom":
            ordered_objects.reverse()

        table_candidates = {
            atom.arguments[1]
            for index, atom in enumerate(review.goal)
            if (
                index in relevant_indexes
                and not atom.negated
                and atom.predicate == contract.stack_root_predicate
                and len(atom.arguments) == 2
            )
        }
        if not table_candidates:
            table_candidates = {
                object_id
                for object_id, types in object_types.items()
                if "table" in types
            }
        if len(table_candidates) != 1:
            blockers.append(
                "explicit stack table grounding is not unique: "
                f"{sorted(table_candidates)}"
            )
            continue
        table = next(iter(table_candidates))
        compiled.extend(
            Atom(
                predicate=contract.stack_bridge_predicate,
                arguments=[upper, lower],
            )
            for upper, lower in zip(
                ordered_objects,
                ordered_objects[1:],
            )
        )
        compiled.append(
            Atom(
                predicate=contract.stack_root_predicate,
                arguments=[ordered_objects[-1], table],
            )
        )
        remove_indexes.update(relevant_indexes)

    if blockers:
        return list(review.goal), blockers, False
    result = [
        atom
        for index, atom in enumerate(review.goal)
        if index not in remove_indexes
    ]
    result.extend(compiled)
    changed = [
        atom.canonical() for atom in result
    ] != [atom.canonical() for atom in review.goal]
    return result, [], changed


def _location_subject(
    atom: Atom,
    contract: PhysicalSemanticContract,
) -> Optional[str]:
    rule = contract.location_predicates.get(atom.predicate)
    if rule is None or rule.subject_argument >= len(atom.arguments):
        return None
    return atom.arguments[rule.subject_argument]


def _ground_location_atom(
    *,
    subject: str,
    target: Optional[str],
    predicate: str,
    rule: LocationRule,
) -> Atom:
    arity = rule.subject_argument + 1
    if rule.target_argument is not None:
        arity = max(arity, rule.target_argument + 1)
    arguments: List[Optional[str]] = [None] * arity
    arguments[rule.subject_argument] = subject
    if rule.target_argument is not None:
        arguments[rule.target_argument] = target
    if any(argument is None for argument in arguments):
        raise ValueError(
            f"Location rule {predicate!r} leaves an argument unbound"
        )
    return Atom(
        predicate=predicate,
        arguments=[str(argument) for argument in arguments],
    )


def _compile_physical_parent(
    *,
    kind: str,
    target: Optional[str],
    target_types: Set[str],
    contract: PhysicalSemanticContract,
) -> Tuple[Optional[str], Optional[LocationRule], Optional[str]]:
    """Map task-free physical semantics into one domain predicate."""

    if kind == "floor_support":
        candidates = [
            (predicate, rule)
            for predicate, rule in contract.location_predicates.items()
            if rule.mode == "direct_support" and rule.target_argument is None
        ]
    elif kind == "held":
        candidates = [
            (predicate, rule)
            for predicate, rule in contract.location_predicates.items()
            if rule.mode == "held"
        ]
    else:
        mode = "direct_support" if kind == "direct_support" else "inside"
        typed = [
            (predicate, rule)
            for predicate, rule in contract.location_predicates.items()
            if (
                rule.mode == mode
                and rule.target_argument is not None
                and rule.allowed_target_types
                and target_types.intersection(rule.allowed_target_types)
            )
        ]
        if typed:
            candidates = typed
        else:
            candidates = [
                (predicate, rule)
                for predicate, rule in contract.location_predicates.items()
                if (
                    rule.mode == mode
                    and rule.target_argument is not None
                    and not rule.allowed_target_types
                )
            ]
    if len(candidates) != 1:
        return (
            None,
            None,
            f"physical compiler found {len(candidates)} mappings for "
            f"kind={kind}, target={target}, target_types={sorted(target_types)}",
        )
    predicate, rule = candidates[0]
    return predicate, rule, None


def _validate_goal(
    *,
    review_input: GoalReviewInput,
    review: GoalStateReview,
    min_confidence: float,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    objects: Set[str],
    predicates: Mapping[str, PredicateDescriptor],
) -> Tuple[List[Atom], List[str], bool]:
    blockers: List[str] = []
    roster_ids = {
        entry.object_id for entry in review_input.entity_roster
    }
    if roster_ids != objects:
        blockers.append(
            "goal review roster disagrees with reconstruction objects"
        )
    input_predicates = {
        descriptor.name: descriptor.arity
        for descriptor in review_input.allowed_goal_predicates
    }
    expected_predicates = {
        name: descriptor.arity
        for name, descriptor in predicates.items()
    }
    if input_predicates != expected_predicates:
        blockers.append(
            "goal review predicate contract disagrees with reconstruction contract"
        )
    if review.status != "resolved":
        blockers.extend(
            f"goal ambiguous: {reason}" for reason in review.ambiguity_reasons
        )
        return [], blockers, False
    if review.confidence < min_confidence:
        blockers.append(
            f"goal confidence {review.confidence:.3f} below {min_confidence:.3f}"
        )
    seen: Set[str] = set()
    signed: Dict[Tuple[str, Tuple[str, ...]], Set[bool]] = defaultdict(set)
    object_types = _types_by_object(problem, contract)
    for atom in review.goal:
        error = _validate_atom(
            atom=atom,
            objects=objects,
            predicates=predicates,
        )
        if error:
            blockers.append(error)
        canonical = atom.canonical()
        if canonical in seen:
            blockers.append(f"duplicate goal literal: {canonical}")
        seen.add(canonical)
        signed[(atom.predicate, tuple(atom.arguments))].add(atom.negated)
        if (
            not atom.negated
            and atom.predicate == contract.stack_bridge_predicate
            and len(atom.arguments) == 2
        ):
            target = atom.arguments[1]
            target_types = object_types.get(target, set())
            specialized = sorted(
                predicate
                for predicate, rule in contract.location_predicates.items()
                if (
                    predicate != contract.stack_bridge_predicate
                    and rule.mode == "direct_support"
                    and rule.target_argument is not None
                    and target_types.intersection(rule.allowed_target_types)
                )
            )
            if specialized:
                blockers.append(
                    "generic goal support used for typed target "
                    f"{target}; expected one of {specialized}"
                )
    for evidence in review.evidence:
        if (
            evidence.instruction_span.casefold()
            not in review_input.instruction.casefold()
        ):
            blockers.append(
                "goal evidence instruction span is not a case-insensitive "
                "contiguous input substring: "
                f"{evidence.instruction_span!r}"
            )
    for key, signs in signed.items():
        if len(signs) > 1:
            blockers.append(
                f"contradictory goal literal: {key[0]} {' '.join(key[1])}"
            )
    compiled_goal, compilation_blockers, compiled_changed = (
        _compile_explicit_stack_orders(
            review_input=review_input,
            review=review,
            problem=problem,
            contract=contract,
        )
    )
    blockers.extend(compilation_blockers)
    for atom in compiled_goal:
        error = _validate_atom(
            atom=atom,
            objects=objects,
            predicates=predicates,
        )
        if error:
            blockers.append(error)
    return compiled_goal, blockers, compiled_changed


def _validate_physical_review(
    *,
    review_input: PhysicalReviewInput,
    review: PhysicalStateReview,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    predicates: Mapping[str, PredicateDescriptor],
    min_confidence: float,
    min_location_margin: float,
) -> Tuple[List[Atom], Dict[str, str], List[str]]:
    blockers: List[str] = []
    roster_ids = {
        entry.object_id for entry in review_input.entity_roster
    }
    if roster_ids != set(problem.objects):
        blockers.append(
            "physical review roster disagrees with source problem objects"
        )
    if set(review_input.physical_parent_kinds) != {
        "direct_support",
        "inside",
        "held",
        "floor_support",
    }:
        blockers.append("physical parent kind contract is incomplete")
    expected_subjects = set(review_input.subjects_to_review)
    actual_subjects = {decision.subject for decision in review.decisions}
    if actual_subjects != expected_subjects:
        blockers.append(
            "physical review subject mismatch: "
            f"missing={sorted(expected_subjects - actual_subjects)}, "
            f"extra={sorted(actual_subjects - expected_subjects)}"
        )

    source_objects = set(problem.objects)
    source_types = _types_by_object(problem, contract)
    represented_fixture_types = {
        type_name
        for object_types in source_types.values()
        for type_name in object_types
        if type_name in contract.stable_root_type_predicates
    }
    expected_new_fixture_types = set(
        contract.stable_root_type_predicates
    ).difference(represented_fixture_types)
    if set(review_input.allowed_new_fixture_types) != expected_new_fixture_types:
        blockers.append(
            "physical fixture type contract disagrees with missing-type set"
        )
    added_types: Dict[str, str] = {}
    for fixture in review.added_fixtures:
        if not _IDENTIFIER.fullmatch(fixture.object_id):
            blockers.append(f"invalid added fixture ID: {fixture.object_id!r}")
        if fixture.object_id in source_objects:
            blockers.append(
                f"added fixture collides with source object: {fixture.object_id}"
            )
        existing_same_type = sorted(
            object_id
            for object_id, object_types in source_types.items()
            if fixture.type_predicate in object_types
        )
        if existing_same_type:
            blockers.append(
                f"added fixture type {fixture.type_predicate} is already "
                f"represented by {existing_same_type}"
            )
        if fixture.type_predicate not in set(
            review_input.allowed_new_fixture_types
        ):
            blockers.append(
                f"disallowed added fixture type: {fixture.type_predicate}"
            )
        descriptor = predicates.get(fixture.type_predicate)
        if descriptor is None or descriptor.arity != 1:
            blockers.append(
                f"invalid fixture type predicate: {fixture.type_predicate}"
            )
        if fixture.confidence < min_confidence:
            blockers.append(
                f"fixture {fixture.object_id} confidence "
                f"{fixture.confidence:.3f} below {min_confidence:.3f}"
            )
        added_types[fixture.object_id] = fixture.type_predicate

    all_objects = source_objects | set(added_types)
    all_types = {
        object_id: set(object_types)
        for object_id, object_types in source_types.items()
    }
    for object_id, type_predicate in added_types.items():
        all_types[object_id] = {type_predicate}

    referenced_added: Set[str] = set()
    chain_expectations: Dict[str, Tuple[str, Optional[str]]] = {}
    reviewed_chain_members: List[str] = []
    for chain_index, chain in enumerate(review.ordered_support_chains, start=1):
        if chain.confidence < min_confidence:
            blockers.append(
                f"ordered support chain {chain_index} confidence "
                f"{chain.confidence:.3f} below {min_confidence:.3f}"
            )
        unknown_members = set(chain.top_to_bottom).difference(all_objects)
        if unknown_members:
            blockers.append(
                f"ordered support chain {chain_index} has unknown objects: "
                f"{sorted(unknown_members)}"
            )
        reviewed_chain_members.extend(
            object_id
            for object_id in chain.top_to_bottom
            if object_id in expected_subjects
        )
        if chain.root_target is not None:
            if chain.root_target not in all_objects:
                blockers.append(
                    f"ordered support chain {chain_index} has unknown root "
                    f"{chain.root_target}"
                )
            if chain.root_target in expected_subjects:
                blockers.append(
                    f"ordered support chain {chain_index} must include reviewed "
                    f"root {chain.root_target} in top_to_bottom"
                )
            if chain.root_target in added_types:
                referenced_added.add(chain.root_target)
        for upper, lower in zip(
            chain.top_to_bottom,
            chain.top_to_bottom[1:],
        ):
            if upper in expected_subjects:
                chain_expectations[upper] = ("direct_support", lower)
        if chain.top_to_bottom[-1] in expected_subjects:
            chain_expectations[chain.top_to_bottom[-1]] = (
                chain.root_kind,
                chain.root_target,
            )
    if len(reviewed_chain_members) != len(set(reviewed_chain_members)):
        blockers.append(
            "a reviewed subject cannot occur in more than one ordered "
            "support chain"
        )

    location_atoms: List[Atom] = []
    held_by_robot: Dict[str, List[str]] = defaultdict(list)
    for decision in review.decisions:
        if decision.status != "resolved":
            blockers.append(
                f"physical location unresolved for {decision.subject}: "
                f"{decision.status}"
            )
            continue
        if decision.confidence < min_confidence:
            blockers.append(
                f"location confidence for {decision.subject} "
                f"{decision.confidence:.3f} below {min_confidence:.3f}"
            )
        if decision.alternatives:
            best_alternative = max(
                alternative.confidence
                for alternative in decision.alternatives
            )
            margin = decision.confidence - best_alternative
            if margin + 1e-9 < min_location_margin:
                blockers.append(
                    f"location margin for {decision.subject} "
                    f"{margin:.3f} below {min_location_margin:.3f}"
                )
        for alternative in decision.alternatives:
            if (
                alternative.target is not None
                and alternative.target not in all_objects
            ):
                blockers.append(
                    f"unknown alternative parent {alternative.target} "
                    f"for {decision.subject}"
                )
            if alternative.target == decision.subject:
                blockers.append(
                    f"self alternative parent for {decision.subject}"
                )
        if decision.subject not in expected_subjects:
            continue
        kind = str(decision.kind)
        chain_expected = chain_expectations.get(decision.subject)
        if (
            chain_expected is not None
            and chain_expected != (kind, decision.target)
        ):
            blockers.append(
                "ordered support chain disagrees with direct-parent decision "
                f"for {decision.subject}: expected "
                f"{chain_expected[0]}->{chain_expected[1]}, got "
                f"{kind}->{decision.target}"
            )
        evidence_text = decision.visible_evidence.casefold()
        if (
            kind == "direct_support"
            and re.search(
                r"\b(is|lies|sits|rests)\s+(directly\s+)?"
                r"(beneath|below|underneath)\b",
                evidence_text,
            )
        ):
            blockers.append(
                "direct-support evidence places subject below its selected "
                f"target: {decision.subject}"
            )
        if (
            kind == "floor_support"
            and "top of" in evidence_text
            and not re.search(
                r"(contact|rest|sit|stand).{0,30}\b(floor|ground)\b",
                evidence_text,
            )
        ):
            blockers.append(
                "floor-support evidence reasons from empty space above rather "
                f"than contact below: {decision.subject}"
            )
        if decision.target is not None:
            if decision.target not in all_objects:
                blockers.append(
                    f"unknown physical parent {decision.target} "
                    f"for {decision.subject}"
                )
                continue
            if decision.target == decision.subject:
                blockers.append(
                    f"self physical parent for {decision.subject}"
                )
            if decision.target in added_types:
                referenced_added.add(decision.target)
        target_types = (
            all_types.get(decision.target, set())
            if decision.target is not None
            else set()
        )
        shared_excluded_types = (
            all_types.get(decision.subject, set())
            .intersection(target_types)
            .intersection(contract.generic_stack_excluded_target_types)
        )
        if kind == "direct_support" and shared_excluded_types:
            blockers.append(
                "same-type fixture support is outside the learned movable "
                f"stack affordance for {decision.subject}->{decision.target}: "
                f"{sorted(shared_excluded_types)}"
            )
        relation, rule, compilation_error = _compile_physical_parent(
            kind=kind,
            target=decision.target,
            target_types=target_types,
            contract=contract,
        )
        if compilation_error is not None or relation is None or rule is None:
            blockers.append(str(compilation_error))
            continue
        atom = _ground_location_atom(
            subject=decision.subject,
            target=decision.target,
            predicate=relation,
            rule=rule,
        )
        error = _validate_atom(
            atom=atom,
            objects=all_objects,
            predicates=predicates,
        )
        if error:
            blockers.append(error)
        location_atoms.append(atom)
        if rule.mode == "held" and decision.target is not None:
            held_by_robot[decision.target].append(decision.subject)

    for decision in review.decisions:
        if (
            decision.status == "resolved"
            and decision.kind == "direct_support"
            and decision.subject in expected_subjects
            and decision.target in expected_subjects
            and (
                decision.subject not in chain_expectations
                or decision.target not in chain_expectations
            )
        ):
            blockers.append(
                "missing ordered support chain for reviewed stack edge: "
                f"{decision.subject}->{decision.target}"
            )

    unused_fixtures = set(added_types).difference(referenced_added)
    if unused_fixtures:
        blockers.append(
            f"unreferenced added fixtures: {sorted(unused_fixtures)}"
        )
    for robot, subjects in held_by_robot.items():
        if len(subjects) > 1:
            blockers.append(
                f"robot {robot} is assigned multiple held objects: {sorted(subjects)}"
            )
    stack_children: Dict[str, Set[str]] = defaultdict(set)
    excluded_stack_targets = set(
        contract.generic_stack_excluded_target_types
    )
    for atom in location_atoms:
        if (
            atom.negated
            or atom.predicate != contract.stack_bridge_predicate
            or len(atom.arguments) != 2
        ):
            continue
        subject, target = atom.arguments
        if all_types.get(target, set()).intersection(excluded_stack_targets):
            continue
        stack_children[target].add(subject)
    for target, children in stack_children.items():
        if len(children) > 1:
            blockers.append(
                "stack support has multiple direct children: "
                f"{target} <- {sorted(children)}"
            )
    return location_atoms, added_types, blockers


def _deduplicate_atoms(atoms: Iterable[Atom]) -> List[Atom]:
    result: Dict[str, Atom] = {}
    for atom in atoms:
        result[atom.canonical()] = atom
    return [result[key] for key in sorted(result)]


def _derive_clear(
    *,
    init: Sequence[Atom],
    reviewed_subjects: Set[str],
    contract: PhysicalSemanticContract,
) -> List[Atom]:
    parents: Dict[str, Tuple[str, Optional[str]]] = {}
    direct_children: Dict[str, Set[str]] = defaultdict(set)
    stack_members: Set[str] = set()
    held: Set[str] = set()
    object_types: Dict[str, Set[str]] = defaultdict(set)
    for atom in init:
        if (
            not atom.negated
            and atom.predicate in contract.known_type_predicates
            and len(atom.arguments) == 1
        ):
            object_types[atom.arguments[0]].add(atom.predicate)
    for atom in init:
        if atom.negated:
            continue
        rule = contract.location_predicates.get(atom.predicate)
        if rule is None or rule.subject_argument >= len(atom.arguments):
            continue
        subject = atom.arguments[rule.subject_argument]
        target = (
            atom.arguments[rule.target_argument]
            if rule.target_argument is not None
            else None
        )
        parents[subject] = (atom.predicate, target)
        if (
            atom.predicate == contract.stack_bridge_predicate
            and target is not None
            and not object_types.get(target, set()).intersection(
                contract.generic_stack_excluded_target_types
            )
        ):
            direct_children[target].add(subject)
            stack_members.update((subject, target))
        if atom.predicate == "holding":
            held.add(subject)

    return [
        Atom(predicate=contract.clear_predicate, arguments=[subject])
        for subject in sorted(reviewed_subjects)
        if (
            subject not in held
            and not direct_children.get(subject)
            and (
                subject in stack_members
                or parents.get(subject, (None, None))[0]
                == contract.stack_root_predicate
            )
        )
    ]


def goal_review_validation_feedback(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    predicate_descriptors: Sequence[PredicateDescriptor],
    goal_input: GoalReviewInput,
    goal_review: GoalStateReview,
    min_confidence: float = 0.80,
) -> List[str]:
    """Validate only a goal review, without diagnosing the pending init graph.

    A joint route reviews the goal before its physical slice.  Running the
    full post-reconstruction diagnosis at that point would attribute existing
    initial-state graph failures to an otherwise valid goal candidate.
    """

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1]")
    predicates = _predicate_map(predicate_descriptors)
    _, blockers, _ = _validate_goal(
        review_input=goal_input,
        review=goal_review,
        min_confidence=min_confidence,
        problem=problem,
        contract=contract,
        objects=set(problem.objects),
        predicates=predicates,
    )
    return sorted(set(blockers))


def reconstruct_problem(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
    predicate_descriptors: Sequence[PredicateDescriptor],
    physical_input: Optional[PhysicalReviewInput] = None,
    physical_review: Optional[PhysicalStateReview] = None,
    goal_input: Optional[GoalReviewInput] = None,
    goal_review: Optional[GoalStateReview] = None,
    min_confidence: float = 0.80,
    min_location_margin: float = 0.20,
) -> ReconstructionResult:
    """Rebuild all reviewed physical state and/or the complete goal."""

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1]")
    if not 0.0 <= min_location_margin <= 1.0:
        raise ValueError("min_location_margin must be in [0, 1]")
    if (physical_input is None) != (physical_review is None):
        raise ValueError("physical_input and physical_review must be supplied together")
    if (goal_input is None) != (goal_review is None):
        raise ValueError("goal_input and goal_review must be supplied together")

    predicates = _predicate_map(predicate_descriptors)
    original_objects = list(problem.objects)
    new_objects = list(original_objects)
    original_init = list(problem.init)
    new_init = list(original_init)
    new_goal = list(problem.goal)
    blockers: List[str] = []
    changes: List[str] = []

    if physical_input is not None and physical_review is not None:
        location_atoms, added_types, physical_blockers = _validate_physical_review(
            review_input=physical_input,
            review=physical_review,
            problem=problem,
            contract=contract,
            predicates=predicates,
            min_confidence=min_confidence,
            min_location_margin=min_location_margin,
        )
        blockers.extend(physical_blockers)
        if not physical_blockers:
            reviewed_subjects = set(physical_input.subjects_to_review)
            new_init = [
                atom
                for atom in original_init
                if (
                    _location_subject(atom, contract) not in reviewed_subjects
                    and not (
                        atom.predicate == contract.clear_predicate
                        and len(atom.arguments) == 1
                        and atom.arguments[0] in reviewed_subjects
                    )
                )
            ]
            new_objects.extend(sorted(added_types))
            new_init.extend(
                Atom(predicate=type_name, arguments=[object_id])
                for object_id, type_name in sorted(added_types.items())
            )
            new_init.extend(location_atoms)
            held_robots = {
                atom.arguments[0]
                for atom in location_atoms
                if atom.predicate == "holding" and len(atom.arguments) == 2
            }
            if held_robots:
                new_init = [
                    atom
                    for atom in new_init
                    if not (
                        atom.predicate == "hand_free"
                        and not atom.negated
                        and atom.arguments
                        and atom.arguments[0] in held_robots
                    )
                ]
            new_init.extend(
                _derive_clear(
                    init=new_init,
                    reviewed_subjects=reviewed_subjects,
                    contract=contract,
                )
            )
            new_init = _deduplicate_atoms(new_init)
            changes.extend(
                [
                    f"reconstructed_direct_locations:{len(location_atoms)}",
                    f"added_visible_fixtures:{len(added_types)}",
                    "regenerated_clear_for_reviewed_subgraph",
                ]
            )

    if goal_input is not None and goal_review is not None:
        candidate_goal, goal_blockers, compiled_stack_order = _validate_goal(
            review_input=goal_input,
            review=goal_review,
            min_confidence=min_confidence,
            problem=problem,
            contract=contract,
            objects=set(original_objects),
            predicates=predicates,
        )
        blockers.extend(goal_blockers)
        if not goal_blockers:
            new_goal = candidate_goal
            changes.append("replaced_complete_goal")
            if compiled_stack_order:
                changes.append("compiled_explicit_stack_order")

    if blockers:
        return ReconstructionResult(
            schema_version="unidomain-reconstruction-result-v1",
            status="abstained",
            blockers=sorted(set(blockers)),
        )

    candidate = ProblemView(
        objects=new_objects,
        init=new_init,
        goal=new_goal,
    )
    post_diagnosis = diagnose_problem(
        problem=candidate,
        plan=[],
        contract=contract,
        include_goal_review=False,
    )
    post_blockers = [
        f"post-reconstruction:{issue.code}:{','.join(issue.subjects)}"
        for issue in post_diagnosis.issues
        if issue.severity == "blocking"
    ]
    if post_blockers:
        return ReconstructionResult(
            schema_version="unidomain-reconstruction-result-v1",
            status="abstained",
            blockers=post_blockers,
        )

    original_signature = (
        tuple(problem.objects),
        tuple(atom.canonical() for atom in problem.init),
        tuple(atom.canonical() for atom in problem.goal),
    )
    candidate_signature = (
        tuple(candidate.objects),
        tuple(atom.canonical() for atom in candidate.init),
        tuple(atom.canonical() for atom in candidate.goal),
    )
    return ReconstructionResult(
        schema_version="unidomain-reconstruction-result-v1",
        status=(
            "unchanged"
            if candidate_signature == original_signature
            else "reconstructed"
        ),
        problem=candidate,
        change_log=changes,
    )


__all__ = ["goal_review_validation_feedback", "reconstruct_problem"]
