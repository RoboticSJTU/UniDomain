"""Deterministic projection from macro support facts to immediate parents.

Vision-language models often describe both a direct support and one of its
ancestors (for example, a book is on a rack and, macroscopically, on the table
under that rack).  This module removes only relations that are provably
transitive in the already observed support graph.  It never guesses between
unrelated candidate parents and contains no task or object identifiers.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

from unidomain.online_repair.contract import (
    LocationRule,
    PhysicalSemanticContract,
)
from unidomain.online_repair.schemas import Atom, ProblemView


def _types_by_object(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    result = {object_id: set() for object_id in problem.objects}
    for atom in problem.init:
        if (
            not atom.negated
            and atom.predicate in contract.known_type_predicates
            and len(atom.arguments) == 1
            and atom.arguments[0] in result
        ):
            result[atom.arguments[0]].add(atom.predicate)
    return result


def _location_endpoints(
    atom: Atom,
    rule: LocationRule,
) -> Optional[Tuple[str, Optional[str]]]:
    if (
        atom.negated
        or len(atom.arguments) != rule.arity
        or rule.subject_argument >= len(atom.arguments)
    ):
        return None
    target = (
        None
        if rule.target_argument is None
        else atom.arguments[rule.target_argument]
    )
    return atom.arguments[rule.subject_argument], target


def _canonicalize_generic_support(
    *,
    atom: Atom,
    object_types: Dict[str, Set[str]],
    contract: PhysicalSemanticContract,
) -> Atom:
    """Map generic support on a typed fixture to its unique typed predicate."""

    if atom.negated or atom.predicate != contract.stack_bridge_predicate:
        return atom
    generic = contract.location_predicates[contract.stack_bridge_predicate]
    endpoints = _location_endpoints(atom, generic)
    if endpoints is None or endpoints[1] is None:
        return atom
    _, target = endpoints
    candidates = [
        (predicate, rule)
        for predicate, rule in contract.location_predicates.items()
        if (
            predicate != contract.stack_bridge_predicate
            and rule.mode == generic.mode
            and rule.subject_argument == generic.subject_argument
            and rule.target_argument == generic.target_argument
            and rule.allowed_target_types
            and object_types.get(target, set()).intersection(
                rule.allowed_target_types
            )
        )
    ]
    if len(candidates) != 1:
        return atom
    predicate, _ = candidates[0]
    return Atom(
        predicate=predicate,
        arguments=list(atom.arguments),
        negated=atom.negated,
    )


def _reachable(
    adjacency: Dict[str, Set[str]],
    source: str,
    target: str,
) -> bool:
    """Return whether target is a strict physical ancestor of source."""

    queue = deque([source])
    visited = {source}
    while queue:
        current = queue.popleft()
        for parent in adjacency.get(current, set()):
            if parent == target:
                return True
            if parent not in visited:
                visited.add(parent)
                queue.append(parent)
    return False


def project_immediate_supports(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Tuple[ProblemView, List[str]]:
    """Canonicalize typed roots and remove only provable ancestor edges.

    For a subject with candidate parents ``rack`` and ``table``, ``table`` is
    removed only when the same graph contains a path ``rack -> ... -> table``.
    If parents are unrelated, cyclic, missing, or otherwise incomparable, the
    original ambiguity is preserved for the selective visual-review gate.
    """

    object_types = _types_by_object(problem, contract)
    normalized = [
        _canonicalize_generic_support(
            atom=atom,
            object_types=object_types,
            contract=contract,
        )
        for atom in problem.init
    ]
    normalized_by_key = {atom.canonical(): atom for atom in normalized}
    normalized = [
        normalized_by_key[key] for key in sorted(normalized_by_key)
    ]

    edges_by_subject: Dict[
        str,
        List[Tuple[Atom, str, str]],
    ] = defaultdict(list)
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for atom in normalized:
        rule = contract.location_predicates.get(atom.predicate)
        if rule is None:
            continue
        endpoints = _location_endpoints(atom, rule)
        if endpoints is None or endpoints[1] is None:
            continue
        subject, parent = endpoints
        edges_by_subject[subject].append((atom, parent, rule.mode))
        adjacency[subject].add(parent)

    removed: Set[str] = set()
    changes: List[str] = []
    for subject, candidates in sorted(edges_by_subject.items()):
        parents = sorted({parent for _, parent, _ in candidates})
        if len(parents) < 2:
            continue
        most_specific = [
            parent
            for parent in parents
            if all(
                parent == other
                or (
                    _reachable(adjacency, parent, other)
                    and not _reachable(adjacency, other, parent)
                )
                for other in parents
            )
        ]
        if len(most_specific) != 1:
            continue
        keep_parent = most_specific[0]
        for atom, parent, _ in candidates:
            if parent == keep_parent:
                continue
            removed.add(atom.canonical())
            changes.append(
                "removed_transitive_parent:"
                f"{subject}:{parent}:via:{keep_parent}"
            )

    projected_init = [
        atom for atom in normalized if atom.canonical() not in removed
    ]
    original_signature = sorted(atom.canonical() for atom in problem.init)
    projected_signature = sorted(
        atom.canonical() for atom in projected_init
    )
    if projected_signature == original_signature:
        return problem, []

    original_atoms = {
        atom.canonical(): atom for atom in problem.init
    }
    projected_atoms = {
        atom.canonical(): atom for atom in projected_init
    }
    for canonical in sorted(set(projected_atoms).difference(original_atoms)):
        changes.append(f"canonicalized_location:{canonical}")
    return (
        ProblemView(
            objects=list(problem.objects),
            init=projected_init,
            goal=list(problem.goal),
        ),
        sorted(set(changes)),
    )


__all__ = ["project_immediate_supports"]
