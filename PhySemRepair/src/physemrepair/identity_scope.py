"""Goal-conditioned physical scope and cross-pass identity diagnostics.

The selective gate is intentionally frozen before an optional goal review.
That ordering prevents a reviewer from silently widening its own authority,
but it also means that a corrected goal can introduce a new action-critical
object after the original physical slice has been selected.  This module
computes that post-goal-review delta without changing the goal or initial
state.

The second helper detects a narrower identity hazard: one perception pass may
name an instruction referent descriptively (for example, by a visible
attribute) while the final pass exposes only opaque or title-based IDs.  A
single closed-roster goal review cannot prove that those aliases denote the
same physical object.  The audit therefore emits a review signal rather than
guessing an alias mapping.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import model_validator

from physemrepair.models import (
    Atom,
    GoalStateReview,
    ProblemView,
    StrictModel,
)
from physemrepair.physical_contract import PhysicalSemanticContract

_TOKEN = re.compile(r"[a-z]+|[0-9]+", re.IGNORECASE)
_REFERENCE_STOPWORDS = {
    "a",
    "an",
    "it",
    "its",
    "of",
    "that",
    "the",
    "their",
    "them",
    "this",
    "those",
}
_VISUAL_GROUNDING_BASES = {"scene_reference", "visible_attribute"}


class GoalConditionedPhysicalScope(StrictModel):
    """Serializable result of expanding a frozen physical review slice."""

    schema_version: Literal["unidomain-goal-conditioned-physical-scope-v1"]
    existing_subjects: List[str]
    changed_goal_objects: List[str]
    visually_grounded_objects: List[str]
    suppressed_hidden_objects: List[str]
    added_subjects: List[str]
    subjects_to_review: List[str]
    reasons: List[str]

    @model_validator(mode="after")
    def validate_canonical_sets(self) -> "GoalConditionedPhysicalScope":
        canonical_fields = (
            "existing_subjects",
            "changed_goal_objects",
            "visually_grounded_objects",
            "suppressed_hidden_objects",
            "added_subjects",
            "subjects_to_review",
        )
        for field_name in canonical_fields:
            values = getattr(self, field_name)
            if values != sorted(set(values)):
                raise ValueError(f"{field_name} must be unique and canonically sorted")
        if set(self.added_subjects).intersection(self.existing_subjects):
            raise ValueError("added_subjects cannot already be in existing_subjects")
        if set(self.subjects_to_review) != set(self.existing_subjects) | set(self.added_subjects):
            raise ValueError("subjects_to_review must be the union of existing and added subjects")
        return self


class CrossPassAliasConflict(StrictModel):
    """One unresolved visual-reference alias across perception passes."""

    code: Literal[
        "unresolved_cross_pass_visual_alias",
        "visual_reference_has_no_cross_pass_anchor",
        "first_pass_roster_missing_for_visual_reference",
        "multiple_visual_references_share_selected_object",
    ]
    referring_expressions: List[str]
    selected_object_id: str
    first_pass_candidates: List[str]
    explanation: str

    @model_validator(mode="after")
    def validate_canonical_lists(self) -> "CrossPassAliasConflict":
        if self.referring_expressions != sorted(set(self.referring_expressions)):
            raise ValueError("referring_expressions must be unique and canonically sorted")
        if self.first_pass_candidates != sorted(set(self.first_pass_candidates)):
            raise ValueError("first_pass_candidates must be unique and canonically sorted")
        return self


class CrossPassIdentityAudit(StrictModel):
    """Serializable signal for whether an independent identity review is needed."""

    schema_version: Literal["unidomain-cross-pass-identity-audit-v1"]
    status: Literal["CLEAR", "CONFLICT", "NOT_APPLICABLE", "NOT_PROVIDED"]
    conflicts: List[CrossPassAliasConflict]
    reasons: List[str]

    @model_validator(mode="after")
    def validate_status(self) -> "CrossPassIdentityAudit":
        if (self.status == "CONFLICT") != bool(self.conflicts):
            raise ValueError("CONFLICT status must be equivalent to a non-empty conflict list")
        return self


def _atom_key(atom: Atom) -> Tuple[str, Tuple[str, ...], bool]:
    return atom.predicate, tuple(atom.arguments), atom.negated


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


def _robot_objects(problem: ProblemView) -> Set[str]:
    robots = {
        atom.arguments[0]
        for atom in problem.init
        if not atom.negated and atom.predicate == "hand_free" and len(atom.arguments) == 1
    }
    robots.update(
        atom.arguments[0]
        for atom in problem.init
        if not atom.negated and atom.predicate == "holding" and len(atom.arguments) == 2
    )
    return robots


def _location_modes(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    modes: Dict[str, Set[str]] = defaultdict(set)
    for atom in problem.init:
        rule = contract.location_predicates.get(atom.predicate)
        if atom.negated or rule is None or len(atom.arguments) != rule.arity:
            continue
        modes[atom.arguments[rule.subject_argument]].add(rule.mode)
    return modes


def _physical_goal_delta_objects(
    *,
    problem: ProblemView,
    goal_review: GoalStateReview,
    contract: PhysicalSemanticContract,
) -> Set[str]:
    source = {_atom_key(atom): atom for atom in problem.goal}
    reviewed = {_atom_key(atom): atom for atom in goal_review.goal}
    changed_keys = set(source).symmetric_difference(reviewed)
    changed: Set[str] = set()
    for key in changed_keys:
        atom = source.get(key, reviewed.get(key))
        if atom is None:
            continue
        rule = contract.location_predicates.get(atom.predicate)
        if rule is None or len(atom.arguments) != rule.arity:
            continue
        changed.add(atom.arguments[rule.subject_argument])
        if rule.target_argument is not None:
            changed.add(atom.arguments[rule.target_argument])
    return changed.intersection(problem.objects)


def _visually_grounded_objects(goal_review: GoalStateReview) -> Set[str]:
    return {
        grounding.object_id
        for evidence in goal_review.evidence
        for grounding in evidence.argument_groundings
        if grounding.basis in _VISUAL_GROUNDING_BASES
    }


def expand_goal_conditioned_physical_scope(
    *,
    problem: ProblemView,
    goal_review: GoalStateReview,
    contract: PhysicalSemanticContract,
    existing_subjects: Sequence[str],
) -> GoalConditionedPhysicalScope:
    """Expand a frozen physical slice after an independent goal review.

    Expansion is limited to movable source-roster objects affected by a
    physical goal delta or grounded through visible attributes.  An object
    known only to be inside a container is not queried image-only unless the
    goal reviewer explicitly grounded that same object visually.
    """

    objects = set(problem.objects)
    existing = sorted(set(existing_subjects))
    unknown_existing = set(existing).difference(objects)
    if unknown_existing:
        raise ValueError(f"Unknown existing physical subjects: {sorted(unknown_existing)}")

    types = _types_by_object(problem, contract)
    stable_roots = {
        object_id
        for object_id, object_types in types.items()
        if object_types.intersection(contract.stable_root_type_predicates)
    }
    nonreviewable = stable_roots | _robot_objects(problem)
    invalid_existing = set(existing).intersection(nonreviewable)
    if invalid_existing:
        raise ValueError(
            "Existing physical subjects must be movable non-root entities: "
            f"{sorted(invalid_existing)}"
        )

    if goal_review.status != "resolved":
        return GoalConditionedPhysicalScope(
            schema_version="unidomain-goal-conditioned-physical-scope-v1",
            existing_subjects=existing,
            changed_goal_objects=[],
            visually_grounded_objects=[],
            suppressed_hidden_objects=[],
            added_subjects=[],
            subjects_to_review=existing,
            reasons=["goal review is ambiguous; physical scope was not expanded"],
        )

    changed = _physical_goal_delta_objects(
        problem=problem,
        goal_review=goal_review,
        contract=contract,
    )
    visual = _visually_grounded_objects(goal_review).intersection(objects)
    modes = _location_modes(problem, contract)

    candidates = (changed | visual).difference(nonreviewable)
    hidden_only = {
        object_id
        for object_id in candidates.difference(visual)
        if modes.get(object_id) == {"inside"}
    }
    eligible = candidates.difference(hidden_only)
    added = sorted(eligible.difference(existing))
    expanded = sorted(set(existing) | set(added))

    reasons: List[str] = []
    if changed:
        reasons.append(
            "goal review changed physical endpoints: "
            + ", ".join(sorted(changed))
        )
    if visual:
        reasons.append(
            "goal review used image-grounded identities: "
            + ", ".join(sorted(visual))
        )
    if hidden_only:
        reasons.append(
            "inside-only nonvisual objects remain locked: "
            + ", ".join(sorted(hidden_only))
        )
    if added:
        reasons.append(
            "physical review scope expanded with: "
            + ", ".join(added)
        )
    else:
        reasons.append("goal review did not add a physical review subject")

    return GoalConditionedPhysicalScope(
        schema_version="unidomain-goal-conditioned-physical-scope-v1",
        existing_subjects=existing,
        changed_goal_objects=sorted(changed),
        visually_grounded_objects=sorted(visual),
        suppressed_hidden_objects=sorted(hidden_only),
        added_subjects=added,
        subjects_to_review=expanded,
        reasons=reasons,
    )


def _reference_tokens(value: str) -> Set[str]:
    return {
        token.casefold()
        for token in _TOKEN.findall(value)
        if token.casefold() not in _REFERENCE_STOPWORDS
    }


def _identifier_tokens(value: str) -> Set[str]:
    return {token.casefold() for token in _TOKEN.findall(value)}


def _visual_groundings(
    goal_review: GoalStateReview,
) -> Iterable[Tuple[str, str]]:
    for evidence in goal_review.evidence:
        for grounding in evidence.argument_groundings:
            if grounding.basis in _VISUAL_GROUNDING_BASES:
                yield grounding.referring_expression, grounding.object_id


def detect_cross_pass_identity_conflicts(
    *,
    final_problem: ProblemView,
    first_pass_problem: Optional[ProblemView],
    goal_review: GoalStateReview,
) -> CrossPassIdentityAudit:
    """Detect unresolved descriptive aliases without inventing a mapping.

    A conflict is raised when a visual referring expression exactly matches an
    ID from the first pass, while the selected final-pass ID does not encode
    that expression.  This does not claim that either ID is correct; it says a
    closed final roster is insufficient evidence for the alias equivalence.
    """

    visual_groundings = list(_visual_groundings(goal_review))
    if not visual_groundings:
        return CrossPassIdentityAudit(
            schema_version="unidomain-cross-pass-identity-audit-v1",
            status="NOT_APPLICABLE",
            conflicts=[],
            reasons=[
                "goal review did not use a visual referring expression"
            ],
        )
    if goal_review.status != "resolved":
        return CrossPassIdentityAudit(
            schema_version="unidomain-cross-pass-identity-audit-v1",
            status="NOT_APPLICABLE",
            conflicts=[],
            reasons=["goal review is ambiguous and cannot define selected identities"],
        )

    final_objects = set(final_problem.objects)
    if first_pass_problem is None:
        conflicts = []
        for referring_expression, selected_object_id in visual_groundings:
            reference_tokens = _reference_tokens(referring_expression)
            selected_tokens = _identifier_tokens(selected_object_id)
            if (
                not reference_tokens
                or reference_tokens.issubset(selected_tokens)
            ):
                continue
            conflicts.append(
                CrossPassAliasConflict(
                    code=(
                        "first_pass_roster_missing_for_visual_reference"
                    ),
                    referring_expressions=[referring_expression],
                    selected_object_id=selected_object_id,
                    first_pass_candidates=[],
                    explanation=(
                        f"{referring_expression!r} was grounded to opaque "
                        f"{selected_object_id!r}, but no first-pass roster "
                        "was provided to audit that identity across passes"
                    ),
                )
            )
        if conflicts:
            return CrossPassIdentityAudit(
                schema_version=(
                    "unidomain-cross-pass-identity-audit-v1"
                ),
                status="CONFLICT",
                conflicts=sorted(
                    conflicts,
                    key=lambda item: (
                        item.selected_object_id,
                        item.referring_expressions,
                    ),
                ),
                reasons=[
                    "visual identities with opaque IDs lack cross-pass evidence"
                ],
            )
        return CrossPassIdentityAudit(
            schema_version="unidomain-cross-pass-identity-audit-v1",
            status="NOT_PROVIDED",
            conflicts=[],
            reasons=[
                "the first pass was absent, but every visual reference is "
                "encoded by its selected final object ID"
            ],
        )

    first_tokens = {
        object_id: _identifier_tokens(object_id)
        for object_id in first_pass_problem.objects
    }
    conflicts: List[CrossPassAliasConflict] = []
    selected_references: Dict[str, Dict[str, Set[str]]] = defaultdict(dict)

    for referring_expression, selected_object_id in visual_groundings:
        reference_tokens = _reference_tokens(referring_expression)
        if not reference_tokens:
            continue
        first_candidates = sorted(
            object_id
            for object_id, tokens in first_tokens.items()
            if reference_tokens.issubset(tokens)
        )
        selected_references[selected_object_id][referring_expression] = set(
            first_candidates
        )
        selected_tokens = _identifier_tokens(selected_object_id)
        selected_is_descriptive_match = reference_tokens.issubset(selected_tokens)
        exact_alias_survives = selected_object_id in first_candidates
        if selected_is_descriptive_match or exact_alias_survives:
            continue
        if not first_candidates:
            conflicts.append(
                CrossPassAliasConflict(
                    code="visual_reference_has_no_cross_pass_anchor",
                    referring_expressions=[referring_expression],
                    selected_object_id=selected_object_id,
                    first_pass_candidates=[],
                    explanation=(
                        f"{referring_expression!r} selected opaque final ID "
                        f"{selected_object_id!r}, but neither perception-pass "
                        "roster contains a descriptive identity anchor"
                    ),
                )
            )
            continue
        conflict = CrossPassAliasConflict(
            code="unresolved_cross_pass_visual_alias",
            referring_expressions=[referring_expression],
            selected_object_id=selected_object_id,
            first_pass_candidates=first_candidates,
            explanation=(
                f"{referring_expression!r} matched first-pass IDs "
                f"{first_candidates}, but the goal review selected "
                f"{selected_object_id!r} from the final closed roster without "
                "an independently certified alias mapping"
            ),
        )
        conflicts.append(conflict)

    for selected_object_id, references in sorted(selected_references.items()):
        grounded_references = {
            expression: candidates
            for expression, candidates in references.items()
            if candidates
        }
        unique_expressions = sorted(grounded_references)
        if len(unique_expressions) < 2:
            continue
        candidate_sets = [
            grounded_references[expression]
            for expression in unique_expressions
        ]
        has_disjoint_aliases = any(
            left.isdisjoint(right)
            for index, left in enumerate(candidate_sets)
            for right in candidate_sets[index + 1 :]
        )
        if not has_disjoint_aliases:
            continue
        conflicts.append(
            CrossPassAliasConflict(
                code="multiple_visual_references_share_selected_object",
                referring_expressions=unique_expressions,
                selected_object_id=selected_object_id,
                first_pass_candidates=[],
                explanation=(
                    f"distinct visual references {unique_expressions} were all "
                    f"grounded to {selected_object_id!r}"
                ),
            )
        )

    conflicts = sorted(
        conflicts,
        key=lambda item: (
            item.code,
            item.selected_object_id,
            item.referring_expressions,
            item.first_pass_candidates,
        ),
    )
    if conflicts:
        missing_selected = sorted(
            {
                conflict.selected_object_id
                for conflict in conflicts
                if conflict.selected_object_id not in final_objects
            }
        )
        reasons = [
            "cross-pass visual aliases require independent identity reconciliation"
        ]
        if missing_selected:
            reasons.append(
                "goal review selected IDs absent from the final roster: "
                + ", ".join(missing_selected)
            )
        return CrossPassIdentityAudit(
            schema_version="unidomain-cross-pass-identity-audit-v1",
            status="CONFLICT",
            conflicts=conflicts,
            reasons=reasons,
        )

    return CrossPassIdentityAudit(
        schema_version="unidomain-cross-pass-identity-audit-v1",
        status="CLEAR",
        conflicts=[],
        reasons=["no unresolved cross-pass visual alias was detected"],
    )


__all__ = [
    "CrossPassAliasConflict",
    "CrossPassIdentityAudit",
    "GoalConditionedPhysicalScope",
    "detect_cross_pass_identity_conflicts",
    "expand_goal_conditioned_physical_scope",
]
