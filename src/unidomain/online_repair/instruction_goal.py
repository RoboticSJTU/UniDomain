"""Deterministic instruction-to-location-goal verification.

This verifier is intentionally narrower than a general language parser.  It
certifies final physical-location directives expressed with common imperative
placement verbs and returns ``UNKNOWN`` whenever grounding is not unique.  Its
purpose is to prevent an internally consistent PDDL goal from passing solely
because the released plan achieves that same, potentially mistranslated goal.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Literal, Optional, Set, Tuple

from pydantic import Field

from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.schemas import Atom, ProblemView, StrictModel

InstructionGoalStatus = Literal["PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE"]

_WORD = re.compile(r"[a-z]+|[0-9]+", re.IGNORECASE)
_COMMAND = re.compile(
    r"\b(?P<verb>put|place|fold|scrunch)\s+"
    r"(?P<subject>[^,.;]+?)\s+"
    r"(?P<preposition>into|in|on)\s+"
    r"(?P<target>[^,.;]+?)"
    r"(?="
    r"\s+and\s+(?:then\s+)?"
    r"(?:put|place|fold|scrunch|push|wipe|close|arrange|stack|"
    r"press|slide|silde|stir|take)\b"
    r"|[,.;]|$"
    r")",
    flags=re.IGNORECASE,
)
_STOPWORDS = {
    "a",
    "an",
    "back",
    "please",
    "the",
}
_COLLECTIVE = {"all", "other"}
_PRONOUNS = {"it", "them"}
_KNOWN_ATTRIBUTES = {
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


class InstructionGoalVerification(StrictModel):
    """Conservative certificate for imperative final-location directives."""

    status: InstructionGoalStatus
    expected_location_goal: List[Atom] = Field(default_factory=list)
    missing_location_goal: List[Atom] = Field(default_factory=list)
    unexpected_location_goal: List[Atom] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


def _tokens(value: str) -> List[str]:
    tokens = [token.casefold() for token in _WORD.findall(value)]
    result: List[str] = []
    for token in tokens:
        if token.endswith("s") and token[:-1] in {
            "block",
            "book",
            "bowl",
            "cup",
            "drawer",
            "plate",
        }:
            token = token[:-1]
        if token not in _STOPWORDS and token not in _COLLECTIVE:
            result.append(token)
    return result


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


def _features(
    object_id: str,
    object_types: Dict[str, Set[str]],
) -> Set[str]:
    result = set(_tokens(object_id))
    result.update(object_types.get(object_id, set()))
    return result


def _category_tokens(
    object_types: Dict[str, Set[str]],
) -> Set[str]:
    result = {
        "block",
        "book",
        "bowl",
        "cup",
        "drawer",
        "egg",
        "jujube",
        "paper",
        "plate",
        "rack",
        "spoon",
        "table",
        "tissue",
        "towel",
        "vegetable",
        "walnut",
        "corn",
    }
    for types in object_types.values():
        result.update(types)
    return result


def _ground_phrase(
    *,
    phrase: str,
    problem: ProblemView,
    object_types: Dict[str, Set[str]],
) -> List[str]:
    phrase_tokens = _tokens(phrase)
    if not phrase_tokens:
        return []
    collective = any(
        token.casefold() in _COLLECTIVE for token in _WORD.findall(phrase)
    )
    feature_map = {
        object_id: _features(object_id, object_types)
        for object_id in problem.objects
    }
    exact = sorted(
        object_id
        for object_id, features in feature_map.items()
        if set(phrase_tokens).issubset(features)
    )
    if exact:
        return exact if collective else exact

    # A visual attribute may be absent from the symbolic identifier.  It is
    # still uniquely grounded if exactly one object has the named category;
    # with multiple category objects we deliberately abstain.
    categories = _category_tokens(object_types)
    named_categories = set(phrase_tokens).intersection(categories)
    if len(named_categories) != 1:
        return []
    category = next(iter(named_categories))
    category_matches = sorted(
        object_id
        for object_id, features in feature_map.items()
        if category in features
    )
    if collective:
        return category_matches
    return category_matches if len(category_matches) == 1 else []


def _mention_aliases(
    object_id: str,
    object_types: Dict[str, Set[str]],
) -> Set[str]:
    features = _features(object_id, object_types)
    identifier_tokens = _tokens(object_id)
    aliases = {" ".join(identifier_tokens)} if identifier_tokens else set()
    aliases.update(features)
    if len(identifier_tokens) == 2:
        aliases.add(" ".join(reversed(identifier_tokens)))
    return {alias for alias in aliases if alias}


def _resolve_pronoun(
    *,
    prefix: str,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    object_types: Dict[str, Set[str]],
) -> List[str]:
    fixture_types = set(contract.fixture_type_predicates)
    candidates: List[Tuple[int, str]] = []
    for object_id in problem.objects:
        if object_types.get(object_id, set()).intersection(fixture_types):
            continue
        best = -1
        for alias in _mention_aliases(object_id, object_types):
            matches = list(
                re.finditer(
                    rf"\b{re.escape(alias)}\b",
                    prefix,
                    flags=re.IGNORECASE,
                )
            )
            if matches:
                best = max(best, matches[-1].start())
        if best >= 0:
            candidates.append((best, object_id))
    if not candidates:
        return []
    latest = max(offset for offset, _ in candidates)
    return sorted(
        object_id for offset, object_id in candidates if offset == latest
    )


def _relation_predicate(
    *,
    preposition: str,
    target: str,
    object_types: Dict[str, Set[str]],
    contract: PhysicalSemanticContract,
) -> Optional[str]:
    target_types = object_types.get(target, set())
    # The released language uses both "in the bowl" and colloquial
    # "on the bowl" for food placement, while the domain's direct-location
    # predicate is consistently ``in_bowl``.
    if preposition.casefold() == "on" and "bowl" in target_types:
        bowl_rules = [
            predicate
            for predicate, rule in contract.location_predicates.items()
            if (
                rule.mode == "inside"
                and "bowl" in rule.allowed_target_types
            )
        ]
        if len(bowl_rules) == 1:
            return bowl_rules[0]
    expected_mode = "inside" if preposition.casefold() in {"in", "into"} else "direct_support"
    specialized = []
    for predicate, rule in contract.location_predicates.items():
        if (
            predicate in {"holding", contract.stack_bridge_predicate}
            or rule.target_argument is None
            or rule.mode != expected_mode
            or not rule.allowed_target_types
        ):
            continue
        if target_types.intersection(rule.allowed_target_types):
            specialized.append(predicate)
    if len(specialized) == 1:
        return specialized[0]
    if not specialized and expected_mode == "direct_support":
        return contract.stack_bridge_predicate
    return None


def _atom_key(atom: Atom) -> Tuple[str, Tuple[str, ...], bool]:
    return atom.predicate, tuple(atom.arguments), atom.negated


def verify_instruction_goal(
    *,
    instruction: str,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    ignored_location_subjects: Iterable[str] = (),
) -> InstructionGoalVerification:
    """Check that final imperative placement directives occur in the PDDL goal.

    Multiple placements of the same subject are interpreted sequentially, so
    only the last stated location is a final-state requirement.
    """

    object_types = _types_by_object(problem, contract)
    goal_keys = {_atom_key(atom) for atom in problem.goal}
    expected_by_subject: Dict[str, Atom] = {}
    reasons: List[str] = []
    command_count = 0
    for match in _COMMAND.finditer(instruction):
        command_count += 1
        subject_phrase = match.group("subject").strip()
        subject_tokens = set(_tokens(subject_phrase))
        if subject_tokens and subject_tokens.issubset(_PRONOUNS):
            subjects = _resolve_pronoun(
                prefix=instruction[: match.start()],
                problem=problem,
                contract=contract,
                object_types=object_types,
            )
        else:
            subjects = _ground_phrase(
                phrase=subject_phrase,
                problem=problem,
                object_types=object_types,
            )
        targets = _ground_phrase(
            phrase=match.group("target"),
            problem=problem,
            object_types=object_types,
        )
        collective = any(
            token.casefold() in _COLLECTIVE
            for token in _WORD.findall(subject_phrase)
        )
        if not subjects or (not collective and len(subjects) != 1):
            reasons.append(
                f"placement subject {subject_phrase!r} is not uniquely grounded: "
                f"{subjects}"
            )
            continue
        if len(targets) != 1:
            reasons.append(
                f"placement target {match.group('target').strip()!r} is not "
                f"uniquely grounded: {targets}"
            )
            continue
        target = targets[0]
        predicate = _relation_predicate(
            preposition=match.group("preposition"),
            target=target,
            object_types=object_types,
            contract=contract,
        )
        if predicate is None:
            reasons.append(
                "placement relation cannot be selected uniquely for "
                f"{match.group('preposition')!r} {target!r}"
            )
            continue
        for subject in subjects:
            expected_atom = Atom(
                predicate=predicate,
                arguments=[subject, target],
            )
            verb = match.group("verb").casefold()
            state_predicate = {
                "fold": "folded",
                "scrunch": "scrunched",
            }.get(verb)
            if (
                state_predicate is not None
                and (
                    state_predicate,
                    (subject,),
                    False,
                ) in goal_keys
                and _atom_key(expected_atom) not in goal_keys
            ):
                # For manipulation verbs whose semantics require a support
                # surface, the terminal state predicate can encode the user
                # intent even when the redundant location literal is omitted.
                continue
            expected_by_subject[subject] = expected_atom

    ignored = set(ignored_location_subjects)
    actual_locations = [
        atom
        for atom in problem.goal
        if (
            not atom.negated
            and atom.predicate in contract.location_predicates
            and atom.predicate != "holding"
            and atom.arguments
            and atom.arguments[0] not in ignored
        )
    ]
    expected = [
        expected_by_subject[subject]
        for subject in sorted(expected_by_subject)
    ]
    actual_keys = {_atom_key(atom) for atom in actual_locations}
    expected_keys = {_atom_key(atom) for atom in expected}
    missing = [
        atom for atom in expected if _atom_key(atom) not in actual_keys
    ]
    unexpected = [
        atom for atom in actual_locations if _atom_key(atom) not in expected_keys
    ]

    if missing:
        return InstructionGoalVerification(
            status="FAIL",
            expected_location_goal=expected,
            missing_location_goal=missing,
            unexpected_location_goal=unexpected,
            reasons=[
                *reasons,
                "at least one grounded final placement directive is absent "
                "from the PDDL goal",
            ],
        )
    if reasons:
        return InstructionGoalVerification(
            status="UNKNOWN",
            expected_location_goal=expected,
            unexpected_location_goal=unexpected,
            reasons=reasons,
        )
    if unexpected:
        return InstructionGoalVerification(
            status="UNKNOWN",
            expected_location_goal=expected,
            unexpected_location_goal=unexpected,
            reasons=[
                "the PDDL goal contains a physical location that is not "
                "covered by a deterministically parsed final directive"
            ],
        )
    if command_count == 0 and not actual_locations:
        return InstructionGoalVerification(
            status="NOT_APPLICABLE",
            reasons=["no final physical-location directive requires checking"],
        )
    if command_count == 0:
        return InstructionGoalVerification(
            status="UNKNOWN",
            unexpected_location_goal=actual_locations,
            reasons=[
                "physical location goals exist, but the instruction wording "
                "is outside the deterministic placement grammar"
            ],
        )
    return InstructionGoalVerification(
        status="PASS",
        expected_location_goal=expected,
        reasons=[
            "every deterministically grounded final placement directive "
            "matches the PDDL goal"
        ],
    )


__all__ = [
    "InstructionGoalStatus",
    "InstructionGoalVerification",
    "verify_instruction_goal",
]
