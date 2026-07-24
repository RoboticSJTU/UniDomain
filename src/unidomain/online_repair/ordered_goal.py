"""Deterministic certificates for explicitly ordered stack goals.

The instruction is the source of truth for order.  A stack edge is directed
from the supported object to its immediate physical parent, so ``on(a, b)``
is represented as ``a -> b``.  The compiler deliberately returns UNKNOWN
when an instruction token or the stack root cannot be grounded uniquely.
"""

from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional, Set, Tuple

from pydantic import Field

from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.schemas import Atom, ProblemView, StrictModel

ParseStatus = Literal["parsed", "no_explicit_order", "ambiguous"]
GoalVerdict = Literal["PASS", "FAIL", "UNKNOWN"]
StackDirection = Literal["top_to_bottom", "bottom_to_top"]

_ORDINAL = (
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"ninth|tenth"
)
_COLON_CUE = re.compile(
    r"(?:\(\s*)?"
    r"(?P<from>from\s+)?"
    r"(?P<start>top|bottom)\s+to\s+(?P<end>bottom|top)"
    r"(?:\s*\))?\s*:\s*",
    flags=re.IGNORECASE,
)
_INLINE_CUE = re.compile(
    r"\bin\s+order\s+(?:from\s+)?"
    r"(?P<start>top|bottom)\s+to\s+(?P<end>bottom|top)\b",
    flags=re.IGNORECASE,
)
_LABELED_STACK_INTRO = re.compile(
    rf"(?:the\s+)?(?P<label>{_ORDINAL})\s+stack"
    r"\s+(?:should\s+)?(?:have|contain)\s+",
    flags=re.IGNORECASE,
)
_GENERIC_STACK_INTRO = re.compile(
    r"\b(?:arrange|stack)\s+(?:all\s+)?",
    flags=re.IGNORECASE,
)
_KNOWN_CATEGORY_PLURALS = {
    "blocks": "block",
    "bowls": "bowl",
    "books": "book",
    "cups": "cup",
    "plates": "plate",
}
_SEPARATOR = re.compile(r"\s*(?:,\s*(?:and\s+)?|\s+and\s+)\s*", re.I)
_NON_IDENTIFIER = re.compile(r"[^a-z0-9]+")


class OrderedStackGoal(StrictModel):
    """One fully grounded explicit stack, listed from top to bottom."""

    label: Optional[str] = None
    source_span: str
    direction: StackDirection
    item_tokens: List[str] = Field(min_length=2)
    object_ids: List[str] = Field(min_length=2)
    root_object: str
    expected_edges: List[Atom] = Field(min_length=2)


class OrderedGoalCompilation(StrictModel):
    """Result of parsing and grounding explicit stack declarations."""

    parse_status: ParseStatus
    stacks: List[OrderedStackGoal] = Field(default_factory=list)
    expected_goal_edges: List[Atom] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class OrderedGoalVerification(StrictModel):
    """Tri-state comparison of a released goal with the compiled certificate."""

    parse_status: ParseStatus
    verdict: GoalVerdict
    failure_kind: Optional[Literal["reversed", "mismatch"]] = None
    stacks: List[OrderedStackGoal] = Field(default_factory=list)
    expected_goal_edges: List[Atom] = Field(default_factory=list)
    missing_goal_edges: List[Atom] = Field(default_factory=list)
    conflicting_goal_edges: List[Atom] = Field(default_factory=list)
    reversed_stack_labels: List[str] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)


class _StackDeclaration(StrictModel):
    label: Optional[str] = None
    source_span: str
    direction: StackDirection
    category: Optional[str] = None
    item_tokens: List[str] = Field(default_factory=list)
    offset: int


def _normal(value: str) -> str:
    return _NON_IDENTIFIER.sub("_", value.casefold()).strip("_")


def _compact(value: str) -> str:
    return _NON_IDENTIFIER.sub("", value.casefold())


def _sentence_start(instruction: str, offset: int) -> int:
    return max(
        instruction.rfind(".", 0, offset),
        instruction.rfind(";", 0, offset),
        instruction.rfind("\n", 0, offset),
    ) + 1


def _category_from_body(body: str) -> Tuple[Optional[str], str]:
    """Remove a collective noun such as ``blocks`` from a list prefix."""

    stripped = body.strip()
    head = re.match(r"(?P<word>[a-z][a-z0-9_-]*)\s+", stripped, re.I)
    if head is None:
        return None, stripped
    word = head.group("word").casefold()
    if word in _KNOWN_CATEGORY_PLURALS:
        return _KNOWN_CATEGORY_PLURALS[word], stripped[head.end() :]
    return None, stripped


def _context_category(prefix: str) -> Optional[str]:
    """Find a useful item kind in the local clause before a colon cue."""

    introductions = list(_GENERIC_STACK_INTRO.finditer(prefix))
    if not introductions:
        return None
    body = prefix[introductions[-1].end() :].lstrip()
    first = re.match(r"(?P<word>[a-z][a-z0-9_-]*)\b", body, re.I)
    if first is None:
        return None
    word = first.group("word").casefold()
    return _KNOWN_CATEGORY_PLURALS.get(word)


def _context_label(prefix: str) -> Optional[str]:
    labels = list(re.finditer(rf"\b(?P<label>{_ORDINAL})\s+stack\b", prefix, re.I))
    if not labels:
        return None
    return labels[-1].group("label").casefold()


def _split_items(raw_items: str) -> List[str]:
    cleaned = raw_items.strip().strip(" \t\n,")
    if not cleaned:
        return []
    parts = [part.strip() for part in _SEPARATOR.split(cleaned)]
    return [part for part in parts if part]


def _direction(start: str, end: str) -> Optional[StackDirection]:
    start_key = start.casefold()
    end_key = end.casefold()
    if start_key == end_key:
        return None
    if start_key == "top":
        return "top_to_bottom"
    return "bottom_to_top"


def _parse_declarations(instruction: str) -> List[_StackDeclaration]:
    declarations: List[_StackDeclaration] = []
    for match in _COLON_CUE.finditer(instruction):
        end = len(instruction)
        for terminator in ".;\n":
            position = instruction.find(terminator, match.end())
            if position >= 0:
                end = min(end, position)
        raw_items = instruction[match.end() : end]
        direction = _direction(match.group("start"), match.group("end"))
        if direction is None:
            continue
        start = _sentence_start(instruction, match.start())
        prefix = instruction[start : match.start()]
        declarations.append(
            _StackDeclaration(
                label=_context_label(prefix),
                source_span=instruction[match.start() : end].strip(),
                direction=direction,
                category=_context_category(prefix),
                item_tokens=_split_items(raw_items),
                offset=match.start(),
            )
        )

    for match in _INLINE_CUE.finditer(instruction):
        start = _sentence_start(instruction, match.start())
        prefix = instruction[start : match.start()]
        labeled = list(_LABELED_STACK_INTRO.finditer(prefix))
        label: Optional[str] = None
        category: Optional[str] = None
        if labeled:
            intro = labeled[-1]
            label = intro.group("label").casefold()
            body = prefix[intro.end() :]
            category, body = _category_from_body(body)
        else:
            generic = list(_GENERIC_STACK_INTRO.finditer(prefix))
            body = prefix[generic[-1].end() :] if generic else prefix
            category, body = _category_from_body(body)
        direction = _direction(match.group("start"), match.group("end"))
        if direction is None:
            continue
        declarations.append(
            _StackDeclaration(
                label=label,
                source_span=instruction[start : match.end()].strip(),
                direction=direction,
                category=category,
                item_tokens=_split_items(body),
                offset=match.start(),
            )
        )

    declarations.sort(key=lambda declaration: declaration.offset)
    return declarations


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


def _category_matches(
    object_id: str,
    category: Optional[str],
    object_types: Dict[str, Set[str]],
) -> bool:
    if category is None:
        return False
    identifier = _normal(object_id)
    return (
        category in object_types[object_id]
        or identifier.startswith(category + "_")
        or identifier.startswith(category)
    )


def _token_matches(token: str, object_id: str) -> bool:
    token_normal = _normal(token)
    token_compact = _compact(token)
    identifier = _normal(object_id)
    if not token_normal or not token_compact:
        return False
    if token_normal == identifier or token_compact == _compact(object_id):
        return True

    parts = [part for part in identifier.split("_") if part]
    aliases = set(parts)
    if len(parts) > 1:
        aliases.add("_".join(parts[1:]))
    numeric_suffix = re.search(r"([0-9]+)$", identifier)
    if numeric_suffix is not None:
        aliases.add(numeric_suffix.group(1))
    compact_suffix = re.search(r"(?:block|bowl|book|cup|plate)([a-z0-9]+)$", identifier)
    if compact_suffix is not None:
        aliases.add(compact_suffix.group(1))
    return token_normal in aliases


def _ground_token(
    *,
    token: str,
    category: Optional[str],
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    object_types: Dict[str, Set[str]],
) -> List[str]:
    excluded = {
        object_id
        for object_id, types in object_types.items()
        if types.intersection(contract.stable_root_type_predicates)
    }
    excluded.update(
        atom.arguments[0]
        for atom in problem.init
        if (
            not atom.negated
            and atom.predicate == "hand_free"
            and atom.arguments
        )
    )
    candidates = [
        object_id
        for object_id in problem.objects
        if object_id not in excluded and _token_matches(token, object_id)
    ]
    category_candidates = [
        object_id
        for object_id in candidates
        if _category_matches(object_id, category, object_types)
    ]
    # When the instruction explicitly names a category, falling back to a
    # differently typed object is an unsafe visual-attribute match (for
    # example, grounding "red block" to ``book_red``).  An empty
    # category-constrained set is ambiguity, not permission to cross types.
    if category is None:
        return candidates
    known_categories = set(_KNOWN_CATEGORY_PLURALS.values())
    compatible_untyped = []
    for object_id in candidates:
        identifier = _normal(object_id)
        observed_categories = set(object_types[object_id]).intersection(
            known_categories
        )
        observed_categories.update(
            known_category
            for known_category in known_categories
            if (
                identifier.startswith(known_category + "_")
                or identifier.startswith(known_category)
            )
        )
        if not observed_categories:
            compatible_untyped.append(object_id)
    return sorted(set(category_candidates + compatible_untyped))


def _root_candidates(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    object_types: Dict[str, Set[str]],
) -> List[str]:
    rule = contract.location_predicates[contract.stack_root_predicate]
    allowed_types = set(rule.allowed_target_types)
    return sorted(
        object_id
        for object_id, types in object_types.items()
        if types.intersection(allowed_types)
    )


def compile_ordered_goal(
    instruction: str,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> OrderedGoalCompilation:
    """Compile explicit stack order into task-ID-free directed goal edges."""

    declarations = _parse_declarations(instruction)
    if not declarations:
        return OrderedGoalCompilation(
            parse_status="no_explicit_order",
            reasons=["instruction has no supported explicit stack-order cue"],
        )

    object_types = _types_by_object(problem, contract)
    roots = _root_candidates(problem, contract, object_types)
    reasons: List[str] = []
    if len(roots) != 1:
        reasons.append(
            "stack root is not uniquely grounded from typed objects: "
            f"{roots}"
        )

    stacks: List[OrderedStackGoal] = []
    used_objects: Set[str] = set()
    for declaration_index, declaration in enumerate(declarations, start=1):
        label = declaration.label or f"stack_{declaration_index}"
        if len(declaration.item_tokens) < 2:
            reasons.append(f"{label} has fewer than two ordered items")
            continue

        grounded: List[str] = []
        declaration_failed = False
        for token in declaration.item_tokens:
            candidates = _ground_token(
                token=token,
                category=declaration.category,
                problem=problem,
                contract=contract,
                object_types=object_types,
            )
            if len(candidates) != 1:
                reasons.append(
                    f"{label} item {token!r} is not uniquely grounded: "
                    f"{sorted(candidates)}"
                )
                declaration_failed = True
                continue
            grounded.append(candidates[0])
        if declaration_failed or len(grounded) != len(declaration.item_tokens):
            continue
        if len(grounded) != len(set(grounded)):
            reasons.append(f"{label} grounds multiple items to the same object")
            continue
        overlap = used_objects.intersection(grounded)
        if overlap:
            reasons.append(
                f"objects occur in more than one explicit stack: {sorted(overlap)}"
            )
            continue
        if len(roots) != 1:
            continue

        top_to_bottom = list(grounded)
        if declaration.direction == "bottom_to_top":
            top_to_bottom.reverse()
        root = roots[0]
        edges = [
            Atom(
                predicate=contract.stack_bridge_predicate,
                arguments=[upper, lower],
            )
            for upper, lower in zip(top_to_bottom, top_to_bottom[1:])
        ]
        edges.append(
            Atom(
                predicate=contract.stack_root_predicate,
                arguments=[top_to_bottom[-1], root],
            )
        )
        stacks.append(
            OrderedStackGoal(
                label=declaration.label,
                source_span=declaration.source_span,
                direction=declaration.direction,
                item_tokens=declaration.item_tokens,
                object_ids=top_to_bottom,
                root_object=root,
                expected_edges=edges,
            )
        )
        used_objects.update(grounded)

    if reasons or len(stacks) != len(declarations):
        return OrderedGoalCompilation(
            parse_status="ambiguous",
            stacks=stacks,
            expected_goal_edges=[
                edge for stack in stacks for edge in stack.expected_edges
            ],
            reasons=reasons or ["not every explicit stack could be compiled"],
        )
    return OrderedGoalCompilation(
        parse_status="parsed",
        stacks=stacks,
        expected_goal_edges=[
            edge for stack in stacks for edge in stack.expected_edges
        ],
    )


def _atom_key(atom: Atom) -> Tuple[str, Tuple[str, ...]]:
    return atom.predicate, tuple(atom.arguments)


def _actual_stack_edges(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    ordered_subjects: Set[str],
) -> List[Atom]:
    predicates = {
        contract.stack_bridge_predicate,
        contract.stack_root_predicate,
    }
    result: List[Atom] = []
    for atom in problem.goal:
        if atom.negated or atom.predicate not in predicates:
            continue
        rule = contract.location_predicates[atom.predicate]
        if len(atom.arguments) <= rule.subject_argument:
            continue
        if atom.arguments[rule.subject_argument] in ordered_subjects:
            result.append(atom)
    return result


def _reverse_edge_keys(
    stack: OrderedStackGoal,
    contract: PhysicalSemanticContract,
) -> Set[Tuple[str, Tuple[str, ...]]]:
    reversed_objects = list(reversed(stack.object_ids))
    edges = [
        Atom(
            predicate=contract.stack_bridge_predicate,
            arguments=[upper, lower],
        )
        for upper, lower in zip(reversed_objects, reversed_objects[1:])
    ]
    edges.append(
        Atom(
            predicate=contract.stack_root_predicate,
            arguments=[reversed_objects[-1], stack.root_object],
        )
    )
    return {_atom_key(edge) for edge in edges}


def compare_ordered_goal(
    compilation: OrderedGoalCompilation,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> OrderedGoalVerification:
    """Compare a complete released goal against a compiled order certificate."""

    if compilation.parse_status != "parsed":
        return OrderedGoalVerification(
            parse_status=compilation.parse_status,
            verdict="UNKNOWN",
            stacks=compilation.stacks,
            expected_goal_edges=compilation.expected_goal_edges,
            reasons=compilation.reasons,
        )

    expected_keys = {
        _atom_key(atom) for atom in compilation.expected_goal_edges
    }
    positive_goal_keys = {
        _atom_key(atom) for atom in problem.goal if not atom.negated
    }
    missing = [
        atom
        for atom in compilation.expected_goal_edges
        if _atom_key(atom) not in positive_goal_keys
    ]

    ordered_subjects = {
        object_id
        for stack in compilation.stacks
        for object_id in stack.object_ids
    }
    actual_edges = _actual_stack_edges(problem, contract, ordered_subjects)
    conflicting = [
        atom for atom in actual_edges if _atom_key(atom) not in expected_keys
    ]
    if not missing and not conflicting:
        return OrderedGoalVerification(
            parse_status="parsed",
            verdict="PASS",
            stacks=compilation.stacks,
            expected_goal_edges=compilation.expected_goal_edges,
            reasons=["released goal exactly covers every ordered support edge"],
        )

    actual_keys = {_atom_key(atom) for atom in actual_edges}
    reversed_labels = [
        stack.label or f"stack_{index}"
        for index, stack in enumerate(compilation.stacks, start=1)
        if _reverse_edge_keys(stack, contract).issubset(actual_keys)
    ]
    all_reversed = len(reversed_labels) == len(compilation.stacks)
    reasons = []
    if reversed_labels:
        reasons.append(
            "released goal reverses top-to-bottom order for: "
            + ", ".join(reversed_labels)
        )
    if missing:
        reasons.append(
            "released goal misses expected edges: "
            + ", ".join(atom.canonical() for atom in missing)
        )
    if conflicting:
        reasons.append(
            "released goal has conflicting stack edges: "
            + ", ".join(atom.canonical() for atom in conflicting)
        )
    return OrderedGoalVerification(
        parse_status="parsed",
        verdict="FAIL",
        failure_kind="reversed" if all_reversed else "mismatch",
        stacks=compilation.stacks,
        expected_goal_edges=compilation.expected_goal_edges,
        missing_goal_edges=missing,
        conflicting_goal_edges=conflicting,
        reversed_stack_labels=reversed_labels,
        reasons=reasons,
    )


def verify_ordered_goal(
    instruction: str,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> OrderedGoalVerification:
    """Compile and compare an explicit ordered-stack instruction."""

    compilation = compile_ordered_goal(instruction, problem, contract)
    return compare_ordered_goal(compilation, problem, contract)


__all__ = [
    "GoalVerdict",
    "OrderedGoalCompilation",
    "OrderedGoalVerification",
    "OrderedStackGoal",
    "ParseStatus",
    "compile_ordered_goal",
    "compare_ordered_goal",
    "verify_ordered_goal",
]
