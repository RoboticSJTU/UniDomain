"""Task-ID-free inputs and prompts for independent Week-4 reviewers."""

from __future__ import annotations

import json
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.schemas import (
    EntityRosterEntry,
    GoalReviewInput,
    GoalStateReview,
    PhysicalReviewInput,
    PhysicalStateReview,
    PlanStep,
    PredicateDescriptor,
    ProblemView,
)
from unidomain.online_repair.sexpr import parse_all


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )


def _predicate_descriptor(
    declaration: str,
    description: str,
) -> PredicateDescriptor:
    expressions = parse_all(declaration)
    if len(expressions) != 1:
        raise ValueError(f"Malformed predicate declaration: {declaration!r}")
    expression = expressions[0]
    if (
        not isinstance(expression, list)
        or not expression
        or not all(isinstance(token, str) for token in expression)
    ):
        raise ValueError(f"Malformed predicate declaration: {declaration!r}")
    return PredicateDescriptor(
        name=expression[0],
        arity=len(expression) - 1,
        description=str(description).strip(),
    )


def predicate_descriptors(
    domain_predicates: Mapping[str, str],
) -> List[PredicateDescriptor]:
    """Parse the released domain's declarations without exposing actions."""

    descriptors = [
        _predicate_descriptor(declaration, description)
        for declaration, description in domain_predicates.items()
    ]
    names = [descriptor.name for descriptor in descriptors]
    if len(names) != len(set(names)):
        raise ValueError("Domain contains duplicate predicate names")
    return sorted(descriptors, key=lambda descriptor: descriptor.name)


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


def _entity_roster(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> List[EntityRosterEntry]:
    types = _types_by_object(problem, contract)
    return [
        EntityRosterEntry(
            object_id=object_id,
            type_predicates=sorted(types[object_id]),
        )
        for object_id in problem.objects
    ]


def _robot_objects(problem: ProblemView) -> Set[str]:
    robots = {
        atom.arguments[0]
        for atom in problem.init
        if (
            not atom.negated
            and atom.predicate == "hand_free"
            and len(atom.arguments) == 1
        )
    }
    robots.update(
        atom.arguments[0]
        for atom in problem.init
        if (
            not atom.negated
            and atom.predicate == "holding"
            and len(atom.arguments) == 2
        )
    )
    return robots


def select_physical_review_subjects(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> List[str]:
    """Select visible-support slices without querying hidden container contents."""

    types = _types_by_object(problem, contract)
    robots = _robot_objects(problem)
    fixtures = {
        object_id
        for object_id, object_types in types.items()
        if object_types.intersection(contract.stable_root_type_predicates)
    }
    locations: Dict[str, Set[Tuple[str, Optional[str]]]] = {}
    for atom in problem.init:
        rule = contract.location_predicates.get(atom.predicate)
        if (
            atom.negated
            or rule is None
            or rule.subject_argument >= len(atom.arguments)
        ):
            continue
        subject = atom.arguments[rule.subject_argument]
        target = (
            atom.arguments[rule.target_argument]
            if rule.target_argument is not None
            else None
        )
        locations.setdefault(subject, set()).add((atom.predicate, target))

    del plan
    candidates = {
        subject
        for subject, options in locations.items()
        if (
            any(
                contract.location_predicates[predicate].mode
                in {"direct_support", "held"}
                for predicate, _ in options
            )
        )
    }
    return sorted(
        candidate
        for candidate in candidates
        if (
            candidate in types
            and candidate not in robots
            and candidate not in fixtures
        )
    )


def build_goal_review_input(
    *,
    problem: ProblemView,
    instruction: str,
    contract: PhysicalSemanticContract,
    domain_predicates: Mapping[str, str],
) -> GoalReviewInput:
    """Build an independent goal-grounding request without the old goal/init."""

    return GoalReviewInput(
        schema_version="unidomain-goal-review-input-v1",
        instruction=instruction,
        entity_roster=_entity_roster(problem, contract),
        allowed_goal_predicates=predicate_descriptors(domain_predicates),
    )


def build_physical_review_input(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
    domain_predicates: Mapping[str, str],
    subjects_to_review: Optional[Sequence[str]] = None,
) -> PhysicalReviewInput:
    """Build an image-only state request with no instruction, goal, or old edges."""

    available = {
        descriptor.name
        for descriptor in predicate_descriptors(domain_predicates)
    }
    missing = set(contract.location_predicates).difference(available)
    if missing:
        raise ValueError(
            f"Physical contract references undefined predicates: {sorted(missing)}"
        )
    if subjects_to_review is None:
        subjects = select_physical_review_subjects(
            problem=problem,
            plan=plan,
            contract=contract,
        )
    else:
        roster_ids = set(problem.objects)
        unknown = set(subjects_to_review).difference(roster_ids)
        if unknown:
            raise ValueError(
                f"Unknown physical review subjects: {sorted(unknown)}"
            )
        types = _types_by_object(problem, contract)
        robots = _robot_objects(problem)
        stable_fixtures = {
            object_id
            for object_id, object_types in types.items()
            if object_types.intersection(
                contract.stable_root_type_predicates
            )
        }
        invalid = set(subjects_to_review).intersection(
            robots | stable_fixtures
        )
        if invalid:
            raise ValueError(
                "Physical review subjects must be movable non-root "
                f"entities: {sorted(invalid)}"
            )
        # A gate can discover the same entity through several failed
        # constraints.  Keep the first occurrence so the prompt and response
        # contract remain deterministic.
        subjects = list(dict.fromkeys(subjects_to_review))
    if not subjects:
        raise ValueError("No physical review subjects were selected")
    existing_fixture_types = {
        type_name
        for entry in _entity_roster(problem, contract)
        for type_name in entry.type_predicates
        if type_name in contract.stable_root_type_predicates
    }
    return PhysicalReviewInput(
        schema_version="unidomain-physical-review-input-v1",
        entity_roster=_entity_roster(problem, contract),
        subjects_to_review=subjects,
        physical_parent_kinds=[
            "direct_support",
            "inside",
            "held",
            "floor_support",
        ],
        allowed_new_fixture_types=sorted(
            set(contract.stable_root_type_predicates)
            - existing_fixture_types
        ),
    )


def _schema_without_titles(model) -> Dict[str, object]:
    schema = model.model_json_schema()

    def strip_titles(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: strip_titles(child)
                for key, child in value.items()
                if key != "title"
            }
        if isinstance(value, list):
            return [strip_titles(child) for child in value]
        return value

    return strip_titles(schema)


def render_goal_review_prompt(review_input: GoalReviewInput) -> str:
    """Render a full-goal prompt that never exposes the previous symbolic goal."""

    payload = _canonical_json(review_input.model_dump(mode="json"))
    output_schema = _canonical_json(_schema_without_titles(GoalStateReview))
    return f"""You are an independent robot-task goal grounder.

Use the attached image, the natural-language instruction, and the symbolic
entity roster below. You are not given the previous PDDL goal or initial state.
Generate the complete desired goal from scratch; never edit or copy an old
literal.

First separate current-state context from requested effects. A declarative
sentence such as "an object is in a drawer" describes the starting scene and is
not a goal unless the instruction explicitly requests that relation as a
desired result. Compile all and only requested or desired effects.

For directional relations, preserve argument order exactly. For instructions
that describe a stack from top to bottom, the top object is the first argument
of `on`, each following object is its direct support, and the bottom object is
directly on the named table. Include every requested effect and no unrequested
current-state fact.
Prefer the target-type-specific location predicate whenever the roster and
allowed predicates provide one: for example, support by a plate uses
`on_plate`, support by a rack uses `on_rack`, and support by a table uses
`on_table`. Use generic `on` only when no more specific predicate matches the
target type, including movable-on-movable stacking.
Do not output operational bookkeeping such as `clear` or `hand_free` unless the
instruction explicitly requests that state; ordinary placement wording does not
request those helper predicates.

Object IDs are symbolic labels. Ground color, printed title, side, or other
references to those exact IDs using visible evidence in the image. When an ID
encodes a printed title or category, first locate that exact visible entity
(using OCR when useful), then read its requested color or spatial attribute;
never infer an object's appearance from its ID. Confidence is limited by the
least certain argument grounding. If an instruction reference cannot be matched
reliably, return `ambiguous` instead of guessing. An ambiguous result may retain
only the literals that are already certain, but must not fill an unresolved
clause. Every retained literal needs its instruction span and concise grounding
evidence. `instruction_span` must be a contiguous substring of the supplied
instruction; capitalization may differ, but words and punctuation may not.

Image visibility is not required for an object that is uniquely identified by
the instruction and roster. For example, a uniquely named item stated to be
inside a closed drawer can use `instruction_identifier` even when hidden. Use
the image only when a visible attribute such as color, title, or side is needed
to distinguish candidates.

For an explicit ordered stack list, ground every listed reference but do not
invent a different order. A deterministic compiler will enforce the declared
top-to-bottom or bottom-to-top direction after grounding.

Input:
{payload}

Return exactly one JSON object matching this schema. Do not use Markdown and do
not add fields:
{output_schema}
"""


def render_physical_review_prompt(review_input: PhysicalReviewInput) -> str:
    """Render an image-only direct-parent reconstruction prompt."""

    payload = _canonical_json(review_input.model_dump(mode="json"))
    output_schema = _canonical_json(_schema_without_titles(PhysicalStateReview))
    return f"""You are an independent image-only physical-state observer.

Use only the attached image and the task-free symbolic roster below. You are not
given an instruction, desired goal, previous location predicates, or plan. For
every `subjects_to_review` entry, reconstruct its current immediate physical
parent. Report direct contact or containment: do not skip a rack, tray, book,
plate, or other intermediate support to report a macro ancestor such as a
table.

Choose only a physical parent kind: `direct_support`, `inside`, `held`, or
`floor_support`. The first three require the immediate parent ID;
`floor_support` has no parent. Do not choose PDDL predicates—the deterministic
compiler will map physical parent kind and parent type into the domain. If pixels
cannot decide between parents, return `ambiguous` with alternatives. If the
source entity cannot be found, return `not_visible`; never infer its location
from its name.

For `direct_support`, the subject is the object above/resting on the target and
the target is the immediately lower supporting object. In a vertical stack
top/middle/bottom, report top->middle and middle->bottom, never the reverse.
Before resolving a pair, verify visible contact and spatial adjacency; distant
objects with similar colors or names cannot support one another. Object IDs are
labels, not spatial assertions. State the relative/contact evidence in
`visible_evidence`.

The JSON `target` always names what is BELOW and supporting the `subject`.
Generic example: if A is visibly above B, B is above C, and C rests on table T,
the only correct decisions are A->B, B->C, and C->T. Never output B->A or C->B.
The top object is not `floor_support` merely because nothing is above it; its
support is the object immediately below it.

Before writing any arrows, silently read each visible vertical stack from
visually TOP to visually BOTTOM using object colors or other visible
identifiers. Whenever a stack contains two or more reviewed subjects, include
that canonical order in `ordered_support_chains`. Its `root_kind` and
`root_target` describe what is directly below the bottom item. Then make the
per-subject decisions agree exactly with that order. The deterministic compiler
uses the ordered chain to prevent an accidental reversal while translating
visual order into support arrows. Every `top_to_bottom` item must come from
`subjects_to_review`: never put a rack, table, fixture, or unreviewed object in
that list—use it as `root_target` instead. If fewer than two reviewed subjects
belong to the same vertical stack, return no chain for that stack. Do not list a
horizontal row as a stack.

An upright rack supports each item through its own slot or contact bars.
Side-by-side or front-to-back plates/books in different rack slots do not
support one another, even when their silhouettes overlap in the 2-D image or
one appears slightly higher. `in front of`, `behind`, projected overlap, and
mere adjacency are not support evidence. A movable-on-movable stack requires a
gravity-bearing contact: the upper object's lower face rests on the lower
object's upper face.

Map an unmodeled thin covering such as cloth or paper to the represented support
beneath it. If the roster contains a table and objects rest on its horizontal
working surface, select that table, not `floor_support`. Use `floor_support`
only for clear contact with an actual room floor/ground plane, not as a fallback
for an uncertain table.

For a resolved decision, confidence must reflect the selected parent. Include
every visually plausible competing parent in `alternatives`; the deterministic
acceptance gate requires the selected confidence to exceed the best alternative
by at least 0.20. Do not inflate confidence to pass the gate.

The old symbolic roster may omit a visibly obvious fixed support/container. In
that case, `added_fixtures` may introduce only a fixed entity whose type is in
`allowed_new_fixture_types`, with a new collision-free lowercase ID and concrete
visual evidence. Do not add movable task objects. A selected decision may use
that new fixture as its target.
First match every visible fixture to existing roster entries by type and scene
role. You may add a fixture only when its fixture type is entirely absent from
the roster; a color or descriptive-name difference never justifies duplicating
an existing typed fixture. The `allowed_new_fixture_types` list has already had
all represented fixture types removed: if a type is not literally in that list,
`added_fixtures` must not contain it. The fixture itself must have visible,
spatially bounded pixels. Never infer an invisible rack, shelf, or support from
the neatness, stability, or alignment of a stack.

Return exactly one decision for every requested subject and no other subject.
Use visual evidence, not hidden reasoning or task usefulness.

Input:
{payload}

Return exactly one JSON object matching this schema. Do not use Markdown and do
not add fields:
{output_schema}
"""


__all__ = [
    "build_goal_review_input",
    "build_physical_review_input",
    "predicate_descriptors",
    "render_goal_review_prompt",
    "render_physical_review_prompt",
    "select_physical_review_subjects",
]
