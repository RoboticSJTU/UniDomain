"""Generate an observation-complete domain without modifying the source domain."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

from unidomain.phygraph.compiler import (
    CompilationError,
    validate_observation_spec,
)
from unidomain.phygraph.schemas import ObservationSpec
from unidomain.schemas.typings import Paths

SExpression = Union[str, List["SExpression"]]


def _parse_sexpression(text: str) -> SExpression:
    text = "\n".join(line.split(";", 1)[0] for line in text.splitlines())
    tokens = text.replace("(", " ( ").replace(")", " ) ").split()
    stack: List[List[SExpression]] = []
    roots: List[SExpression] = []
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            if not stack:
                raise CompilationError("Unbalanced ')' in action definition")
            expression = stack.pop()
            if stack:
                stack[-1].append(expression)
            else:
                roots.append(expression)
        elif stack:
            stack[-1].append(token)
        else:
            roots.append(token)
    if stack:
        raise CompilationError("Unbalanced '(' in action definition")
    if len(roots) != 1:
        raise CompilationError("Expected one action S-expression")
    return roots[0]


def _serialize_sexpression(expression: SExpression) -> str:
    if isinstance(expression, str):
        return expression
    return "(" + " ".join(_serialize_sexpression(item) for item in expression) + ")"


def _has_positive_top_level_conjunct(
    precondition: SExpression,
    condition: SExpression,
) -> bool:
    if precondition == condition:
        return True
    if not isinstance(precondition, list) or not precondition:
        return False
    return precondition[0] == "and" and condition in precondition[1:]


def _add_action_condition(
    action_text: str,
    action_name: str,
    condition: SExpression,
    required_parameter: str,
) -> str:
    parsed = _parse_sexpression(action_text)
    if not isinstance(parsed, list) or len(parsed) < 2:
        raise CompilationError(f"Malformed action {action_name!r}")
    if parsed[0:2] != [":action", action_name]:
        raise CompilationError(
            f"Operator key {action_name!r} does not match action header {parsed[0:2]!r}"
        )

    try:
        parameters_index = parsed.index(":parameters")
        precondition_index = parsed.index(":precondition")
    except ValueError as error:
        raise CompilationError(
            f"Action {action_name!r} lacks parameters or precondition"
        ) from error

    if parameters_index + 1 >= len(parsed) or not isinstance(
        parsed[parameters_index + 1], list
    ):
        raise CompilationError(f"Malformed parameters in action {action_name!r}")
    parameters = parsed[parameters_index + 1]
    if required_parameter not in parameters:
        raise CompilationError(
            f"Guard parameter {required_parameter!r} is not declared by action "
            f"{action_name!r}"
        )

    if precondition_index + 1 >= len(parsed) or not isinstance(
        parsed[precondition_index + 1], list
    ):
        raise CompilationError(f"Malformed precondition in action {action_name!r}")
    precondition = parsed[precondition_index + 1]
    if _has_positive_top_level_conjunct(precondition, condition):
        return _serialize_sexpression(parsed)
    if precondition and precondition[0] == "and":
        precondition.append(condition)
    else:
        parsed[precondition_index + 1] = ["and", precondition, condition]
    return _serialize_sexpression(parsed)


def _add_action_guard(
    action_text: str,
    action_name: str,
    predicate: str,
    parameter: str,
) -> str:
    return _add_action_condition(
        action_text,
        action_name,
        [predicate, parameter],
        parameter,
    )


def _append_top_level_conjunct(
    expression: SExpression,
    condition: SExpression,
) -> Tuple[SExpression, bool]:
    """Append a conjunct without treating a nested occurrence as sufficient."""

    if _has_positive_top_level_conjunct(expression, condition):
        return expression, False
    if isinstance(expression, list) and expression and expression[0] == "and":
        expression.append(condition)
        return expression, True
    return ["and", expression, condition], True


def _action_sections(
    parsed: SExpression,
    action_name: str,
) -> Tuple[List[SExpression], int, int]:
    if not isinstance(parsed, list) or parsed[0:2] != [":action", action_name]:
        raise CompilationError(f"Malformed action {action_name!r}")
    try:
        parameters_index = parsed.index(":parameters")
        precondition_index = parsed.index(":precondition")
        effect_index = parsed.index(":effect")
    except ValueError as error:
        raise CompilationError(
            f"Action {action_name!r} lacks parameters, precondition, or effect"
        ) from error
    if parameters_index + 1 >= len(parsed) or not isinstance(
        parsed[parameters_index + 1], list
    ):
        raise CompilationError(f"Malformed parameters in action {action_name!r}")
    for index, label in (
        (precondition_index, "precondition"),
        (effect_index, "effect"),
    ):
        if index + 1 >= len(parsed) or not isinstance(parsed[index + 1], list):
            raise CompilationError(f"Malformed {label} in action {action_name!r}")
    return parsed[parameters_index + 1], precondition_index, effect_index


def _top_level_conjuncts(expression: SExpression) -> List[SExpression]:
    if isinstance(expression, list) and expression and expression[0] == "and":
        return expression[1:]
    return [expression]


def _negative_atom(expression: SExpression) -> Union[List[SExpression], None]:
    if (
        isinstance(expression, list)
        and len(expression) == 2
        and expression[0] == "not"
        and isinstance(expression[1], list)
        and expression[1]
    ):
        return expression[1]
    return None


def _support_argument_layouts(
    observation_spec: ObservationSpec,
) -> Dict[str, Tuple[int, Union[int, None]]]:
    """Return subject/target atom indexes for physical support predicates."""

    layouts: Dict[str, Tuple[int, Union[int, None]]] = {}
    rules = [*observation_spec.support_rules, observation_spec.generic_support_rule]
    for rule in rules:
        arguments = list(rule.arguments)
        subject_index = arguments.index("subject") + 1
        target_index = arguments.index("target") + 1 if "target" in arguments else None
        layout = (subject_index, target_index)
        previous = layouts.get(rule.predicate)
        if previous is not None and previous != layout:
            raise CompilationError(
                f"Support predicate {rule.predicate!r} has conflicting argument layouts"
            )
        layouts[rule.predicate] = layout
    missing_exclusive = set(
        observation_spec.clear_rule.exclusive_support_predicates
    ).difference(layouts)
    if missing_exclusive:
        raise CompilationError(
            "Exclusive support predicates lack physical argument mappings: "
            f"{sorted(missing_exclusive)}"
        )
    return layouts


def _enforce_clear_action_invariant(
    action_text: str,
    action_name: str,
    observation_spec: ObservationSpec,
    support_layouts: Dict[str, Tuple[int, Union[int, None]]],
) -> Tuple[str, bool]:
    """Keep ``clear == top-free and not-held`` true across domain actions.

    Pickup transitions require and consume ``clear(object)``.  Releasing a held
    object restores its own ``clear`` fact.  Binary direct-support effects mark
    their target occupied; predicates declared exclusive additionally require a
    clear target and restore it when their sole support edge is removed.
    """

    parsed = _parse_sexpression(action_text)
    parameters, precondition_index, effect_index = _action_sections(
        parsed, action_name
    )
    precondition = parsed[precondition_index + 1]
    effect = parsed[effect_index + 1]
    original_effects = _top_level_conjuncts(effect)
    context_predicates = {
        guard.context_predicate for guard in observation_spec.stack_context_guards
    }

    def is_generated_context_effect(item: SExpression) -> bool:
        return (
            isinstance(item, list)
            and len(item) == 3
            and item[0] == "when"
            and isinstance(item[2], list)
            and bool(item[2])
            and item[2][0] in context_predicates
        )

    unsupported_effects = [
        item
        for item in original_effects
        if isinstance(item, list)
        and item
        and (
            item[0] == "forall"
            or (item[0] == "when" and not is_generated_context_effect(item))
        )
    ]
    if unsupported_effects:
        raise CompilationError(
            "Cannot soundly maintain clear through conditional or quantified "
            f"effects in action {action_name!r}"
        )
    positive_atoms = [
        item
        for item in original_effects
        if isinstance(item, list)
        and item
        and isinstance(item[0], str)
        and item[0] not in {"not", "when", "forall"}
    ]
    negative_atoms = [
        atom for item in original_effects if (atom := _negative_atom(item)) is not None
    ]

    clear_predicate = observation_spec.clear_rule.predicate
    holding_predicate = observation_spec.holding_predicate
    exclusive = set(observation_spec.clear_rule.exclusive_support_predicates)
    additions_to_precondition: List[SExpression] = []
    additions_to_effect: List[SExpression] = []

    for atom in positive_atoms:
        if atom[0] == holding_predicate and len(atom) != 3:
            raise CompilationError(
                f"Malformed holding effect in action {action_name!r}: {atom!r}"
            )
        if atom[0] == holding_predicate:
            held_object = atom[2]
            additions_to_precondition.append([clear_predicate, held_object])
            additions_to_effect.append(["not", [clear_predicate, held_object]])

        layout = support_layouts.get(str(atom[0]))
        if layout is None:
            continue
        subject_index, target_index = layout
        required_index = (
            subject_index
            if target_index is None
            else max(subject_index, target_index)
        )
        if required_index >= len(atom):
            raise CompilationError(
                f"Malformed support effect in action {action_name!r}: {atom!r}"
            )
        if target_index is None:
            continue
        subject = atom[subject_index]
        target = atom[target_index]
        additions_to_precondition.append(["not", ["=", subject, target]])
        additions_to_effect.append(["not", [clear_predicate, target]])
        if atom[0] in exclusive:
            additions_to_precondition.append([clear_predicate, target])

    for atom in negative_atoms:
        if atom[0] == holding_predicate and len(atom) != 3:
            raise CompilationError(
                f"Malformed holding effect in action {action_name!r}: {atom!r}"
            )
        if atom[0] == holding_predicate:
            additions_to_effect.append([clear_predicate, atom[2]])

        layout = support_layouts.get(str(atom[0]))
        if layout is None:
            continue
        subject_index, target_index = layout
        required_index = (
            subject_index
            if target_index is None
            else max(subject_index, target_index)
        )
        if required_index >= len(atom):
            raise CompilationError(
                f"Malformed support effect in action {action_name!r}: {atom!r}"
            )
        additions_to_precondition.append([clear_predicate, atom[subject_index]])
        if atom[0] not in exclusive:
            continue
        if target_index is None:
            continue
        additions_to_precondition.append(
            ["not", ["=", atom[subject_index], atom[target_index]]]
        )
        additions_to_effect.append([clear_predicate, atom[target_index]])

    changed = False
    for condition in additions_to_precondition:
        for variable in _variables_in(condition):
            if variable not in parameters:
                raise CompilationError(
                    f"Generated condition for {action_name!r} uses undeclared "
                    f"parameter {variable!r}"
                )
        precondition, added = _append_top_level_conjunct(precondition, condition)
        changed = changed or added
    for literal in additions_to_effect:
        for variable in _variables_in(literal):
            if variable not in parameters:
                raise CompilationError(
                    f"Generated effect for {action_name!r} uses undeclared "
                    f"parameter {variable!r}"
                )
        effect, added = _append_top_level_conjunct(effect, literal)
        changed = changed or added
    parsed[precondition_index + 1] = precondition
    parsed[effect_index + 1] = effect
    return _serialize_sexpression(parsed), changed


def _enforce_stack_context_action_invariant(
    action_text: str,
    action_name: str,
    observation_spec: ObservationSpec,
    support_layouts: Dict[str, Tuple[int, Union[int, None]]],
) -> Tuple[str, bool]:
    """Maintain dynamic certificates that a support chain reaches a stable root."""

    parsed = _parse_sexpression(action_text)
    parameters, _, effect_index = _action_sections(parsed, action_name)
    effect = parsed[effect_index + 1]
    original_effects = _top_level_conjuncts(effect)
    context_predicates = {
        guard.context_predicate for guard in observation_spec.stack_context_guards
    }

    def is_generated_context_effect(item: SExpression) -> bool:
        return (
            isinstance(item, list)
            and len(item) == 3
            and item[0] == "when"
            and isinstance(item[2], list)
            and bool(item[2])
            and item[2][0] in context_predicates
        )

    unsupported_effects = [
        item
        for item in original_effects
        if isinstance(item, list)
        and item
        and (
            item[0] == "forall"
            or (item[0] == "when" and not is_generated_context_effect(item))
        )
    ]
    if unsupported_effects:
        raise CompilationError(
            "Cannot soundly maintain stack context through conditional or "
            f"quantified effects in action {action_name!r}"
        )
    positive_atoms = [
        item
        for item in original_effects
        if isinstance(item, list)
        and item
        and isinstance(item[0], str)
        and item[0] not in {"not", "when", "forall"}
    ]
    negative_atoms = [
        atom for item in original_effects if (atom := _negative_atom(item)) is not None
    ]

    additions: List[SExpression] = []
    for guard in observation_spec.stack_context_guards:
        for atom in positive_atoms:
            if atom[0] == observation_spec.holding_predicate:
                if len(atom) != 3:
                    raise CompilationError(
                        f"Malformed holding effect in action {action_name!r}: {atom!r}"
                    )
                additions.append(["not", [guard.context_predicate, atom[2]]])

            layout = support_layouts.get(str(atom[0]))
            if layout is None:
                continue
            subject_index, target_index = layout
            required_index = (
                subject_index
                if target_index is None
                else max(subject_index, target_index)
            )
            if required_index >= len(atom):
                raise CompilationError(
                    f"Malformed support effect in action {action_name!r}: {atom!r}"
                )
            subject = atom[subject_index]
            if target_index is None:
                if atom[0] in guard.unary_base_location_predicates:
                    additions.append([guard.context_predicate, subject])
                continue
            target = atom[target_index]
            rooted_or_certified: SExpression = [
                "or",
                [guard.root_predicate, target],
                [
                    "and",
                    [guard.bridge_predicate, target],
                    [guard.context_predicate, target],
                ],
            ]
            additions.append(
                [
                    "when",
                    rooted_or_certified,
                    [guard.context_predicate, subject],
                ]
            )

        for atom in negative_atoms:
            layout = support_layouts.get(str(atom[0]))
            if layout is None:
                continue
            subject_index, target_index = layout
            required_index = (
                subject_index
                if target_index is None
                else max(subject_index, target_index)
            )
            if required_index >= len(atom):
                raise CompilationError(
                    f"Malformed support effect in action {action_name!r}: {atom!r}"
                )
            additions.append(
                ["not", [guard.context_predicate, atom[subject_index]]]
            )

    changed = False
    for literal in additions:
        for variable in _variables_in(literal):
            if variable not in parameters:
                raise CompilationError(
                    f"Generated context effect for {action_name!r} uses "
                    f"undeclared parameter {variable!r}"
                )
        effect, added = _append_top_level_conjunct(effect, literal)
        changed = changed or added
    parsed[effect_index + 1] = effect
    return _serialize_sexpression(parsed), changed


def _variables_in(expression: SExpression) -> List[str]:
    if isinstance(expression, str):
        return [expression] if expression.startswith("?") else []
    variables: List[str] = []
    for item in expression:
        variables.extend(_variables_in(item))
    return variables


def build_observation_domain(
    source_domain_path: Paths,
    observation_spec: ObservationSpec,
    output_path: Paths,
) -> Path:
    """Add generic affordance predicates and guards to a copied JSON domain."""

    source_path = Path(source_domain_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if destination == source_path:
        raise CompilationError(
            "The observation domain must be written to a new path; the source "
            "meta-domain is immutable"
        )
    with source_path.open("r", encoding="utf-8") as file:
        domain = json.load(file)

    if not isinstance(domain.get("predicates"), dict) or not isinstance(
        domain.get("operators"), dict
    ):
        raise CompilationError(f"Not a UniDomain JSON domain: {source_path}")

    predicate_arities = {}
    for declaration in domain["predicates"]:
        tokens = declaration.strip().strip("()").split()
        if tokens:
            predicate_arities[tokens[0]] = sum(
                token.startswith("?") for token in tokens[1:]
            )

    added_predicates = []
    guarded_actions = []
    for context_predicate in dict.fromkeys(
        guard.context_predicate for guard in observation_spec.stack_context_guards
    ):
        existing_arity = predicate_arities.get(context_predicate)
        if existing_arity is not None and existing_arity != 1:
            raise CompilationError(
                f"Context predicate {context_predicate!r} already exists with "
                f"arity {existing_arity}"
            )
        if existing_arity is None:
            declaration = f"({context_predicate} ?o)"
            domain["predicates"][declaration] = (
                "Object ?o currently has a certified support chain to a stable root."
            )
            predicate_arities[context_predicate] = 1
            added_predicates.append(declaration)

    for affordance in observation_spec.static_affordances:
        existing_arity = predicate_arities.get(affordance.predicate)
        if existing_arity is not None and existing_arity != 1:
            raise CompilationError(
                f"Affordance predicate {affordance.predicate!r} already exists with "
                f"arity {existing_arity}"
            )
        if existing_arity is None:
            declaration = f"({affordance.predicate} ?o)"
            domain["predicates"][declaration] = (
                "Object ?o has the physical affordance role "
                f"{affordance.entity_role.value}."
            )
            predicate_arities[affordance.predicate] = 1
            added_predicates.append(declaration)

        for guard in affordance.action_guards:
            action_text = domain["operators"].get(guard.action)
            if action_text is None:
                raise CompilationError(
                    f"Observation spec guards undefined action {guard.action!r}"
                )
            domain["operators"][guard.action] = _add_action_guard(
                action_text,
                guard.action,
                affordance.predicate,
                guard.parameter,
            )
            guarded_actions.append(
                {
                    "action": guard.action,
                    "predicate": affordance.predicate,
                    "parameter": guard.parameter,
                }
            )

    validate_observation_spec(observation_spec, predicate_arities)

    for guard in observation_spec.stack_context_guards:
        action_text = domain["operators"].get(guard.action)
        if action_text is None:
            raise CompilationError(
                f"Stack context guards undefined action {guard.action!r}"
            )
        condition: SExpression = [guard.context_predicate, guard.target_parameter]
        domain["operators"][guard.action] = _add_action_condition(
            action_text,
            guard.action,
            condition,
            guard.target_parameter,
        )
        guarded_actions.append(
            {
                "action": guard.action,
                "condition": _serialize_sexpression(condition),
                "parameter": guard.target_parameter,
            }
        )

    context_invariant_actions = []
    if observation_spec.stack_context_guards:
        support_layouts = _support_argument_layouts(observation_spec)
        for action_name, action_text in list(domain["operators"].items()):
            augmented, changed = _enforce_stack_context_action_invariant(
                action_text,
                action_name,
                observation_spec,
                support_layouts,
            )
            domain["operators"][action_name] = augmented
            if changed:
                context_invariant_actions.append(action_name)

    clear_invariant_actions = []
    if (
        observation_spec.clear_rule.enabled
        and observation_spec.clear_rule.maintain_action_invariant
    ):
        support_layouts = _support_argument_layouts(observation_spec)
        for action_name, action_text in list(domain["operators"].items()):
            augmented, changed = _enforce_clear_action_invariant(
                action_text,
                action_name,
                observation_spec,
                support_layouts,
            )
            domain["operators"][action_name] = augmented
            if changed:
                clear_invariant_actions.append(action_name)

    domain["_phygraph"] = {
        "schema_version": observation_spec.schema_version,
        "source_domain": str(source_path),
        "added_predicates": added_predicates,
        "guarded_actions": guarded_actions,
        "clear_invariant_actions": clear_invariant_actions,
        "context_invariant_actions": context_invariant_actions,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as file:
        json.dump(domain, file, ensure_ascii=False, indent=2)
    return destination
