"""Compile generic stack-affordance guards into a per-run domain copy."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Mapping, Sequence, Set, Tuple

from physemrepair.models import Atom, ProblemView
from physemrepair.pddl_parsing import SExpression, parse_all
from physemrepair.physical_contract import PhysicalSemanticContract

STACK_SUPPORTED_PREDICATE = "stack_supported"
UNSTACK_SUPPORT_PREDICATE = "unstack_support"


def _serialize(expression: SExpression) -> str:
    if isinstance(expression, str):
        return expression
    return "(" + " ".join(_serialize(item) for item in expression) + ")"


def _append_conjunct(
    expression: SExpression,
    condition: SExpression,
) -> SExpression:
    if isinstance(expression, list) and expression and expression[0] == "and":
        if condition not in expression[1:]:
            expression.append(condition)
        return expression
    if expression == condition:
        return expression
    return ["and", expression, condition]


def _guard_stack_operator(
    *,
    action_text: str,
    action_name: str,
    stackable_predicate: str,
    target_capability_predicate: str,
    stack_supported_predicate: str,
    require_supported_target: bool,
) -> str:
    expressions = parse_all(action_text)
    if len(expressions) != 1:
        raise ValueError(f"Malformed action definition: {action_name}")
    action = expressions[0]
    if not isinstance(action, list) or action[0:2] != [":action", action_name]:
        raise ValueError(f"Action key/header mismatch: {action_name}")
    try:
        parameters_index = action.index(":parameters")
        precondition_index = action.index(":precondition")
    except ValueError as error:
        raise ValueError(f"Action lacks parameters or precondition: {action_name}") from error
    parameters = action[parameters_index + 1]
    if not isinstance(parameters, list) or not all(isinstance(parameter, str) for parameter in parameters):
        raise ValueError(f"Unsupported stack parameter list: {action_name}")
    variables = [parameter for parameter in parameters if parameter.startswith("?")]
    if len(variables) < 3:
        raise ValueError(f"Unsupported stack parameter list: {action_name}")
    subject, target = variables[-2], variables[-1]
    precondition = action[precondition_index + 1]
    for condition in (
        [stackable_predicate, subject],
        [target_capability_predicate, target],
        ["not", ["=", subject, target]],
    ):
        precondition = _append_conjunct(precondition, condition)
    if require_supported_target:
        precondition = _append_conjunct(
            precondition,
            [stack_supported_predicate, target],
        )
    action[precondition_index + 1] = precondition
    return _serialize(action)


def _effect_literals(
    expression: SExpression,
    *,
    negated: bool = False,
) -> List[Tuple[bool, List[str]]]:
    if not isinstance(expression, list) or not expression:
        raise ValueError(f"Malformed action effect: {expression!r}")
    if expression[0] == "and":
        literals: List[Tuple[bool, List[str]]] = []
        for child in expression[1:]:
            literals.extend(_effect_literals(child, negated=negated))
        return literals
    if expression[0] == "not":
        if len(expression) != 2:
            raise ValueError(f"Malformed negated action effect: {expression!r}")
        return _effect_literals(expression[1], negated=not negated)
    if not all(isinstance(token, str) for token in expression):
        raise ValueError(f"Nested expression is not an effect atom: {expression!r}")
    return [(negated, list(expression))]


def _rewrite_dynamic_support_effects(
    *,
    action_text: str,
    action_name: str,
    contract: PhysicalSemanticContract,
    stack_supported_predicate: str,
) -> str:
    """Maintain table-rooted support as ordinary STRIPS add/delete effects."""

    expressions = parse_all(action_text)
    if len(expressions) != 1:
        raise ValueError(f"Malformed action definition: {action_name}")
    action = expressions[0]
    if not isinstance(action, list) or action[0:2] != [":action", action_name]:
        raise ValueError(f"Action key/header mismatch: {action_name}")
    try:
        effect_index = action.index(":effect")
    except ValueError as error:
        raise ValueError(f"Action lacks effect: {action_name}") from error

    effect = action[effect_index + 1]
    add_supported: Set[str] = set()
    remove_supported: Set[str] = set()
    for negated, literal in _effect_literals(effect):
        predicate = literal[0]
        rule = contract.location_predicates.get(predicate)
        if rule is None or len(literal) <= rule.subject_argument:
            continue
        subject = literal[rule.subject_argument + 1]
        if negated:
            remove_supported.add(subject)
        elif predicate == contract.stack_root_predicate:
            add_supported.add(subject)
        elif predicate == contract.stack_bridge_predicate and action_name in contract.stack_action_names:
            # Only the guarded stack action proves that the generic target is
            # already table-rooted.  An arbitrary future operator with an
            # ``on`` effect must not mint this derived capability.
            add_supported.add(subject)
        else:
            remove_supported.add(subject)

    # An add wins when an action establishes a table-rooted relation while
    # simultaneously deleting a previous location or holding relation.
    remove_supported.difference_update(add_supported)
    for subject in sorted(add_supported):
        effect = _append_conjunct(
            effect,
            [stack_supported_predicate, subject],
        )
    for subject in sorted(remove_supported):
        effect = _append_conjunct(
            effect,
            ["not", [stack_supported_predicate, subject]],
        )
    action[effect_index + 1] = effect
    return _serialize(action)


def _guard_floor_root_pickup(
    *,
    action_text: str,
    action_name: str,
    contract: PhysicalSemanticContract,
) -> str:
    """Require a floor-rooted object to have no generic stack child.

    Some released domains omit ``clear`` from ``pick_from_floor`` even though
    their unstack effects maintain it.  Detect the semantic action shape from
    effects instead of relying on an action name: a moved subject loses the
    unary floor-root relation and becomes held.
    """

    expressions = parse_all(action_text)
    if len(expressions) != 1:
        raise ValueError(f"Malformed action definition: {action_name}")
    action = expressions[0]
    if not isinstance(action, list) or action[0:2] != [":action", action_name]:
        raise ValueError(f"Action key/header mismatch: {action_name}")
    try:
        precondition_index = action.index(":precondition")
        effect_index = action.index(":effect")
    except ValueError as error:
        raise ValueError(f"Action lacks precondition or effect: {action_name}") from error

    floor_subjects: Set[str] = set()
    held_subjects: Set[str] = set()
    holding_rule = contract.location_predicates.get("holding")
    for negated, literal in _effect_literals(action[effect_index + 1]):
        predicate = literal[0]
        rule = contract.location_predicates.get(predicate)
        arguments = literal[1:]
        if rule is None or len(arguments) != rule.arity:
            continue
        subject = arguments[rule.subject_argument]
        if negated and rule.target_argument is None and rule.mode == "direct_support":
            floor_subjects.add(subject)
        if not negated and predicate == "holding" and holding_rule is not None:
            held_subjects.add(subject)

    moved_floor_subjects = floor_subjects.intersection(held_subjects)
    if not moved_floor_subjects:
        return action_text
    if len(moved_floor_subjects) != 1:
        raise ValueError(f"Ambiguous floor pickup subjects in action: {action_name}")
    subject = next(iter(moved_floor_subjects))
    action[precondition_index + 1] = _append_conjunct(
        action[precondition_index + 1],
        [contract.clear_predicate, subject],
    )
    return _serialize(action)


def _types_by_object(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {object_id: set() for object_id in problem.objects}
    for atom in problem.init:
        if (
            not atom.negated
            and atom.predicate in contract.known_type_predicates
            and len(atom.arguments) == 1
            and atom.arguments[0] in result
        ):
            result[atom.arguments[0]].add(atom.predicate)
    return result


def infer_stackable_objects(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Set[str]:
    """Certify only objects participating in valid generic stack semantics."""

    types = _types_by_object(problem, contract)
    excluded = set(contract.generic_stack_excluded_target_types)
    stackable: Set[str] = set()
    fallback_types = contract.generic_support_fallback_types
    # A movable object observed on a stable root for which the released
    # domain has no typed direct-support predicate must remain removable.
    # Only the subject is certified; the root is never enabled as a target
    # for the stack action.
    for atom in problem.init:
        if atom.negated or atom.predicate != contract.stack_bridge_predicate or len(atom.arguments) != 2:
            continue
        subject, target = atom.arguments
        if not types.get(subject, set()).intersection(excluded) and types.get(target, set()).intersection(fallback_types):
            stackable.add(subject)
    for atom in [*problem.init, *problem.goal]:
        if atom.negated or atom.predicate != contract.stack_bridge_predicate or len(atom.arguments) != 2:
            continue
        subject, target = atom.arguments
        if types.get(subject, set()).intersection(excluded) or types.get(target, set()).intersection(excluded):
            continue
        stackable.update((subject, target))
    return stackable


def infer_unstack_support_objects(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    stackable: Set[str],
) -> Set[str]:
    """Return legal generic-unstack parents without enabling stack-to-root."""

    types = _types_by_object(problem, contract)
    fallback_types = contract.generic_support_fallback_types
    supports = set(stackable)
    for atom in problem.init:
        if atom.negated or atom.predicate != contract.stack_bridge_predicate or len(atom.arguments) != 2:
            continue
        subject, target = atom.arguments
        if subject in stackable and types.get(target, set()).intersection(fallback_types):
            supports.add(target)
    return supports


def infer_stack_supported_objects(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Set[str]:
    """Return objects whose current ``on`` chain terminates at ``on_table``."""

    types = _types_by_object(problem, contract)
    excluded = set(contract.generic_stack_excluded_target_types)
    locations_by_subject: Dict[str, List[Atom]] = {}
    for atom in problem.init:
        rule = contract.location_predicates.get(atom.predicate)
        if atom.negated or rule is None or len(atom.arguments) != rule.arity:
            continue
        subject = atom.arguments[rule.subject_argument]
        locations_by_subject.setdefault(subject, []).append(atom)

    root_rule = contract.location_predicates[contract.stack_root_predicate]
    supported: Set[str] = set()
    for subject, locations in locations_by_subject.items():
        if len(locations) != 1:
            continue
        atom = locations[0]
        if atom.predicate != contract.stack_root_predicate:
            continue
        assert root_rule.target_argument is not None
        parent = atom.arguments[root_rule.target_argument]
        if (
            types.get(subject, set()).intersection(excluded)
            or parent not in problem.objects
            or (root_rule.allowed_target_types and not types.get(parent, set()).intersection(root_rule.allowed_target_types))
        ):
            continue
        supported.add(subject)
    bridge_rule = contract.location_predicates[contract.stack_bridge_predicate]
    changed = True
    while changed:
        changed = False
        for subject, locations in locations_by_subject.items():
            if len(locations) != 1:
                continue
            atom = locations[0]
            if atom.predicate != contract.stack_bridge_predicate:
                continue
            subject = atom.arguments[bridge_rule.subject_argument]
            assert bridge_rule.target_argument is not None
            target = atom.arguments[bridge_rule.target_argument]
            if (
                not types.get(subject, set()).intersection(excluded)
                and not types.get(target, set()).intersection(excluded)
                and target in supported
                and subject not in supported
            ):
                supported.add(subject)
                changed = True
    return supported


def compile_stack_affordance_guard(
    *,
    meta_domain: Mapping[str, object],
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Tuple[Dict[str, object], ProblemView, Set[str]]:
    """Return guarded domain/problem copies without mutating released inputs."""

    predicates = meta_domain.get("predicates")
    operators = meta_domain.get("operators")
    if not isinstance(predicates, dict) or not isinstance(operators, dict):
        raise ValueError("Meta-domain must contain predicate/operator dictionaries")
    declaration = f"({contract.stackable_predicate} ?o)"
    if declaration in predicates:
        raise ValueError("Source domain already defines the stackable predicate")
    support_declaration = f"({STACK_SUPPORTED_PREDICATE} ?o)"
    if support_declaration in predicates:
        raise ValueError("Source domain already defines the stack-supported predicate")
    unstack_support_declaration = f"({UNSTACK_SUPPORT_PREDICATE} ?o)"
    if unstack_support_declaration in predicates:
        raise ValueError("Source domain already defines the unstack-support predicate")

    guarded_domain = deepcopy(dict(meta_domain))
    guarded_predicates = dict(predicates)
    guarded_predicates[declaration] = (
        "Object ?o is certified for generic stack/unstack operations in this reconstructed physical state."
    )
    guarded_predicates[support_declaration] = "Object ?o is currently connected to a table by direct generic support edges."
    guarded_predicates[unstack_support_declaration] = (
        "Object ?o is a certified generic unstack parent: either a movable "
        "stack object or an observed stable support for which the domain has "
        "no fixture-specific direct-support predicate."
    )
    guarded_operators = dict(operators)
    guarded_actions: Sequence[str] = [
        *contract.stack_action_names,
        *contract.unstack_action_names,
    ]
    for action_name in guarded_actions:
        action_text = guarded_operators.get(action_name)
        if not isinstance(action_text, str):
            raise ValueError(f"Missing guarded action: {action_name}")
        guarded_operators[action_name] = _guard_stack_operator(
            action_text=action_text,
            action_name=action_name,
            stackable_predicate=contract.stackable_predicate,
            target_capability_predicate=(
                contract.stackable_predicate if action_name in contract.stack_action_names else UNSTACK_SUPPORT_PREDICATE
            ),
            stack_supported_predicate=STACK_SUPPORTED_PREDICATE,
            require_supported_target=(action_name in contract.stack_action_names),
        )
    for action_name, action_text in guarded_operators.items():
        if not isinstance(action_text, str):
            raise ValueError(f"Malformed operator text: {action_name}")
        action_text = _guard_floor_root_pickup(
            action_text=action_text,
            action_name=action_name,
            contract=contract,
        )
        guarded_operators[action_name] = _rewrite_dynamic_support_effects(
            action_text=action_text,
            action_name=action_name,
            contract=contract,
            stack_supported_predicate=STACK_SUPPORTED_PREDICATE,
        )
    guarded_domain["predicates"] = guarded_predicates
    guarded_domain["operators"] = guarded_operators

    stackable = infer_stackable_objects(problem=problem, contract=contract)
    unstack_supports = infer_unstack_support_objects(
        problem=problem,
        contract=contract,
        stackable=stackable,
    )
    stack_supported = infer_stack_supported_objects(
        problem=problem,
        contract=contract,
    )
    guarded_init: List[Atom] = list(problem.init)
    guarded_init.extend(
        Atom(
            predicate=contract.stackable_predicate,
            arguments=[object_id],
        )
        for object_id in sorted(stackable)
    )
    guarded_init.extend(
        Atom(
            predicate=STACK_SUPPORTED_PREDICATE,
            arguments=[object_id],
        )
        for object_id in sorted(stack_supported)
    )
    guarded_init.extend(
        Atom(
            predicate=UNSTACK_SUPPORT_PREDICATE,
            arguments=[object_id],
        )
        for object_id in sorted(unstack_supports)
    )
    guarded_problem = ProblemView(
        objects=list(problem.objects),
        init=guarded_init,
        goal=list(problem.goal),
    )
    return guarded_domain, guarded_problem, stackable


__all__ = [
    "STACK_SUPPORTED_PREDICATE",
    "UNSTACK_SUPPORT_PREDICATE",
    "compile_stack_affordance_guard",
    "infer_stackable_objects",
    "infer_stack_supported_objects",
    "infer_unstack_support_objects",
]
