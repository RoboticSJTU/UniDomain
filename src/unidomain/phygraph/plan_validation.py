"""Post-hoc symbolic replay for PhyGraph Fast Downward plans.

This module is an evaluator only.  It consumes an already compiled Oracle
true-state problem, an observation-domain JSON file, and a planner result.  It
must never be used as perception evidence or as an input to belief resolution.

The replay implements the fragment emitted by the current PhyGraph compiler:
ground atoms, ``and``, ``or``, ``not``, equality, and ``when`` conditional
effects.  Unsupported constructs (including quantifiers) fail closed instead
of being skipped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

from unidomain.phygraph.compiler import CompilationError, _parse_sexpression
from unidomain.phygraph.schemas import IDENTIFIER_PATTERN
from unidomain.schemas.typings import Paths

Expression = Union[str, List[object]]
VARIABLE_PATTERN = re.compile(r"^\?[a-z][a-z0-9_-]*$")


class PlanValidationError(ValueError):
    """Raised when replay inputs cannot be interpreted safely."""


class UnsupportedPDDLConstructError(PlanValidationError):
    """Raised when the domain uses logic outside the supported replay fragment."""


@dataclass(frozen=True, order=True)
class GroundAtom:
    """One positive atom in the replayed classical state."""

    predicate: str
    arguments: Tuple[str, ...]

    def to_pddl(self) -> str:
        arguments = " ".join(self.arguments)
        return f"({self.predicate} {arguments})" if arguments else f"({self.predicate})"


@dataclass(frozen=True)
class PlanAction:
    """One grounded action parsed from Fast Downward output."""

    name: str
    arguments: Tuple[str, ...]

    def to_pddl(self) -> str:
        arguments = " ".join(self.arguments)
        return f"({self.name} {arguments})" if arguments else f"({self.name})"


@dataclass(frozen=True)
class PlanStepValidation:
    """Audit record for one attempted action; step numbers are one-based."""

    step_number: int
    action: str
    applicable: bool
    failed_preconditions: Tuple[str, ...] = ()
    added_atoms: Tuple[str, ...] = ()
    deleted_atoms: Tuple[str, ...] = ()
    failure_reason: Optional[str] = None


@dataclass(frozen=True)
class PlanValidationResult:
    """Result of replaying a complete plan or stopping at its first failure."""

    applicable: bool
    failed_step: Optional[int]
    failed_action: Optional[str]
    failure_reason: Optional[str]
    executed_steps: int
    goal_satisfied: bool
    unsatisfied_goal_literals: Tuple[str, ...]
    steps: Tuple[PlanStepValidation, ...]
    final_state: FrozenSet[GroundAtom]

    def as_dict(self) -> Dict[str, object]:
        return {
            "applicable": self.applicable,
            "failed_step": self.failed_step,
            "failed_action": self.failed_action,
            "failure_reason": self.failure_reason,
            "executed_steps": self.executed_steps,
            "goal_satisfied": self.goal_satisfied,
            "unsatisfied_goal_literals": list(self.unsatisfied_goal_literals),
            "steps": [
                {
                    "step_number": step.step_number,
                    "action": step.action,
                    "applicable": step.applicable,
                    "failed_preconditions": list(step.failed_preconditions),
                    "added_atoms": list(step.added_atoms),
                    "deleted_atoms": list(step.deleted_atoms),
                    "failure_reason": step.failure_reason,
                }
                for step in self.steps
            ],
            "final_state": sorted(atom.to_pddl() for atom in self.final_state),
        }


@dataclass(frozen=True)
class _ActionSchema:
    name: str
    parameters: Tuple[str, ...]
    precondition: Expression
    effect: Expression


def _parse_expression(text: str, context: str) -> Expression:
    if not isinstance(text, str) or not text.strip():
        raise PlanValidationError(f"{context} must be a non-empty S-expression")
    try:
        parsed = _parse_sexpression(text)
    except CompilationError as error:
        raise PlanValidationError(f"Malformed {context}: {error}") from error
    if not isinstance(parsed, (str, list)):
        raise PlanValidationError(f"Malformed {context}")
    return parsed


def _expression_text(expression: Expression) -> str:
    if isinstance(expression, str):
        return expression
    return "(" + " ".join(_expression_text(item) for item in expression) + ")"


def _require_expression_list(expression: Expression, context: str) -> List[object]:
    if not isinstance(expression, list) or not expression:
        raise PlanValidationError(f"{context} must be a non-empty list expression")
    if not isinstance(expression[0], str):
        raise PlanValidationError(f"{context} has a non-symbol head")
    return expression


def _load_json_object(path: Paths, label: str) -> Mapping[str, object]:
    resolved = Path(path).expanduser().resolve()
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise PlanValidationError(f"Malformed {label} JSON: {resolved}") from error
    if not isinstance(value, dict):
        raise PlanValidationError(f"{label} JSON must contain an object")
    return value


def _predicate_signatures(domain: Mapping[str, object]) -> Dict[str, int]:
    declarations = domain.get("predicates")
    if not isinstance(declarations, dict) or not declarations:
        raise PlanValidationError("Observation domain needs a non-empty predicates map")

    signatures: Dict[str, int] = {}
    for declaration in declarations:
        parsed = _require_expression_list(
            _parse_expression(declaration, "predicate declaration"),
            "Predicate declaration",
        )
        if any(not isinstance(item, str) for item in parsed):
            raise PlanValidationError(
                f"Predicate declaration contains a nested term: {declaration}"
            )
        predicate = parsed[0]
        arguments = parsed[1:]
        if not IDENTIFIER_PATTERN.fullmatch(predicate):
            raise PlanValidationError(f"Invalid predicate name: {predicate!r}")
        if any(not VARIABLE_PATTERN.fullmatch(argument) for argument in arguments):
            raise UnsupportedPDDLConstructError(
                f"Typed or non-variable predicate terms are unsupported: {declaration}"
            )
        if len(arguments) != len(set(arguments)):
            raise PlanValidationError(
                f"Predicate declaration repeats a parameter: {declaration}"
            )
        previous = signatures.get(predicate)
        if previous is not None and previous != len(arguments):
            raise PlanValidationError(
                f"Predicate {predicate!r} has conflicting arities"
            )
        signatures[predicate] = len(arguments)
    return signatures


def _validate_term(
    term: object,
    parameters: Set[str],
    object_ids: Set[str],
    context: str,
) -> None:
    if not isinstance(term, str):
        raise PlanValidationError(f"Nested term is unsupported in {context}: {term!r}")
    if term.startswith("?"):
        if term not in parameters:
            raise PlanValidationError(f"Unbound variable {term!r} in {context}")
        return
    if term not in object_ids:
        raise PlanValidationError(f"Unknown domain constant {term!r} in {context}")


def _validate_atom(
    expression: Expression,
    signatures: Mapping[str, int],
    parameters: Set[str],
    object_ids: Set[str],
    context: str,
) -> None:
    node = _require_expression_list(expression, context)
    predicate = node[0]
    expected = signatures.get(predicate)
    if expected is None:
        raise PlanValidationError(f"Undefined predicate {predicate!r} in {context}")
    if len(node) - 1 != expected:
        raise PlanValidationError(
            f"Predicate {predicate!r} expects {expected} arguments in {context}, "
            f"got {len(node) - 1}"
        )
    for term in node[1:]:
        _validate_term(term, parameters, object_ids, context)


def _validate_condition(
    expression: Expression,
    signatures: Mapping[str, int],
    parameters: Set[str],
    object_ids: Set[str],
    context: str,
) -> None:
    node = _require_expression_list(expression, context)
    head = node[0]
    if head in {"and", "or"}:
        for child in node[1:]:
            _validate_condition(child, signatures, parameters, object_ids, context)
        return
    if head == "not":
        if len(node) != 2:
            raise PlanValidationError(f"'not' needs one operand in {context}")
        _validate_condition(node[1], signatures, parameters, object_ids, context)
        return
    if head == "=":
        if len(node) != 3:
            raise PlanValidationError(f"Equality needs two terms in {context}")
        _validate_term(node[1], parameters, object_ids, context)
        _validate_term(node[2], parameters, object_ids, context)
        return
    if head in {
        "forall",
        "exists",
        "imply",
        "when",
        "preference",
        "at",
        "always",
        "sometime",
        "within",
    }:
        raise UnsupportedPDDLConstructError(
            f"Unsupported condition construct {head!r} in {context}"
        )
    _validate_atom(expression, signatures, parameters, object_ids, context)


def _validate_effect(
    expression: Expression,
    signatures: Mapping[str, int],
    parameters: Set[str],
    object_ids: Set[str],
    context: str,
    *,
    allow_when: bool = True,
) -> None:
    node = _require_expression_list(expression, context)
    head = node[0]
    if head == "and":
        for child in node[1:]:
            _validate_effect(
                child,
                signatures,
                parameters,
                object_ids,
                context,
                allow_when=allow_when,
            )
        return
    if head == "not":
        if len(node) != 2:
            raise PlanValidationError(f"Negative effect needs one atom in {context}")
        _validate_atom(node[1], signatures, parameters, object_ids, context)
        return
    if head == "when":
        if not allow_when:
            raise UnsupportedPDDLConstructError(
                f"Nested conditional effects are unsupported in {context}"
            )
        if len(node) != 3:
            raise PlanValidationError(
                f"Conditional effect needs a condition and effect in {context}"
            )
        _validate_condition(
            node[1], signatures, parameters, object_ids, f"{context} condition"
        )
        _validate_effect(
            node[2],
            signatures,
            parameters,
            object_ids,
            f"{context} consequence",
            allow_when=False,
        )
        return
    if head in {
        "forall",
        "exists",
        "or",
        "imply",
        "=",
        "oneof",
        "probabilistic",
        "assign",
        "increase",
        "decrease",
        "scale-up",
        "scale-down",
    }:
        raise UnsupportedPDDLConstructError(
            f"Unsupported effect construct {head!r} in {context}"
        )
    _validate_atom(expression, signatures, parameters, object_ids, context)


def _action_schemas(
    domain: Mapping[str, object],
    signatures: Mapping[str, int],
    object_ids: Set[str],
) -> Dict[str, _ActionSchema]:
    operators = domain.get("operators")
    if not isinstance(operators, dict) or not operators:
        raise PlanValidationError("Observation domain needs a non-empty operators map")

    schemas = {}
    for operator_name, action_text in operators.items():
        if not isinstance(operator_name, str) or not IDENTIFIER_PATTERN.fullmatch(
            operator_name
        ):
            raise PlanValidationError(f"Invalid operator name: {operator_name!r}")
        if not isinstance(action_text, str):
            raise PlanValidationError(
                f"Operator {operator_name!r} must contain an action string"
            )
        action = _require_expression_list(
            _parse_expression(action_text, f"action {operator_name!r}"),
            f"Action {operator_name!r}",
        )
        if (
            len(action) != 8
            or action[0:2] != [":action", operator_name]
            or action[2] != ":parameters"
            or action[4] != ":precondition"
            or action[6] != ":effect"
        ):
            raise UnsupportedPDDLConstructError(
                f"Action {operator_name!r} does not use the supported "
                "parameters/precondition/effect layout"
            )
        raw_parameters = action[3]
        if not isinstance(raw_parameters, list) or any(
            not isinstance(item, str) for item in raw_parameters
        ):
            raise PlanValidationError(
                f"Action {operator_name!r} has malformed parameters"
            )
        parameters = tuple(raw_parameters)
        if any(not VARIABLE_PATTERN.fullmatch(item) for item in parameters):
            raise UnsupportedPDDLConstructError(
                f"Typed action parameters are unsupported in {operator_name!r}"
            )
        if len(parameters) != len(set(parameters)):
            raise PlanValidationError(
                f"Action {operator_name!r} repeats a parameter"
            )
        parameter_set = set(parameters)
        precondition = action[5]
        effect = action[7]
        _validate_condition(
            precondition,
            signatures,
            parameter_set,
            object_ids,
            f"precondition of {operator_name!r}",
        )
        _validate_effect(
            effect,
            signatures,
            parameter_set,
            object_ids,
            f"effect of {operator_name!r}",
        )
        schemas[operator_name] = _ActionSchema(
            name=operator_name,
            parameters=parameters,
            precondition=precondition,
            effect=effect,
        )
    return schemas


def _problem_objects(problem: Mapping[str, object]) -> Tuple[str, ...]:
    raw_objects = problem.get("objects")
    if not isinstance(raw_objects, list) or any(
        not isinstance(item, str) for item in raw_objects
    ):
        raise PlanValidationError("Compiled problem needs a list of object ids")
    objects = tuple(raw_objects)
    if not objects or len(objects) != len(set(objects)):
        raise PlanValidationError("Compiled problem object ids must be non-empty and unique")
    invalid = [item for item in objects if not IDENTIFIER_PATTERN.fullmatch(item)]
    if invalid:
        raise PlanValidationError(f"Invalid compiled-problem object ids: {invalid}")
    return objects


def _ground_atom(
    expression: Expression,
    signatures: Mapping[str, int],
    object_ids: Set[str],
    context: str,
) -> GroundAtom:
    _validate_atom(expression, signatures, set(), object_ids, context)
    node = _require_expression_list(expression, context)
    return GroundAtom(node[0], tuple(node[1:]))  # type: ignore[arg-type]


def _ground_literal(
    expression: Expression,
    signatures: Mapping[str, int],
    object_ids: Set[str],
    context: str,
) -> Tuple[bool, GroundAtom]:
    node = _require_expression_list(expression, context)
    if node[0] != "not":
        return True, _ground_atom(expression, signatures, object_ids, context)
    if len(node) != 2:
        raise PlanValidationError(f"Negative literal needs one atom in {context}")
    return False, _ground_atom(node[1], signatures, object_ids, context)


def _initial_state(
    problem: Mapping[str, object],
    signatures: Mapping[str, int],
    object_ids: Set[str],
) -> Set[GroundAtom]:
    raw_init = problem.get("init")
    if not isinstance(raw_init, list) or any(
        not isinstance(item, str) for item in raw_init
    ):
        raise PlanValidationError("Compiled problem needs a list of init atoms")
    state: Set[GroundAtom] = set()
    explicit_false: Set[GroundAtom] = set()
    for atom_text in raw_init:
        truth, atom = _ground_literal(
            _parse_expression(atom_text, "initial literal"),
            signatures,
            object_ids,
            "initial state",
        )
        (state if truth else explicit_false).add(atom)

    raw_known_false = problem.get("known_false", [])
    if not isinstance(raw_known_false, list) or any(
        not isinstance(item, str) for item in raw_known_false
    ):
        raise PlanValidationError("known_false must be a list when present")
    known_false = {
        _ground_atom(
            _parse_expression(atom, "known-false atom"),
            signatures,
            object_ids,
            "known-false state",
        )
        for atom in raw_known_false
    }
    contradiction = state & (known_false | explicit_false)
    if contradiction:
        rendered = sorted(atom.to_pddl() for atom in contradiction)
        raise PlanValidationError(
            f"Compiled problem marks atoms both true and false: {rendered}"
        )
    return state


def _require_complete_true_state(problem: Mapping[str, object]) -> None:
    for key in ("unknown", "unmapped_planning_relevant"):
        values = problem.get(key, [])
        if not isinstance(values, list):
            raise PlanValidationError(f"{key} must be a list when present")
        if values:
            raise PlanValidationError(
                f"Post-hoc classical replay requires a complete true state; "
                f"{key} is non-empty"
            )


def _goal_expression(
    problem: Mapping[str, object],
    signatures: Mapping[str, int],
    object_ids: Set[str],
) -> Expression:
    raw_goal = problem.get("goal")
    goal = _parse_expression(raw_goal, "goal")  # type: ignore[arg-type]
    _validate_condition(goal, signatures, set(), object_ids, "goal")
    return goal


def _parse_plan(plan_text: str) -> Tuple[PlanAction, ...]:
    if not isinstance(plan_text, str):
        raise PlanValidationError("Fast Downward plan must be text")
    actions = []
    for line_number, raw_line in enumerate(plan_text.splitlines(), start=1):
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue
        parsed = _require_expression_list(
            _parse_expression(line, f"plan line {line_number}"),
            f"Plan line {line_number}",
        )
        if any(not isinstance(item, str) for item in parsed):
            raise PlanValidationError(
                f"Plan line {line_number} contains a nested term"
            )
        name = parsed[0]
        arguments = tuple(parsed[1:])
        if not IDENTIFIER_PATTERN.fullmatch(name):
            raise PlanValidationError(
                f"Plan line {line_number} has an invalid action name"
            )
        if any(not IDENTIFIER_PATTERN.fullmatch(item) for item in arguments):
            raise PlanValidationError(
                f"Plan line {line_number} has an invalid object id"
            )
        actions.append(PlanAction(name, arguments))
    return tuple(actions)


def _substitute(expression: Expression, binding: Mapping[str, str]) -> Expression:
    if isinstance(expression, str):
        return binding.get(expression, expression)
    return [_substitute(item, binding) for item in expression]


def _evaluate(expression: Expression, state: Set[GroundAtom]) -> bool:
    node = _require_expression_list(expression, "ground condition")
    head = node[0]
    if head == "and":
        return all(_evaluate(child, state) for child in node[1:])
    if head == "or":
        return any(_evaluate(child, state) for child in node[1:])
    if head == "not":
        return not _evaluate(node[1], state)
    if head == "=":
        return node[1] == node[2]
    return GroundAtom(head, tuple(node[1:])) in state  # type: ignore[arg-type]


def _failed_top_level_conditions(
    expression: Expression,
    state: Set[GroundAtom],
) -> Tuple[str, ...]:
    node = _require_expression_list(expression, "ground condition")
    conditions = node[1:] if node[0] == "and" else [node]
    return tuple(
        _expression_text(condition)
        for condition in conditions
        if not _evaluate(condition, state)
    )


def _collect_effects(
    expression: Expression,
    state_before_action: Set[GroundAtom],
    additions: Set[GroundAtom],
    deletions: Set[GroundAtom],
) -> None:
    node = _require_expression_list(expression, "ground effect")
    head = node[0]
    if head == "and":
        for child in node[1:]:
            _collect_effects(child, state_before_action, additions, deletions)
        return
    if head == "not":
        atom = _require_expression_list(node[1], "negative ground effect")
        deletions.add(GroundAtom(atom[0], tuple(atom[1:])))  # type: ignore[arg-type]
        return
    if head == "when":
        if _evaluate(node[1], state_before_action):
            _collect_effects(node[2], state_before_action, additions, deletions)
        return
    additions.add(GroundAtom(head, tuple(node[1:])))  # type: ignore[arg-type]


def _failed_step_result(
    *,
    action: PlanAction,
    step_number: int,
    reason: str,
    failed_preconditions: Sequence[str],
) -> PlanStepValidation:
    return PlanStepValidation(
        step_number=step_number,
        action=action.to_pddl(),
        applicable=False,
        failed_preconditions=tuple(failed_preconditions),
        failure_reason=reason,
    )


def replay_fast_downward_plan(
    plan_text: str,
    compiled_problem: Mapping[str, object],
    observation_domain: Mapping[str, object],
) -> PlanValidationResult:
    """Replay plan text without invoking a planner or modifying resolver state."""

    if not isinstance(compiled_problem, Mapping):
        raise PlanValidationError("Compiled problem must be a mapping")
    if not isinstance(observation_domain, Mapping):
        raise PlanValidationError("Observation domain must be a mapping")
    _require_complete_true_state(compiled_problem)
    objects = _problem_objects(compiled_problem)
    object_ids = set(objects)
    signatures = _predicate_signatures(observation_domain)
    schemas = _action_schemas(observation_domain, signatures, object_ids)
    state = _initial_state(compiled_problem, signatures, object_ids)
    goal = _goal_expression(compiled_problem, signatures, object_ids)
    actions = _parse_plan(plan_text)

    reports: List[PlanStepValidation] = []
    failed_step: Optional[int] = None
    failed_action: Optional[str] = None
    failure_reason: Optional[str] = None
    executed_steps = 0

    for step_number, action in enumerate(actions, start=1):
        schema = schemas.get(action.name)
        if schema is None:
            failure_reason = f"unknown action {action.name!r}"
            reports.append(
                _failed_step_result(
                    action=action,
                    step_number=step_number,
                    reason=failure_reason,
                    failed_preconditions=(),
                )
            )
            failed_step = step_number
            failed_action = action.to_pddl()
            break
        if len(action.arguments) != len(schema.parameters):
            failure_reason = (
                f"action {action.name!r} expects {len(schema.parameters)} arguments, "
                f"got {len(action.arguments)}"
            )
            reports.append(
                _failed_step_result(
                    action=action,
                    step_number=step_number,
                    reason=failure_reason,
                    failed_preconditions=(),
                )
            )
            failed_step = step_number
            failed_action = action.to_pddl()
            break
        unknown_objects = sorted(set(action.arguments) - object_ids)
        if unknown_objects:
            failure_reason = f"action references unknown objects: {unknown_objects}"
            reports.append(
                _failed_step_result(
                    action=action,
                    step_number=step_number,
                    reason=failure_reason,
                    failed_preconditions=(),
                )
            )
            failed_step = step_number
            failed_action = action.to_pddl()
            break

        binding = dict(zip(schema.parameters, action.arguments))
        precondition = _substitute(schema.precondition, binding)
        failed_preconditions = _failed_top_level_conditions(precondition, state)
        if failed_preconditions:
            failure_reason = "precondition not satisfied"
            reports.append(
                _failed_step_result(
                    action=action,
                    step_number=step_number,
                    reason=failure_reason,
                    failed_preconditions=failed_preconditions,
                )
            )
            failed_step = step_number
            failed_action = action.to_pddl()
            break

        effect = _substitute(schema.effect, binding)
        additions: Set[GroundAtom] = set()
        deletions: Set[GroundAtom] = set()
        _collect_effects(effect, state, additions, deletions)
        conflict = additions & deletions
        if conflict:
            rendered = sorted(atom.to_pddl() for atom in conflict)
            raise PlanValidationError(
                f"Action {action.name!r} has conflicting active effects: {rendered}"
            )
        state.difference_update(deletions)
        state.update(additions)
        executed_steps += 1
        reports.append(
            PlanStepValidation(
                step_number=step_number,
                action=action.to_pddl(),
                applicable=True,
                added_atoms=tuple(sorted(atom.to_pddl() for atom in additions)),
                deleted_atoms=tuple(sorted(atom.to_pddl() for atom in deletions)),
            )
        )

    unsatisfied_goal = _failed_top_level_conditions(goal, state)
    return PlanValidationResult(
        applicable=failed_step is None,
        failed_step=failed_step,
        failed_action=failed_action,
        failure_reason=failure_reason,
        executed_steps=executed_steps,
        goal_satisfied=not unsatisfied_goal,
        unsatisfied_goal_literals=unsatisfied_goal,
        steps=tuple(reports),
        final_state=frozenset(state),
    )


def validate_fast_downward_plan(
    plan_path: Paths,
    compiled_problem_path: Paths,
    observation_domain_path: Paths,
) -> PlanValidationResult:
    """Load three frozen artifacts and perform independent post-hoc replay."""

    resolved_plan = Path(plan_path).expanduser().resolve()
    plan_text = resolved_plan.read_text(encoding="utf-8")
    problem = _load_json_object(compiled_problem_path, "compiled problem")
    domain = _load_json_object(observation_domain_path, "observation domain")
    return replay_fast_downward_plan(plan_text, problem, domain)


__all__ = [
    "GroundAtom",
    "PlanAction",
    "PlanStepValidation",
    "PlanValidationError",
    "PlanValidationResult",
    "UnsupportedPDDLConstructError",
    "replay_fast_downward_plan",
    "validate_fast_downward_plan",
]
