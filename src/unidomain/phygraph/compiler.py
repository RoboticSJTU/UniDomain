"""Compile a universal physical graph into a UniDomain PDDL problem."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from unidomain.phygraph.schemas import (
    CompiledOracleProblem,
    DerivedGraph,
    Entity,
    EntityRole,
    GenericSupportRule,
    ObservationSpec,
    ObservationTraceEntry,
    OracleScene,
    RelationKind,
    RelationObservation,
    RelationRule,
    TruthValue,
)
from unidomain.schemas.typings import Paths


class CompilationError(ValueError):
    """Raised when a scene cannot be projected safely into a PDDL domain."""


@dataclass(frozen=True, order=True)
class GroundAtom:
    """A positive grounded PDDL atom."""

    predicate: str
    arguments: Tuple[str, ...]

    def to_pddl(self) -> str:
        arguments = " ".join(self.arguments)
        return f"({self.predicate} {arguments})" if arguments else f"({self.predicate})"

    def to_negative_pddl(self) -> str:
        return f"(not {self.to_pddl()})"


def load_oracle_scene(path: Paths) -> OracleScene:
    """Load and validate one Oracle scene JSON file."""

    scene_path = Path(path).expanduser().resolve()
    with scene_path.open("r", encoding="utf-8") as file:
        return OracleScene.model_validate(json.load(file))


def load_observation_spec(path: Optional[Paths] = None) -> ObservationSpec:
    """Load an observation spec, defaulting to the packaged UniDomain mapping."""

    if path is None:
        spec_text = resources.files("unidomain.phygraph").joinpath(
            "default_observation_spec.json"
        ).read_text(encoding="utf-8")
        return ObservationSpec.model_validate_json(spec_text)

    spec_path = Path(path).expanduser().resolve()
    with spec_path.open("r", encoding="utf-8") as file:
        return ObservationSpec.model_validate(json.load(file))


def load_domain_signatures(path: Paths) -> Dict[str, int]:
    """Read predicate arities from a UniDomain JSON domain."""

    domain_path = Path(path).expanduser().resolve()
    with domain_path.open("r", encoding="utf-8") as file:
        domain = json.load(file)

    if not isinstance(domain, dict) or not isinstance(domain.get("predicates"), dict):
        raise CompilationError(f"Not a UniDomain JSON domain: {domain_path}")

    signatures = {}
    for declaration in domain["predicates"]:
        tokens = declaration.strip().strip("()").split()
        if not tokens:
            raise CompilationError(f"Empty predicate declaration in {domain_path}")
        predicate = tokens[0]
        arity = sum(token.startswith("?") for token in tokens[1:])
        previous = signatures.get(predicate)
        if previous is not None and previous != arity:
            raise CompilationError(
                f"Predicate {predicate!r} is declared with conflicting arities"
            )
        signatures[predicate] = arity
    return signatures


def _parse_sexpression(text: str) -> Union[str, List[object]]:
    tokens = text.replace("(", " ( ").replace(")", " ) ").split()
    if not tokens:
        raise CompilationError("Empty PDDL expression")

    stack: List[List[object]] = []
    roots: List[object] = []
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            if not stack:
                raise CompilationError("Unbalanced ')' in PDDL expression")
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
        raise CompilationError("Unbalanced '(' in PDDL expression")
    if len(roots) != 1:
        raise CompilationError("Expected exactly one PDDL expression")
    return roots[0]


def _validate_goal(
    goal: str,
    signatures: Dict[str, int],
    object_ids: Set[str],
) -> None:
    expression = _parse_sexpression(goal)

    def visit(node: object) -> None:
        if not isinstance(node, list) or not node:
            raise CompilationError(f"Malformed goal expression: {node!r}")
        head = node[0]
        if not isinstance(head, str):
            raise CompilationError(f"Malformed goal operator: {head!r}")
        if head in {"and", "or"}:
            for child in node[1:]:
                visit(child)
            return
        if head == "not":
            if len(node) != 2:
                raise CompilationError("Goal 'not' must have exactly one operand")
            visit(node[1])
            return
        if head == "=":
            if len(node) != 3 or any(not isinstance(item, str) for item in node[1:]):
                raise CompilationError("Malformed equality in goal")
            missing = set(node[1:]) - object_ids
            if missing:
                raise CompilationError(f"Goal equality references unknown objects: {missing}")
            return
        if head.startswith(":"):
            raise CompilationError("Store only the goal expression, without a (:goal ...) wrapper")

        arguments = node[1:]
        if any(not isinstance(argument, str) for argument in arguments):
            raise CompilationError(f"Nested term in grounded atom {node!r}")
        _validate_atom(GroundAtom(head, tuple(arguments)), signatures, object_ids)

    visit(expression)


def _validate_atom(
    atom: GroundAtom,
    signatures: Dict[str, int],
    object_ids: Set[str],
) -> None:
    expected_arity = signatures.get(atom.predicate)
    if expected_arity is None:
        raise CompilationError(f"Predicate {atom.predicate!r} is not defined by the domain")
    if len(atom.arguments) != expected_arity:
        raise CompilationError(
            f"Predicate {atom.predicate!r} expects {expected_arity} arguments, "
            f"got {len(atom.arguments)}"
        )
    unknown_objects = set(atom.arguments) - object_ids
    if unknown_objects:
        raise CompilationError(
            f"Atom {atom.to_pddl()} references unknown objects: {sorted(unknown_objects)}"
        )


def _validate_rule(
    predicate: str,
    arguments: Sequence[str],
    signatures: Dict[str, int],
    label: str,
) -> None:
    expected_arity = signatures.get(predicate)
    if expected_arity is None:
        raise CompilationError(
            f"Observation rule {label!r} uses undefined predicate {predicate!r}"
        )
    if expected_arity != len(arguments):
        raise CompilationError(
            f"Observation rule {label!r} maps {len(arguments)} arguments to "
            f"{predicate!r}/{expected_arity}"
        )


def validate_observation_spec(
    spec: ObservationSpec,
    signatures: Dict[str, int],
) -> None:
    """Reject mappings that cannot preserve the compiler's safety invariants."""

    if spec.stack_context_guards and not (
        spec.clear_rule.enabled and spec.clear_rule.maintain_action_invariant
    ):
        raise CompilationError(
            "Stack context certificates require the clear action invariant so "
            "a loaded support cannot be moved while descendants retain stale "
            "certificates"
        )
    for index, predicate in enumerate(spec.category_predicates):
        _validate_rule(
            predicate,
            ["subject"],
            signatures,
            f"category_predicates[{index}]",
        )
    for label, rules in (
        ("support_rules", spec.support_rules),
        ("containment_rules", spec.containment_rules),
    ):
        target_categories = [rule.target_category for rule in rules]
        duplicates = {
            category
            for category in target_categories
            if target_categories.count(category) > 1
        }
        if duplicates:
            raise CompilationError(
                f"{label} contains order-dependent duplicate target categories: "
                f"{sorted(duplicates)}"
            )
    affordance_predicates = [rule.predicate for rule in spec.static_affordances]
    duplicate_affordances = {
        predicate
        for predicate in affordance_predicates
        if affordance_predicates.count(predicate) > 1
    }
    if duplicate_affordances:
        raise CompilationError(
            "Static affordance predicates must be unique: "
            f"{sorted(duplicate_affordances)}"
        )
    for index, rule in enumerate(spec.support_rules):
        _validate_rule(
            rule.predicate,
            rule.arguments,
            signatures,
            f"support_rules[{index}]",
        )
    for index, rule in enumerate(spec.containment_rules):
        _validate_rule(
            rule.predicate,
            rule.arguments,
            signatures,
            f"containment_rules[{index}]",
        )
    _validate_rule(
        spec.generic_support_rule.predicate,
        spec.generic_support_rule.arguments,
        signatures,
        "generic_support_rule",
    )
    _validate_rule(spec.holding_predicate, ["target", "subject"], signatures, "holding")
    _validate_rule(spec.hand_free_predicate, ["robot"], signatures, "hand_free")
    if spec.clear_rule.enabled:
        _validate_rule(spec.clear_rule.predicate, ["subject"], signatures, "clear")
        for predicate in spec.clear_rule.exclusive_support_predicates:
            _validate_rule(
                predicate,
                ["subject", "target"],
                signatures,
                "clear_rule.exclusive_support_predicates",
            )
    for index, affordance in enumerate(spec.static_affordances):
        _validate_rule(
            affordance.predicate,
            ["subject"],
            signatures,
            f"static_affordances[{index}]",
        )
    stack_roles = set()
    non_context_predicates = {
        *(rule.predicate for rule in spec.support_rules),
        *(rule.predicate for rule in spec.containment_rules),
        spec.generic_support_rule.predicate,
        spec.holding_predicate,
        spec.hand_free_predicate,
        spec.clear_rule.predicate,
        *affordance_predicates,
    }
    for index, guard in enumerate(spec.stack_context_guards):
        if guard.context_predicate in non_context_predicates:
            raise CompilationError(
                f"Dynamic context predicate {guard.context_predicate!r} collides "
                "with another observation semantic"
            )
        _validate_rule(
            guard.root_predicate,
            ["support"],
            signatures,
            f"stack_context_guards[{index}].root_predicate",
        )
        for predicate in guard.unary_base_location_predicates:
            _validate_rule(
                predicate,
                ["target"],
                signatures,
                f"stack_context_guards[{index}].unary_base_location_predicates",
            )
        _validate_rule(
            guard.bridge_predicate,
            ["support"],
            signatures,
            f"stack_context_guards[{index}].bridge_predicate",
        )
        _validate_rule(
            guard.context_predicate,
            ["subject"],
            signatures,
            f"stack_context_guards[{index}].context_predicate",
        )
        stack_roles.add((guard.root_role, guard.bridge_role))
        if not any(
            affordance.predicate == guard.root_predicate
            and affordance.entity_role == guard.root_role
            for affordance in spec.static_affordances
        ):
            raise CompilationError(
                f"Stack context guard {index} requires static affordance "
                f"{guard.root_predicate!r} to map role {guard.root_role.value!r}"
            )
        bridge_affordance = next(
            (
                affordance
                for affordance in spec.static_affordances
                if affordance.predicate == guard.bridge_predicate
                and affordance.entity_role == guard.bridge_role
            ),
            None,
        )
        if bridge_affordance is None:
            raise CompilationError(
                f"Stack context guard {index} requires static affordance "
                f"{guard.bridge_predicate!r} to map role "
                f"{guard.bridge_role.value!r}"
            )
        if not any(
            action_guard.action == guard.action
            and action_guard.parameter == guard.target_parameter
            for action_guard in bridge_affordance.action_guards
        ):
            raise CompilationError(
                f"Stack context guard {index} requires {guard.bridge_predicate!r} "
                f"to guard {guard.action!r} parameter {guard.target_parameter!r}"
            )
    if len(stack_roles) > 1:
        raise CompilationError(
            "All stack context guards must share the same root and bridge roles"
        )


def _ground_rule(
    rule: Union[RelationRule, GenericSupportRule],
    relation: RelationObservation,
) -> GroundAtom:
    binding = {"subject": relation.subject, "target": relation.target}
    return GroundAtom(rule.predicate, tuple(binding[name] for name in rule.arguments))


def _find_relation_rule(
    relation: RelationObservation,
    subject: Entity,
    target: Entity,
    spec: ObservationSpec,
    generic_target_allowed: bool = True,
) -> Tuple[Optional[GroundAtom], str]:
    if relation.kind == RelationKind.HELD:
        return (
            GroundAtom(spec.holding_predicate, (relation.target, relation.subject)),
            "held(target_robot, subject_object)",
        )

    rules: Iterable[RelationRule]
    if relation.kind == RelationKind.DIRECT_SUPPORT:
        rules = spec.support_rules
    else:
        rules = spec.containment_rules

    matches: List[Tuple[GroundAtom, str]] = []
    for rule in rules:
        if rule.target_category not in target.categories:
            continue
        if rule.subject_categories and not set(rule.subject_categories).intersection(
            subject.categories
        ):
            continue
        if any(role not in subject.roles for role in rule.required_subject_roles):
            continue
        if any(role in subject.roles for role in rule.forbidden_subject_roles):
            continue
        matches.append(
            (
                _ground_rule(rule, relation),
                f"{relation.kind.value}.target_category={rule.target_category}",
            )
        )

    distinct_atoms = {atom for atom, _ in matches}
    if len(distinct_atoms) > 1:
        descriptions = [f"{label}->{atom.to_pddl()}" for atom, label in matches]
        raise CompilationError(
            f"Relation {relation.kind.value}({relation.subject}, "
            f"{relation.target}) matches ambiguous observation rules: "
            f"{descriptions}"
        )
    if matches:
        return matches[0]

    generic = spec.generic_support_rule
    if (
        relation.kind == RelationKind.DIRECT_SUPPORT
        and generic.target_role in target.roles
        and generic_target_allowed
    ):
        return _ground_rule(generic, relation), (
            f"direct_support.target_role={generic.target_role.value}"
        )

    return None, "no_domain_observation_rule"


def _owned_predicates(spec: ObservationSpec) -> Set[str]:
    predicates = {rule.predicate for rule in spec.support_rules}
    predicates.update(rule.predicate for rule in spec.containment_rules)
    predicates.update(
        {
            spec.generic_support_rule.predicate,
            spec.holding_predicate,
            spec.hand_free_predicate,
            spec.clear_rule.predicate,
        }
    )
    predicates.update(rule.predicate for rule in spec.static_affordances)
    predicates.update(guard.context_predicate for guard in spec.stack_context_guards)
    return predicates


def _derive_graph(scene: OracleScene, spec: ObservationSpec) -> DerivedGraph:
    true_support = {
        relation.subject: relation.target
        for relation in scene.relations
        if relation.kind == RelationKind.DIRECT_SUPPORT
        and relation.truth == TruthValue.TRUE
    }
    occupied = set(true_support.values())
    uncertain_occupied = {
        relation.target
        for relation in scene.relations
        if relation.kind == RelationKind.DIRECT_SUPPORT
        and relation.truth == TruthValue.UNKNOWN
    }

    support_ancestors = {}
    for entity in scene.entities:
        ancestors = []
        current = entity.id
        while current in true_support:
            current = true_support[current]
            ancestors.append(current)
        support_ancestors[entity.id] = ancestors

    top_free_truth = {}
    for entity in scene.entities:
        if entity.id in occupied:
            value = TruthValue.FALSE
        elif entity.id in uncertain_occupied or not entity.incoming_support_complete:
            value = TruthValue.UNKNOWN
        else:
            value = TruthValue.TRUE
        top_free_truth[entity.id] = value
    top_free = sorted(
        entity_id
        for entity_id, truth in top_free_truth.items()
        if truth == TruthValue.TRUE
    )

    entity_by_id = {entity.id: entity for entity in scene.entities}
    true_location = {
        relation.subject: relation
        for relation in scene.relations
        if relation.truth == TruthValue.TRUE
    }
    unknown_location_subjects = {
        relation.subject
        for relation in scene.relations
        if relation.truth == TruthValue.UNKNOWN
    }
    memo: Dict[str, TruthValue] = {}
    if spec.stack_context_guards:
        stack_context = spec.stack_context_guards[0]
        root_role = stack_context.root_role
        bridge_role = stack_context.bridge_role
    else:
        root_role = EntityRole.STABLE_SUPPORT_ROOT
        bridge_role = EntityRole.INTRINSIC_STACK_TARGET

    def stack_accessibility(entity_id: str) -> TruthValue:
        if entity_id in memo:
            return memo[entity_id]
        relation = true_location.get(entity_id)
        if relation is None:
            value = (
                TruthValue.UNKNOWN
                if entity_id in unknown_location_subjects
                else TruthValue.FALSE
            )
        elif relation.kind != RelationKind.DIRECT_SUPPORT:
            value = TruthValue.FALSE
        else:
            parent = entity_by_id[relation.target]
            if root_role in parent.roles:
                value = TruthValue.TRUE
            elif bridge_role in parent.roles:
                value = stack_accessibility(parent.id)
            elif not parent.roles_complete:
                value = TruthValue.UNKNOWN
            else:
                value = TruthValue.FALSE
        memo[entity_id] = value
        return value

    stack_accessible = sorted(
        entity.id
        for entity in scene.entities
        if stack_accessibility(entity.id) == TruthValue.TRUE
    )
    return DerivedGraph(
        support_parent=dict(sorted(true_support.items())),
        support_ancestors=support_ancestors,
        top_free=top_free,
        top_free_truth=top_free_truth,
        stack_accessible=stack_accessible,
        stack_accessible_truth={
            entity.id: stack_accessibility(entity.id) for entity in scene.entities
        },
    )


def compile_oracle_scene(
    scene: OracleScene,
    observation_domain_path: Paths,
    observation_spec: Optional[ObservationSpec] = None,
) -> CompiledOracleProblem:
    """Project a scene into a domain produced by ``build_observation_domain``."""

    spec = observation_spec or load_observation_spec()
    signatures = load_domain_signatures(observation_domain_path)
    validate_observation_spec(spec, signatures)

    object_ids = {entity.id for entity in scene.entities}
    _validate_goal(scene.goal, signatures, object_ids)
    entity_by_id = {entity.id: entity for entity in scene.entities}
    derived = _derive_graph(scene, spec)

    true_atoms: Set[str] = set()
    negative_init: Set[str] = set()
    false_atoms: Set[str] = set()
    unknown_atoms: Set[str] = set()
    trace: List[ObservationTraceEntry] = []
    unmapped_true_relations = []
    unmapped_unknown_relations = []
    unmapped_planning_relevant = []
    exclusive_occupants: Dict[Tuple[str, str], str] = {}
    exclusive_support_predicates = set(
        spec.clear_rule.exclusive_support_predicates
    )

    def record(
        atom: Optional[GroundAtom],
        truth: TruthValue,
        source: str,
        rule: str,
        provenance: str,
        explicit_negative: bool = False,
    ) -> None:
        atom_text = atom.to_pddl() if atom is not None else None
        emitted = False
        if atom is not None:
            _validate_atom(atom, signatures, object_ids)
            if truth == TruthValue.TRUE:
                true_atoms.add(atom_text)
                emitted = True
            elif truth == TruthValue.FALSE:
                false_atoms.add(atom_text)
                if explicit_negative:
                    negative_init.add(atom.to_negative_pddl())
                    emitted = True
            else:
                unknown_atoms.add(atom_text)
        trace.append(
            ObservationTraceEntry(
                source=source,
                truth=truth,
                atom=atom_text,
                rule=rule,
                provenance=provenance,
                emitted_to_init=emitted,
            )
        )

    for entity in scene.entities:
        for category in entity.categories:
            if category not in spec.category_predicates:
                trace.append(
                    ObservationTraceEntry(
                        source=f"entity:{entity.id}:category:{category}",
                        truth=TruthValue.TRUE,
                        atom=None,
                        rule="category_not_declared_by_observation_spec",
                        provenance=entity.inventory_provenance,
                        emitted_to_init=False,
                    )
                )
                continue
            arity = signatures.get(category)
            if arity is None:
                trace.append(
                    ObservationTraceEntry(
                        source=f"entity:{entity.id}:category:{category}",
                        truth=TruthValue.TRUE,
                        atom=None,
                        rule="category_not_observed_by_domain",
                        provenance=entity.inventory_provenance,
                        emitted_to_init=False,
                    )
                )
                continue
            if arity != 1:
                raise CompilationError(
                    f"Entity category {category!r} collides with a non-unary predicate"
                )
            record(
                GroundAtom(category, (entity.id,)),
                TruthValue.TRUE,
                f"entity:{entity.id}:category:{category}",
                "domain_unary_category",
                entity.inventory_provenance,
            )

    for affordance in spec.static_affordances:
        for entity in scene.entities:
            if affordance.entity_role in entity.roles:
                truth = TruthValue.TRUE
            elif entity.roles_complete:
                truth = TruthValue.FALSE
            else:
                truth = TruthValue.UNKNOWN
            record(
                GroundAtom(affordance.predicate, (entity.id,)),
                truth,
                f"entity:{entity.id}:role:{affordance.entity_role.value}",
                "static_physical_affordance",
                entity.inventory_provenance,
            )

    emitted_context_predicates = set()
    for guard in spec.stack_context_guards:
        if guard.context_predicate in emitted_context_predicates:
            continue
        emitted_context_predicates.add(guard.context_predicate)
        for entity in scene.entities:
            record(
                GroundAtom(guard.context_predicate, (entity.id,)),
                derived.stack_accessible_truth[entity.id],
                f"derived:stack_context:{entity.id}",
                "valid_stack_context_iff_support_chain_reaches_stable_root",
                "observation_spec",
            )

    stack_accessible = set(derived.stack_accessible)
    for index, relation in enumerate(scene.relations):
        subject = entity_by_id[relation.subject]
        target = entity_by_id[relation.target]
        atom, rule = _find_relation_rule(
            relation,
            subject,
            target,
            spec,
            generic_target_allowed=(
                relation.truth != TruthValue.TRUE or target.id in stack_accessible
            ),
        )
        if relation.kind == RelationKind.DIRECT_SUPPORT and relation.truth == TruthValue.TRUE:
            for guard_index, guard in enumerate(spec.stack_context_guards):
                if (
                    atom is not None
                    and atom.predicate in guard.unary_base_location_predicates
                    and guard.bridge_role in subject.roles
                    and guard.root_role not in target.roles
                ):
                    raise CompilationError(
                        f"Intrinsic stack target {subject.id!r} uses unary base "
                        f"predicate {atom.predicate!r}, but physical support "
                        f"{target.id!r} lacks root role {guard.root_role.value!r} "
                        f"required by stack context guard {guard_index}"
                    )
            if (
                atom is not None
                and atom.predicate in exclusive_support_predicates
            ):
                occupancy_key = (atom.predicate, relation.target)
                previous_subject = exclusive_occupants.get(occupancy_key)
                if previous_subject is not None:
                    raise CompilationError(
                        f"Exclusive support {atom.predicate!r} target "
                        f"{relation.target!r} has both {previous_subject!r} and "
                        f"{relation.subject!r} as true occupants"
                    )
                exclusive_occupants[occupancy_key] = relation.subject
        if (
            atom is not None
            and relation.truth == TruthValue.FALSE
            and relation.target not in atom.arguments
        ):
            atom = None
            rule = f"{rule}; target_specific_false_not_projectable"
        relation_text = f"{relation.kind.value}({relation.subject}, {relation.target})"
        if atom is None:
            if relation.truth == TruthValue.TRUE:
                unmapped_true_relations.append(relation_text)
            elif relation.truth == TruthValue.UNKNOWN:
                unmapped_unknown_relations.append(relation_text)
            if (
                relation.truth in {TruthValue.TRUE, TruthValue.UNKNOWN}
                and relation.planning_relevant
            ):
                unmapped_planning_relevant.append(relation_text)
        record(
            atom,
            relation.truth,
            f"relation:{index}:{relation.kind.value}({relation.subject},{relation.target})",
            rule,
            relation.provenance,
        )

    compiler_owned = _owned_predicates(spec)
    for index, prop in enumerate(scene.properties):
        if prop.predicate in compiler_owned:
            raise CompilationError(
                f"Property {prop.predicate!r} is owned by the physical observation "
                "compiler and cannot be injected directly"
            )
        atom = GroundAtom(prop.predicate, tuple(prop.arguments))
        record(
            atom,
            prop.truth,
            f"property:{index}:{prop.predicate}",
            "explicit_non_spatial_property",
            prop.provenance,
            explicit_negative=(
                prop.truth == TruthValue.FALSE
                and spec.emit_explicit_negative_properties
            ),
        )

    true_held_robots = {
        relation.target
        for relation in scene.relations
        if relation.kind == RelationKind.HELD and relation.truth == TruthValue.TRUE
    }
    unknown_held_robots = {
        relation.target
        for relation in scene.relations
        if relation.kind == RelationKind.HELD and relation.truth == TruthValue.UNKNOWN
    }
    true_held_subjects = {
        relation.subject
        for relation in scene.relations
        if relation.kind == RelationKind.HELD and relation.truth == TruthValue.TRUE
    }
    unknown_held_subjects = {
        relation.subject
        for relation in scene.relations
        if relation.kind == RelationKind.HELD and relation.truth == TruthValue.UNKNOWN
    }
    true_nonheld_subjects = {
        relation.subject
        for relation in scene.relations
        if relation.kind != RelationKind.HELD and relation.truth == TruthValue.TRUE
    }
    for entity in scene.entities:
        if EntityRole.ROBOT not in entity.roles:
            continue
        if entity.id in true_held_robots:
            hand_truth = TruthValue.FALSE
        elif entity.id in unknown_held_robots or not scene.held_candidates_complete:
            hand_truth = TruthValue.UNKNOWN
        else:
            hand_truth = TruthValue.TRUE
        record(
            GroundAtom(spec.hand_free_predicate, (entity.id,)),
            hand_truth,
            f"derived:hand_state:{entity.id}",
            "hand_free_iff_held_candidates_are_complete_and_none_is_true",
            scene.hand_state_provenance,
        )

    if spec.clear_rule.enabled:
        for entity in scene.entities:
            if spec.clear_rule.subject_role not in entity.roles:
                continue
            if entity.id in true_held_subjects:
                at_rest_truth = TruthValue.FALSE
            elif entity.id in true_nonheld_subjects:
                at_rest_truth = TruthValue.TRUE
            elif (
                entity.id in unknown_held_subjects
                or not scene.held_candidates_complete
            ):
                at_rest_truth = TruthValue.UNKNOWN
            else:
                at_rest_truth = TruthValue.TRUE
            top_free_truth = derived.top_free_truth[entity.id]
            if TruthValue.FALSE in {top_free_truth, at_rest_truth}:
                clear_truth = TruthValue.FALSE
            elif TruthValue.UNKNOWN in {top_free_truth, at_rest_truth}:
                clear_truth = TruthValue.UNKNOWN
            else:
                clear_truth = TruthValue.TRUE
            record(
                GroundAtom(spec.clear_rule.predicate, (entity.id,)),
                clear_truth,
                f"derived:clear:{entity.id}",
                "clear_iff_top_free_and_not_held",
                "observation_spec",
            )

    contradictory_false = true_atoms.intersection(false_atoms)
    contradictory_unknown = true_atoms.intersection(unknown_atoms)
    false_and_unknown = false_atoms.intersection(unknown_atoms)
    if contradictory_false or contradictory_unknown or false_and_unknown:
        raise CompilationError(
            "Observation rules produced contradictory truth values: "
            f"true/false={sorted(contradictory_false)}, "
            f"true/unknown={sorted(contradictory_unknown)}, "
            f"false/unknown={sorted(false_and_unknown)}"
        )

    return CompiledOracleProblem(
        scene_id=scene.scene_id,
        objects=sorted(object_ids),
        init=sorted(true_atoms.union(negative_init)),
        goal=scene.goal,
        known_false=sorted(false_atoms),
        unknown=sorted(unknown_atoms),
        unmapped_true_relations=sorted(unmapped_true_relations),
        unmapped_unknown_relations=sorted(unmapped_unknown_relations),
        unmapped_planning_relevant=sorted(unmapped_planning_relevant),
        derived=derived,
        trace=trace,
    )
