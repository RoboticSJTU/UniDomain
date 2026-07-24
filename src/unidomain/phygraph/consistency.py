"""Typed, goal-independent consistency resolution for Week-3 candidates."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from pydantic import ValidationError

from unidomain.phygraph.belief_schemas import (
    AnchorAlternative,
    AnchorCandidate,
    AnchorResolution,
    CategoryRoleCatalog,
    ConstraintTraceEntry,
    PhysicalBeliefScene,
    PlanningProjection,
    ProjectionCompletenessCertificate,
    ProjectionStatus,
    RelationModeEvidence,
    ResolutionStatus,
    ResolvedBeliefEntity,
    SolverDiagnostics,
    Week3InputBinding,
    Week3ResolverConfig,
    Week3TaskContext,
)
from unidomain.phygraph.schemas import (
    Entity,
    EntityRole,
    OracleScene,
    RelationKind,
    RelationObservation,
    TruthValue,
)
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene


@dataclass(frozen=True)
class _Option:
    subject: str
    target: str
    modes: Tuple[RelationKind, ...]
    probability: float
    mode_probabilities: Tuple[Tuple[RelationKind, float], ...]
    best_rank: int
    candidate_ids: Tuple[str, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_category_role_catalog(path: Union[str, Path]) -> CategoryRoleCatalog:
    return CategoryRoleCatalog.model_validate_json(
        Path(path).expanduser().resolve().read_text(encoding="utf-8")
    )


def load_week3_task_context(path: Union[str, Path]) -> Week3TaskContext:
    return Week3TaskContext.model_validate_json(
        Path(path).expanduser().resolve().read_text(encoding="utf-8")
    )


def load_week3_resolver_config(path: Union[str, Path]) -> Week3ResolverConfig:
    return Week3ResolverConfig.model_validate_json(
        Path(path).expanduser().resolve().read_text(encoding="utf-8")
    )


def make_input_binding(
    *,
    repository_root: Union[str, Path],
    study_manifest_path: Union[str, Path],
    candidate_path: Union[str, Path],
    week2_release_path: Union[str, Path],
    week2_input_manifest_path: Optional[Union[str, Path]],
    role_catalog_path: Union[str, Path],
    task_context_path: Union[str, Path],
    resolver_config_path: Union[str, Path],
) -> Week3InputBinding:
    root = Path(repository_root).expanduser().resolve()
    candidate = Path(candidate_path).expanduser().resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Week-3 candidate must be inside repository_root")
    run_manifest = candidate.parent / "run_manifest.json"
    if not run_manifest.is_file():
        raise FileNotFoundError(run_manifest)
    return Week3InputBinding(
        study_manifest_sha256=_sha256_file(
            Path(study_manifest_path).expanduser().resolve()
        ),
        candidate_path=candidate.relative_to(root).as_posix(),
        candidate_sha256=_sha256_file(candidate),
        run_manifest_sha256=_sha256_file(run_manifest),
        week2_release_manifest_sha256=_sha256_file(
            Path(week2_release_path).expanduser().resolve()
        ),
        week2_input_manifest_sha256=(
            _sha256_file(
                Path(week2_input_manifest_path).expanduser().resolve()
            )
            if week2_input_manifest_path is not None
            else None
        ),
        role_catalog_sha256=_sha256_file(
            Path(role_catalog_path).expanduser().resolve()
        ),
        task_context_sha256=_sha256_file(
            Path(task_context_path).expanduser().resolve()
        ),
        resolver_config_sha256=_sha256_file(
            Path(resolver_config_path).expanduser().resolve()
        ),
    )


def _true_categories(entity: object) -> List[str]:
    categories = sorted(
        {
            judgment.label
            for judgment in entity.category_judgments
            if judgment.judgment == TruthValue.TRUE
        }
    )
    if len(categories) != 1:
        raise ValueError(
            f"Closed-inventory entity {entity.id!r} must have exactly one "
            "asserted category"
        )
    return categories


def _catalog_roles(
    categories: Sequence[str],
    catalog: CategoryRoleCatalog,
) -> Tuple[List[EntityRole], bool]:
    roles = set()
    complete = True
    for category in categories:
        entry = catalog.categories.get(category)
        if entry is None:
            roles.update(catalog.unknown_category_roles)
            complete = complete and catalog.unknown_category_roles_complete
        else:
            roles.update(entry.roles)
            complete = complete and entry.roles_complete
    return sorted(roles, key=lambda role: role.value), complete


def _resolve_entities(
    raw: RawVLMCandidateScene,
    catalog: CategoryRoleCatalog,
    context: Week3TaskContext,
) -> List[ResolvedBeliefEntity]:
    entities = []
    seen = set()
    for raw_entity in raw.entities:
        if raw_entity.existence.judgment != TruthValue.TRUE:
            raise ValueError(
                f"Closed-inventory entity {raw_entity.id!r} lacks true existence"
            )
        categories = _true_categories(raw_entity)
        roles, complete = _catalog_roles(categories, catalog)
        entities.append(
            ResolvedBeliefEntity(
                id=raw_entity.id,
                categories=categories,
                roles=roles,
                roles_complete=complete,
                observed=True,
                provenance=f"week2_{raw_entity.origin}",
                role_provenance=f"category_catalog:{catalog.catalog_id}",
            )
        )
        seen.add(raw_entity.id)

    for supplemental in context.supplemental_entities:
        if supplemental.id in seen:
            raise ValueError(
                f"Task context duplicates observed entity {supplemental.id!r}"
            )
        roles, complete = _catalog_roles([supplemental.category], catalog)
        entities.append(
            ResolvedBeliefEntity(
                id=supplemental.id,
                categories=[supplemental.category],
                roles=roles,
                roles_complete=complete,
                observed=supplemental.observed,
                provenance=supplemental.provenance,
                role_provenance=f"category_catalog:{catalog.catalog_id}",
            )
        )
        seen.add(supplemental.id)
    return sorted(entities, key=lambda entity: entity.id)


def _mode_rejection(
    kind: RelationKind,
    subject: ResolvedBeliefEntity,
    target: ResolvedBeliefEntity,
) -> Optional[str]:
    if subject.id == target.id:
        return "self_anchor_forbidden"
    if EntityRole.STABLE_SUPPORT_ROOT in subject.roles:
        return "stable_support_root_cannot_have_parent"
    if EntityRole.ROBOT in subject.roles:
        return "robot_parent_outside_planning_ontology"
    required_target = {
        RelationKind.DIRECT_SUPPORT: EntityRole.SURFACE,
        RelationKind.INSIDE: EntityRole.CONTAINER,
        RelationKind.HELD: EntityRole.ROBOT,
    }[kind]
    if required_target not in target.roles:
        if target.roles_complete:
            return f"target_lacks_{required_target.value}_capability"
        return "target_capability_unknown"
    if kind == RelationKind.HELD and EntityRole.MOVABLE not in subject.roles:
        if not subject.roles_complete:
            return "held_subject_capability_unknown"
        return "held_subject_not_movable"
    return None


def _conservative_parent_probability(probabilities: Iterable[float]) -> float:
    """Aggregate correlated mode scores without manufacturing confidence."""

    return max(probabilities, default=0.0)


def _build_anchor_candidates(
    raw: RawVLMCandidateScene,
    entities: Sequence[ResolvedBeliefEntity],
) -> Tuple[List[AnchorCandidate], List[ConstraintTraceEntry]]:
    entity_by_id = {entity.id: entity for entity in entities}
    triples: Dict[Tuple[RelationKind, str, str], List[object]] = defaultdict(list)
    for candidate in raw.relation_candidates:
        triples[(candidate.kind, candidate.subject, candidate.target)].append(candidate)

    modes_by_anchor: Dict[Tuple[str, str], List[RelationModeEvidence]] = defaultdict(list)
    traces: List[ConstraintTraceEntry] = []
    for (kind, subject_id, target_id), candidates in sorted(
        triples.items(), key=lambda item: (item[0][1], item[0][2], item[0][0].value)
    ):
        subject = entity_by_id[subject_id]
        target = entity_by_id[target_id]
        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(candidates) != 1:
            judgments = {candidate.judgment for candidate in candidates}
            reason = (
                "duplicate_relation_candidate"
                if len(judgments) == 1
                else "conflicting_relation_candidates"
            )
            modes_by_anchor[(subject_id, target_id)].append(
                RelationModeEvidence(
                    kind=kind,
                    judgment=TruthValue.UNKNOWN,
                    true_probability=max(
                        float(candidate.probabilities.true) for candidate in candidates
                    ),
                    rank=min(candidate.rank for candidate in candidates),
                    candidate_ids=candidate_ids,
                    compatible=False,
                    rejection_reason=reason,
                )
            )
            traces.append(
                ConstraintTraceEntry(
                    rule="unique_semantic_triple",
                    outcome="rejected",
                    subject=subject_id,
                    target=target_id,
                    detail=reason,
                    candidate_ids=candidate_ids,
                )
            )
            continue

        candidate = candidates[0]
        rejection = _mode_rejection(kind, subject, target)
        modes_by_anchor[(subject_id, target_id)].append(
            RelationModeEvidence(
                kind=kind,
                judgment=candidate.judgment,
                true_probability=float(candidate.probabilities.true),
                rank=candidate.rank,
                candidate_ids=[candidate.candidate_id],
                compatible=rejection is None,
                rejection_reason=rejection,
            )
        )
        traces.append(
            ConstraintTraceEntry(
                rule="typed_relation_mode",
                outcome="accepted" if rejection is None else "rejected",
                subject=subject_id,
                target=target_id,
                detail=(
                    f"{kind.value} is type-compatible"
                    if rejection is None
                    else rejection
                ),
                candidate_ids=[candidate.candidate_id],
            )
        )

    anchors = []
    for (subject, target), modes in sorted(modes_by_anchor.items()):
        type_compatible = any(mode.compatible for mode in modes)
        selectable = [
            mode
            for mode in modes
            if mode.compatible and mode.judgment == TruthValue.TRUE
        ]
        reasons = sorted(
            {
                mode.rejection_reason
                for mode in modes
                if mode.rejection_reason is not None
            }
        )
        if not selectable:
            reasons.append("no_compatible_asserted_true_mode")
        probability_modes = selectable if selectable else modes
        anchors.append(
            AnchorCandidate(
                subject=subject,
                target=target,
                modes=sorted(modes, key=lambda mode: mode.kind.value),
                parent_probability=_conservative_parent_probability(
                    mode.true_probability for mode in probability_modes
                ),
                best_rank=min(mode.rank for mode in modes),
                type_compatible=type_compatible,
                selectable=bool(selectable),
                rejection_reasons=sorted(set(reasons)),
            )
        )
    return anchors, traces


def _option(anchor: AnchorCandidate, config: Week3ResolverConfig) -> Optional[_Option]:
    integrity_failures = {
        "duplicate_relation_candidate",
        "conflicting_relation_candidates",
    }
    if any(
        mode.rejection_reason in integrity_failures for mode in anchor.modes
    ):
        return None
    selected_evidence = sorted(
        (
            mode
            for mode in anchor.modes
            if (
                mode.compatible
                and mode.judgment == TruthValue.TRUE
                and mode.true_probability >= config.min_mode_probability
            )
        ),
        key=lambda mode: mode.kind.value,
    )
    modes = tuple(
        sorted(
            (mode.kind for mode in selected_evidence),
            key=lambda kind: kind.value,
        )
    )
    probability = max(
        (mode.true_probability for mode in selected_evidence),
        default=0.0,
    )
    if not modes or probability < config.min_parent_probability:
        return None
    if RelationKind.HELD in modes and len(modes) > 1:
        return None
    candidate_ids = tuple(
        sorted(
            candidate_id
            for mode in anchor.modes
            if mode.kind in modes
            for candidate_id in mode.candidate_ids
        )
    )
    return _Option(
        subject=anchor.subject,
        target=anchor.target,
        modes=modes,
        probability=probability,
        mode_probabilities=tuple(
            (mode.kind, mode.true_probability) for mode in selected_evidence
        ),
        best_rank=anchor.best_rank,
        candidate_ids=candidate_ids,
    )


def _parent_edge(option: _Option) -> bool:
    return RelationKind.HELD not in option.modes


def _has_cycle(parent: Mapping[str, str]) -> bool:
    for start in parent:
        path = set()
        current = start
        while current in parent:
            if current in path:
                return True
            path.add(current)
            current = parent[current]
    return False


def _path_reaches(start: str, goal: str, parent: Mapping[str, str]) -> bool:
    seen = set()
    current = start
    while current in parent and current not in seen:
        seen.add(current)
        current = parent[current]
        if current == goal:
            return True
    return False


def _has_hierarchical_anchor_conflict(
    subject: str,
    assignments: Sequence[Mapping[str, Optional[_Option]]],
    options_by_subject: Mapping[str, Sequence[_Option]],
) -> bool:
    for assignment in assignments:
        selected = assignment.get(subject)
        if selected is None or not _parent_edge(selected):
            continue
        parent = {
            item_subject: option.target
            for item_subject, option in assignment.items()
            if option is not None and _parent_edge(option)
        }
        for alternative in options_by_subject.get(subject, []):
            if alternative.target == selected.target or not _parent_edge(alternative):
                continue
            if _path_reaches(
                alternative.target, selected.target, parent
            ) or _path_reaches(selected.target, alternative.target, parent):
                return True
    return False


def _alternatives(
    subject: str,
    anchors_by_subject: Mapping[str, Sequence[AnchorCandidate]],
) -> List[AnchorAlternative]:
    alternatives = []
    for anchor in anchors_by_subject.get(subject, []):
        modes = sorted(
            {
                mode.kind
                for mode in anchor.modes
                if mode.compatible and mode.judgment != TruthValue.FALSE
            },
            key=lambda kind: kind.value,
        )
        if modes:
            alternatives.append(
                AnchorAlternative(
                    target=anchor.target,
                    modes=modes,
                    parent_probability=anchor.parent_probability,
                    best_rank=anchor.best_rank,
                )
            )
    return sorted(alternatives, key=lambda item: (item.best_rank, item.target))


def _operational_mode(
    modes: Sequence[RelationKind],
    config: Week3ResolverConfig,
) -> RelationKind:
    for kind in config.operational_mode_precedence:
        if kind in modes:
            return kind
    raise ValueError("No operational mode for a non-empty mode set")


def _operational_confidence(
    option: _Option,
    config: Week3ResolverConfig,
) -> float:
    operational_mode = _operational_mode(option.modes, config)
    return dict(option.mode_probabilities)[operational_mode]


def _unresolved_status(
    anchors: Sequence[AnchorCandidate],
    config: Week3ResolverConfig,
) -> ResolutionStatus:
    if not anchors:
        return ResolutionStatus.UNOBSERVED
    compatible_modes = [
        mode
        for anchor in anchors
        for mode in anchor.modes
        if mode.compatible
    ]
    if not compatible_modes:
        return ResolutionStatus.INCOMPATIBLE
    if all(mode.judgment == TruthValue.FALSE for mode in compatible_modes):
        return ResolutionStatus.UNSUPPORTED
    if any(
        mode.judgment == TruthValue.UNKNOWN
        or (
            mode.judgment == TruthValue.TRUE
            and mode.true_probability < config.min_mode_probability
        )
        for mode in compatible_modes
    ):
        return ResolutionStatus.AMBIGUOUS
    return ResolutionStatus.AMBIGUOUS


def _requires_anchor(entity: ResolvedBeliefEntity) -> bool:
    if EntityRole.STABLE_SUPPORT_ROOT in entity.roles:
        return False
    return bool(
        {EntityRole.MOVABLE, EntityRole.FIXTURE}.intersection(entity.roles)
    )


def _local_top1_resolutions(
    subjects: Sequence[str],
    anchors_by_subject: Mapping[str, Sequence[AnchorCandidate]],
    config: Week3ResolverConfig,
) -> Tuple[List[AnchorResolution], SolverDiagnostics, List[ConstraintTraceEntry]]:
    resolutions = []
    traces = []
    for subject in subjects:
        modes = []
        for anchor in anchors_by_subject.get(subject, []):
            for mode in anchor.modes:
                if mode.judgment == TruthValue.TRUE and mode.compatible:
                    modes.append((mode.rank, anchor.target, mode))
        modes.sort(key=lambda item: (item[0], item[1], item[2].kind.value))
        alternatives = _alternatives(subject, anchors_by_subject)
        if not modes:
            subject_anchors = anchors_by_subject.get(subject, [])
            status = _unresolved_status(subject_anchors, config)
            reason = (
                "no candidate was proposed for this required subject"
                if status == ResolutionStatus.UNOBSERVED
                else (
                    "type-compatible evidence is uncertain or below threshold"
                    if status == ResolutionStatus.AMBIGUOUS
                    else (
                        "all type-compatible candidates are explicitly false"
                        if status == ResolutionStatus.UNSUPPORTED
                        else "no type-compatible candidate"
                    )
                )
            )
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=status,
                    alternatives=alternatives,
                    reason=reason,
                )
            )
            continue
        _, target, mode = modes[0]
        if mode.true_probability < config.min_mode_probability:
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=ResolutionStatus.AMBIGUOUS,
                    alternatives=alternatives,
                    reason="rank-1 candidate is below the resolution threshold",
                )
            )
            continue
        resolutions.append(
            AnchorResolution(
                subject=subject,
                status=ResolutionStatus.RESOLVED,
                selected_target=target,
                selected_modes=[mode.kind],
                operational_mode=mode.kind,
                anchor_confidence=mode.true_probability,
                operational_confidence=mode.true_probability,
                alternatives=alternatives,
                reason="highest-ranked type-compatible mode; no graph-level correction",
            )
        )
        traces.append(
            ConstraintTraceEntry(
                rule="local_top1",
                outcome="accepted",
                subject=subject,
                target=target,
                detail=f"selected rank {mode.rank} {mode.kind.value}",
                candidate_ids=mode.candidate_ids,
            )
        )
    return (
        resolutions,
        SolverDiagnostics(
            strategy="local_top1",
            enumerated_assignments=1,
            feasible_assignments=1,
            best_score=None,
            near_optimal_assignment_count=1,
        ),
        traces,
    )


def _typed_local_anchor_resolutions(
    subjects: Sequence[str],
    anchors_by_subject: Mapping[str, Sequence[AnchorCandidate]],
    config: Week3ResolverConfig,
) -> Tuple[List[AnchorResolution], SolverDiagnostics, List[ConstraintTraceEntry]]:
    """Resolve anchors independently while sharing global's mode semantics."""

    resolutions = []
    traces = []
    option_count = 0
    near_option_count = 0
    for subject in subjects:
        options = [
            option
            for anchor in anchors_by_subject.get(subject, [])
            if (option := _option(anchor, config)) is not None
        ]
        options.sort(
            key=lambda item: (-item.probability, item.best_rank, item.target)
        )
        option_count += len(options)
        alternatives = _alternatives(subject, anchors_by_subject)
        if not options:
            subject_anchors = anchors_by_subject.get(subject, [])
            status = _unresolved_status(subject_anchors, config)
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=status,
                    alternatives=alternatives,
                    reason=(
                        "no candidate was proposed for this required subject"
                        if status == ResolutionStatus.UNOBSERVED
                        else (
                            "type-compatible evidence is uncertain or below threshold"
                            if status == ResolutionStatus.AMBIGUOUS
                            else (
                                "all type-compatible candidates are explicitly false"
                                if status == ResolutionStatus.UNSUPPORTED
                                else "no type-compatible candidate"
                            )
                        )
                    ),
                )
            )
            continue

        best_score = options[0].probability
        near = [
            option
            for option in options
            if option.probability >= best_score - config.ambiguity_margin - 1e-12
        ]
        near_option_count += len(near)
        if len(near) != 1:
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=ResolutionStatus.AMBIGUOUS,
                    alternatives=alternatives,
                    reason="multiple local anchors remain within the ambiguity margin",
                )
            )
            traces.append(
                ConstraintTraceEntry(
                    rule="local_anchor_margin",
                    outcome="abstained",
                    subject=subject,
                    detail="multiple independent anchor options remain near-optimal",
                )
            )
            continue

        selected = near[0]
        modes = list(selected.modes)
        resolutions.append(
            AnchorResolution(
                subject=subject,
                status=ResolutionStatus.RESOLVED,
                selected_target=selected.target,
                selected_modes=modes,
                operational_mode=_operational_mode(modes, config),
                anchor_confidence=selected.probability,
                operational_confidence=_operational_confidence(selected, config),
                alternatives=alternatives,
                reason="best independent typed anchor; no cross-subject constraints",
            )
        )
        traces.append(
            ConstraintTraceEntry(
                rule="typed_local_anchor",
                outcome="accepted",
                subject=subject,
                target=selected.target,
                detail="selected the unique locally near-optimal anchor",
                candidate_ids=list(selected.candidate_ids),
            )
        )

    return (
        resolutions,
        SolverDiagnostics(
            strategy="typed_local_anchor",
            enumerated_assignments=option_count,
            feasible_assignments=option_count,
            best_score=None,
            near_optimal_assignment_count=near_option_count,
        ),
        traces,
    )


def _global_resolutions(
    subjects: Sequence[str],
    anchors_by_subject: Mapping[str, Sequence[AnchorCandidate]],
    config: Week3ResolverConfig,
) -> Tuple[List[AnchorResolution], SolverDiagnostics, List[ConstraintTraceEntry]]:
    options_by_subject: Dict[str, List[_Option]] = {}
    for subject in subjects:
        options = []
        for anchor in anchors_by_subject.get(subject, []):
            candidate = _option(anchor, config)
            if candidate is not None:
                options.append(candidate)
        options_by_subject[subject] = sorted(
            options,
            key=lambda item: (-item.probability, item.best_rank, item.target),
        )

    ordered_subjects = sorted(subjects, key=lambda item: (len(options_by_subject[item]), item))
    feasible: List[Tuple[float, Dict[str, Optional[_Option]]]] = []
    enumerated = 0
    truncated = False
    cycle_rejections = 0
    held_rejections = 0

    def visit(
        index: int,
        assignment: Dict[str, Optional[_Option]],
        parent: Dict[str, str],
        held_targets: set[str],
        score: float,
    ) -> None:
        nonlocal enumerated, truncated, cycle_rejections, held_rejections
        if truncated:
            return
        if index == len(ordered_subjects):
            enumerated += 1
            if enumerated > config.max_assignments:
                truncated = True
                return
            feasible.append((score, dict(assignment)))
            return

        subject = ordered_subjects[index]
        choices: List[Optional[_Option]] = [*options_by_subject[subject], None]
        for option in choices:
            assignment[subject] = option
            next_parent = parent
            next_held = held_targets
            if option is not None and RelationKind.HELD in option.modes:
                if option.target in held_targets:
                    held_rejections += 1
                    continue
                next_held = set(held_targets)
                next_held.add(option.target)
            elif option is not None:
                next_parent = dict(parent)
                next_parent[subject] = option.target
                if _has_cycle(next_parent):
                    cycle_rejections += 1
                    continue
            visit(
                index + 1,
                assignment,
                next_parent,
                next_held,
                score + (option.probability if option is not None else 0.0),
            )
        assignment.pop(subject, None)

    visit(0, {}, {}, set(), 0.0)
    traces = [
        ConstraintTraceEntry(
            rule="global_assignment_search",
            outcome="diagnostic",
            subject="system",
            detail=(
                f"cycle_rejections={cycle_rejections}; "
                f"held_capacity_rejections={held_rejections}"
            ),
        )
    ]

    best_score = max((score for score, _ in feasible), default=None)
    near = []
    if best_score is not None and not truncated:
        near = [
            assignment
            for score, assignment in feasible
            if score >= best_score - config.ambiguity_margin - 1e-12
        ]

    resolutions = []
    for subject in sorted(subjects):
        alternatives = _alternatives(subject, anchors_by_subject)
        if truncated:
            status = (
                ResolutionStatus.AMBIGUOUS
                if alternatives
                else ResolutionStatus.UNOBSERVED
            )
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=status,
                    alternatives=alternatives,
                    reason="exact search exceeded max_assignments; fail-closed",
                )
            )
            continue
        if not near:
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=ResolutionStatus.INCOMPATIBLE,
                    alternatives=alternatives,
                    reason="no globally feasible assignment",
                )
            )
            continue

        selected = {assignment.get(subject) for assignment in near}
        if len(selected) == 1 and None not in selected:
            option = next(iter(selected))
            assert option is not None
            if _has_hierarchical_anchor_conflict(
                subject,
                near,
                options_by_subject,
            ):
                resolutions.append(
                    AnchorResolution(
                        subject=subject,
                        status=ResolutionStatus.AMBIGUOUS,
                        alternatives=alternatives,
                        reason=(
                            "direct-parent and ancestor-support interpretations "
                            "cannot be distinguished from sparse candidates"
                        ),
                    )
                )
                traces.append(
                    ConstraintTraceEntry(
                        rule="hierarchical_anchor_semantics",
                        outcome="abstained",
                        subject=subject,
                        detail=(
                            "nested candidate targets may represent direct or "
                            "macro support; targeted observation is required"
                        ),
                    )
                )
                continue
            modes = list(option.modes)
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=ResolutionStatus.RESOLVED,
                    selected_target=option.target,
                    selected_modes=modes,
                    operational_mode=_operational_mode(modes, config),
                    anchor_confidence=option.probability,
                    operational_confidence=_operational_confidence(option, config),
                    alternatives=alternatives,
                    reason="agreed by every near-optimal globally feasible assignment",
                )
            )
            traces.append(
                ConstraintTraceEntry(
                    rule="near_optimal_consensus",
                    outcome="accepted",
                    subject=subject,
                    target=option.target,
                    detail="anchor and modes agree across the near-optimal set",
                    candidate_ids=list(option.candidate_ids),
                )
            )
        elif selected == {None}:
            status = _unresolved_status(
                anchors_by_subject.get(subject, []), config
            )
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=status,
                    alternatives=alternatives,
                    reason=(
                        "all type-compatible candidates are explicitly false"
                        if status == ResolutionStatus.UNSUPPORTED
                        else (
                            "type-compatible evidence is uncertain or below threshold"
                            if status == ResolutionStatus.AMBIGUOUS
                            else (
                                "no candidate was proposed for this required subject"
                                if status == ResolutionStatus.UNOBSERVED
                                else "no compatible candidate survives global constraints"
                            )
                        )
                    ),
                )
            )
        else:
            resolutions.append(
                AnchorResolution(
                    subject=subject,
                    status=ResolutionStatus.AMBIGUOUS,
                    alternatives=alternatives,
                    reason="near-optimal globally feasible assignments disagree",
                )
            )
            traces.append(
                ConstraintTraceEntry(
                    rule="near_optimal_consensus",
                    outcome="abstained",
                    subject=subject,
                    detail="multiple anchor explanations remain within the margin",
                )
            )

    diagnostics = SolverDiagnostics(
        strategy="global_consistency",
        enumerated_assignments=enumerated,
        feasible_assignments=len(feasible),
        best_score=best_score,
        near_optimal_assignment_count=len(near),
        truncated=truncated,
    )
    return resolutions, diagnostics, traces


def _project_to_compiler_scene(
    raw: RawVLMCandidateScene,
    entities: Sequence[ResolvedBeliefEntity],
    resolutions: Sequence[AnchorResolution],
    context: Week3TaskContext,
    strategy: str,
    diagnostics: SolverDiagnostics,
) -> PlanningProjection:
    blockers = []
    resolution_by_subject = {resolution.subject: resolution for resolution in resolutions}
    if diagnostics.truncated:
        blockers.append("resolver search truncated")
    if not context.visible_inventory_complete:
        blockers.append("visible inventory is not declared complete")
    if not context.held_candidates_complete:
        blockers.append("held-state candidates are not declared complete")
    for entity in entities:
        if not entity.roles_complete:
            blockers.append(f"entity {entity.id} has incomplete physical roles")
        if not _requires_anchor(entity):
            continue
        resolution = resolution_by_subject.get(entity.id)
        if resolution is None or resolution.status != ResolutionStatus.RESOLVED:
            status = resolution.status.value if resolution is not None else "missing"
            blockers.append(f"locatable {entity.id} has unresolved anchor: {status}")
    if blockers:
        return PlanningProjection(
            status=ProjectionStatus.ABSTAINED,
            blockers=sorted(set(blockers)),
        )

    oracle_entities = [
        Entity(
            id=entity.id,
            categories=entity.categories,
            roles=entity.roles,
            observed=entity.observed,
            inventory_provenance=entity.provenance,
            roles_complete=entity.roles_complete,
            incoming_support_complete=True,
        )
        for entity in entities
    ]
    entity_by_id = {entity.id: entity for entity in entities}
    relations = []
    for resolution in resolutions:
        if resolution.status != ResolutionStatus.RESOLVED:
            continue
        assert resolution.selected_target is not None
        assert resolution.operational_mode is not None
        subject = entity_by_id[resolution.subject]
        relations.append(
            RelationObservation(
                kind=resolution.operational_mode,
                subject=resolution.subject,
                target=resolution.selected_target,
                truth=TruthValue.TRUE,
                provenance=f"week3_{strategy}_projection_v0_3",
                planning_relevant=EntityRole.MOVABLE in subject.roles,
            )
        )

    try:
        scene = OracleScene(
            scene_id=f"{raw.scene_id}_{strategy}_belief_v0_3",
            source_task=raw.source_task,
            image=raw.input.image,
            instruction=None,
            observation_scope="image_only",
            held_candidates_complete=context.held_candidates_complete,
            hand_state_provenance=context.hand_state_provenance,
            entities=oracle_entities,
            relations=relations,
            properties=[],
            goal=context.goal,
        )
    except ValidationError as error:
        return PlanningProjection(
            status=ProjectionStatus.INFEASIBLE,
            blockers=[f"compiler-scene validation failed: {error}"],
        )
    certificate = ProjectionCompletenessCertificate(
        visible_inventory_provenance=context.visible_inventory_provenance,
        held_candidates_provenance=context.held_candidates_provenance,
        hand_state_provenance=context.hand_state_provenance,
    )
    return PlanningProjection(
        status=ProjectionStatus.READY,
        blockers=[],
        scene=scene,
        completeness_certificate=certificate,
    )


def resolve_physical_belief(
    raw: RawVLMCandidateScene,
    catalog: CategoryRoleCatalog,
    context: Week3TaskContext,
    input_binding: Week3InputBinding,
    *,
    strategy: str = "global_consistency",
    config: Optional[Week3ResolverConfig] = None,
) -> Tuple[PhysicalBeliefScene, PlanningProjection]:
    """Resolve one independent Week-2 sample without goal-conditioned inference."""

    resolver_config = config or Week3ResolverConfig()
    if raw.input.inventory_mode != "closed_inventory":
        raise ValueError("Week-3 schema 0.3 supports only closed_inventory inputs")
    if strategy not in {
        "local_top1",
        "typed_local_anchor",
        "global_consistency",
    }:
        raise ValueError(f"Unsupported resolution strategy: {strategy!r}")
    if raw.scene_id != context.scene_id or raw.source_task != context.source_task:
        raise ValueError("Raw candidate and task context identify different scenes")
    valid_relation_samples = [
        sample
        for sample in raw.samples
        if sample.stage == "relations" and sample.status == "valid"
    ]
    if len(valid_relation_samples) != 1:
        raise ValueError("Week-3 expects exactly one valid relation sample per run")

    entities = _resolve_entities(raw, catalog, context)
    anchors, traces = _build_anchor_candidates(raw, entities)
    anchors_by_subject: Dict[str, List[AnchorCandidate]] = defaultdict(list)
    for anchor in anchors:
        anchors_by_subject[anchor.subject].append(anchor)
    subjects = sorted(
        set(anchors_by_subject)
        | {
            entity.id
            for entity in entities
            if _requires_anchor(entity)
        }
    )

    if strategy == "local_top1":
        resolutions, diagnostics, strategy_trace = _local_top1_resolutions(
            subjects, anchors_by_subject, resolver_config
        )
    elif strategy == "typed_local_anchor":
        resolutions, diagnostics, strategy_trace = _typed_local_anchor_resolutions(
            subjects, anchors_by_subject, resolver_config
        )
    else:
        resolutions, diagnostics, strategy_trace = _global_resolutions(
            subjects, anchors_by_subject, resolver_config
        )
    traces.extend(strategy_trace)
    belief = PhysicalBeliefScene(
        scene_id=raw.scene_id,
        source_task=raw.source_task,
        role_catalog_id=catalog.catalog_id,
        resolver_config_id=resolver_config.config_id,
        input_binding=input_binding,
        entities=entities,
        anchor_candidates=anchors,
        resolutions=resolutions,
        constraint_trace=traces,
        diagnostics=diagnostics,
    )
    projection = _project_to_compiler_scene(
        raw,
        entities,
        resolutions,
        context,
        strategy,
        diagnostics,
    )
    return belief, projection


__all__ = [
    "load_category_role_catalog",
    "load_week3_resolver_config",
    "load_week3_task_context",
    "make_input_binding",
    "resolve_physical_belief",
]
