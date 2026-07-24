"""Post-hoc evaluation for Week-3 belief artifacts.

This module is deliberately downstream of the resolver.  Oracle relations are
accepted only here, after a ``PhysicalBeliefScene`` has been produced, so they
cannot influence candidate selection or abstention.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from unidomain.phygraph.belief_schemas import (
    PhysicalBeliefScene,
    ResolutionStatus,
)
from unidomain.phygraph.schemas import (
    EntityRole,
    OracleScene,
    RelationKind,
    TruthValue,
)


@dataclass(frozen=True)
class SubjectBeliefEvaluation:
    subject: str
    gold_target: str
    gold_kind: RelationKind
    resolution_status: ResolutionStatus
    predicted_target: Optional[str]
    selected_modes: List[RelationKind]
    operational_mode: Optional[RelationKind]
    anchor_correct: bool
    gold_mode_retained: bool
    operational_exact: bool


@dataclass(frozen=True)
class BeliefEvaluation:
    scene_id: str
    source_task: Optional[str]
    strategy: str
    oracle_use: str
    oracle_scene_id: str
    oracle_sha256: str
    oracle_observation_scope: str
    gold_scope: str
    gold_subject_count: int
    resolved_count: int
    coverage: Optional[float]
    correct_anchor_count: int
    anchor_accuracy: Optional[float]
    conditional_anchor_accuracy: Optional[float]
    gold_mode_retained_count: int
    gold_mode_recall: Optional[float]
    operational_exact_count: int
    operational_exact_accuracy: Optional[float]
    abstained_subjects: List[str]
    predicted_only_resolved_subjects: List[str]
    predicted_only_entity_ids: List[str]
    subjects: List[SubjectBeliefEvaluation]

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def _gold_locations(
    oracle: OracleScene,
    scored_relations: Optional[Sequence[Tuple[RelationKind, str, str]]],
) -> Dict[str, object]:
    entity_by_id = {entity.id: entity for entity in oracle.entities}
    scored = set(scored_relations) if scored_relations is not None else None
    gold = {}
    for relation in oracle.relations:
        subject = entity_by_id[relation.subject]
        if (
            relation.truth != TruthValue.TRUE
            or not relation.planning_relevant
            or EntityRole.MOVABLE not in subject.roles
            or (
                scored is not None
                and (relation.kind, relation.subject, relation.target) not in scored
            )
        ):
            continue
        previous = gold.get(relation.subject)
        if previous is not None:
            raise ValueError(
                f"Oracle has multiple true planning locations for {relation.subject!r}"
            )
        gold[relation.subject] = relation
    return gold


def evaluate_belief_against_oracle(
    belief: PhysicalBeliefScene,
    oracle: OracleScene,
    *,
    oracle_sha256: str,
    gold_scope: str,
    scored_relations: Optional[
        Sequence[Tuple[RelationKind, str, str]]
    ] = None,
) -> BeliefEvaluation:
    """Score resolution only; never feed Oracle information back to inference."""

    if (
        belief.source_task is not None
        and oracle.source_task is not None
        and belief.source_task != oracle.source_task
    ):
        raise ValueError("Belief and Oracle refer to different source tasks")
    if len(oracle_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in oracle_sha256
    ):
        raise ValueError("oracle_sha256 must be a lowercase SHA-256 digest")
    if not gold_scope.strip():
        raise ValueError("gold_scope must be non-empty")
    gold = _gold_locations(oracle, scored_relations)
    resolution_by_subject = {
        resolution.subject: resolution for resolution in belief.resolutions
    }
    rows = []
    for subject, relation in sorted(gold.items()):
        resolution = resolution_by_subject.get(subject)
        status = (
            resolution.status
            if resolution is not None
            else ResolutionStatus.UNOBSERVED
        )
        predicted_target = (
            resolution.selected_target if resolution is not None else None
        )
        selected_modes = (
            list(resolution.selected_modes) if resolution is not None else []
        )
        operational_mode = (
            resolution.operational_mode if resolution is not None else None
        )
        anchor_correct = (
            status == ResolutionStatus.RESOLVED
            and predicted_target == relation.target
        )
        rows.append(
            SubjectBeliefEvaluation(
                subject=subject,
                gold_target=relation.target,
                gold_kind=relation.kind,
                resolution_status=status,
                predicted_target=predicted_target,
                selected_modes=selected_modes,
                operational_mode=operational_mode,
                anchor_correct=anchor_correct,
                gold_mode_retained=(
                    anchor_correct and relation.kind in selected_modes
                ),
                operational_exact=(
                    anchor_correct and operational_mode == relation.kind
                ),
            )
        )

    resolved_count = sum(
        row.resolution_status == ResolutionStatus.RESOLVED for row in rows
    )
    correct_anchor_count = sum(row.anchor_correct for row in rows)
    retained_count = sum(row.gold_mode_retained for row in rows)
    operational_count = sum(row.operational_exact for row in rows)
    belief_entity_by_id = {entity.id: entity for entity in belief.entities}
    predicted_resolved_movable = {
        resolution.subject
        for resolution in belief.resolutions
        if (
            resolution.status == ResolutionStatus.RESOLVED
            and EntityRole.MOVABLE
            in belief_entity_by_id[resolution.subject].roles
        )
    }
    return BeliefEvaluation(
        scene_id=belief.scene_id,
        source_task=belief.source_task,
        strategy=belief.diagnostics.strategy,
        oracle_use="post_hoc_evaluation_only",
        oracle_scene_id=oracle.scene_id,
        oracle_sha256=oracle_sha256,
        oracle_observation_scope=oracle.observation_scope,
        gold_scope=gold_scope,
        gold_subject_count=len(rows),
        resolved_count=resolved_count,
        coverage=_ratio(resolved_count, len(rows)),
        correct_anchor_count=correct_anchor_count,
        anchor_accuracy=_ratio(correct_anchor_count, len(rows)),
        conditional_anchor_accuracy=_ratio(correct_anchor_count, resolved_count),
        gold_mode_retained_count=retained_count,
        gold_mode_recall=_ratio(retained_count, len(rows)),
        operational_exact_count=operational_count,
        operational_exact_accuracy=_ratio(operational_count, len(rows)),
        abstained_subjects=[
            row.subject
            for row in rows
            if row.resolution_status != ResolutionStatus.RESOLVED
        ],
        predicted_only_resolved_subjects=sorted(
            predicted_resolved_movable - set(gold)
        ),
        predicted_only_entity_ids=sorted(
            set(belief_entity_by_id)
            - {entity.id for entity in oracle.entities}
        ),
        subjects=rows,
    )


__all__ = [
    "BeliefEvaluation",
    "SubjectBeliefEvaluation",
    "evaluate_belief_against_oracle",
]
