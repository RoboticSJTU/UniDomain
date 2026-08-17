"""Honest sparse-proposal metrics for frozen Week-2 candidate artifacts.

The Week-2 prompt explicitly defines an omitted triple as *not proposed*, not
as a negative observation.  The legacy evaluator is retained unchanged for
historical reproducibility; this module provides the set-retrieval view that is
appropriate for the frozen ``RawVLMCandidateScene`` 0.2 contract.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from unidomain.phygraph.schemas import OracleScene, RelationKind, TruthValue
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene

RelationKey = Tuple[RelationKind, str, str]
LOCATION_KINDS = {
    RelationKind.DIRECT_SUPPORT,
    RelationKind.INSIDE,
    RelationKind.HELD,
}


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def _key(candidate: object) -> RelationKey:
    return candidate.kind, candidate.subject, candidate.target


def _key_text(key: RelationKey) -> str:
    kind, subject, target = key
    return f"{kind.value}({subject}, {target})"


@dataclass(frozen=True)
class SparseRelationMetrics:
    """Relation proposal metrics without turning omission into ``false``."""

    explicit_gold_count: int
    gold_true_count: int
    gold_false_count: int
    gold_unknown_count: int
    proposed_labelled_count: int
    not_proposed_labelled_count: int
    asserted_true_count: int
    true_positive_count: int
    false_positive_count: int
    asserted_on_gold_unknown_count: int
    explicit_binary_scoped_positive_precision: Optional[float]
    positive_precision_scope: str
    positive_recall: Optional[float]
    explicit_false_correct_count: int
    explicit_false_recall: Optional[float]
    explicit_unknown_correct_count: int
    explicit_unknown_recall: Optional[float]
    duplicate_or_conflict_count: int
    unscored_asserted_true_count: int
    missing_gold_true: List[str]
    unscored_asserted_true: List[str]


@dataclass(frozen=True)
class SparseAnchorQuery:
    subject: str
    gold_target: str
    rank: Optional[int]
    reciprocal_rank: float


@dataclass(frozen=True)
class SparseAnchorMetrics:
    """Target-only parent retrieval, independent of relation mode."""

    query_count: int
    hit_count: int
    top1_count: int
    top1_accuracy: Optional[float]
    recall_at_k: Dict[int, Optional[float]]
    mean_reciprocal_rank: Optional[float]
    same_anchor_multi_mode_count: int
    same_anchor_multi_modes: Dict[str, List[str]]
    competing_anchor_subject_count: int
    competing_anchor_subjects: Dict[str, List[str]]
    queries: List[SparseAnchorQuery]


@dataclass(frozen=True)
class SparseSampleEvaluation:
    sample_id: str
    status: str
    schema_valid: bool
    relation: SparseRelationMetrics
    anchor: SparseAnchorMetrics


@dataclass(frozen=True)
class SparseClosedInventoryEvaluation:
    prediction_scene_id: str
    oracle_scene_id: str
    contract: str
    absence_semantics: str
    gold_scope: str
    samples: List[SparseSampleEvaluation]

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _groups(candidates: Sequence[object]) -> Dict[RelationKey, List[object]]:
    grouped: Dict[RelationKey, List[object]] = defaultdict(list)
    for candidate in candidates:
        grouped[_key(candidate)].append(candidate)
    return grouped


def _sparse_relation_metrics(
    gold: Mapping[RelationKey, TruthValue],
    candidates: Sequence[object],
) -> SparseRelationMetrics:
    grouped = _groups(candidates)
    unique = {
        key: entries[0]
        for key, entries in grouped.items()
        if len(entries) == 1
    }
    labelled = set(gold)
    proposed_labelled = labelled & set(grouped)
    asserted_true = {
        key
        for key, candidate in unique.items()
        if candidate.judgment == TruthValue.TRUE
    }
    gold_true = {key for key, truth in gold.items() if truth == TruthValue.TRUE}
    gold_false = {key for key, truth in gold.items() if truth == TruthValue.FALSE}
    gold_unknown = {key for key, truth in gold.items() if truth == TruthValue.UNKNOWN}
    true_positive = asserted_true & gold_true
    false_positive = asserted_true & gold_false
    asserted_unknown_gold = asserted_true & gold_unknown
    correct_false = {
        key
        for key, candidate in unique.items()
        if key in gold_false and candidate.judgment == TruthValue.FALSE
    }
    correct_unknown = {
        key
        for key, candidate in unique.items()
        if key in gold_unknown and candidate.judgment == TruthValue.UNKNOWN
    }
    unscored_asserted = asserted_true - labelled
    duplicate_or_conflict = {key for key, entries in grouped.items() if len(entries) != 1}

    return SparseRelationMetrics(
        explicit_gold_count=len(gold),
        gold_true_count=len(gold_true),
        gold_false_count=len(gold_false),
        gold_unknown_count=len(gold_unknown),
        proposed_labelled_count=len(proposed_labelled),
        not_proposed_labelled_count=len(labelled - set(grouped)),
        asserted_true_count=len(asserted_true),
        true_positive_count=len(true_positive),
        false_positive_count=len(false_positive),
        asserted_on_gold_unknown_count=len(asserted_unknown_gold),
        explicit_binary_scoped_positive_precision=_ratio(
            len(true_positive), len(true_positive) + len(false_positive)
        ),
        positive_precision_scope=(
            "asserted_true_candidates_with_explicit_true_or_false_gold_only"
        ),
        positive_recall=_ratio(len(true_positive), len(gold_true)),
        explicit_false_correct_count=len(correct_false),
        explicit_false_recall=_ratio(len(correct_false), len(gold_false)),
        explicit_unknown_correct_count=len(correct_unknown),
        explicit_unknown_recall=_ratio(len(correct_unknown), len(gold_unknown)),
        duplicate_or_conflict_count=len(duplicate_or_conflict),
        unscored_asserted_true_count=len(unscored_asserted),
        missing_gold_true=sorted(_key_text(key) for key in gold_true - asserted_true),
        unscored_asserted_true=sorted(_key_text(key) for key in unscored_asserted),
    )


def _anchor_metrics(
    gold_relations: Sequence[object],
    candidates: Sequence[object],
    recall_ks: Sequence[int],
    inventory_ids: set[str],
) -> SparseAnchorMetrics:
    gold_targets: Dict[str, str] = {}
    for relation in gold_relations:
        if (
            relation.kind not in LOCATION_KINDS
            or relation.truth != TruthValue.TRUE
            or relation.subject not in inventory_ids
            or relation.target not in inventory_ids
        ):
            continue
        previous = gold_targets.get(relation.subject)
        if previous is not None and previous != relation.target:
            raise ValueError(
                f"Gold subject {relation.subject!r} has multiple anchor targets"
            )
        gold_targets[relation.subject] = relation.target

    grouped = _groups(candidates)
    unique_true = [
        entries[0]
        for entries in grouped.values()
        if len(entries) == 1 and entries[0].judgment == TruthValue.TRUE
    ]
    by_anchor: Dict[Tuple[str, str], List[object]] = defaultdict(list)
    for candidate in unique_true:
        if candidate.kind in LOCATION_KINDS:
            by_anchor[(candidate.subject, candidate.target)].append(candidate)

    anchor_rank = {
        anchor: min(candidate.rank for candidate in entries)
        for anchor, entries in by_anchor.items()
    }
    subject_targets: Dict[str, List[str]] = defaultdict(list)
    same_anchor_modes: Dict[str, List[str]] = {}
    for (subject, target), entries in sorted(by_anchor.items()):
        subject_targets[subject].append(target)
        modes = sorted({candidate.kind.value for candidate in entries})
        if len(modes) > 1:
            same_anchor_modes[f"{subject}->{target}"] = modes

    competing = {
        subject: sorted(set(targets))
        for subject, targets in sorted(subject_targets.items())
        if len(set(targets)) > 1
    }
    queries = []
    for subject, target in sorted(gold_targets.items()):
        rank = anchor_rank.get((subject, target))
        queries.append(
            SparseAnchorQuery(
                subject=subject,
                gold_target=target,
                rank=rank,
                reciprocal_rank=1.0 / rank if rank is not None else 0.0,
            )
        )
    hit_count = sum(query.rank is not None for query in queries)
    top1_count = sum(query.rank == 1 for query in queries)
    return SparseAnchorMetrics(
        query_count=len(queries),
        hit_count=hit_count,
        top1_count=top1_count,
        top1_accuracy=_ratio(top1_count, len(queries)),
        recall_at_k={
            k: _ratio(
                sum(query.rank is not None and query.rank <= k for query in queries),
                len(queries),
            )
            for k in recall_ks
        },
        mean_reciprocal_rank=(
            sum(query.reciprocal_rank for query in queries) / len(queries)
            if queries
            else None
        ),
        same_anchor_multi_mode_count=len(same_anchor_modes),
        same_anchor_multi_modes=same_anchor_modes,
        competing_anchor_subject_count=len(competing),
        competing_anchor_subjects=competing,
        queries=queries,
    )


def evaluate_sparse_closed_inventory(
    prediction: RawVLMCandidateScene,
    oracle: OracleScene,
    *,
    recall_ks: Sequence[int] = (1, 3, 5),
    scored_relations: Optional[Sequence[RelationKey]] = None,
) -> SparseClosedInventoryEvaluation:
    """Evaluate a frozen Week-2 artifact as sparse candidate retrieval."""

    if prediction.input.inventory_mode != "closed_inventory":
        raise ValueError("Sparse exact-id evaluation requires closed_inventory")
    if not recall_ks or any(not isinstance(k, int) or k <= 0 for k in recall_ks):
        raise ValueError("recall_ks must contain positive integers")
    recall_ks = tuple(sorted(set(recall_ks)))
    if prediction.source_task is not None and oracle.source_task is not None:
        same_scene = prediction.source_task == oracle.source_task
    else:
        same_scene = prediction.scene_id == oracle.scene_id
    if not same_scene:
        raise ValueError("Prediction and Oracle refer to different scenes")

    relation_by_key = {
        (relation.kind, relation.subject, relation.target): relation
        for relation in oracle.relations
    }
    if scored_relations is None:
        scoped = list(oracle.relations)
    else:
        requested = set(scored_relations)
        missing = requested - set(relation_by_key)
        if missing:
            raise ValueError(
                "scored_relations contains keys absent from Oracle: "
                f"{sorted(_key_text(key) for key in missing)}"
            )
        scoped = [relation_by_key[key] for key in scored_relations]
    planning = [relation for relation in scoped if relation.planning_relevant]
    inventory_ids = {entity.id for entity in prediction.entities}
    gold = {
        (relation.kind, relation.subject, relation.target): relation.truth
        for relation in planning
        if relation.subject in inventory_ids and relation.target in inventory_ids
    }

    relation_samples = [
        sample for sample in prediction.samples if sample.stage == "relations"
    ]
    if not relation_samples:
        raise ValueError("Prediction contains no relation-stage attempts")
    candidates_by_sample: Dict[str, List[object]] = defaultdict(list)
    for candidate in prediction.relation_candidates:
        candidates_by_sample[candidate.sample_id].append(candidate)

    samples = []
    for sample in relation_samples:
        candidates = candidates_by_sample.get(sample.sample_id, [])
        samples.append(
            SparseSampleEvaluation(
                sample_id=sample.sample_id,
                status=sample.status,
                schema_valid=sample.status == "valid",
                relation=_sparse_relation_metrics(gold, candidates),
                anchor=_anchor_metrics(planning, candidates, recall_ks, inventory_ids),
            )
        )

    return SparseClosedInventoryEvaluation(
        prediction_scene_id=prediction.scene_id,
        oracle_scene_id=oracle.scene_id,
        contract="raw_vlm_candidates_0.2_sparse_proposals",
        absence_semantics="not_proposed_neither_false_nor_unknown",
        gold_scope="planning_relevant_explicit_labels",
        samples=samples,
    )


__all__ = [
    "SparseAnchorMetrics",
    "SparseClosedInventoryEvaluation",
    "SparseRelationMetrics",
    "SparseSampleEvaluation",
    "evaluate_sparse_closed_inventory",
]
