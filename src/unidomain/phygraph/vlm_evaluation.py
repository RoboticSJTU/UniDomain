"""Offline evaluation for raw VLM physical-relation candidates.

The evaluator deliberately uses closed-inventory, exact-id matching.  It never
constructs Cartesian-product negatives: ternary metrics are defined only on
relation triples that the Oracle fixture explicitly labels true, false, or
unknown and whose two endpoints were supplied in the prediction inventory.
Gold triples outside that inventory are reported, not silently discarded.  Raw
predictions outside the labelled set remain visible as
``unscored_prediction_triples`` and can still trigger graph-integrity checks.

Every relation-stage attempt is scored independently.  Failed JSON, schema, and
API attempts remain in both the protocol denominator and the per-attempt report
as zero-candidate failures; this module does not vote, pool, retry-select, or
select the best sample.

The primary ternary and direct-parent metrics use only Oracle relations marked
``planning_relevant=true``.  Metrics over every explicit Oracle edge are kept
separately as diagnostics, so easy facility-support edges cannot lift the main
planning score.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from unidomain.phygraph.schemas import (
    EntityRole,
    OracleScene,
    RelationKind,
    TruthValue,
)
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene

RelationKey = Tuple[RelationKind, str, str]
LOCATION_KINDS = {
    RelationKind.DIRECT_SUPPORT,
    RelationKind.INSIDE,
    RelationKind.HELD,
}
PARENT_GRAPH_KINDS = {
    RelationKind.DIRECT_SUPPORT,
    RelationKind.INSIDE,
}
TRUTH_ORDER = (TruthValue.TRUE, TruthValue.FALSE, TruthValue.UNKNOWN)


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None


def _key_text(key: RelationKey) -> str:
    kind, subject, target = key
    return f"{kind.value}({subject}, {target})"


def _candidate_key(candidate: object) -> RelationKey:
    return (candidate.kind, candidate.subject, candidate.target)


def _probability(candidate: object, truth: TruthValue) -> float:
    probabilities = candidate.probabilities
    if isinstance(probabilities, Mapping):
        return float(probabilities[truth.value])
    return float(getattr(probabilities, truth.value))


@dataclass(frozen=True)
class TruthClassMetrics:
    """One-vs-rest metrics for one of the three Oracle truth labels."""

    support: int
    predicted: int
    true_positive: int
    false_positive: int
    false_negative: int
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]


@dataclass(frozen=True)
class TernaryMetrics:
    """Three-valued relation classification on explicitly labelled triples."""

    explicit_gold_count: int
    covered_count: int
    coverage: Optional[float]
    correct_count: int
    strict_accuracy: Optional[float]
    covered_accuracy: Optional[float]
    macro_f1: Optional[float]
    multiclass_brier: Optional[float]
    per_class: Dict[str, TruthClassMetrics]
    gold_unknown_count: int
    gold_unknown_coverage: Optional[float]
    gold_unknown_recall: Optional[float]
    predicted_unknown_fraction: Optional[float]
    missing_prediction_triples: List[str]
    duplicate_prediction_triples: List[str]
    conflicted_prediction_triples: List[str]
    unscored_prediction_triples: List[str]


@dataclass(frozen=True)
class ParentQueryResult:
    """Rank of one explicitly true immediate physical parent."""

    subject: str
    gold_relation: str
    query_group: Optional[str]
    rank: Optional[int]
    reciprocal_rank: float


@dataclass(frozen=True)
class ParentRankingMetrics:
    """Exact immediate-parent retrieval metrics.

    A hit requires the exact Oracle relation kind and target and a ``true`` VLM
    judgment.  Thus an ancestor of the gold parent is never accepted as a hit.
    The model-provided rank is used as-is; the evaluator never re-normalizes or
    re-ranks a query group.
    """

    query_count: int
    hit_count: int
    top1_count: int
    top1_accuracy: Optional[float]
    recall_at_k: Dict[int, Optional[float]]
    mean_reciprocal_rank: Optional[float]
    queries: List[ParentQueryResult]


@dataclass(frozen=True)
class StructuralMetrics:
    """Raw graph-integrity violations for one VLM sample."""

    duplicate_triple_count: int
    duplicate_triples: List[str]
    triple_conflict_count: int
    triple_conflicts: List[str]
    multi_location_subject_count: int
    multi_location_subjects: Dict[str, List[str]]
    self_edge_count: int
    self_edges: List[str]
    cycle_component_count: int
    cycle_components: List[List[str]]
    target_role_mismatch_count: int
    target_role_mismatches: List[str]
    unknown_endpoint_count: int
    unknown_endpoint_triples: List[str]
    transitive_shortcut_count: int
    transitive_shortcuts: List[str]


@dataclass(frozen=True)
class ProtocolMetrics:
    """Schema compliance across every declared relation-stage attempt.

    ``attempt_count`` is the denominator of ``schema_valid_rate``.  It includes
    the initial attempt, every retry, and attempts ending in invalid JSON,
    schema errors, or API errors.
    """

    attempt_count: int
    schema_valid_count: int
    schema_invalid_count: int
    schema_valid_rate: Optional[float]
    retry_count: int
    has_schema_valid_sample: bool
    status_counts: Dict[str, int]
    failed_sample_ids: List[str]


@dataclass(frozen=True)
class SampleEvaluation:
    """All metrics for one relation-stage attempt.

    A non-schema-valid attempt has no trusted parsed candidates.  Its task
    metrics are therefore evaluated as zero coverage rather than omitted.
    """

    sample_id: str
    status: str
    schema_valid: bool
    num_candidates: int
    ternary: TernaryMetrics
    direct_parent: ParentRankingMetrics
    all_edge_ternary: TernaryMetrics
    all_edge_direct_parent: ParentRankingMetrics
    structural: StructuralMetrics


@dataclass(frozen=True)
class ClosedInventoryEvaluation:
    """Per-sample report for one prediction scene and one Oracle scene."""

    prediction_scene_id: str
    oracle_scene_id: str
    oracle_observation_scope: str
    primary_gold_scope: str
    protocol: ProtocolMetrics
    excluded_gold_count: int
    excluded_gold_triples: List[str]
    all_edge_excluded_gold_count: int
    all_edge_excluded_gold_triples: List[str]
    samples: List[SampleEvaluation]

    def as_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable representation without changing values."""

        return asdict(self)


def _candidate_groups(
    candidates: Sequence[object],
) -> Dict[RelationKey, List[object]]:
    groups: Dict[RelationKey, List[object]] = defaultdict(list)
    for candidate in candidates:
        groups[_candidate_key(candidate)].append(candidate)
    return groups


def _conflicted_keys(
    candidate_groups: Mapping[RelationKey, Sequence[object]],
) -> set[RelationKey]:
    return {
        key
        for key, candidates in candidate_groups.items()
        if len({candidate.judgment for candidate in candidates}) > 1
    }


def _single_predictions(
    candidate_groups: Mapping[RelationKey, Sequence[object]],
) -> Dict[RelationKey, object]:
    """Keep only unambiguous singleton triples for probabilistic scoring.

    Even duplicate entries with the same hard judgment are excluded.  Averaging
    or choosing one would silently repair a raw model output and could improve
    its score.  Duplicate/conflicting triples remain visible in structural
    metrics and count as uncovered explicit-gold triples.
    """

    return {
        key: candidates[0]
        for key, candidates in candidate_groups.items()
        if len(candidates) == 1
    }


def _truth_class_metrics(
    gold_labels: Mapping[RelationKey, TruthValue],
    predictions: Mapping[RelationKey, object],
) -> Tuple[Dict[str, TruthClassMetrics], Optional[float]]:
    per_class: Dict[str, TruthClassMetrics] = {}
    supported_f1 = []
    for label in TRUTH_ORDER:
        support = sum(gold == label for gold in gold_labels.values())
        predicted = sum(
            candidate.judgment == label
            for key, candidate in predictions.items()
            if key in gold_labels
        )
        true_positive = sum(
            gold_labels[key] == label and candidate.judgment == label
            for key, candidate in predictions.items()
            if key in gold_labels
        )
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        precision = _ratio(true_positive, true_positive + false_positive)
        recall = _ratio(true_positive, true_positive + false_negative)
        if precision is None or recall is None or precision + recall == 0:
            f1 = 0.0 if support else None
        else:
            f1 = 2 * precision * recall / (precision + recall)
        if support:
            supported_f1.append(f1 if f1 is not None else 0.0)
        per_class[label.value] = TruthClassMetrics(
            support=support,
            predicted=predicted,
            true_positive=true_positive,
            false_positive=false_positive,
            false_negative=false_negative,
            precision=precision,
            recall=recall,
            f1=f1,
        )
    macro_f1 = sum(supported_f1) / len(supported_f1) if supported_f1 else None
    return per_class, macro_f1


def _ternary_metrics(
    gold_labels: Mapping[RelationKey, TruthValue],
    candidates: Sequence[object],
) -> TernaryMetrics:
    groups = _candidate_groups(candidates)
    single = _single_predictions(groups)
    covered = {key: candidate for key, candidate in single.items() if key in gold_labels}
    correct = sum(
        candidate.judgment == gold_labels[key]
        for key, candidate in covered.items()
    )
    per_class, macro_f1 = _truth_class_metrics(gold_labels, covered)

    brier_terms = []
    for key, candidate in covered.items():
        gold = gold_labels[key]
        brier_terms.append(
            sum(
                (
                    _probability(candidate, label)
                    - (1.0 if label == gold else 0.0)
                )
                ** 2
                for label in TRUTH_ORDER
            )
        )

    unknown_keys = {key for key, truth in gold_labels.items() if truth == TruthValue.UNKNOWN}
    covered_unknown = unknown_keys & set(covered)
    correct_unknown = sum(
        covered[key].judgment == TruthValue.UNKNOWN for key in covered_unknown
    )
    predicted_unknown = sum(
        candidate.judgment == TruthValue.UNKNOWN for candidate in covered.values()
    )
    conflicts = _conflicted_keys(groups)

    return TernaryMetrics(
        explicit_gold_count=len(gold_labels),
        covered_count=len(covered),
        coverage=_ratio(len(covered), len(gold_labels)),
        correct_count=correct,
        strict_accuracy=_ratio(correct, len(gold_labels)),
        covered_accuracy=_ratio(correct, len(covered)),
        macro_f1=macro_f1,
        multiclass_brier=(
            sum(brier_terms) / len(brier_terms) if brier_terms else None
        ),
        per_class=per_class,
        gold_unknown_count=len(unknown_keys),
        gold_unknown_coverage=_ratio(len(covered_unknown), len(unknown_keys)),
        gold_unknown_recall=_ratio(correct_unknown, len(unknown_keys)),
        predicted_unknown_fraction=_ratio(predicted_unknown, len(covered)),
        missing_prediction_triples=sorted(
            _key_text(key) for key in set(gold_labels) - set(groups)
        ),
        duplicate_prediction_triples=sorted(
            _key_text(key)
            for key in set(gold_labels)
            if len(groups.get(key, [])) > 1
        ),
        conflicted_prediction_triples=sorted(
            _key_text(key) for key in set(gold_labels) & conflicts
        ),
        unscored_prediction_triples=sorted(
            _key_text(key) for key in set(groups) - set(gold_labels)
        ),
    )


def _parent_ranking_metrics(
    gold_relations: Sequence[object],
    candidates: Sequence[object],
    recall_ks: Sequence[int],
    inventory_ids: set[str],
) -> ParentRankingMetrics:
    true_parents = [
        relation
        for relation in gold_relations
        if relation.kind in LOCATION_KINDS and relation.truth == TruthValue.TRUE
        and relation.subject in inventory_ids
        and relation.target in inventory_ids
    ]
    groups = _candidate_groups(candidates)
    queries: List[ParentQueryResult] = []
    for relation in true_parents:
        key = (relation.kind, relation.subject, relation.target)
        predictions = groups.get(key, [])
        qualifying = [
            candidate
            for candidate in predictions
            if candidate.judgment == TruthValue.TRUE
        ]
        # Duplicate assertions are structurally ambiguous and are not repaired.
        candidate = qualifying[0] if len(predictions) == 1 and qualifying else None
        rank = candidate.rank if candidate is not None else None
        queries.append(
            ParentQueryResult(
                subject=relation.subject,
                gold_relation=_key_text(key),
                query_group=(candidate.query_group if candidate is not None else None),
                rank=rank,
                reciprocal_rank=(1.0 / rank if rank is not None else 0.0),
            )
        )

    hit_count = sum(query.rank is not None for query in queries)
    top1_count = sum(query.rank == 1 for query in queries)
    recall_at_k = {
        k: _ratio(
            sum(
                query.rank is not None and query.rank <= k
                for query in queries
            ),
            len(queries),
        )
        for k in recall_ks
    }
    return ParentRankingMetrics(
        query_count=len(queries),
        hit_count=hit_count,
        top1_count=top1_count,
        top1_accuracy=_ratio(top1_count, len(queries)),
        recall_at_k=recall_at_k,
        mean_reciprocal_rank=(
            sum(query.reciprocal_rank for query in queries) / len(queries)
            if queries
            else None
        ),
        queries=queries,
    )


def _protocol_metrics(relation_samples: Sequence[object]) -> ProtocolMetrics:
    statuses = ("valid", "invalid_json", "schema_error", "api_error")
    status_counts = {
        status: sum(sample.status == status for sample in relation_samples)
        for status in statuses
    }
    schema_valid_count = status_counts["valid"]
    attempt_count = len(relation_samples)
    return ProtocolMetrics(
        attempt_count=attempt_count,
        schema_valid_count=schema_valid_count,
        schema_invalid_count=attempt_count - schema_valid_count,
        schema_valid_rate=_ratio(schema_valid_count, attempt_count),
        retry_count=max(0, attempt_count - 1),
        has_schema_valid_sample=schema_valid_count > 0,
        status_counts=status_counts,
        failed_sample_ids=[
            sample.sample_id
            for sample in relation_samples
            if sample.status != "valid"
        ],
    )


def _cycle_components(edges: Iterable[Tuple[str, str]]) -> List[List[str]]:
    """Return deterministic strongly-connected cyclic components."""

    adjacency: Dict[str, set[str]] = defaultdict(set)
    nodes = set()
    for subject, target in edges:
        adjacency[subject].add(target)
        nodes.update((subject, target))

    index = 0
    indices: Dict[str, int] = {}
    lowlinks: Dict[str, int] = {}
    stack: List[str] = []
    on_stack = set()
    components: List[List[str]] = []

    def visit(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for target in sorted(adjacency[node]):
            if target not in indices:
                visit(target)
                lowlinks[node] = min(lowlinks[node], lowlinks[target])
            elif target in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[target])

        if lowlinks[node] != indices[node]:
            return
        component = []
        while True:
            member = stack.pop()
            on_stack.remove(member)
            component.append(member)
            if member == node:
                break
        component.sort()
        if len(component) > 1 or node in adjacency[node]:
            components.append(component)

    for node in sorted(nodes):
        if node not in indices:
            visit(node)
    return sorted(components)


def _gold_strict_ancestors(
    gold_relations: Sequence[object],
) -> Dict[str, set[str]]:
    parent = {
        relation.subject: relation.target
        for relation in gold_relations
        if relation.kind in PARENT_GRAPH_KINDS and relation.truth == TruthValue.TRUE
    }
    ancestors: Dict[str, set[str]] = {}
    for subject, immediate_parent in parent.items():
        current = parent.get(immediate_parent)
        strict = set()
        while current is not None:
            strict.add(current)
            current = parent.get(current)
        ancestors[subject] = strict
    return ancestors


def _target_role_matches(kind: RelationKind, target_roles: set[EntityRole]) -> bool:
    required = {
        RelationKind.DIRECT_SUPPORT: EntityRole.SURFACE,
        RelationKind.INSIDE: EntityRole.CONTAINER,
        RelationKind.HELD: EntityRole.ROBOT,
    }[kind]
    return required in target_roles


def _structural_metrics(
    oracle: OracleScene,
    gold_relations: Sequence[object],
    candidates: Sequence[object],
) -> StructuralMetrics:
    inventory = {entity.id: entity for entity in oracle.entities}
    groups = _candidate_groups(candidates)
    conflicts = _conflicted_keys(groups)
    true_keys = {
        key
        for key, entries in groups.items()
        if any(entry.judgment == TruthValue.TRUE for entry in entries)
    }

    locations_by_subject: Dict[str, List[RelationKey]] = defaultdict(list)
    for key in true_keys:
        locations_by_subject[key[1]].append(key)

    unknown_endpoints = {
        key
        for key in groups
        if key[1] not in inventory or key[2] not in inventory
    }
    self_edges = {key for key in true_keys if key[1] == key[2]}
    parent_edges = {
        (subject, target)
        for kind, subject, target in true_keys
        if kind in PARENT_GRAPH_KINDS
    }
    role_mismatches = {
        key
        for key in true_keys
        if key[2] in inventory
        and not _target_role_matches(key[0], set(inventory[key[2]].roles))
    }
    strict_ancestors = _gold_strict_ancestors(gold_relations)
    shortcuts = {
        key
        for key in true_keys
        if key[0] in PARENT_GRAPH_KINDS
        and key[2] in strict_ancestors.get(key[1], set())
    }
    duplicates = {
        key for key, entries in groups.items() if len(entries) > 1
    }
    multi_locations = {
        subject: sorted(_key_text(key) for key in keys)
        for subject, keys in sorted(locations_by_subject.items())
        if len(keys) > 1
    }
    cycles = _cycle_components(parent_edges)

    return StructuralMetrics(
        duplicate_triple_count=len(duplicates),
        duplicate_triples=sorted(_key_text(key) for key in duplicates),
        triple_conflict_count=len(conflicts),
        triple_conflicts=sorted(_key_text(key) for key in conflicts),
        multi_location_subject_count=len(multi_locations),
        multi_location_subjects=multi_locations,
        self_edge_count=len(self_edges),
        self_edges=sorted(_key_text(key) for key in self_edges),
        cycle_component_count=len(cycles),
        cycle_components=cycles,
        target_role_mismatch_count=len(role_mismatches),
        target_role_mismatches=sorted(
            _key_text(key) for key in role_mismatches
        ),
        unknown_endpoint_count=len(unknown_endpoints),
        unknown_endpoint_triples=sorted(
            _key_text(key) for key in unknown_endpoints
        ),
        transitive_shortcut_count=len(shortcuts),
        transitive_shortcuts=sorted(_key_text(key) for key in shortcuts),
    )


def evaluate_closed_inventory(
    prediction: RawVLMCandidateScene,
    oracle: OracleScene,
    *,
    recall_ks: Sequence[int] = (1, 3, 5),
    scored_relations: Optional[Sequence[RelationKey]] = None,
) -> ClosedInventoryEvaluation:
    """Evaluate each raw VLM sample against explicit Oracle relation labels.

    Args:
        prediction: Raw samples and candidate relations.  Entity ids are treated
            as exact closed-inventory ids; no fuzzy entity matching is performed.
        oracle: Validated gold scene.  Callers must choose the evidence-matched
            fixture (for Desktop-16 image-only evaluation this is
            ``desktop_16_image_only.json``).
        recall_ks: Positive ranks reported for immediate-parent recall.
        scored_relations: Optional exact Oracle relation-key whitelist.  Both the
            primary planning subset and all-edge diagnostics are restricted to
            this set before metrics are computed.

    Returns:
        A report containing one independent result per declared relation-stage
        attempt, including failed attempts.

    Raises:
        ValueError: If rank cutoffs are invalid, the input is not the primary
            closed-inventory track, the prediction references a different
            source scene than the Oracle fixture, or no relation-stage attempt
            is declared.
    """

    if not recall_ks or any(not isinstance(k, int) or k <= 0 for k in recall_ks):
        raise ValueError("recall_ks must contain positive integers")
    recall_ks = tuple(sorted(set(recall_ks)))

    if prediction.input.inventory_mode != "closed_inventory":
        raise ValueError(
            "Closed-inventory exact-id evaluation requires inventory_mode="
            "'closed_inventory'"
        )
    if prediction.source_task is not None and oracle.source_task is not None:
        same_scene = prediction.source_task == oracle.source_task
    else:
        same_scene = prediction.scene_id == oracle.scene_id
    if not same_scene:
        raise ValueError(
            "Prediction and Oracle refer to different scenes: "
            f"prediction={prediction.source_task or prediction.scene_id!r}, "
            f"oracle={oracle.source_task or oracle.scene_id!r}"
        )

    relation_samples = [
        sample for sample in prediction.samples if sample.stage == "relations"
    ]
    if not relation_samples:
        raise ValueError("Prediction contains no relation-stage attempts")
    protocol = _protocol_metrics(relation_samples)

    relation_by_key = {
        (relation.kind, relation.subject, relation.target): relation
        for relation in oracle.relations
    }
    if scored_relations is None:
        scoped_relations = list(oracle.relations)
    else:
        scored_keys = set(scored_relations)
        if not scored_keys:
            raise ValueError("scored_relations must not be empty")
        if len(scored_keys) != len(scored_relations):
            raise ValueError("scored_relations must contain unique relation keys")
        missing_scored = scored_keys - set(relation_by_key)
        if missing_scored:
            raise ValueError(
                "scored_relations contains keys absent from Oracle: "
                f"{sorted(_key_text(key) for key in missing_scored)}"
            )
        scoped_relations = [
            relation
            for relation in oracle.relations
            if (relation.kind, relation.subject, relation.target) in scored_keys
        ]

    planning_relations = [
        relation for relation in scoped_relations if relation.planning_relevant
    ]
    all_edge_gold_labels = {
        (relation.kind, relation.subject, relation.target): relation.truth
        for relation in scoped_relations
    }
    planning_gold_labels = {
        (relation.kind, relation.subject, relation.target): relation.truth
        for relation in planning_relations
    }
    inventory_ids = {entity.id for entity in prediction.entities}
    gold_labels = {
        key: truth
        for key, truth in planning_gold_labels.items()
        if key[1] in inventory_ids and key[2] in inventory_ids
    }
    all_edge_gold_labels_in_inventory = {
        key: truth
        for key, truth in all_edge_gold_labels.items()
        if key[1] in inventory_ids and key[2] in inventory_ids
    }
    excluded_gold = set(planning_gold_labels) - set(gold_labels)
    all_edge_excluded_gold = (
        set(all_edge_gold_labels) - set(all_edge_gold_labels_in_inventory)
    )
    candidates_by_sample: Dict[str, List[object]] = defaultdict(list)
    for candidate in prediction.relation_candidates:
        candidates_by_sample[candidate.sample_id].append(candidate)

    relation_sample_ids = {sample.sample_id for sample in relation_samples}
    wrong_stage_sample_ids = set(candidates_by_sample) - relation_sample_ids
    if wrong_stage_sample_ids:
        raise ValueError(
            "Relation candidates reference non-relation-stage samples: "
            f"{sorted(wrong_stage_sample_ids)}"
        )

    sample_results = []
    for sample in relation_samples:
        sample_candidates = candidates_by_sample.get(sample.sample_id, [])
        sample_results.append(
            SampleEvaluation(
                sample_id=sample.sample_id,
                status=sample.status,
                schema_valid=sample.status == "valid",
                num_candidates=len(sample_candidates),
                ternary=_ternary_metrics(gold_labels, sample_candidates),
                direct_parent=_parent_ranking_metrics(
                    planning_relations,
                    sample_candidates,
                    recall_ks,
                    inventory_ids,
                ),
                all_edge_ternary=_ternary_metrics(
                    all_edge_gold_labels_in_inventory,
                    sample_candidates,
                ),
                all_edge_direct_parent=_parent_ranking_metrics(
                    scoped_relations,
                    sample_candidates,
                    recall_ks,
                    inventory_ids,
                ),
                structural=_structural_metrics(
                    oracle,
                    scoped_relations,
                    sample_candidates,
                ),
            )
        )

    return ClosedInventoryEvaluation(
        prediction_scene_id=prediction.scene_id,
        oracle_scene_id=oracle.scene_id,
        oracle_observation_scope=oracle.observation_scope,
        primary_gold_scope="planning_relevant_only",
        protocol=protocol,
        excluded_gold_count=len(excluded_gold),
        excluded_gold_triples=sorted(_key_text(key) for key in excluded_gold),
        all_edge_excluded_gold_count=len(all_edge_excluded_gold),
        all_edge_excluded_gold_triples=sorted(
            _key_text(key) for key in all_edge_excluded_gold
        ),
        samples=sample_results,
    )


__all__ = [
    "ClosedInventoryEvaluation",
    "ParentQueryResult",
    "ParentRankingMetrics",
    "ProtocolMetrics",
    "SampleEvaluation",
    "StructuralMetrics",
    "TernaryMetrics",
    "TruthClassMetrics",
    "evaluate_closed_inventory",
]
