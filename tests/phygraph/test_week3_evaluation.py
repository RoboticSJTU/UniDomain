import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from unidomain.phygraph.belief_schemas import PhysicalBeliefScene
from unidomain.phygraph.consistency import (
    load_category_role_catalog,
    load_week3_resolver_config,
    load_week3_task_context,
    make_input_binding,
    resolve_physical_belief,
)
from unidomain.phygraph.schemas import OracleScene
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene
from unidomain.phygraph.week2_manifest import load_week2_manifest
from unidomain.phygraph.week3_evaluation import evaluate_belief_against_oracle

pytestmark = pytest.mark.frozen

ROOT = Path(__file__).resolve().parents[2]
WEEK2_ROOT = ROOT / "outputs/phygraph_week2/gpt-4.1/closed_inventory"
RELEASE = ROOT / "data/phygraph/week2_gpt41_closed_v1_inference_release.json"
WEEK2_MANIFEST = ROOT / "data/phygraph/week2_manifest.json"
STUDY = ROOT / "data/phygraph/week3/inference_study_v1.json"
CATALOG = ROOT / "data/phygraph/week3/category_roles_v1.json"
CONFIG = ROOT / "data/phygraph/week3/resolver_config_v1.json"
CONTEXT_ROOT = ROOT / "data/phygraph/week3/context"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _belief(scene_id, sample_index=0, strategy="global_consistency"):
    candidate = WEEK2_ROOT / scene_id / f"sample_{sample_index}/raw_candidate_scene.json"
    context_path = CONTEXT_ROOT / f"{scene_id}.json"
    raw = RawVLMCandidateScene.model_validate_json(
        candidate.read_text(encoding="utf-8")
    )
    binding = make_input_binding(
        repository_root=ROOT,
        study_manifest_path=STUDY,
        candidate_path=candidate,
        week2_release_path=RELEASE,
        week2_input_manifest_path=None,
        role_catalog_path=CATALOG,
        task_context_path=context_path,
        resolver_config_path=CONFIG,
    )
    belief, _ = resolve_physical_belief(
        raw,
        load_category_role_catalog(CATALOG),
        load_week3_task_context(context_path),
        binding,
        strategy=strategy,
        config=load_week3_resolver_config(CONFIG),
    )
    return belief


def test_desktop_perception_and_fused_scopes_are_not_interchangeable():
    belief = _belief("desktop_16")
    manifest = load_week2_manifest(WEEK2_MANIFEST)
    scene = next(item for item in manifest.scenes if item.scene_id == "desktop_16")
    image_oracle_path = ROOT / scene.oracle
    image_oracle = OracleScene.model_validate_json(
        image_oracle_path.read_text(encoding="utf-8")
    )
    fused_path = ROOT / "data/phygraph/oracle/desktop_16.json"
    fused_oracle = OracleScene.model_validate_json(
        fused_path.read_text(encoding="utf-8")
    )

    perception = evaluate_belief_against_oracle(
        belief,
        image_oracle,
        oracle_sha256=_sha256(image_oracle_path),
        gold_scope="week2_image_only_scored_relations",
        scored_relations=[relation.key() for relation in scene.scored_relations],
    )
    fused = evaluate_belief_against_oracle(
        belief,
        fused_oracle,
        oracle_sha256=_sha256(fused_path),
        gold_scope="oracle_fused_all_planning_relevant_true_locations",
    )

    assert perception.oracle_observation_scope == "image_only"
    assert perception.gold_subject_count == 2
    assert perception.coverage == 1.0
    assert fused.oracle_observation_scope == "oracle_fused"
    assert fused.gold_subject_count == 3
    assert fused.coverage == pytest.approx(2 / 3)
    assert fused.abstained_subjects == ["tissue1"]


def test_belief_schema_rejects_selected_parent_without_anchor_evidence():
    belief = _belief("kitchen_12")
    data = belief.model_dump(mode="json")
    resolution = next(
        item for item in data["resolutions"] if item["subject"] == "jujube1"
    )
    resolution["selected_target"] = "table1"

    with pytest.raises(ValidationError, match="no matching anchor"):
        PhysicalBeliefScene.model_validate(data)
