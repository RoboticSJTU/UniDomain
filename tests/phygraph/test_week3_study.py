from pathlib import Path

import pytest

from unidomain.phygraph.study import (
    load_week3_study,
    require_study_artifact,
    verify_week3_study,
)

pytestmark = pytest.mark.frozen

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_STUDY_PATH = (
    ROOT / "data/phygraph/week3/inference_study_v1.json"
)
EVALUATION_STUDY_PATH = (
    ROOT / "data/phygraph/week3/evaluation_study_v1.json"
)


@pytest.mark.frozen
def test_week3_inference_study_freezes_inputs_without_gold_artifacts():
    study = load_week3_study(INFERENCE_STUDY_PATH)

    verified = verify_week3_study(study, ROOT)

    assert len(verified) == len(study.artifacts)
    assert study.study_phase == "inference"
    assert study.evaluation_scenes == []
    assert all(
        artifact.kind not in {"week2_input_manifest", "evaluation_oracle"}
        for artifact in study.artifacts
    )
    assert study.strategies == [
        "local_top1",
        "typed_local_anchor",
        "global_consistency",
    ]
    assert {
        entry.scene_id: entry.sample_indices for entry in study.run_matrix
    } == {
        "combination_16": [0, 1, 2],
        "desktop_16": [0, 1, 2],
        "kitchen_12": [0, 1, 2],
    }
    artifact = require_study_artifact(
        study,
        ROOT,
        ROOT / "data/phygraph/week3/resolver_config_v1.json",
        "resolver_config",
    )
    assert artifact.kind == "resolver_config"


@pytest.mark.frozen
def test_week3_evaluation_study_binds_inference_and_scene_oracles():
    inference = load_week3_study(INFERENCE_STUDY_PATH)
    evaluation = load_week3_study(EVALUATION_STUDY_PATH)

    verify_week3_study(evaluation, ROOT)

    assert evaluation.study_phase == "evaluation"
    assert evaluation.run_matrix == inference.run_matrix
    assert {item.scene_id for item in evaluation.evaluation_scenes} == {
        "combination_16",
        "desktop_16",
        "kitchen_12",
    }
    receipt = require_study_artifact(
        evaluation,
        ROOT,
        INFERENCE_STUDY_PATH,
        "inference_study",
    )
    assert receipt.kind == "inference_study"


def test_week3_study_verification_fails_on_any_source_hash_change():
    study = load_week3_study(INFERENCE_STUDY_PATH)
    artifacts = list(study.artifacts)
    artifacts[0] = artifacts[0].model_copy(update={"sha256": "0" * 64})
    tampered = study.model_copy(update={"artifacts": artifacts})

    with pytest.raises(ValueError, match="hash mismatch"):
        verify_week3_study(tampered, ROOT)
