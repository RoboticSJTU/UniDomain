from collections import Counter
from pathlib import Path

import pytest

from unidomain.phygraph.release import (
    ReleaseArtifact,
    Week2ReleaseManifest,
    load_week2_release,
    verify_week2_release,
)
from unidomain.phygraph.schemas import OracleScene
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene
from unidomain.phygraph.week2_sparse import evaluate_sparse_closed_inventory

ROOT = Path(__file__).resolve().parents[2]
RELEASE_PATH = ROOT / "data" / "phygraph" / "week2_gpt41_closed_v1_release.json"
KITCHEN_SAMPLE_2 = (
    ROOT
    / "outputs"
    / "phygraph_week2"
    / "gpt-4.1"
    / "closed_inventory"
    / "kitchen_12"
    / "sample_2"
    / "raw_candidate_scene.json"
)


@pytest.mark.frozen
def test_frozen_week2_release_verifies_every_declared_artifact():
    release = load_week2_release(RELEASE_PATH)

    verified = verify_week2_release(release, ROOT)

    assert len(verified) == len(release.artifacts) == 34
    assert Counter(artifact.kind for artifact in release.artifacts) == {
        "contract": 3,
        "prompt": 1,
        "input_manifest": 1,
        "report": 1,
        "summary": 1,
        "evaluation": 9,
        "candidate": 9,
        "run_manifest": 9,
    }
    assert all(path.is_file() for path in verified)


def test_release_verification_fails_closed_on_hash_mismatch(tmp_path):
    artifact_path = tmp_path / "artifact.txt"
    artifact_path.write_text("tampered", encoding="utf-8")
    release = Week2ReleaseManifest(
        release_id="synthetic_release",
        frozen_contract="raw_vlm_candidates_0.2_sparse_proposals",
        git_head_at_freeze="0" * 40,
        source_recovery_note="Synthetic mismatch test.",
        artifacts=[
            ReleaseArtifact(
                kind="contract",
                path="artifact.txt",
                sha256="0" * 64,
            )
        ],
    )

    with pytest.raises(ValueError, match="hash mismatch"):
        verify_week2_release(release, tmp_path)


@pytest.mark.frozen
def test_kitchen_sparse_metrics_do_not_treat_omission_as_false_or_unknown():
    prediction = RawVLMCandidateScene.model_validate_json(
        KITCHEN_SAMPLE_2.read_text(encoding="utf-8")
    )
    oracle = OracleScene.model_validate_json(
        (ROOT / "data" / "phygraph" / "oracle" / "kitchen_12.json").read_text(
            encoding="utf-8"
        )
    )

    report = evaluate_sparse_closed_inventory(prediction, oracle)
    sample = report.samples[0]

    assert report.contract == "raw_vlm_candidates_0.2_sparse_proposals"
    assert report.absence_semantics == "not_proposed_neither_false_nor_unknown"
    assert sample.relation.gold_false_count == 4
    assert sample.relation.not_proposed_labelled_count == 4
    assert sample.relation.explicit_false_correct_count == 0
    assert sample.relation.explicit_false_recall == 0.0
    assert sample.relation.explicit_unknown_correct_count == 0
    assert sample.anchor.same_anchor_multi_modes == {
        "jujube1->bowl1": ["direct_support", "inside"],
        "walnut1->bowl1": ["direct_support", "inside"],
    }
    assert sample.anchor.competing_anchor_subject_count == 0
