import hashlib
from pathlib import Path

import pytest

from unidomain.phygraph.release import load_week2_release
from unidomain.phygraph.week3_cli import main

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_RELEASE = (
    ROOT / "data/phygraph/week2_gpt41_closed_v1_inference_release.json"
)
INFERENCE_STUDY = ROOT / "data/phygraph/week3/inference_study_v1.json"


def _resolve_args(scene_id, sample_index, output):
    candidate = (
        ROOT
        / "outputs/phygraph_week2/gpt-4.1/closed_inventory"
        / f"{scene_id}/sample_{sample_index}/raw_candidate_scene.json"
    )
    return [
        "resolve",
        "--candidate",
        str(candidate),
        "--week2-release",
        str(INFERENCE_RELEASE),
        "--manifest-scene",
        scene_id,
        "--root",
        str(ROOT),
        "--role-catalog",
        str(ROOT / "data/phygraph/week3/category_roles_v1.json"),
        "--task-context",
        str(ROOT / f"data/phygraph/week3/context/{scene_id}.json"),
        "--resolver-config",
        str(ROOT / "data/phygraph/week3/resolver_config_v1.json"),
        "--inference-study-manifest",
        str(INFERENCE_STUDY),
        "--output",
        str(output),
        "--strategy",
        "global_consistency",
    ]


def _tree_hashes(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_inference_release_contains_only_candidate_run_pairs():
    release = load_week2_release(INFERENCE_RELEASE)

    assert release.release_scope == "inference_only"
    assert len(release.artifacts) == 18
    assert {artifact.kind for artifact in release.artifacts} == {
        "candidate",
        "run_manifest",
    }
    assert "week2_manifest.json" not in INFERENCE_RELEASE.read_text(
        encoding="utf-8"
    )


@pytest.mark.frozen
@pytest.mark.parametrize(
    ("scene_id", "sample_index"),
    [
        (scene_id, sample_index)
        for scene_id in ("combination_16", "desktop_16", "kitchen_12")
        for sample_index in range(3)
    ],
)
def test_resolve_process_never_opens_gold_files(
    monkeypatch,
    tmp_path,
    scene_id,
    sample_index,
):
    original_open = Path.open
    forbidden_files = {
        (ROOT / "data/phygraph/week2_manifest.json").resolve(),
        (ROOT / "data/phygraph/week2_gpt41_closed_v1_release.json").resolve(),
        (ROOT / "data/phygraph/week3/study_v1.json").resolve(),
        (ROOT / "data/phygraph/week3/evaluation_study_v1.json").resolve(),
        (ROOT / "outputs/phygraph_week2/gpt-4.1/summary.json").resolve(),
        (ROOT / "docs/phygraph_week2_gpt41_results.md").resolve(),
    }
    oracle_root = (ROOT / "data/phygraph/oracle").resolve()
    week2_runs = (
        ROOT / "outputs/phygraph_week2/gpt-4.1/closed_inventory"
    ).resolve()

    def guarded_open(path, *args, **kwargs):
        resolved = Path(path).expanduser().resolve()
        is_run_evaluation = (
            resolved.is_relative_to(week2_runs)
            and resolved.name == "evaluation.json"
        )
        if (
            resolved in forbidden_files
            or resolved.is_relative_to(oracle_root)
            or is_run_evaluation
        ):
            raise AssertionError(f"Inference attempted to open gold file: {resolved}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    output = tmp_path / "isolated_resolve"
    exit_code = main(_resolve_args(scene_id, sample_index, output))

    assert exit_code in {0, 2}
    assert (output / "resolution_manifest.json").is_file()


@pytest.mark.frozen
def test_resolve_is_create_only_and_does_not_change_first_run(tmp_path):
    output = tmp_path / "create_only"
    args = _resolve_args("combination_16", 1, output)

    assert main(args) == 0
    before = _tree_hashes(output)
    with pytest.raises(FileExistsError):
        main(args)

    assert _tree_hashes(output) == before


def test_compilation_requires_explicit_frozen_spec(tmp_path):
    args = _resolve_args("combination_16", 1, tmp_path / "missing_spec")
    args.extend(["--domain", str(ROOT / "data/meta_domain/meta_domain.json")])

    with pytest.raises(ValueError, match="explicit frozen --spec"):
        main(args)
