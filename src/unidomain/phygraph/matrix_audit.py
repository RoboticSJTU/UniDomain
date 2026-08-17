"""Study-level completeness and fairness gate for formal Week-3 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from unidomain.phygraph.environment import (
    load_runtime_environment,
    verify_runtime_environment,
)
from unidomain.phygraph.study import (
    load_week3_study,
    require_study_phase,
    verify_week3_study,
)

RunKey = Tuple[str, str, int]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_object(path: Path, label: str) -> Dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _safe_run_file(run_dir: Path, relative: str) -> Path:
    path = (run_dir / relative).resolve()
    if not path.is_relative_to(run_dir) or not path.is_file():
        raise ValueError(f"Invalid resolution artifact path: {relative!r}")
    return path


def _verify_run_artifacts(
    run_dir: Path,
    manifest: Mapping[str, object],
) -> List[Dict[str, str]]:
    raw_receipts = manifest.get("artifacts")
    if not isinstance(raw_receipts, list):
        raise ValueError("Resolution manifest has no artifact receipts")
    receipts: List[Dict[str, str]] = []
    paths = []
    for raw in raw_receipts:
        if not isinstance(raw, dict):
            raise ValueError("Resolution artifact receipt must be an object")
        relative = raw.get("path")
        digest = raw.get("sha256")
        kind = raw.get("kind")
        if not all(isinstance(value, str) and value for value in (relative, digest, kind)):
            raise ValueError("Malformed resolution artifact receipt")
        path = _safe_run_file(run_dir, relative)
        if _sha256_file(path) != digest:
            raise ValueError(f"Resolution artifact hash mismatch: {relative}")
        paths.append(relative)
        receipts.append({"path": relative, "sha256": digest, "kind": kind})
    if len(paths) != len(set(paths)):
        raise ValueError("Resolution artifact receipts contain duplicate paths")
    actual = {
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file() and path.name != "resolution_manifest.json"
    }
    if set(paths) != actual:
        raise ValueError("Resolution artifact receipts are not directory-complete")
    required = {
        "physical_belief.json",
        "planning_projection.json",
        "resolver_config.json",
        "input_binding.json",
        "constraint_trace.json",
    }
    if not required.issubset(actual):
        raise ValueError("Resolution run is missing required belief artifacts")
    return receipts


def _expected_keys(study) -> set[RunKey]:
    return {
        (strategy, entry.scene_id, sample_index)
        for strategy in study.strategies
        for entry in study.run_matrix
        for sample_index in entry.sample_indices
    }


def audit_formal_matrix(
    *,
    repository_root: Path,
    inference_study_path: Path,
    resolution_root: Path,
) -> Dict[str, object]:
    root = repository_root.expanduser().resolve()
    study_path = inference_study_path.expanduser().resolve()
    runs_root = resolution_root.expanduser().resolve()
    if not study_path.is_relative_to(root) or not runs_root.is_relative_to(root):
        raise ValueError("Study and resolution root must be inside the repository")
    study_sha256 = _sha256_file(study_path)
    study = load_week3_study(study_path)
    require_study_phase(study, "inference")
    verify_week3_study(study, root)
    environment_artifacts = [
        artifact for artifact in study.artifacts if artifact.kind == "environment"
    ]
    if len(environment_artifacts) != 1:
        raise ValueError("Inference study has no unique environment receipt")
    environment_path = (root / environment_artifacts[0].path).resolve()
    runtime = verify_runtime_environment(
        load_runtime_environment(environment_path),
        root,
    )

    expected = _expected_keys(study)
    manifests = sorted(runs_root.rglob("resolution_manifest.json"))
    rows = []
    bindings: Dict[Tuple[str, int], Dict[str, object]] = {}
    provenances: Dict[Tuple[str, int], Dict[str, object]] = {}
    seen: Dict[RunKey, Path] = {}
    for manifest_path in manifests:
        run_dir = manifest_path.parent.resolve()
        relative = manifest_path.relative_to(runs_root)
        if len(relative.parts) != 4 or relative.name != "resolution_manifest.json":
            raise ValueError(f"Unexpected resolution-manifest layout: {relative}")
        strategy, scene_id, sample_dir, _ = relative.parts
        if not sample_dir.startswith("sample_") or not sample_dir[7:].isdigit():
            raise ValueError(f"Malformed sample directory: {sample_dir}")
        sample_index = int(sample_dir[7:])
        key = (strategy, scene_id, sample_index)
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate formal run: {key}")
        seen[key] = manifest_path

        manifest_sha256 = _sha256_file(manifest_path)
        manifest = _load_object(manifest_path, "resolution manifest")
        if manifest.get("schema_version") != "week3-resolution-run-v1" or (
            manifest.get("command") != "resolve"
        ):
            raise ValueError(f"Unsupported resolution manifest for {key}")
        if manifest.get("formal_result") is not True:
            raise ValueError(f"Non-formal run in formal matrix: {key}")
        integrity = manifest.get("input_integrity")
        if not isinstance(integrity, dict) or (
            integrity.get("status") != "verified_after_execution"
        ):
            raise ValueError(f"Unverified resolution inputs for {key}")
        if manifest.get("strategy") != strategy:
            raise ValueError(f"Strategy/path mismatch for {key}")

        provenance = manifest.get("strict_week2_provenance")
        binding = manifest.get("input_binding")
        week3_inputs = manifest.get("week3_inputs")
        if not all(
            isinstance(value, dict)
            for value in (provenance, binding, week3_inputs)
        ):
            raise ValueError(f"Missing input binding for {key}")
        scene_record = provenance.get("scene")
        if not isinstance(scene_record, dict) or (
            scene_record.get("manifest_scene") != scene_id
        ):
            raise ValueError(f"Scene/path mismatch for {key}")
        if binding.get("study_manifest_sha256") != study_sha256:
            raise ValueError(f"Inference-study hash mismatch for {key}")
        if binding.get("week2_input_manifest_sha256") is not None:
            raise ValueError(f"Gold manifest leaked into inference binding for {key}")
        study_record = week3_inputs.get("inference_study_manifest")
        if not isinstance(study_record, dict) or (
            study_record.get("sha256") != study_sha256
            or study_record.get("sample_index") != sample_index
        ):
            raise ValueError(f"Study receipt mismatch for {key}")
        if week3_inputs.get("runtime_environment") != runtime:
            raise ValueError(f"Runtime receipt mismatch for {key}")
        for record_name, binding_name in (
            ("role_catalog", "role_catalog_sha256"),
            ("task_context", "task_context_sha256"),
            ("resolver_config", "resolver_config_sha256"),
        ):
            record = week3_inputs.get(record_name)
            if not isinstance(record, dict) or (
                record.get("sha256") != binding.get(binding_name)
            ):
                raise ValueError(f"{record_name} receipt mismatch for {key}")

        pipeline = manifest.get("pipeline")
        if not isinstance(pipeline, dict) or (
            pipeline.get("requested") is not True
            or pipeline.get("planner_requested") is not True
            or pipeline.get("allow_unknown") is not False
        ):
            raise ValueError(f"Formal planner protocol mismatch for {key}")
        if pipeline.get("status") not in {
            "complete",
            "failed",
            "skipped_projection_not_ready",
            "no_plan",
        }:
            raise ValueError(f"Unknown pipeline status for {key}")
        _verify_run_artifacts(run_dir, manifest)

        comparison_key = (scene_id, sample_index)
        if comparison_key in bindings and bindings[comparison_key] != binding:
            raise ValueError(f"Strategies received different bindings for {comparison_key}")
        if comparison_key in provenances and provenances[comparison_key] != provenance:
            raise ValueError(
                f"Strategies received different Week-2 inputs for {comparison_key}"
            )
        bindings[comparison_key] = dict(binding)
        provenances[comparison_key] = dict(provenance)
        rows.append(
            {
                "strategy": strategy,
                "scene_id": scene_id,
                "sample_index": sample_index,
                "resolution_manifest": manifest_path.relative_to(root).as_posix(),
                "resolution_manifest_sha256": manifest_sha256,
                "binding_sha256": _canonical_sha256(binding),
                "projection_status": manifest.get("projection_status"),
                "pipeline_status": pipeline.get("status"),
            }
        )

    if set(seen) != expected:
        missing = sorted(expected - set(seen))
        extra = sorted(set(seen) - expected)
        raise ValueError(f"Incomplete formal matrix: missing={missing}, extra={extra}")
    rows.sort(key=lambda row: (row["strategy"], row["scene_id"], row["sample_index"]))
    strategy_summary = {}
    for strategy in study.strategies:
        selected = [row for row in rows if row["strategy"] == strategy]
        strategy_summary[strategy] = {
            "run_count": len(selected),
            "planner_complete_count": sum(
                row["pipeline_status"] == "complete" for row in selected
            ),
            "projection_ready_count": sum(
                row["projection_status"] == "ready" for row in selected
            ),
        }
    return {
        "schema_version": "week3-formal-matrix-audit-v1",
        "complete": True,
        "fair_inputs": True,
        "expected_run_count": len(expected),
        "verified_run_count": len(rows),
        "inference_study": {
            "path": study_path.relative_to(root).as_posix(),
            "sha256": study_sha256,
            "study_id": study.study_id,
        },
        "runtime_environment": runtime,
        "resolution_root": runs_root.relative_to(root).as_posix(),
        "strategy_summary": strategy_summary,
        "runs": rows,
    }


def _write_json_exclusive(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit completeness and fairness of a formal Week-3 matrix."
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inference-study-manifest", required=True, type=Path)
    parser.add_argument("--resolution-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = audit_formal_matrix(
        repository_root=args.root,
        inference_study_path=args.inference_study_manifest,
        resolution_root=args.resolution_root,
    )
    _write_json_exclusive(args.output.expanduser().resolve(), result)
    print(f"Formal matrix audit -> {args.output.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
